import os
import sys
import json
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from train_phase3 import (
    inject_dual_lora_into_rwkv,
    detect_dual_lora_ranks,
    load_dual_lora_state_dict,
    set_rwkv_lora_rollout_merged,
    ensure_phase3_fp32_scalars,
    sample_top_p_batch,
)
from src.memory.phase3_write_trainer import split_prompt_body_and_tail

RWKV_PATH = r"G:\models\RWKV7-G1k-1.5B-20260930"
CKPT_PATH = os.path.join(ROOT, "checkpoints", "phase3_v2", "phase3_mb_001100.pt")
TASKS_JSON = os.path.join(ROOT, "benchmarks", "simple_test_extended", "tasks.json")


def load_real_model():
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(RWKV_PATH, trust_remote_code=True)
    rwkv = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv, RWKV_PATH, device="cpu")
    rwkv = rwkv.to(device=device, dtype=torch.bfloat16)

    bank = K2HorizonKnowledgeBank.__new__(K2HorizonKnowledgeBank)
    torch.nn.Module.__init__(bank)
    bank.selected_layers = (9, 14, 20, 27)
    bank.hf_model = bank.native_decoder = None
    bank.device = "cpu"

    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv, knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=768, k_tokens=8, n_probes=8, rank=12,
        enable_memory_bus=True, enable_arith_module=False, enable_ukb_v2=True,
        ukb_m_slots=8, ukb_k_soft=16, ukb_k_resp=8, ukb_sane_a=3.0,
        enable_virtual_wkv=False, enable_mac_readout=True,
        enable_ds_msh=True, enable_vcro=True, enable_pointer_copy=True,
    ).to(device=device, dtype=torch.bfloat16)

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    r_mem, r_main = detect_dual_lora_ranks(ckpt["rwkv_lora"], 16, 32)
    inject_dual_lora_into_rwkv(hybrid.rwkv, lora_main_r=r_main, lora_mem_r=r_mem, early_layers=6)
    for k in ("memory_probes", "query_proj", "ukb", "memory_bus"):
        if k in ckpt:
            getattr(hybrid, k).load_state_dict(ckpt[k], strict=False)
    load_dual_lora_state_dict(hybrid.rwkv, ckpt["rwkv_lora"])
    hybrid.rwkv.mac_readouts.load_state_dict(ckpt["rwkv_mac_readouts"], strict=False)
    hybrid.rwkv.ds_msh.load_state_dict(ckpt["rwkv_ds_msh"], strict=False)
    hybrid.rwkv.pointer_head.load_state_dict(ckpt["rwkv_pointer_head"], strict=False)
    ensure_phase3_fp32_scalars(hybrid)

    hybrid.memory_bus.enable_semantic = True
    hybrid.memory_bus.enable_larimar = True
    hybrid.memory_bus.symbolic.enable_rosa = True
    hybrid.memory_bus.symbolic.enable_engram = True
    hybrid.memory_bus.symbolic.rosa.enable_undo_log = False
    hybrid.memory_bus.symbolic.engram.enable_undo_log = False
    hybrid.ukb.force_bypass_gates = True
    hybrid.ukb.force_disable_memory_bus = False
    hybrid.ukb.enable_query_hub = False
    hybrid.ukb.vcro_dropout_prob = 0.0

    hybrid.eval()
    set_rwkv_lora_rollout_merged(hybrid.rwkv, True)
    return hybrid, tok


def load_real_prompts(tok, n=8):
    with open(TASKS_JSON, "r", encoding="utf-8") as f:
        tasks = json.load(f)[:n]
    sys_p = (
        "You are a mathematical reasoning assistant. Solve the problem step by step inside <think>...</think>. "
        "After </think>, write only the concise final answer inside \\boxed{answer}."
    )
    return [f"System: {sys_p}\n\nUser: {t['problem']}\n\nAssistant: <think>\n" for t in tasks]


@torch.no_grad()
def check_parity(hybrid, tok, prompt_text: str):
    print("\n=== [1/2] Проверка паритета (Kit 1 vs Eager Reference) ===")
    device = "cuda"
    ids = tok.encode(prompt_text, add_special_tokens=False)
    body_ids, tail_ids = split_prompt_body_and_tail(torch.tensor(ids, dtype=torch.long, device=device), tok)

    # 1. Проверка DS-MSH fold/unfold
    assert hybrid.rwkv.ds_msh._w_folded, "DS-MSH должен быть свёрнут после hybrid.eval()!"
    x_probe = torch.tensor([ids[:32]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg_folded, _, _, _, _ = hybrid.rwkv(idx=x_probe, states=None, compute_logits=True, last_token_only=True)
    hybrid.rwkv.ds_msh.unfold_from_rwkv(hybrid.rwkv.blocks)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg_unfolded, _, _, _, _ = hybrid.rwkv(idx=x_probe, states=None, compute_logits=True, last_token_only=True)
    hybrid.rwkv.ds_msh.fold_into_rwkv(hybrid.rwkv.blocks)
    d_fold = (lg_folded.float() - lg_unfolded.float()).abs().max().item()
    print(f"  [OK] DS-MSH fold parity: max|d_logit|={d_fold:.5f} | argmax_match={bool((lg_folded.argmax(-1) == lg_unfolded.argmax(-1)).all())}")

    # 2. Полный паритет генерации 64 greedy токенов: Split CUDA Graph (Kit 1) vs Eager (CG=OFF)
    def run_64(use_cg: bool, with_vcro_history: bool):
        hybrid.rwkv.use_cuda_graph = use_cg
        hybrid.memory_bus.reset_session()
        hybrid.rwkv.clear_mac_context()
        sym_hook = hybrid.memory_bus.apply_symbolic_step
        st = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
        for s in st:
            s["att"]["att"] = s["att"]["att"].float()

        if with_vcro_history:
            # Прогоняем реальный промпт как прошлый чанк, чтобы активировать M+ + VCRO + PointerCopyHead
            p128 = torch.tensor([ids[:128] if len(ids) >= 128 else (ids + ids)[:128]], dtype=torch.long, device=device)
            p128_cpu = p128.cpu()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, st, _, _, h0 = hybrid.rwkv(idx=p128, states=st, return_layer_hiddens=True, symbolic_contour=sym_hook, compute_logits=False, tok_cpu=p128_cpu)
                st, _ = hybrid.forward_chunk_knowledge(
                    current_states=st, layer_hiddens=h0, disable_knowledge_bank=True,
                    disable_memory_bus=False, chunk_tok_cpu=p128_cpu, write_only=True,
                )

        b_gpu = body_ids.unsqueeze(0)
        b_cpu = b_gpu.cpu()
        t_gpu = tail_ids.unsqueeze(0)
        t_cpu = t_gpu.cpu()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, st, _, _, hb = hybrid.rwkv(idx=b_gpu, states=st, return_layer_hiddens=True, symbolic_contour=sym_hook, compute_logits=False, tok_cpu=b_cpu)
            st, _ = hybrid.forward_chunk_knowledge(
                current_states=st, layer_hiddens=hb, disable_knowledge_bank=True,
                disable_memory_bus=False, chunk_tok_cpu=b_cpu, query_tok_cpu=b_cpu, write_only=False, skip_vcro_append=True,
            )
            lg, st, _, _, _ = hybrid.rwkv(idx=t_gpu, states=st, return_layer_hiddens=True, symbolic_contour=sym_hook, compute_logits=True, last_token_only=True, tok_cpu=t_cpu)

        out_toks = []
        cur = lg[:, -1, :]
        for _ in range(64):
            nt = torch.argmax(cur, dim=-1)
            tid = int(nt.item())
            out_toks.append(tid)
            nc = torch.tensor([[tid]], dtype=torch.int64)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, st, _, _, _ = hybrid.rwkv(idx=nt.unsqueeze(1), states=st, return_layer_hiddens=True, symbolic_contour=sym_hook, tok_cpu=nc)
            cur = lg[:, -1, :]
        return out_toks

    for label, vcro_on in [("Reset (MAC only, Ptr=OFF)", False), ("Persist (MAC + Sparse Ptr=ON)", True)]:
        t_eager = run_64(use_cg=False, with_vcro_history=vcro_on)
        t_cg = run_64(use_cg=True, with_vcro_history=vcro_on)
        matches = sum(a == b for a, b in zip(t_eager, t_cg))
        print(f"  [{'OK' if matches == 64 else 'DIFF'}] {label:32s}: greedy match = {matches}/64 токенов")


@torch.no_grad()
def bench_decode(hybrid, tok, prompts, B: int, with_vcro: bool, use_grpo_sample: bool, steps: int = 128, label: str = ""):
    device = "cuda"
    hybrid.rwkv.use_cuda_graph = True
    hybrid.memory_bus.reset_session()
    hybrid.rwkv.clear_mac_context()
    sym = hybrid.memory_bus.symbolic
    sym.enable_profile = True
    sym.prof_rosa_sec = 0.0
    sym.prof_engram_sec = 0.0
    sym.prof_calls = 0
    sym_hook = hybrid.memory_bus.apply_symbolic_step

    ids0 = tok.encode(prompts[0], add_special_tokens=False)
    body_ids, tail_ids = split_prompt_body_and_tail(torch.tensor(ids0, dtype=torch.long, device=device), tok)
    st = hybrid.rwkv.get_initial_states(B, device, dtype=torch.bfloat16)
    for s in st:
        s["att"]["att"] = s["att"]["att"].float()

    if with_vcro:
        p128 = torch.tensor((ids0 + ids0)[:128], dtype=torch.long, device=device).unsqueeze(0).expand(B, -1).contiguous()
        p128_cpu = p128.cpu()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, st, _, _, h0 = hybrid.rwkv(idx=p128, states=st, return_layer_hiddens=True, symbolic_contour=sym_hook, compute_logits=False, tok_cpu=p128_cpu)
            st, _ = hybrid.forward_chunk_knowledge(
                current_states=st, layer_hiddens=h0, disable_knowledge_bank=True,
                disable_memory_bus=False, chunk_tok_cpu=p128_cpu, write_only=True,
            )

    b_gpu = body_ids.unsqueeze(0).expand(B, -1).contiguous()
    b_cpu = b_gpu.cpu()
    t_gpu = tail_ids.unsqueeze(0).expand(B, -1).contiguous()
    t_cpu = t_gpu.cpu()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, st, _, _, hb = hybrid.rwkv(idx=b_gpu, states=st, return_layer_hiddens=True, symbolic_contour=sym_hook, compute_logits=False, tok_cpu=b_cpu)
        st, _ = hybrid.forward_chunk_knowledge(
            current_states=st, layer_hiddens=hb, disable_knowledge_bank=True,
            disable_memory_bus=False, chunk_tok_cpu=b_cpu, query_tok_cpu=b_cpu, write_only=False, skip_vcro_append=True,
        )
        lg, st, _, _, _ = hybrid.rwkv(idx=t_gpu, states=st, return_layer_hiddens=True, symbolic_contour=sym_hook, compute_logits=True, last_token_only=True, tok_cpu=t_cpu)

    cur = lg[:, -1, :]
    # Прогрев CUDA Graph (8 шагов)
    for _ in range(8):
        nt = torch.argmax(cur, dim=-1)
        nc = nt.cpu().unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, st, _, _, _ = hybrid.rwkv(idx=nt.unsqueeze(1), states=st, return_layer_hiddens=True, symbolic_contour=sym_hook, tok_cpu=nc)
        cur = lg[:, -1, :]

    torch.cuda.synchronize()
    sym.prof_rosa_sec = 0.0
    sym.prof_engram_sec = 0.0
    sym.prof_calls = 0
    t_samp = 0.0
    t_rwkv = 0.0
    t0 = time.perf_counter()

    for _ in range(steps):
        ts0 = time.perf_counter()
        if use_grpo_sample:
            nt, lp, ent = sample_top_p_batch(cur, temperature=0.8, top_p=0.95)
            meta = torch.stack([nt.float(), lp, ent], dim=0).cpu()
            nc = meta[0].to(torch.int64).unsqueeze(1)
        else:
            nt = torch.argmax(cur, dim=-1)
            nc = nt.cpu().unsqueeze(1)
        t_samp += time.perf_counter() - ts0

        tr0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, st, _, _, _ = hybrid.rwkv(idx=nt.unsqueeze(1), states=st, return_layer_hiddens=True, symbolic_contour=sym_hook, tok_cpu=nc)
        cur = lg[:, -1, :]
        t_rwkv += time.perf_counter() - tr0

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tot_tok = B * steps
    calls = max(1, sym.prof_calls)
    print(
        f"  [{label:26s}] {tot_tok / dt:6.1f} tok/s ({dt / steps * 1000:5.2f} ms/step) | "
        f"rwkv+sym={t_rwkv/steps*1000:5.2f}ms (rosa={sym.prof_rosa_sec/calls*1000:4.2f}ms, eng={sym.prof_engram_sec/calls*1000:4.2f}ms) | "
        f"samp={t_samp/steps*1000:4.2f}ms"
    )


def main():
    hybrid, tok = load_real_model()
    prompts = load_real_prompts(tok, n=8)
    check_parity(hybrid, tok, prompts[0])

    print("\n=== [2/2] Бенчмарк декодирования (128 шагов, phase3_mb_001100.pt) ===")
    bench_decode(hybrid, tok, prompts, B=1, with_vcro=False, use_grpo_sample=False, label="B=1 Reset (Ptr=OFF)")
    bench_decode(hybrid, tok, prompts, B=1, with_vcro=True,  use_grpo_sample=False, label="B=1 Persist (Ptr=ON)")
    bench_decode(hybrid, tok, prompts, B=6, with_vcro=True,  use_grpo_sample=True,  label="B=6 GRPO (Ptr=ON+Sample)")
    bench_decode(hybrid, tok, prompts, B=8, with_vcro=False, use_grpo_sample=False, label="B=8 Eval (Ptr=OFF)")


if __name__ == "__main__":
    main()