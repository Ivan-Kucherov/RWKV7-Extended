import os
import sys
import json
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F

from src.w8a16_linear import load_rwkv7_w8a16_cuda, W8A16Linear, quantize_rwkv_blocks_w8a16
from src.memory.phase3_write_trainer import split_prompt_body_and_tail
from src.phase3_verifier import _extract_boxed, _check_math_core
import scripts.bench_speedup_kit1 as kit1
import scripts.bench_speedup_kit3a as kit3a


@torch.no_grad()
def verify_w8a16_kernel():
    print("=== [1/4] Компиляция и проверка ядра rwkv7_w8a16::gemv_bf16 ===")
    assert load_rwkv7_w8a16_cuda(verbose=True), "Не удалось скомпилировать rwkv7_w8a16_lib!"
    torch.manual_seed(0)
    dev = "cuda"
    for M, N, K in [(1, 2048, 2048), (1, 8192, 2048), (5, 2048, 8192), (6, 2048, 2048), (8, 8192, 2048)]:
        w_bf = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        mod = W8A16Linear(w_bf).to(dev)
        y_cu = mod(x)
        w_deq = (mod.weight_q.float() * mod.scales.unsqueeze(1))
        y_ref = F.linear(x.float(), w_deq)
        max_d = (y_cu.float() - y_ref).abs().max().item()
        rel_d = (y_cu.float() - y_ref).norm().item() / max(1e-6, y_ref.norm().item())
        print(f"  [OK] M={M}, N={N:4d}, K={K:4d}: max_diff={max_d:.2e}, rel_err={rel_d*100:.3f}%")
        assert rel_d < 5e-3


@torch.no_grad()
def eval_25_tasks_w8a16(hybrid, tok):
    print("\n=== [4/4] Контроль точности W8A16 на всех 25 задачах Simple Test Extended (Reset, B=8) ===")
    with open(kit1.TASKS_JSON, "r", encoding="utf-8") as f:
        tasks = json.load(f)
    sys_p = (
        "You are a mathematical reasoning assistant. Solve the problem step by step inside <think>...</think>. "
        "After </think>, write only the concise final answer inside \\boxed{answer}."
    )
    device = "cuda"
    hybrid.rwkv.use_cuda_graph = True
    sym_hook = hybrid.memory_bus.apply_symbolic_step
    eos_id = getattr(tok, "eos_token_id", None)

    correct = 0
    tot_gen_toks = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for w_start in range(0, len(tasks), 8):
        wave = tasks[w_start : w_start + 8]
        B = len(wave)
        p_texts = [f"System: {sys_p}\n\nUser: {t['problem']}\n\nAssistant: <think>\n" for t in wave]
        p_ids_list = [tok.encode(p, add_special_tokens=False) for p in p_texts]

        hybrid.memory_bus.reset_session()
        hybrid.rwkv.clear_mac_context()
        st = hybrid.rwkv.get_initial_states(B, device, dtype=torch.bfloat16)
        for s in st:
            s["att"]["att"] = s["att"]["att"].float()

        # Индивидуальный префилл слотов в B=1 (гарантирует точное совпадение с Reset)
        cur_logits = torch.empty((B, hybrid.rwkv.vocab_size), dtype=torch.bfloat16, device=device)
        for b_i, pids in enumerate(p_ids_list):
            p_t = torch.tensor(pids, dtype=torch.long, device=device)
            body_ids, tail_ids = split_prompt_body_and_tail(p_t, tok)
            b_gpu, t_gpu = body_ids.unsqueeze(0), tail_ids.unsqueeze(0)
            b_cpu, t_cpu = b_gpu.cpu(), t_gpu.cpu()
            st1 = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
            for s1 in st1:
                s1["att"]["att"] = s1["att"]["att"].float()
            hybrid.memory_bus.reset_session()
            hybrid.rwkv.clear_mac_context()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, st1, _, _, hb = hybrid.rwkv(idx=b_gpu, states=st1, return_layer_hiddens=True, symbolic_contour=sym_hook, compute_logits=False, tok_cpu=b_cpu)
                st1, _ = hybrid.forward_chunk_knowledge(
                    current_states=st1, layer_hiddens=hb, disable_knowledge_bank=True,
                    disable_memory_bus=False, chunk_tok_cpu=b_cpu, query_tok_cpu=b_cpu, write_only=False, skip_vcro_append=True,
                )
                lg1, st1, _, _, _ = hybrid.rwkv(idx=t_gpu, states=st1, return_layer_hiddens=False, symbolic_contour=sym_hook, compute_logits=True, last_token_only=True, tok_cpu=t_cpu)
            cur_logits[b_i].copy_(lg1[0, -1])
            for l_i in range(hybrid.n_layer):
                st[l_i]["att"]["shift"][b_i].copy_(st1[l_i]["att"]["shift"][0])
                st[l_i]["att"]["att"][b_i].copy_(st1[l_i]["att"]["att"][0])
                st[l_i]["ffn"]["shift"][b_i].copy_(st1[l_i]["ffn"]["shift"][0])

        # Чистая генерация B=8 (ROSA/Engram сброшены для независимых слотов)
        hybrid.memory_bus.reset_session()
        hybrid.rwkv.clear_mac_context()
        gen_b = [[] for _ in range(B)]
        done = [False] * B
        for _ in range(1024):
            nt = torch.argmax(cur_logits, dim=-1)
            toks = nt.cpu().tolist()
            for b_i in range(B):
                if done[b_i]:
                    toks[b_i] = 0
                    continue
                tid = int(toks[b_i])
                if tid == 0 or (eos_id is not None and tid == eos_id):
                    done[b_i] = True
                    toks[b_i] = 0
                    continue
                gen_b[b_i].append(tid)
                n_g = len(gen_b[b_i])
                if n_g >= 4 and n_g % 4 == 0:
                    tail = tok.decode(gen_b[b_i][-16:], skip_special_tokens=False)
                    if "\n\nUser:" in tail or "</answer>" in tail:
                        done[b_i] = True
                    elif "</think>" in tail or "\\boxed{" in tail:
                        full = tok.decode(gen_b[b_i], skip_special_tokens=False)
                        if "</think>" in full:
                            _, aft = full.split("</think>", 1)
                            if ("\\boxed{" in aft and "}" in aft.split("\\boxed{", 1)[1]) or len(aft) > 300:
                                done[b_i] = True
            if all(done):
                break
            nc = torch.tensor(toks, dtype=torch.int64).unsqueeze(1)
            nx = nc.to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_s, st, _, _, _ = hybrid.rwkv(idx=nx, states=st, return_layer_hiddens=False, symbolic_contour=sym_hook, tok_cpu=nc)
            cur_logits = lg_s[:, -1, :]

        for b_i, t in enumerate(wave):
            txt = tok.decode(gen_b[b_i], skip_special_tokens=False)
            tot_gen_toks += len(gen_b[b_i])
            pred = _extract_boxed(txt) or ""
            gt = str(t.get("answer") or t.get("expected") or t.get("exact_target") or t.get("gt") or "")
            ok = bool(_check_math_core(pred, gt))
            correct += int(ok)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"  [W8A16 Simple Test Extended] Итого: {correct}/{len(tasks)} ({100.0*correct/len(tasks):.1f}%) | {tot_gen_toks} tok за {dt:.1f}s ({tot_gen_toks/dt:.1f} tok/s)")


def main():
    verify_w8a16_kernel()
    hybrid, tok = kit1.load_real_model()
    prompts = kit1.load_real_prompts(tok, n=8)

    vram_before = torch.cuda.memory_allocated() / (1024 ** 3)
    q_info = quantize_rwkv_blocks_w8a16(hybrid.rwkv)
    vram_after = torch.cuda.memory_allocated() / (1024 ** 3)
    print(
        f"\n[W8A16] Квантовано слоёв: {int(q_info['quantized_layers'])} | "
        f"VRAM модели: {vram_before:.2f} GB -> {vram_after:.2f} GB (экономия {vram_before - vram_after:.2f} GB)"
    )

    print("\n=== [2/4] Бенчмарк декодирования W8A16 (Единый CUDA Graph + T1 Fused + C++ Engram) ===")
    kit1.bench_decode(hybrid, tok, prompts, B=1, with_vcro=False, use_grpo_sample=False, label="W8A16 B=1 Reset (Ptr=OFF)")
    kit1.bench_decode(hybrid, tok, prompts, B=1, with_vcro=True,  use_grpo_sample=False, label="W8A16 B=1 Persist (Ptr=ON)")
    kit1.bench_decode(hybrid, tok, prompts, B=6, with_vcro=True,  use_grpo_sample=True,  label="W8A16 B=6 GRPO (Sample)")
    kit1.bench_decode(hybrid, tok, prompts, B=8, with_vcro=False, use_grpo_sample=False, label="W8A16 B=8 Eval (Ptr=OFF)")

    print("\n=== [3/4] Комбо W8A16 + Lossless Spec T=5 на 8 реальных задачах (B=1 Persist) ===")
    _ = kit3a.run_persist_chain(hybrid, tok, prompts[:1], use_spec=False, max_new_tokens=32)
    _ = kit3a.run_persist_chain(hybrid, tok, prompts[:1], use_spec=True,  max_new_tokens=32)
    out_b, tok_b, dt_b, _ = kit3a.run_persist_chain(hybrid, tok, prompts, use_spec=False, max_new_tokens=256)
    out_s, tok_s, dt_s, st_s = kit3a.run_persist_chain(hybrid, tok, prompts, use_spec=True,  max_new_tokens=256)
    exact_t = sum(a == b for a, b in zip(out_b, out_s))
    acc_r = 100.0 * st_s["draft_accepted"] / max(1, st_s["draft_proposed"])
    print(f"  [W8A16 Base T=1 Persist] {tok_b:4d} tok за {dt_b:5.2f}s -> {tok_b / dt_b:6.1f} tok/s")
    print(f"  [W8A16 Spec T=5 Persist] {tok_s:4d} tok за {dt_s:5.2f}s -> {tok_s / dt_s:6.1f} tok/s (x{dt_b / max(dt_s, 1e-6):.2f}) | exact={exact_t}/8 | accept={acc_r:.1f}%")

    eval_25_tasks_w8a16(hybrid, tok)


if __name__ == "__main__":
    main()