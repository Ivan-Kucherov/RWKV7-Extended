import os
import sys
import json
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from model import load_rwkv7_t1_fused_cuda
from src.memory.phase3_write_trainer import split_prompt_body_and_tail
from src.speculative_decoder import LosslessSpeculativeDecoder
import scripts.bench_speedup_kit1 as kit1


@torch.no_grad()
def verify_spec_wkv_kernel():
    print("=== [1/3] Проверка ядра wkv7_infer_spec_save_states (T=5) ===")
    assert load_rwkv7_t1_fused_cuda(verbose=True), "Не удалось перекомпилировать rwkv7_t1_fused_lib!"
    torch.manual_seed(0)
    dev = "cuda"
    B, T, C, H = 1, 5, 2048, 32
    r, w, k, v, a, b = [torch.randn(B, T, C, device=dev, dtype=torch.bfloat16) * 0.3 for _ in range(6)]
    s0 = torch.randn(B, H, 64, 64, device=dev, dtype=torch.float32) * 0.2

    # Эталон: 5 последовательных вызовов wkv7_infer_t1_fast
    st_seq = s0.clone()
    ys_ref, ss_ref = [], []
    for t in range(T):
        y_t = torch.empty(B, 1, C, device=dev, dtype=torch.bfloat16)
        torch.ops.rwkv7_t1_fused.wkv7_infer_t1_fast(
            st_seq, r[:, t:t+1].contiguous(), w[:, t:t+1].contiguous(),
            k[:, t:t+1].contiguous(), v[:, t:t+1].contiguous(),
            a[:, t:t+1].contiguous(), b[:, t:t+1].contiguous(), y_t,
        )
        ys_ref.append(y_t)
        ss_ref.append(st_seq.clone())
    y_ref = torch.cat(ys_ref, dim=1)
    s_ref = torch.stack(ss_ref, dim=0)

    # Спекулятивное ядро за 1 проход
    y_spec = torch.empty(B, T, C, device=dev, dtype=torch.bfloat16)
    s_spec = torch.empty(T, B, H, 64, 64, device=dev, dtype=torch.float32)
    torch.ops.rwkv7_t1_fused.wkv7_infer_spec_save_states(s0, r, w, k, v, a, b, y_spec, s_spec)

    dy = (y_ref.float() - y_spec.float()).abs().max().item()
    ds = (s_ref - s_spec).abs().max().item()
    print(f"  [OK] wkv7_infer_spec_save_states: max_diff(y)={dy:.2e}, max_diff(S[0..4])={ds:.2e}")
    assert dy < 1e-3 and ds < 1e-5


def _make_stop_checker(tok):
    def _stop(gen_ids):
        n = len(gen_ids)
        if n < 4 or (n % 4) != 0:
            return False
        tail = tok.decode(gen_ids[-16:], skip_special_tokens=False)
        if "\n\nUser:" in tail or "</answer>" in tail:
            return True
        if "</think>" in tail or "\\boxed{" in tail:
            full = tok.decode(gen_ids, skip_special_tokens=False)
            if "</think>" in full:
                _, after = full.split("</think>", 1)
                if "\\boxed{" in after and "}" in after.split("\\boxed{", 1)[1]:
                    return True
                if len(after) > 300:
                    return True
        return False
    return _stop


@torch.no_grad()
def run_persist_chain(hybrid, tok, prompts, use_spec: bool, max_new_tokens: int = 256):
    device = "cuda"
    hybrid.rwkv.use_cuda_graph = True
    hybrid.memory_bus.reset_session()
    hybrid.rwkv.clear_mac_context()
    sym_hook = hybrid.memory_bus.apply_symbolic_step

    st = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
    for s in st:
        s["att"]["att"] = s["att"]["att"].float()

    decoder = LosslessSpeculativeDecoder(hybrid, tok, max_draft=4, min_draft=1, device=device) if use_spec else None
    stop_fn = _make_stop_checker(tok)

    outputs = []
    tot_tokens = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for p_idx, p_txt in enumerate(prompts):
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        p_t = torch.tensor(p_ids, dtype=torch.long, device=device)
        body_ids, tail_ids = split_prompt_body_and_tail(p_t, tok)
        b_gpu, t_gpu = body_ids.unsqueeze(0), tail_ids.unsqueeze(0)
        b_cpu, t_cpu = b_gpu.cpu(), t_gpu.cpu()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, st, _, _, hb = hybrid.rwkv(
                idx=b_gpu, states=st, return_layer_hiddens=True,
                symbolic_contour=sym_hook, compute_logits=False, tok_cpu=b_cpu,
            )
            st, _ = hybrid.forward_chunk_knowledge(
                current_states=st, layer_hiddens=hb, disable_knowledge_bank=True,
                disable_memory_bus=False, chunk_tok_cpu=b_cpu, query_tok_cpu=b_cpu,
                write_only=False, skip_vcro_append=True,
            )
            lg, st, _, _, _ = hybrid.rwkv(
                idx=t_gpu, states=st, return_layer_hiddens=True,
                symbolic_contour=sym_hook, compute_logits=True, last_token_only=True, tok_cpu=t_cpu,
            )
        cur = lg[:, -1, :]

        if use_spec:
            decoder.observe_prompt(p_ids)
            gen_ids, st, cur = decoder.generate_greedy(
                cur_logits=cur, states=st, max_new_tokens=max_new_tokens,
                use_symbolic=True, use_chunk_memory=True,
                chunk_h_cnt_init=int(tail_ids.shape[0]),
                chunk_tok_buf_init=[t_cpu],
                stop_check_fn=stop_fn,
            )
        else:
            eos_id = getattr(tok, "eos_token_id", None)
            gen_ids = []
            c_cnt = int(tail_ids.shape[0])
            c_buf = [t_cpu]
            c_hsum = None
            for _ in range(max_new_tokens):
                tid = int(torch.argmax(cur, dim=-1).item())
                if tid == 0 or (eos_id is not None and tid == eos_id):
                    break
                gen_ids.append(tid)
                if stop_fn(gen_ids):
                    break
                nc = torch.tensor([[tid]], dtype=torch.int64)
                nx = nc.to(device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg_s, st, _, _, hids = hybrid.rwkv(
                        idx=nx, states=st, return_layer_hiddens=True,
                        symbolic_contour=sym_hook, tok_cpu=nc,
                    )
                cur = lg_s[:, -1, :]
                c_buf.append(nc)
                if c_hsum is None:
                    c_hsum = [h.float().clone() for h in hids]
                else:
                    for l_i in range(len(hids)):
                        c_hsum[l_i].add_(hids[l_i].float())
                c_cnt += 1
                if c_cnt >= 128:
                    hybrid.rwkv._last_chunk_means = [(t / c_cnt).to(dtype=hids[0].dtype) for t in c_hsum]
                    st, _ = hybrid.forward_chunk_knowledge(
                        current_states=st, layer_hiddens=hids,
                        disable_knowledge_bank=True, disable_memory_bus=False,
                        chunk_tok_cpu=torch.cat(c_buf, dim=1), write_only=True,
                    )
                    hybrid.rwkv._last_chunk_means = None
                    c_hsum, c_cnt, c_buf = None, 0, []

        outputs.append(gen_ids)
        tot_tokens += len(gen_ids)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    extra = decoder.stats if decoder is not None else None
    return outputs, tot_tokens, dt, extra


def main():
    verify_spec_wkv_kernel()
    hybrid, tok = kit1.load_real_model()
    prompts = kit1.load_real_prompts(tok, n=8)

    # Прогрев обоих путей (захват CUDA Graph T=1 и T=5) на 1 задаче
    _ = run_persist_chain(hybrid, tok, prompts[:1], use_spec=False, max_new_tokens=32)
    _ = run_persist_chain(hybrid, tok, prompts[:1], use_spec=True,  max_new_tokens=32)

    print("\n=== [2/3] Цепочка из 8 реальных задач Simple Test Extended (B=1 Persist) ===")
    out_base, tok_base, dt_base, _ = run_persist_chain(hybrid, tok, prompts, use_spec=False, max_new_tokens=256)
    out_spec, tok_spec, dt_spec, st_spec = run_persist_chain(hybrid, tok, prompts, use_spec=True,  max_new_tokens=256)

    exact_tasks = sum(a == b for a, b in zip(out_base, out_spec))
    exact_toks = sum(sum(x == y for x, y in zip(a, b)) for a, b in zip(out_base, out_spec))
    tot_steps = st_spec["t1_steps"] + st_spec["spec_steps"]
    acc_rate = 100.0 * st_spec["draft_accepted"] / max(1, st_spec["draft_proposed"])
    tok_per_step = st_spec["total_tokens"] / max(1, tot_steps)

    print(f"  [Base T=1 Persist] {tok_base:4d} tok за {dt_base:5.2f}s -> {tok_base / dt_base:6.1f} tok/s")
    print(
        f"  [Spec T=5 Persist] {tok_spec:4d} tok за {dt_spec:5.2f}s -> {tok_spec / dt_spec:6.1f} tok/s "
        f"(x{dt_base / max(dt_spec, 1e-6):.2f} ускорение)"
    )
    print(
        f"  [Parity & Stats  ] совпало задач: {exact_tasks}/{len(prompts)}, токенов: {exact_toks}/{tok_base} | "
        f"accept={acc_rate:.1f}% ({st_spec['draft_accepted']}/{st_spec['draft_proposed']}), "
        f"avg tok/step={tok_per_step:.2f} (spec={st_spec['spec_steps']}, t1={st_spec['t1_steps']})"
    )

    print("\n=== [3/3] Повторный замер базовых скоростей с Engram flush=64 ===")
    kit1.bench_decode(hybrid, tok, prompts, B=1, with_vcro=False, use_grpo_sample=False, label="B=1 Reset (Ptr=OFF)")
    kit1.bench_decode(hybrid, tok, prompts, B=1, with_vcro=True,  use_grpo_sample=False, label="B=1 Persist (Ptr=ON)")
    kit1.bench_decode(hybrid, tok, prompts, B=6, with_vcro=True,  use_grpo_sample=True,  label="B=6 GRPO (Ptr=ON+Sample)")
    kit1.bench_decode(hybrid, tok, prompts, B=8, with_vcro=False, use_grpo_sample=False, label="B=8 Eval (Ptr=OFF)")


if __name__ == "__main__":
    main()