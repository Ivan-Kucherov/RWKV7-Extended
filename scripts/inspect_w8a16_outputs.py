import os
import sys
import re
import json
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from src.w8a16_linear import quantize_rwkv_blocks_w8a16
from src.memory.phase3_write_trainer import split_prompt_body_and_tail
from src.phase3_verifier import _extract_boxed, _check_math_core
import scripts.bench_speedup_kit1 as kit1
import scripts.bench_speedup_kit3a as kit3a


def extract_gt(task: dict) -> str:
    for k in ("gt", "answer", "expected", "expected_answer", "exact_target", "target", "gold", "ref", "reference"):
        v = task.get(k)
        if v is not None and str(v).strip() != "":
            return str(v).strip()
    return ""
    
def extract_last_boxed(txt: str) -> str:
    res = _extract_boxed(txt)
    if isinstance(res, list):
        return str(res[-1]).strip() if res else ""
    return str(res).strip() if res else ""

def check_match(pred: str, gt: str) -> bool:
    if not pred or not gt:
        return False
    p_clean = re.sub(r"[\s\$]+", "", pred.strip())
    g_clean = re.sub(r"[\s\$]+", "", gt.strip())
    if p_clean == g_clean:
        return True
    try:
        res = _check_math_core(pred, gt)
        if isinstance(res, tuple):
            return bool(res[0])
        return bool(res)
    except Exception:
        return False


@torch.no_grad()
def run_reset_b8(hybrid, tok, tasks):
    sys_p = (
        "You are a mathematical reasoning assistant. Solve the problem step by step inside <think>...</think>. "
        "After </think>, write only the concise final answer inside \\boxed{answer}."
    )
    device = "cuda"
    hybrid.rwkv.use_cuda_graph = True
    sym_hook = hybrid.memory_bus.apply_symbolic_step
    eos_id = getattr(tok, "eos_token_id", None)

    results = []
    tot_toks = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for w_start in range(0, len(tasks), 8):
        wave = tasks[w_start : w_start + 8]
        B = len(wave)
        p_texts = [f"System: {sys_p}\n\nUser: {t['problem']}\n\nAssistant: <think>\n" for t in wave]
        p_ids_list = [tok.encode(p, add_special_tokens=False) for p in p_texts]

        st = hybrid.rwkv.get_initial_states(B, device, dtype=torch.bfloat16)
        for s in st:
            s["att"]["att"] = s["att"]["att"].float()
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
                _, st1, _, _, hb = hybrid.rwkv(
                    idx=b_gpu, states=st1, return_layer_hiddens=True,
                    symbolic_contour=sym_hook, compute_logits=False, tok_cpu=b_cpu,
                )
                st1, _ = hybrid.forward_chunk_knowledge(
                    current_states=st1, layer_hiddens=hb, disable_knowledge_bank=True,
                    disable_memory_bus=False, chunk_tok_cpu=b_cpu, query_tok_cpu=b_cpu,
                    write_only=False, skip_vcro_append=True,
                )
                lg1, st1, _, _, _ = hybrid.rwkv(
                    idx=t_gpu, states=st1, return_layer_hiddens=False,
                    symbolic_contour=sym_hook, compute_logits=True, last_token_only=True, tok_cpu=t_cpu,
                )
            cur_logits[b_i].copy_(lg1[0, -1])
            for l_i in range(hybrid.n_layer):
                st[l_i]["att"]["shift"][b_i].copy_(st1[l_i]["att"]["shift"][0])
                st[l_i]["att"]["att"][b_i].copy_(st1[l_i]["att"]["att"][0])
                st[l_i]["ffn"]["shift"][b_i].copy_(st1[l_i]["ffn"]["shift"][0])

        hybrid.memory_bus.reset_session()
        hybrid.memory_bus.symbolic.rosa.import_tokens(p_ids_list)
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
                lg_s, st, _, _, _ = hybrid.rwkv(
                    idx=nx, states=st, return_layer_hiddens=False,
                    symbolic_contour=sym_hook, tok_cpu=nc,
                )
            cur_logits = lg_s[:, -1, :]

        for b_i, t in enumerate(wave):
            txt = tok.decode(gen_b[b_i], skip_special_tokens=False)
            pred = extract_last_boxed(txt)
            gt = extract_gt(t)
            ok = check_match(pred, gt)
            tot_toks += len(gen_b[b_i])
            results.append((w_start + b_i + 1, t.get("title", t.get("category", "")), pred, gt, ok, len(gen_b[b_i]), txt))

    torch.cuda.synchronize()
    return results, tot_toks, time.perf_counter() - t0


def main():
    with open(kit1.TASKS_JSON, "r", encoding="utf-8") as f:
        tasks = json.load(f)
    print(f"[tasks.json] Ключи первой задачи: {list(tasks[0].keys())}")
    print(f"[tasks.json] Пример задачи #1: { {k: str(v)[:80] for k, v in tasks[0].items()} }\n")

    hybrid, tok = kit1.load_real_model()
    quantize_rwkv_blocks_w8a16(hybrid.rwkv)

    # 1. W8A16 Reset (B=8)
    res_b8, toks_b8, dt_b8 = run_reset_b8(hybrid, tok, tasks)
    ok_b8 = sum(1 for r in res_b8 if r[4])
    print(f"=== W8A16 [Reset B=8]: {ok_b8}/{len(tasks)} ({100.0*ok_b8/len(tasks):.1f}%) | {toks_b8} tok за {dt_b8:.1f}s ({toks_b8/dt_b8:.1f} tok/s) ===")
    for idx, title, pred, gt, ok, n_t, _ in res_b8:
        print(f"  #{idx:2d} [{ 'OK ' if ok else 'MISS'}] Pred={pred!r:14s} vs GT={gt!r:10s} | {n_t:4d} tok | {title}")

    print("\n--- Примеры полных выводов W8A16 (задачи #1, #3, #5) ---")
    for show_i in (0, 2, 4):
        idx, title, pred, gt, ok, n_t, txt = res_b8[show_i]
        print(f"\n[#{idx} {title} | Pred={pred!r} vs GT={gt!r} | {'OK' if ok else 'MISS'}]")
        print(txt[:900])

    # 2. W8A16 Persist (B=1 + Spec T=5) на всех 25 задачах подряд
    sys_p = (
        "You are a mathematical reasoning assistant. Solve the problem step by step inside <think>...</think>. "
        "After </think>, write only the concise final answer inside \\boxed{answer}."
    )
    prompts_all = [f"System: {sys_p}\n\nUser: {t['problem']}\n\nAssistant: <think>\n" for t in tasks]
    _ = kit3a.run_persist_chain(hybrid, tok, prompts_all[:1], use_spec=True, max_new_tokens=32)
    outs_p, toks_p, dt_p, st_p = kit3a.run_persist_chain(hybrid, tok, prompts_all, use_spec=True, max_new_tokens=1024)
    ok_p = 0
    for i, (g_ids, t) in enumerate(zip(outs_p, tasks)):
        txt = tok.decode(g_ids, skip_special_tokens=False)
        pred = extract_last_boxed(txt)
        gt = extract_gt(t)
        ok_p += int(check_match(pred, gt))
    acc_r = 100.0 * st_p["draft_accepted"] / max(1, st_p["draft_proposed"])
    print(
        f"\n=== W8A16 [Persist B=1 + Spec T=5]: {ok_p}/{len(tasks)} ({100.0*ok_p/len(tasks):.1f}%) | "
        f"{toks_p} tok за {dt_p:.1f}s ({toks_p/dt_p:.1f} tok/s, spec accept={acc_r:.1f}%) ==="
    )


if __name__ == "__main__":
    main()