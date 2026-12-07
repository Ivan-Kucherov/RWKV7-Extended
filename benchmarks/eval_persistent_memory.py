# benchmarks\eval_persistent_memory.py
# =============================================================================
# БЕНЧМАРК НЕПРЕРЫВНОГО РЕШЕНИЯ ЗАДАЧ С СОХРАНЕНИЕМ ПАМЯТИ (ЗАМОРОЖЕННЫЕ ВЕСА)
# Конфиги: C0_Clean_Reset, P2_Symbolic, P4_Full_Raw, P5_Full_Protected
# =============================================================================
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

import json
import time
import random
import argparse
import importlib.util
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

_orig_find_spec = importlib.util.find_spec
def _patched_find_spec(name, *args, **kwargs):
    if name == "torchaudio":
        return None
    return _orig_find_spec(name, *args, **kwargs)
importlib.util.find_spec = _patched_find_spec

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from src.phase3_dataset import Phase3GRPODataset
from src.phase3_verifier import (
    extract_answer_and_format_reward,
    check_deterministic,
    _grade_exact_str,
    _extract_boxed,
)
from src.memory.memory_hygiene import MemoryHygiene


@dataclass
class PersistBenchConfig:
    name: str
    reset_each_task: bool
    enable_rosa: bool
    enable_engram: bool
    enable_semantic: bool
    enable_larimar: bool
    use_hygiene: bool = False


ALL_CONFIGS = [
    PersistBenchConfig("C0_Clean_Reset", True, True, True, True, True, False),
    PersistBenchConfig("P2_Symbolic", False, True, True, False, False, False),
    PersistBenchConfig("P4_Full_Raw", False, True, True, True, True, False),
    PersistBenchConfig("P5_Full_Protected", False, True, True, True, True, True),
]


@torch.no_grad()
def merge_dual_lora(rwkv_model: nn.Module, lora_sd: Dict[str, torch.Tensor]) -> int:
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if k.endswith(".lora_A"):
            pairs.setdefault(k[: -len(".lora_A")], {})["A"] = v
        elif k.endswith(".lora_B"):
            pairs.setdefault(k[: -len(".lora_B")], {})["B"] = v
    merged = 0
    for base_k, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        mod = rwkv_model
        ok = True
        for p in base_k.split("."):
            if hasattr(mod, p):
                mod = getattr(mod, p)
            elif p.isdigit() and isinstance(mod, (nn.ModuleList, list)):
                mod = mod[int(p)]
            else:
                ok = False
                break
        if ok and isinstance(mod, nn.Linear):
            delta = ab["B"].to(mod.weight.device, torch.float32) @ ab["A"].to(mod.weight.device, torch.float32)
            mod.weight.data.copy_((mod.weight.data.float() + delta).to(mod.weight.dtype))
            merged += 1
    return merged


def prepare_fp32_scalars(hybrid: HybridRWKV7KnowledgeBank) -> None:
    mb = getattr(hybrid, "memory_bus", None)
    if mb is not None and hasattr(mb, "symbolic"):
        sym = mb.symbolic
        sym.rosa.in_proj.float()
        sym.rosa.out_proj.float()
        sym.rosa.len_gain.data = sym.rosa.len_gain.data.float()
        sym.rosa.len_bias.data = sym.rosa.len_bias.data.float()
        sym.rosa.occ_scale.data = sym.rosa.occ_scale.data.float()
        sym.engram.read_proj.float()
        sym.engram.write_proj.float()
        sym.engram.key_proj.float()
        sym.engram.gate.data = sym.engram.gate.data.float()
    if mb is not None:
        if hasattr(mb, "coverage") and hasattr(mb.coverage, "penalty_scale"):
            mb.coverage.penalty_scale.data = mb.coverage.penalty_scale.data.float()
        if hasattr(mb, "semantic"):
            if hasattr(mb.semantic.fifo, "layer_mix_logits"):
                mb.semantic.fifo.layer_mix_logits.data = mb.semantic.fifo.layer_mix_logits.data.float()
            if hasattr(mb.semantic.archive, "logit_scale"):
                mb.semantic.archive.logit_scale.data = mb.semantic.archive.logit_scale.data.float()
    ukb = getattr(hybrid, "ukb", None)
    if ukb is not None:
        ukb.query_hub.mhc_req_logits.data = ukb.query_hub.mhc_req_logits.data.float()
        ukb.mhc_resp_logits.data = ukb.mhc_resp_logits.data.float()
        ukb.reinjection.v_scale_raw.data = ukb.reinjection.v_scale_raw.data.float()
        if hasattr(ukb.reinjection, "sane_tau_proj"):
            ukb.reinjection.sane_tau_proj.data = ukb.reinjection.sane_tau_proj.data.float()


def apply_bench_config(hybrid: HybridRWKV7KnowledgeBank, cfg: PersistBenchConfig) -> None:
    mb = hybrid.memory_bus
    use_chunk_mem = cfg.enable_semantic or cfg.enable_larimar
    if mb is not None:
        mb.enable_semantic = cfg.enable_semantic
        mb.enable_larimar = cfg.enable_larimar
        mb.symbolic.enable_rosa = cfg.enable_rosa
        mb.symbolic.enable_engram = cfg.enable_engram
        mb.symbolic.rosa.enable_undo_log = False
        mb.symbolic.engram.enable_undo_log = False
    if hybrid.ukb is not None:
        hybrid.ukb.force_bypass_gates = use_chunk_mem
        hybrid.ukb.force_disable_memory_bus = not use_chunk_mem


def _sample_next_token(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 0.95) -> int:
    lf = logits.float()
    if temperature <= 1e-4:
        return int(torch.argmax(lf).item())
    scaled = lf / temperature
    k_cap = min(256, scaled.numel())
    top_l, top_i = torch.topk(scaled, k=k_cap)
    probs = torch.softmax(top_l, dim=-1)
    if top_p < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        mask = cum > top_p
        mask[1:] = mask[:-1].clone()
        mask[0] = False
        probs = probs.masked_fill(mask, 0.0)
        probs = probs / probs.sum().clamp_min(1e-8)
    pick = int(torch.multinomial(probs, 1).item())
    return int(top_i[pick].item())


def _accum_2d_means(
    chunk_h_sum: Optional[List[torch.Tensor]],
    chunk_h_cnt: int,
    hiddens: List[torch.Tensor],
    chunk_means: Optional[List[torch.Tensor]],
    n_tokens: int,
) -> Tuple[List[torch.Tensor], int]:
    src = chunk_means if (chunk_means is not None and len(chunk_means) == len(hiddens)) else hiddens
    w = float(n_tokens)
    if chunk_h_sum is None:
        return [m.float() * w for m in src], int(n_tokens)
    for l in range(len(src)):
        chunk_h_sum[l].add_(src[l].float() * w)
    return chunk_h_sum, chunk_h_cnt + int(n_tokens)


def build_holdout_task_sequence(
    unified_parquet: str,
    drill_parquet: str,
    tokenizer: Any,
    num_tasks: int = 80,
    eval_holdout_frac: float = 0.20,
    babilong_manifest: Optional[str] = None,
    babilong_tokens: Optional[str] = None,
    babilong_mask: Optional[str] = None,
    babilong_ratio: float = 0.15,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    extra_pqs = [drill_parquet] if (drill_parquet and os.path.exists(drill_parquet)) else []
    eval_ds = Phase3GRPODataset(
        parquet_path=unified_parquet,
        extra_parquets=extra_pqs,
        drill_weight_mult=1.0,
        seed=seed,
        split="eval",
        eval_holdout_frac=eval_holdout_frac,
        babilong_manifest=babilong_manifest,
        babilong_tokens=babilong_tokens,
        babilong_mask=babilong_mask,
        memory_mix_ratio=(babilong_ratio if babilong_manifest else 0.0),
        tokenizer=tokenizer,
        enable_tools=False,
    )

    rng = random.Random(seed)
    seq: List[Dict[str, Any]] = []
    seen_q = set()
    data_it = iter(eval_ds)
    attempts = 0
    while len(seq) < num_tasks and attempts < num_tasks * 12:
        attempts += 1
        item = next(data_it)
        if not item.get("exact_target"):
            continue
        qk = (item.get("source", ""), item.get("question_text", "")[:160])
        if qk in seen_q:
            continue
        seen_q.add(qk)
        item["task_idx"] = len(seq)
        seq.append(item)

    rng.shuffle(seq)
    for idx, it in enumerate(seq):
        it["task_idx"] = idx
    return seq


def grade_task_deterministic(item: Dict[str, Any], completion: str, max_len_hit: bool) -> Dict[str, Any]:
    ev_mode = item["eval_mode"]
    exact_tgt = str(item.get("exact_target") or "").strip()
    q_txt = item.get("question_text", "")

    if ev_mode == "exact_str":
        clean_s = completion.split("</think>", 1)[-1].strip() if "</think>" in completion else completion.strip()
        first_line = clean_s.splitlines()[0].strip() if clean_s else ""
        acc = 1.0 if _grade_exact_str(first_line, exact_tgt) else 0.0
        fmt_ok = bool(first_line) and not max_len_hit
        return {"acc": acc, "fmt_ok": fmt_ok, "pred": first_line[:100]}

    pred, fmt_r, t_ok, a_ok = extract_answer_and_format_reward(completion, prompt_text=q_txt)
    has_close = "</think>" in completion
    has_box = bool(_extract_boxed(completion))
    if fmt_r <= -0.35 or not pred or ((not has_close) and (not has_box)):
        acc = 0.0
    else:
        det = check_deterministic(pred, exact_tgt, question_text=q_txt)
        acc = 1.0 if det is True else 0.0
    return {"acc": acc, "fmt_ok": (t_ok > 0.0 and a_ok > 0.0), "fmt_reward": fmt_r, "pred": pred[:100]}


@torch.no_grad()
def run_one_task(
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer: Any,
    cfg: PersistBenchConfig,
    item: Dict[str, Any],
    states: Optional[List[Dict[str, Any]]],
    global_pos: int,
    chunk_h_sum: Optional[List[torch.Tensor]],
    chunk_h_cnt: int,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_new_tokens: int = 1024,
    chunk_size: int = 128,
    device: str = "cuda",
) -> Tuple[str, int, bool, float, List[Dict[str, Any]], int, Optional[List[torch.Tensor]], int]:
    t0 = time.perf_counter()
    use_sym = cfg.enable_rosa or cfg.enable_engram
    use_chunk_mem = cfg.enable_semantic or cfg.enable_larimar
    use_mem = (hybrid.memory_bus is not None) and (use_sym or use_chunk_mem)

    if cfg.reset_each_task or states is None:
        if use_mem:
            hybrid.memory_bus.reset_session()
        states = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
        for st in states:
            st["att"]["att"] = st["att"]["att"].float()
        global_pos = 0
        chunk_h_sum = None
        chunk_h_cnt = 0

    sym_hook = hybrid.memory_bus.apply_symbolic_step if (hybrid.memory_bus is not None and use_sym) else None
    prefix_sep = "\n\n" if ((not cfg.reset_each_task) and global_pos > 0) else ""
    max_p_len = int(item.get("max_prompt_len", 512))
    enc_ids = tokenizer.encode(prefix_sep + item["prompt_text"], add_special_tokens=False)
    if len(enc_ids) > max_p_len:
        enc_ids = enc_ids[-max_p_len:]

    p_tensor = torch.tensor([enc_ids], dtype=torch.long, device=device)
    p_cpu = torch.tensor([enc_ids], dtype=torch.int64, device="cpu")
    hybrid.rwkv._collect_chunk_means = use_chunk_mem

    logits = None
    s = 0
    while s < len(enc_ids):
        step_len = min(len(enc_ids) - s, max(1, chunk_size - chunk_h_cnt)) if use_chunk_mem else min(len(enc_ids) - s, chunk_size)
        p_ch = p_tensor[:, s : s + step_len]
        c_ch = p_cpu[:, s : s + step_len]
        clen = int(p_ch.shape[1])
        s += clen
        hybrid.rwkv._last_chunk_means = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, states, _, _, hiddens = hybrid.rwkv(
                idx=p_ch,
                states=states,
                return_layer_hiddens=use_chunk_mem,
                symbolic_contour=sym_hook,
                tok_cpu=c_ch,
            )
        global_pos += clen
        if use_chunk_mem:
            rwkv_means = getattr(hybrid.rwkv, "_last_chunk_means", None)
            hybrid.rwkv._last_chunk_means = None
            chunk_h_sum, chunk_h_cnt = _accum_2d_means(chunk_h_sum, chunk_h_cnt, hiddens, rwkv_means, clen)
            if chunk_h_cnt >= chunk_size:
                c_means = [(t / max(1, chunk_h_cnt)).to(dtype=hiddens[0].dtype) for t in chunk_h_sum]
                hybrid.rwkv._last_chunk_means = c_means
                states, _ = hybrid.forward_chunk_knowledge(
                    current_states=states,
                    layer_hiddens=hiddens,
                    disable_knowledge_bank=True,
                    shuffle_bank=False,
                    disable_memory_bus=False,
                )
                hybrid.rwkv._last_chunk_means = None
                chunk_h_sum = None
                chunk_h_cnt = 0

    cur_logits = logits[0, -1, :]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    task_max_new = int(item.get("max_new_tokens", max_new_tokens))
    ev_mode = item["eval_mode"]
    gen_ids: List[int] = []
    finished = False

    for _ in range(task_max_new):
        tid = _sample_next_token(cur_logits, temperature=temperature, top_p=top_p)
        if tid == 0 or (eos_id is not None and tid == eos_id):
            finished = True
            break
        gen_ids.append(tid)

        if ev_mode == "exact_str":
            if len(gen_ids) >= 2:
                tail = tokenizer.decode(gen_ids[-8:], skip_special_tokens=False)
                if "\n" in tail or "Question:" in tail:
                    finished = True
        elif len(gen_ids) >= 4 and len(gen_ids) % 4 == 0:
            tail = tokenizer.decode(gen_ids[-16:], skip_special_tokens=False)
            if "</answer>" in tail or "\n\nUser:" in tail or "<think>" in tail:
                finished = True
            elif "</think>" in tail or "\\boxed{" in tail:
                full_s = tokenizer.decode(gen_ids, skip_special_tokens=False)
                if full_s.count("</think>") >= 2:
                    finished = True
                elif "</think>" in full_s:
                    after = full_s.split("</think>", 1)[1]
                    if len(after) > 400:
                        finished = True
                    elif "\\boxed{" in after:
                        b0 = after.find("\\boxed{") + len("\\boxed{")
                        d, j = 1, b0
                        while j < len(after) and d > 0:
                            if after[j] == "{":
                                d += 1
                            elif after[j] == "}":
                                d -= 1
                            j += 1
                        if d == 0 and (len(after[j:]) >= 4 or "\n" in after[j:] or after[j:].endswith(".")):
                            finished = True

        nx = torch.tensor([[tid]], dtype=torch.long, device=device)
        nc = torch.tensor([[tid]], dtype=torch.int64, device="cpu")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, states, _, _, hiddens = hybrid.rwkv(
                idx=nx,
                states=states,
                return_layer_hiddens=use_chunk_mem,
                symbolic_contour=sym_hook,
                tok_cpu=nc,
            )
        cur_logits = lg[0, -1, :]
        global_pos += 1

        if use_chunk_mem:
            chunk_h_sum, chunk_h_cnt = _accum_2d_means(chunk_h_sum, chunk_h_cnt, hiddens, None, 1)
            if chunk_h_cnt >= chunk_size:
                probs_e = torch.softmax(cur_logits.float(), dim=-1)
                last_ent = float(-(probs_e * torch.log(probs_e.clamp_min(1e-9))).sum().item())
                c_means = [(t / max(1, chunk_h_cnt)).to(dtype=hiddens[0].dtype) for t in chunk_h_sum]
                hybrid.rwkv._last_chunk_means = c_means
                states, _ = hybrid.forward_chunk_knowledge(
                    current_states=states,
                    layer_hiddens=hiddens,
                    disable_knowledge_bank=True,
                    shuffle_bank=False,
                    last_entropy=last_ent,
                    disable_memory_bus=False,
                )
                hybrid.rwkv._last_chunk_means = None
                chunk_h_sum = None
                chunk_h_cnt = 0

        if finished:
            break

    completion = tokenizer.decode(gen_ids, skip_special_tokens=False)
    dt = time.perf_counter() - t0
    return completion, len(gen_ids), (not finished), dt, states, global_pos, chunk_h_sum, chunk_h_cnt


@torch.no_grad()
def evaluate_config(
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer: Any,
    cfg: PersistBenchConfig,
    tasks: List[Dict[str, Any]],
    out_dir: str,
    temperature: float = 0.0,
    max_new_tokens: int = 1024,
    dedup_sim_thresh: float = 0.90,
    dedup_keep: int = 2,
    device: str = "cuda",
) -> Dict[str, Any]:
    print("\n" + "=" * 92, flush=True)
    print(
        f" КОНФИГ: {cfg.name} | Reset={cfg.reset_each_task} | "
        f"ROSA={cfg.enable_rosa} Engram={cfg.enable_engram} "
        f"M+={cfg.enable_semantic} Larimar={cfg.enable_larimar} Protected={cfg.use_hygiene}",
        flush=True,
    )
    print("=" * 92, flush=True)

    apply_bench_config(hybrid, cfg)
    hybrid.eval()
    use_mem = (hybrid.memory_bus is not None) and (cfg.enable_rosa or cfg.enable_engram or cfg.enable_semantic or cfg.enable_larimar)

    states = None
    global_pos = 0
    chunk_h_sum = None
    chunk_h_cnt = 0
    rollbacks = 0
    dedup_removed = 0

    records: List[Dict[str, Any]] = []
    trace_path = os.path.join(out_dir, f"trace_{cfg.name}.jsonl")
    t_cfg0 = time.perf_counter()

    with open(trace_path, "w", encoding="utf-8") as tf:
        for i, item in enumerate(tasks):
            pre_states = MemoryHygiene.clone_states_snap(states) if (cfg.use_hygiene and states is not None) else None
            pre_mem = hybrid.memory_bus.export_session_state() if (cfg.use_hygiene and use_mem and states is not None) else None
            pre_gpos = global_pos
            pre_hsum = [t.clone() for t in chunk_h_sum] if (cfg.use_hygiene and chunk_h_sum is not None) else None
            pre_hcnt = chunk_h_cnt

            comp, n_tok, max_hit, dt, states, global_pos, chunk_h_sum, chunk_h_cnt = run_one_task(
                hybrid=hybrid,
                tokenizer=tokenizer,
                cfg=cfg,
                item=item,
                states=states,
                global_pos=global_pos,
                chunk_h_sum=chunk_h_sum,
                chunk_h_cnt=chunk_h_cnt,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                device=device,
            )

            max_s_norm = max(float(st["att"]["att"].float().norm().item()) for st in states) if states else 0.0
            graded = grade_task_deterministic(item, comp, max_hit)
            healthy, h_reason, hm = MemoryHygiene.check_trajectory_health(
                completion=comp,
                prompt_text=item["question_text"],
                eval_mode=item["eval_mode"],
                max_len_hit=max_hit,
                state_norm=max_s_norm,
            )

            action = "commit"
            if cfg.use_hygiene and not cfg.reset_each_task:
                if healthy:
                    d_st = MemoryHygiene.deduplicate_live_memory_bus(
                        hybrid.memory_bus,
                        sim_thresh=dedup_sim_thresh,
                        keep_per_cluster=dedup_keep,
                    )
                    if d_st["dedup_removed"] > 0:
                        dedup_removed += d_st["dedup_removed"]
                        action = f"commit+dedup(-{d_st['dedup_removed']})"
                else:
                    # Карантин: откат к здоровому снимку до задачи без какого-либо затухания памяти
                    rollbacks += 1
                    action = f"rollback({h_reason})"
                    if pre_states is not None:
                        states = pre_states
                        global_pos = pre_gpos
                        chunk_h_sum = pre_hsum
                        chunk_h_cnt = pre_hcnt
                        if use_mem and pre_mem is not None:
                            hybrid.memory_bus.import_broadcast_state(pre_mem, 1)

            rec = {
                "idx": i,
                "source": item["source"],
                "eval_mode": item["eval_mode"],
                "acc": float(graded["acc"]),
                "fmt_ok": bool(graded["fmt_ok"]),
                "healthy": bool(healthy),
                "health_reason": h_reason,
                "cjk_glitch": float(hm["cjk_glitch"]),
                "role_confusion": float(hm["role_confusion"]),
                "loop": float(hm["loop"]),
                "max_len_hit": float(max_hit),
                "gen_tokens": int(n_tok),
                "ctx_tokens": int(global_pos),
                "max_state_norm": round(max_s_norm, 2),
                "action": action,
                "pred": graded["pred"],
                "target": str(item["exact_target"]),
                "time_sec": round(dt, 2),
            }
            records.append(rec)
            tf.write(json.dumps({**rec, "completion_tail": comp[-500:]}, ensure_ascii=False) + "\n")

            if (i + 1) % 10 == 0 or (i + 1) == len(tasks):
                win = records[max(0, i - 9) : i + 1]
                w_acc = 100.0 * sum(r["acc"] for r in win) / len(win)
                w_fmt = 100.0 * sum(r["fmt_ok"] for r in win) / len(win)
                w_cjk = 100.0 * sum(r["cjk_glitch"] for r in win) / len(win)
                print(
                    f"  [{i+1:3d}/{len(tasks)}] ctx={global_pos:7,d} tok | "
                    f"win10 Acc={w_acc:5.1f}% Fmt={w_fmt:5.1f}% CJK={w_cjk:4.1f}% | "
                    f"Max‖S‖={max_s_norm:6.1f} | rb={rollbacks} dedup=-{dedup_removed}",
                    flush=True,
                )

    math_recs = [r for r in records if r["eval_mode"] != "exact_str"]
    mem_recs = [r for r in records if r["eval_mode"] == "exact_str"]

    def _pct(rs, key):
        return round(100.0 * sum(float(r[key]) for r in rs) / max(1, len(rs)), 2)

    buckets = []
    step_b = max(1, len(records) // 4)
    for b_i in range(0, len(records), step_b):
        sub = records[b_i : b_i + step_b]
        if not sub:
            continue
        buckets.append({
            "tasks": f"{b_i+1}..{b_i+len(sub)}",
            "ctx_end": sub[-1]["ctx_tokens"],
            "acc_pct": _pct(sub, "acc"),
            "fmt_pct": _pct(sub, "fmt_ok"),
            "cjk_pct": _pct(sub, "cjk_glitch"),
            "loop_pct": _pct(sub, "loop"),
            "max_norm": max(r["max_state_norm"] for r in sub),
        })

    first_collapse_tok = None
    for i in range(4, len(records)):
        w5 = records[i - 4 : i + 1]
        if sum(1 for r in w5 if not r["healthy"]) >= 4 and sum(r["acc"] for r in w5) == 0.0:
            first_collapse_tok = w5[0]["ctx_tokens"]
            break

    return {
        "config": cfg.name,
        "flags": cfg.__dict__,
        "num_tasks": len(records),
        "final_ctx_tokens": records[-1]["ctx_tokens"] if records else 0,
        "total_acc_pct": _pct(records, "acc"),
        "math_acc_pct": _pct(math_recs, "acc") if math_recs else None,
        "recall_acc_pct": _pct(mem_recs, "acc") if mem_recs else None,
        "fmt_pct": _pct(records, "fmt_ok"),
        "healthy_pct": _pct(records, "healthy"),
        "max_len_hit_pct": _pct(records, "max_len_hit"),
        "loop_pct": _pct(records, "loop"),
        "cjk_glitch_pct": _pct(records, "cjk_glitch"),
        "role_conf_pct": _pct(records, "role_confusion"),
        "max_state_norm": round(max((r["max_state_norm"] for r in records), default=0.0), 1),
        "rollbacks": rollbacks,
        "dedup_removed": dedup_removed,
        "first_collapse_tokens": first_collapse_tok,
        "buckets": buckets,
        "total_time_sec": round(time.perf_counter() - t_cfg0, 1),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def rebuild_report(out_dir: str, ckpt_path: str, temperature: float) -> None:
    data: Dict[str, Dict[str, Any]] = {}
    for cfg in ALL_CONFIGS:
        jp = os.path.join(out_dir, f"{cfg.name}.json")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                data[cfg.name] = json.load(f)

    ref_acc = data["C0_Clean_Reset"]["total_acc_pct"] if "C0_Clean_Reset" in data else None

    lines = [
        "# Бенчмарк непрерывного решения задач с сохранением памяти (C0 / P2 / P4 / P5)\n",
        f"- **Чекпоинт:** `{ckpt_path}` | **Температура:** `{temperature}` | **Обновлено:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- **Критерий успеха:** просадка относительно `C0_Clean_Reset` **≤ 10.0 п.п.** без коллапса синтаксиса/CJK (без затухания редкой памяти).\n",
        "## 1. Сводная таблица (Scorecard)\n",
        "| Конфиг | Acc Total (Δ vs Clean) | Math Acc | Recall Acc | Format | Healthy | Loop / CJK / MaxHit | Max‖S‖ | Ctx Tok | Rollback / Dedup | Коллапс | Вердикт |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for cfg in ALL_CONFIGS:
        if cfg.name not in data:
            continue
        r = data[cfg.name]
        acc = r["total_acc_pct"]
        if ref_acc is not None and cfg.name != "C0_Clean_Reset":
            delta = acc - ref_acc
            acc_col = f"{acc:.1f}% ({delta:+.1f}%)"
            if r["first_collapse_tokens"] is not None or r["cjk_glitch_pct"] >= 5.0:
                verdict = "COLLAPSE"
            elif delta >= -10.0:
                verdict = "PASS (≤10%)"
            else:
                verdict = "DEGRADED"
        else:
            acc_col = f"{acc:.1f}%"
            verdict = "BASELINE" if cfg.name == "C0_Clean_Reset" else "—"

        m_acc = f"{r['math_acc_pct']:.1f}%" if r["math_acc_pct"] is not None else "—"
        b_acc = f"{r['recall_acc_pct']:.1f}%" if r["recall_acc_pct"] is not None else "—"
        col_tok = f"{r['first_collapse_tokens']:,}" if r["first_collapse_tokens"] is not None else "Нет"
        lines.append(
            f"| **{cfg.name}** | {acc_col} | {m_acc} | {b_acc} | {r['fmt_pct']:.1f}% | {r['healthy_pct']:.1f}% | "
            f"{r['loop_pct']:.1f}% / {r['cjk_glitch_pct']:.1f}% / {r['max_len_hit_pct']:.1f}% | "
            f"{r['max_state_norm']:.1f} | {r['final_ctx_tokens']:,} | {r['rollbacks']} / -{r['dedup_removed']} | "
            f"{col_tok} | **{verdict}** |"
        )

    lines.append("\n## 2. Динамика по четвертям последовательности (рост контекста)\n")
    lines.append("| Конфиг | Q1 (Acc / Fmt / Ctx) | Q2 (Acc / Fmt / Ctx) | Q3 (Acc / Fmt / Ctx) | Q4 (Acc / Fmt / Ctx) |")
    lines.append("|:---|:---:|:---:|:---:|:---:|")
    for cfg in ALL_CONFIGS:
        if cfg.name not in data:
            continue
        bks = data[cfg.name].get("buckets", [])
        cols = []
        for qi in range(4):
            if qi < len(bks):
                b = bks[qi]
                cols.append(f"{b['acc_pct']:.1f}% / {b['fmt_pct']:.1f}% ({b['ctx_end']//1000}k)")
            else:
                cols.append("—")
        lines.append(f"| **{cfg.name}** | " + " | ".join(cols) + " |")

    rep_path = os.path.join(out_dir, "report_persistent_memory.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[Report] Сохранён отчёт: {rep_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Бенчмарк непрерывного решения задач (C0, P2_Symbolic, P4_Full_Raw, P5_Full_Protected)")
    parser.add_argument("--ckpt", type=str, required=True, help="Путь к чекпоинту Фазы 2/3")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--unified_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_unified.parquet")
    parser.add_argument("--drill_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_math_drill.parquet")
    parser.add_argument("--babilong_manifest", type=str, default=r"G:\datasets\babilong_0_4k_manifest_seed42.parquet")
    parser.add_argument("--babilong_tokens", type=str, default=r"G:\datasets\babilong_0_4k_tokens_seed42.bin")
    parser.add_argument("--babilong_mask", type=str, default=r"G:\datasets\babilong_0_4k_loss_mask_seed42.bin")
    parser.add_argument("--babilong_ratio", type=float, default=0.15)
    parser.add_argument("--num_tasks", type=int, default=80, help="Длина непрерывной цепочки задач")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dedup_sim_thresh", type=float, default=0.90)
    parser.add_argument("--dedup_keep", type=int, default=2)
    parser.add_argument("--configs", type=str, default="", help="Список из C0_Clean_Reset,P2_Symbolic,P4_Full_Raw,P5_Full_Protected")
    parser.add_argument("--out_dir", type=str, default=r"benchmarks\persistent_mem_eval")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("[Init] Загрузка токенизатора и построение holdout-цепочки задач (split='eval')...", flush=True)
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    tasks = build_holdout_task_sequence(
        unified_parquet=args.unified_parquet,
        drill_parquet=args.drill_parquet,
        tokenizer=rwkv_tok,
        num_tasks=args.num_tasks,
        babilong_manifest=(args.babilong_manifest if args.babilong_ratio > 0 else None),
        babilong_tokens=args.babilong_tokens,
        babilong_mask=args.babilong_mask,
        babilong_ratio=args.babilong_ratio,
        seed=args.seed,
    )
    n_bb = sum(1 for t in tasks if t["eval_mode"] == "exact_str")
    print(f"  ✓ Задач в цепочке: {len(tasks)} (Math={len(tasks) - n_bb}, Babilong={n_bb})", flush=True)

    print("[Init] Загрузка RWKV-7 (1.5B) и чекпоинта...", flush=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)
    rwkv_model.use_cuda_graph = False

    bank = K2HorizonKnowledgeBank.__new__(K2HorizonKnowledgeBank)
    nn.Module.__init__(bank)
    bank.selected_layers = (9, 14, 20, 27)
    bank.hf_model = None
    bank.native_decoder = None
    bank.device = "cpu"

    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model,
        knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=512, k_tokens=8, n_probes=8, rank=4,
        enable_memory_bus=True,
        enable_arith_module=False,
        enable_ukb_v2=True,
        ukb_m_slots=8, ukb_k_soft=16, ukb_k_resp=8, ukb_sane_a=3.0,
    ).to(device=device, dtype=torch.bfloat16)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if "rwkv_lora" in ckpt:
        n_m = merge_dual_lora(hybrid.rwkv, ckpt["rwkv_lora"])
        print(f"  ✓ Dual-LoRA вплавлен в {n_m} слоёв", flush=True)
    for k_name in ("memory_probes", "query_proj", "ukb", "memory_bus"):
        if k_name in ckpt and getattr(hybrid, k_name, None) is not None:
            miss, unexp = getattr(hybrid, k_name).load_state_dict(ckpt[k_name], strict=False)
            print(f"  ✓ {k_name}: loaded (missing={len(miss)}, unexpected={len(unexp)})", flush=True)
    if getattr(hybrid.memory_bus.symbolic.rosa, "_frozen_emb_ref", False):
        hybrid.memory_bus.symbolic.rosa.rosa_embed.to("cpu")
    prepare_fp32_scalars(hybrid)

    wanted = {x.strip() for x in args.configs.split(",") if x.strip()} if args.configs else None
    for cfg in ALL_CONFIGS:
        if wanted is not None and cfg.name not in wanted:
            continue
        out_json = os.path.join(args.out_dir, f"{cfg.name}.json")
        if (not args.force) and os.path.exists(out_json):
            print(f"\n[Skip] Уже есть результат: {out_json}", flush=True)
            continue
        res = evaluate_config(
            hybrid=hybrid,
            tokenizer=rwkv_tok,
            cfg=cfg,
            tasks=tasks,
            out_dir=args.out_dir,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            dedup_sim_thresh=args.dedup_sim_thresh,
            dedup_keep=args.dedup_keep,
            device=device,
        )
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        rebuild_report(args.out_dir, args.ckpt, args.temperature)

    rebuild_report(args.out_dir, args.ckpt, args.temperature)
    print("\n[Done] Бенчмарк завершён!", flush=True)


if __name__ == "__main__":
    main()