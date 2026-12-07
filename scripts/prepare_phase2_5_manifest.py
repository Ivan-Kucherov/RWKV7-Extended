# scripts\prepare_phase2_5_manifest.py
# prepare_phase2_5_manifest.py
# =============================================================================
# БЫСТРЫЙ ПРЕПРОЦЕССИНГ (MULTIPROCESSING), ШАБЛОНЫ, LOSS-МАСКА И МАНИФЕСТ ФАЗЫ 2.5
# =============================================================================
import os
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

import re
import sys
import json
import time
import argparse
import multiprocessing as mp
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from main import RWKV_TOKENIZER

_WORKER_TOK: Optional[RWKV_TOKENIZER] = None
_WORKER_MIN_LEN: int = 2048
_WORKER_MAX_LEN: int = 16384
_TIR_OUTPUT_RE = re.compile(r"(```output\b.*?```|<output>.*?</output>)", re.DOTALL)


def _init_worker(vocab_path: str, min_len: int, max_len: int):
    global _WORKER_TOK, _WORKER_MIN_LEN, _WORKER_MAX_LEN
    _WORKER_TOK = RWKV_TOKENIZER(vocab_path)
    _WORKER_MIN_LEN = min_len
    _WORKER_MAX_LEN = max_len


def get_bucket_id(length: int) -> int:
    for b in (2048, 4096, 8192, 16384, 32768):
        if length <= b:
            return b
    return 65536


def _encode_no_zero(tok: RWKV_TOKENIZER, text: str) -> List[int]:
    if not text:
        return []
    return [t for t in tok.encode(text) if t != 0]


def _append_segment(ids_acc: List[int], mask_acc: List[int], tok: RWKV_TOKENIZER, text: str, mask_val: int):
    seg = _encode_no_zero(tok, text)
    ids_acc.extend(seg)
    mask_acc.extend([mask_val] * len(seg))


def build_babilong_episode(rec: Dict[str, Any], tok: RWKV_TOKENIZER) -> Optional[Tuple[List[int], List[int]]]:
    ctx = str(rec.get("input", "")).strip()
    q = str(rec.get("question", "")).strip()
    ans = str(rec.get("target", "")).strip()
    if not ctx or not q or not ans:
        return None

    prefix = (
        "System: Внимательно прочитай текст, запомни все факты, имена, объекты и их перемещения. "
        "Ответь на вопрос в конце максимально точно и кратко, опираясь только на факты из текста.\n\n"
        f"User: {ctx}\n\n"
        f"Вопрос: {q}\n\n"
        "Assistant: "
    )
    ids = [0]
    mask = [0]
    _append_segment(ids, mask, tok, prefix, 0)
    _append_segment(ids, mask, tok, ans, 1)
    return ids, mask


def _extract_compact_tools(rec: Dict[str, Any], sys_content: str) -> str:
    raw_tools = rec.get("available_tools")
    if not raw_tools and "<|im_middle|>" in sys_content:
        raw_tools = sys_content.split("<|im_middle|>", 1)[-1].replace("<|im_end|>", "").strip()
    if not raw_tools:
        return "[]"
    try:
        parsed = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
        return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return str(raw_tools).strip()


def build_toucan_episode(rec: Dict[str, Any], tok: RWKV_TOKENIZER) -> Optional[Tuple[List[int], List[int]]]:
    msgs = rec.get("messages") or rec.get("conversations")
    if msgs is None:
        return None
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            return None
    if not isinstance(msgs, (list, tuple)) or len(msgs) == 0:
        return None

    sys_raw = ""
    for m in msgs:
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "system":
            sys_raw = str(m.get("content") or "")
            break

    compact_tools = _extract_compact_tools(rec, sys_raw)
    ids = [0]
    mask = [0]
    sys_block = (
        "System: У тебя есть доступ к следующим инструментам. Вызывай их строго по схеме JSON, "
        "если это необходимо для решения задачи.\n\n"
        f"<tools>\n{compact_tools}\n</tools>"
    )
    _append_segment(ids, mask, tok, sys_block, 0)

    has_final_assistant = False
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "user").lower()
        if role == "system":
            continue
        content = m.get("content") or m.get("value") or ""
        if isinstance(content, list):
            content = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        content = (
            str(content)
            .replace("<|im_system|>", "")
            .replace("<|im_middle|>", "\n")
            .replace("<|im_end|>", "")
            .strip()
        )

        if role in ("user", "human"):
            _append_segment(ids, mask, tok, f"\n\nUser: {content}", 0)
        elif role in ("tool", "function", "observation"):
            fn_name = str(m.get("name") or "tool")
            _append_segment(
                ids, mask, tok, f'\n\nTool: <tool_response name="{fn_name}">\n{content}\n</tool_response>', 0
            )
        elif role in ("assistant", "gpt"):
            tcall = m.get("tool_calls") or m.get("function_call")
            _append_segment(ids, mask, tok, "\n\nAssistant: ", 0)
            if tcall:
                try:
                    tc_obj = json.loads(tcall) if isinstance(tcall, str) else tcall
                    tc_list = tc_obj if isinstance(tc_obj, list) and len(tc_obj) > 0 else [tc_obj]
                    calls_txt = []
                    for item in tc_list:
                        fn = item.get("function", item) if isinstance(item, dict) else {}
                        t_name = fn.get("name", "unknown")
                        t_args = fn.get("arguments", {})
                        if isinstance(t_args, str):
                            try:
                                t_args = json.loads(t_args)
                            except Exception:
                                pass
                        payload = json.dumps(
                            {"name": t_name, "arguments": t_args}, ensure_ascii=False, separators=(",", ":")
                        )
                        calls_txt.append(f"<tool_call>\n{payload}\n</tool_call>")
                    asst_body = (f"<think>\n{content}\n</think>\n" if content else "") + "\n".join(calls_txt)
                except Exception:
                    asst_body = (content + f"\n<tool_call>\n{tcall}\n</tool_call>").strip()
                _append_segment(ids, mask, tok, asst_body, 1)
            else:
                if content:
                    has_final_assistant = True
                    _append_segment(ids, mask, tok, content, 1)

    if not has_final_assistant:
        return None
    return ids, mask


def build_openmath_episode(rec: Dict[str, Any], tok: RWKV_TOKENIZER) -> Optional[Tuple[List[int], List[int]]]:
    problem = str(rec.get("problem") or rec.get("question") or "").strip()
    solution = str(rec.get("generated_solution") or rec.get("solution") or "").strip()
    expected = str(rec.get("expected_answer") or rec.get("answer") or "").strip()
    if not problem or not solution:
        return None
    if "</think>" not in solution and "\\boxed{" not in solution:
        return None
    if not solution.lstrip().startswith("<think>"):
        solution = "<think>\n" + solution
    if expected and "\\boxed{" not in solution.split("</think>")[-1]:
        solution = solution + f"\nИтоговый ответ: \\boxed{{{expected}}}"

    ids = [0]
    mask = [0]
    prefix = (
        "System: Реши математическую задачу пошагово. Сохраняй точность всех числовых констант "
        "и промежуточных вычислений. Итоговый ответ запиши в \\boxed{}.\n\n"
        f"User: {problem}\n\n"
        "Assistant: "
    )
    _append_segment(ids, mask, tok, prefix, 0)

    pos = 0
    for m in _TIR_OUTPUT_RE.finditer(solution):
        if m.start() > pos:
            _append_segment(ids, mask, tok, solution[pos : m.start()], 1)
        _append_segment(ids, mask, tok, m.group(0), 0)
        pos = m.end()
    if pos < len(solution):
        _append_segment(ids, mask, tok, solution[pos:], 1)
    return ids, mask


def _process_chunk_worker(task: Tuple[str, str, List[Tuple[int, Dict[str, Any]]]]):
    """Обрабатывает батч записей в отдельном процессе (сохраняет детерминированный порядок)."""
    source, rel, items = task
    out = []
    for row_idx, rec in items:
        if source == "openmath":
            built = build_openmath_episode(rec, _WORKER_TOK)
        elif source == "toucan":
            built = build_toucan_episode(rec, _WORKER_TOK)
        else:
            built = build_babilong_episode(rec, _WORKER_TOK)

        if built is None:
            continue
        ids, msk = built
        if len(ids) < _WORKER_MIN_LEN:
            continue
        if _WORKER_MAX_LEN > 0 and len(ids) > _WORKER_MAX_LEN:
            ids, msk = ids[:_WORKER_MAX_LEN], msk[:_WORKER_MAX_LEN]
        if sum(msk) == 0:
            continue
        out.append((
            source,
            rel,
            row_idx,
            np.asarray(ids, dtype=np.uint16),
            np.asarray(msk, dtype=np.uint8),
        ))
    return len(items), out


def main():
    parser = argparse.ArgumentParser(description="Быстрая сборка статического манифеста Фазы 2.5 (seed=42)")
    parser.add_argument("--babilong_dir", type=str, default=r"G:\datasets\babilong_data")
    parser.add_argument("--toucan_dir", type=str, default=r"G:\datasets\toucan_kimi_k2")
    parser.add_argument("--openmath_dir", type=str, default=r"G:\datasets\openmath_reasoning")
    parser.add_argument("--out_manifest", type=str, default=r"G:\datasets\phase2_5_manifest_seed42.parquet")
    parser.add_argument("--out_tokens", type=str, default=r"G:\datasets\phase2_5_tokens_seed42.bin")
    parser.add_argument("--out_mask", type=str, default=r"G:\datasets\phase2_5_loss_mask_seed42.bin")
    parser.add_argument("--vocab_path", type=str, default="rwkv_vocab_v20230424.txt")
    parser.add_argument("--min_len", type=int, default=2048)
    parser.add_argument("--max_len", type=int, default=0, help="0 = без обрезки длинных текстов")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_global = time.time()
    print(f"[Init] Запуск препроцессинга Фазы 2.5 (workers={args.workers}, min_len={args.min_len}, max_len={args.max_len})...", flush=True)

    per_source: Dict[str, List[Tuple[str, str, int, np.ndarray, np.ndarray]]] = {
        "openmath": [],
        "toucan": [],
        "babilong": [],
    }

    with mp.Pool(processes=args.workers, initializer=_init_worker, initargs=(args.vocab_path, args.min_len, args.max_len)) as pool:
        # 1. OpenMathReasoning (первые 5 parquet, дедуп по задаче)
        om_files = sorted(
            os.path.join(r, f)
            for r, _, fs in os.walk(args.openmath_dir)
            for f in fs if f.endswith(".parquet")
        )[:5]
        seen_problems: Dict[str, int] = {}
        for f_i, fp in enumerate(om_files, 1):
            rel = os.path.relpath(fp, args.openmath_dir)
            pf = pq.ParquetFile(fp)
            total_rows = pf.metadata.num_rows
            tasks = []
            row_idx = 0
            for batch in pf.iter_batches(batch_size=256):
                items = []
                for rec in batch.to_pylist():
                    prob = str(rec.get("problem") or rec.get("question") or "").strip()
                    norm_p = re.sub(r"\s+", " ", prob.lower())
                    if norm_p and seen_problems.get(norm_p, 0) < 2:
                        seen_problems[norm_p] = seen_problems.get(norm_p, 0) + 1
                        items.append((row_idx, rec))
                    row_idx += 1
                if items:
                    tasks.append(("openmath", rel, items))

            done_rows = 0
            t0 = time.time()
            for n_in, res_list in pool.imap(_process_chunk_worker, tasks, chunksize=1):
                per_source["openmath"].extend(res_list)
                done_rows += n_in
                if done_rows % 5120 < 256 or done_rows >= len(tasks) * 256:
                    dt = max(time.time() - t0, 0.01)
                    print(f"  [OpenMath {f_i}/{len(om_files)} {rel}] обработано ~{done_rows} | отобрано всего: {len(per_source['openmath'])} ({done_rows/dt:.0f} rec/s)", flush=True)
            print(f"  ✓ [OpenMath {f_i}/{len(om_files)}] файл завершён (всего в файле: {total_rows}, отобрано: {len(per_source['openmath'])})", flush=True)

        # 2. Toucan-1.5M / Kimi-K2 (первые 15 parquet)
        tc_files = sorted(
            os.path.join(r, f)
            for r, _, fs in os.walk(args.toucan_dir)
            for f in fs if f.endswith(".parquet")
        )[:15]
        for f_i, fp in enumerate(tc_files, 1):
            rel = os.path.relpath(fp, args.toucan_dir)
            pf = pq.ParquetFile(fp)
            total_rows = pf.metadata.num_rows
            tasks = []
            row_idx = 0
            for batch in pf.iter_batches(batch_size=256):
                recs = batch.to_pylist()
                items = [(row_idx + j, r) for j, r in enumerate(recs)]
                row_idx += len(recs)
                tasks.append(("toucan", rel, items))

            done_rows = 0
            t0 = time.time()
            for n_in, res_list in pool.imap(_process_chunk_worker, tasks, chunksize=1):
                per_source["toucan"].extend(res_list)
                done_rows += n_in
                if done_rows % 2560 < 256 or done_rows >= total_rows:
                    dt = max(time.time() - t0, 0.01)
                    pct = done_rows / max(total_rows, 1) * 100.0
                    print(f"  [Toucan {f_i}/{len(tc_files)} {rel}] {done_rows}/{total_rows} ({pct:.1f}%) | отобрано: {len(per_source['toucan'])} ({done_rows/dt:.0f} rec/s)", flush=True)

        # 3. BABILong (лимит target_bb под 14% микса)
        base_total = len(per_source["openmath"]) + len(per_source["toucan"])
        target_bb = max(1, int(base_total * 0.14 / 0.86))
        bb_files = sorted(
            os.path.join(r, f)
            for r, _, fs in os.walk(args.babilong_dir)
            for f in fs if f.endswith(".json")
        )
        print(f"[BABILong] Целевая квота (14%): {target_bb} эпизодов из {len(bb_files)} файлов...", flush=True)
        for f_i, fp in enumerate(bb_files, 1):
            if len(per_source["babilong"]) >= target_bb:
                break
            rel = os.path.relpath(fp, args.babilong_dir)
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            tasks = []
            for s in range(0, len(data), 128):
                chunk = data[s : s + 128]
                tasks.append(("babilong", rel, [(s + j, r) for j, r in enumerate(chunk)]))
            for _, res_list in pool.imap(_process_chunk_worker, tasks, chunksize=1):
                per_source["babilong"].extend(res_list)
                if len(per_source["babilong"]) >= target_bb:
                    break
            print(f"  [BABILong {f_i}/{len(bb_files)} {rel}] отобрано: {min(len(per_source['babilong']), target_bb)}/{target_bb}", flush=True)

    selected_bb = per_source["babilong"][:target_bb]
    combined = per_source["openmath"] + per_source["toucan"] + selected_bb
    rng = np.random.Generator(np.random.PCG64(seed=args.seed))
    perm = rng.permutation(len(combined))

    print(f"\n[Write] Запись манифеста и бинарных файлов ({len(combined)} эпизодов)...", flush=True)
    os.makedirs(os.path.dirname(args.out_manifest), exist_ok=True)
    rows = []
    offset = 0
    with open(args.out_tokens, "wb") as bin_f, open(args.out_mask, "wb") as msk_f:
        for ep_idx, p_idx in enumerate(perm):
            src, rel, r_idx, arr, m_arr = combined[int(p_idx)]
            assert arr[0] == 0 and not np.any(arr[1:] == 0), f"Нарушен инвариант токена 0 в {src}:{r_idx}"
            arr.tofile(bin_f)
            m_arr.tofile(msk_f)
            tlen = int(len(arr))
            rows.append({
                "episode_idx": ep_idx,
                "source_id": src,
                "rel_file_path": rel,
                "row_idx": r_idx,
                "token_length": tlen,
                "loss_tokens": int(m_arr.sum()),
                "bucket_id": get_bucket_id(tlen),
                "offset_tokens": offset,
            })
            offset += tlen

    df = pd.DataFrame(rows)
    df.to_parquet(args.out_manifest, index=False)
    bb_pct = (len(selected_bb) / max(len(rows), 1)) * 100.0
    dt_total = time.time() - t_global
    print(f"[Done] Завершено за {dt_total:.1f}s! Манифест: {args.out_manifest} ({len(rows)} эпизодов, BABILong={bb_pct:.1f}%)", flush=True)
    print(f"[Done] Токены: {args.out_tokens} ({offset * 2 / (1024**2):.1f} MB) | Маска: {args.out_mask}", flush=True)


if __name__ == "__main__":
    main()
