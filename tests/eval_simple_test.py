# =============================================================================
# SIMPLE TEST (AMC 8 / AMC 10): СРАВНЕНИЕ RWKV7-G1K-1.5B И ГИБРИДА v0.1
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
import argparse
import importlib.util

_orig_find_spec = importlib.util.find_spec
def _patched_find_spec(name, *args, **kwargs):
    if name == "torchaudio":
        return None
    return _orig_find_spec(name, *args, **kwargs)
importlib.util.find_spec = _patched_find_spec

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM
from eval_aime_2026 import generate_and_force_answer, extract_aime_answer, normalize_problem_text


def run_simple_eval(
    model_id: str,
    out_json_path: str,
    responses_md_path: str,
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer,
    tasks: list,
    disable_knowledge_bank: bool,
    max_tokens: int = 8192,
    temperature: float = 0.4,
    top_p: float = 0.88,
    presence_penalty: float = 0.25,
    frequency_penalty: float = 0.45,
    penalty_decay: float = 0.996,
    device: str = "cuda",
    disable_memory_bus: bool = False,
):
    use_mem = (getattr(hybrid, "memory_bus", None) is not None) and (not disable_memory_bus)
    print("\n" + "=" * 80, flush=True)
    print(f" SIMPLE TEST: {model_id}", flush=True)
    print(f" Задач: {len(tasks)} | max_tokens: {max_tokens} | Банк знаний: {'OFF' if disable_knowledge_bank else 'ON'} | Память: {'ON' if use_mem else 'OFF'}", flush=True)
    print("=" * 80, flush=True)

    hybrid.eval()
    correct = 0
    truncated_cnt = 0
    details = []
    t_start = time.time()

    with open(responses_md_path, "w", encoding="utf-8") as rf:
        rf.write(f"# Ответы модели {model_id} на Simple Test (5 задач)\n\n")

    for i, task in enumerate(tasks):
        tid = task["id"]
        title = task["title"]
        gt = str(int(task["answer"]))
        question = normalize_problem_text(task["problem"])
        prompt = f"User: {question}\n\nAssistant: <think>\n"

        print(f"\n--- [{i+1}/{len(tasks)}] Задача #{tid}: {title} (Эталон: {gt}) ---", flush=True)
        full_output, n_tok, truncated, loop_detected, dt = generate_and_force_answer(
            hybrid=hybrid,
            tokenizer=tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            disable_knowledge_bank=disable_knowledge_bank,
            device=device,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            penalty_decay=penalty_decay,
            stream_print=True,
            disable_memory_bus=disable_memory_bus,
        )

        pred = extract_aime_answer(full_output)
        is_ok = (pred == gt)
        if is_ok:
            correct += 1
        if truncated:
            truncated_cnt += 1

        tps = n_tok / max(dt, 0.001)
        print(
            f">>> ИТОГ #{tid} ({title}): Pred={pred or '-'} vs GT={gt} [{'OK' if is_ok else 'MISS'}] | "
            f"{n_tok} tok ({tps:.1f} tok/s, {dt:.1f}s) | loop={loop_detected} | Счёт: {correct}/{i+1}",
            flush=True,
        )

        item_res = {
            "id": tid,
            "title": title,
            "ground_truth": gt,
            "prediction": pred,
            "correct": is_ok,
            "truncated": truncated,
            "loop_detected": loop_detected,
            "tokens": n_tok,
            "time_sec": round(dt, 2),
            "response": full_output,
        }
        details.append(item_res)

        with open(responses_md_path, "a", encoding="utf-8") as rf:
            rf.write(f"## Задача #{tid}: {title}\n")
            rf.write(f"- **Эталон:** `{gt}` | **Ответ модели:** `{pred}` | **Статус:** {'OK' if is_ok else 'MISS'} | **Токенов:** {n_tok} | **Loop:** {loop_detected}\n\n")
            rf.write("```text\n" + full_output.strip() + "\n```\n\n---\n\n")

    total_time = time.time() - t_start
    acc = correct / max(len(tasks), 1) * 100.0
    res = {
        "model_id": model_id,
        "correct": correct,
        "total": len(tasks),
        "accuracy_pct": round(acc, 2),
        "truncated_count": truncated_cnt,
        "total_time_sec": round(total_time, 1),
        "details": details,
    }
    with open(out_json_path, "w", encoding="utf-8") as jf:
        json.dump(res, jf, ensure_ascii=False, indent=2)

    print("-" * 80, flush=True)
    print(f" ФИНАЛ ({model_id}): {correct}/{len(tasks)} ({acc:.1f}%) за {total_time:.1f}s", flush=True)
    print("-" * 80, flush=True)
    return res


def safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name).strip("_")


def rebuild_simple_comparison(out_dir: str):
    """Пересобирает comparison.md из всех JSON-результатов в папке simple_test."""
    entries = []
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith(".json") or fn == "tasks.json":
            continue
        with open(os.path.join(out_dir, fn), "r", encoding="utf-8") as f:
            entries.append(json.load(f))
    # Сортируем: Baseline первым, остальные по имени
    entries.sort(key=lambda x: (0 if "RWKV7-G1k-1.5B" == x.get("model_id") else 1, x.get("model_id", "")))

    lines = [
        "# Сравнительная таблица результатов: Simple Test (AMC 8 / AMC 10, 5 задач)\n",
        "| Модель / Версия | Точность | #1 (6) | #2 (16) | #3 (5) | #4 (10) | #5 (276) | Время |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in entries:
        cols = []
        for det in r["details"]:
            mark = "OK" if det["correct"] else "MISS"
            cols.append(f"{det['prediction'] or '-'} ({mark})")
        lines.append(
            f"| **{r['model_id']}** | {r['correct']}/{r['total']} ({r['accuracy_pct']}%) | "
            + " | ".join(cols)
            + f" | {r['total_time_sec']}s |"
        )
    comp_path = os.path.join(out_dir, "comparison.md")
    with open(comp_path, "w", encoding="utf-8") as cf:
        cf.write("\n".join(lines) + "\n")
    print(f"\n[Done] Сводная таблица обновлена: {comp_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--adapter_ckpt", type=str, default=r"checkpoints/phase2/phase2_adapter_step_00500.pt")
    parser.add_argument("--model_name", type=str, default="", help="Отображаемое имя модели в сравнении")
    parser.add_argument("--skip_baseline", action="store_true", help="Не перепрогонять чистый RWKV7-G1k-1.5B")
    parser.add_argument("--tasks_json", type=str, default=r"benchmarks/simple_test/tasks.json")
    parser.add_argument("--out_dir", type=str, default=r"benchmarks/simple_test")
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--enable_memory_bus", action="store_true", help="Активировать шину памяти MultiContourMemoryBus")
    parser.add_argument("--memory_ckpt", type=str, default="", help="Отдельный чекпоинт весов memory_bus (например phase2_memory_best.pt)")
    parser.add_argument("--disable_memory_bus", action="store_true", help="Принудительно отключить memory_bus при оценке")
    parser.add_argument("--run_rwkv_memory", action="store_true", help="Также прогнать версию RWKV7-G1k-1.5B+Memory (без K2-Horizon)")
    parser.add_argument("--rwkv_memory_name", type=str, default="RWKV7-G1k-1.5B+Memory", help="Имя для RWKV+Memory в сравнении")
    parser.add_argument("--skip_hybrid", action="store_true", help="Не прогонять гибридную версию")
    args = parser.parse_args()

    model_id = args.model_name or f"Hybrid: {os.path.basename(args.adapter_ckpt)}"
    safe_id = safe_filename(model_id)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.tasks_json, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Init] Загрузка токенизатора и RWKV-7 (1.5B) на {device}...", flush=True)
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)

    print(f"[Init] Загрузка K2-Horizon (0.9B) на {device}...", flush=True)
    k2_cfg = K2HorizonConfig()
    k2_model = K2HorizonForCausalLM(k2_cfg)
    sf_file = os.path.join(args.k2_path, "model-00000-of-00001.safetensors")
    if os.path.exists(sf_file):
        weights = load_file(sf_file, device="cpu")
        k2_model.load_state_dict(weights, strict=False)
        del weights
    k2_model = k2_model.to(device=device, dtype=torch.bfloat16)

    bank = K2HorizonKnowledgeBank(device=device)
    bank.hf_model = k2_model

    use_mem_arch = args.enable_memory_bus or bool(args.memory_ckpt)
    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model,
        knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=512, k_tokens=8, n_probes=8, rank=4,
        enable_memory_bus=use_mem_arch,
    ).to(device=device, dtype=torch.bfloat16)

    print(f"[Init] Загрузка адаптеров ({model_id}): {args.adapter_ckpt}", flush=True)
    ckpt = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=True)
    from src.rwkv_lora import load_rwkv_and_lora_from_ckpt
    load_rwkv_and_lora_from_ckpt(hybrid.rwkv, ckpt)
    for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
        if name in ckpt and hasattr(hybrid, name):
            getattr(hybrid, name).load_state_dict(ckpt[name], strict=False)
    if use_mem_arch and "memory_bus" in ckpt and hybrid.memory_bus is not None:
        hybrid.memory_bus.load_state_dict(ckpt["memory_bus"], strict=False)
        print("  ✓ Веса memory_bus загружены из adapter_ckpt", flush=True)
    if use_mem_arch and args.memory_ckpt and os.path.exists(args.memory_ckpt):
        mem_ckpt = torch.load(args.memory_ckpt, map_location="cpu", weights_only=True)
        if "memory_bus" in mem_ckpt and hybrid.memory_bus is not None:
            hybrid.memory_bus.load_state_dict(mem_ckpt["memory_bus"], strict=False)
            print(f"  ✓ Веса memory_bus загружены из {args.memory_ckpt} (шаг: {mem_ckpt.get('step')})", flush=True)

    if not args.skip_baseline:
        run_simple_eval(
            model_id="RWKV7-G1k-1.5B",
            out_json_path=os.path.join(args.out_dir, "RWKV7-G1k-1.5B.json"),
            responses_md_path=os.path.join(args.out_dir, "responses_RWKV7-G1k-1.5B.md"),
            hybrid=hybrid,
            tokenizer=rwkv_tok,
            tasks=tasks,
            disable_knowledge_bank=True,
            max_tokens=args.max_tokens,
            device=device,
            disable_memory_bus=True,
        )

    if args.run_rwkv_memory:
        rwkv_mem_id = args.rwkv_memory_name
        rwkv_mem_safe = safe_filename(rwkv_mem_id)
        run_simple_eval(
            model_id=rwkv_mem_id,
            out_json_path=os.path.join(args.out_dir, f"{rwkv_mem_safe}.json"),
            responses_md_path=os.path.join(args.out_dir, f"responses_{rwkv_mem_safe}.md"),
            hybrid=hybrid,
            tokenizer=rwkv_tok,
            tasks=tasks,
            disable_knowledge_bank=True,
            max_tokens=args.max_tokens,
            device=device,
            disable_memory_bus=False,
        )

    if not args.skip_hybrid:
        run_simple_eval(
            model_id=model_id,
            out_json_path=os.path.join(args.out_dir, f"{safe_id}.json"),
            responses_md_path=os.path.join(args.out_dir, f"responses_{safe_id}.md"),
            hybrid=hybrid,
            tokenizer=rwkv_tok,
            tasks=tasks,
            disable_knowledge_bank=False,
            max_tokens=args.max_tokens,
            device=device,
            disable_memory_bus=args.disable_memory_bus or (not use_mem_arch),
        )

    rebuild_simple_comparison(args.out_dir)


if __name__ == "__main__":
    main()
