# tests\tune_simple_test_hparams.py
# tune_simple_test_hparams.py
# =============================================================================
# ПОДБОР ГИПЕРПАРАМЕТРОВ ГЕНЕРАЦИИ НА SIMPLE TEST (2 ПРОГОНА НА КОНФИГУРАЦИЮ)
# =============================================================================
import os
import sys
import json
import time
import random

os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM
from src.rwkv_lora import load_rwkv_and_lora_from_ckpt
from eval_aime_2026 import generate_and_force_answer, extract_aime_answer, normalize_problem_text


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rwkv_path = r"G:\models\RWKV7-G1k-1.5B-20260930"
    k2_path = r"G:\models\K2-Horizon-0.9B"
    adapter_ckpt = r"checkpoints/phase3/phase3_mb_000200.pt"
    tasks_json = r"benchmarks/simple_test/tasks.json"

    with open(tasks_json, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    print("[Init] Загрузка токенизатора, RWKV-7 и K2-Horizon...", flush=True)
    rwkv_tok = AutoTokenizer.from_pretrained(rwkv_path, trust_remote_code=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)

    k2_cfg = K2HorizonConfig()
    k2_model = K2HorizonForCausalLM(k2_cfg)
    sf_file = os.path.join(k2_path, "model-00000-of-00001.safetensors")
    if os.path.exists(sf_file):
        weights = load_file(sf_file, device="cpu")
        k2_model.load_state_dict(weights, strict=False)
        del weights
    k2_model = k2_model.to(device=device, dtype=torch.bfloat16)

    bank = K2HorizonKnowledgeBank(device=device)
    bank.hf_model = k2_model
    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model,
        knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=512, k_tokens=8, n_probes=8, rank=4,
        enable_memory_bus=True,
    ).to(device=device, dtype=torch.bfloat16)

    print(f"[Init] Загрузка чекпоинта: {adapter_ckpt}", flush=True)
    ckpt = torch.load(adapter_ckpt, map_location="cpu", weights_only=True)
    load_rwkv_and_lora_from_ckpt(hybrid.rwkv, ckpt)
    for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
        if name in ckpt and hasattr(hybrid, name):
            getattr(hybrid, name).load_state_dict(ckpt[name], strict=False)
    if "memory_bus" in ckpt and hybrid.memory_bus is not None:
        hybrid.memory_bus.load_state_dict(ckpt["memory_bus"], strict=False)
    hybrid.eval()

    # Сетка гиперпараметров (включая baseline)
    configs = [
        {"name": "baseline",        "temperature": 0.4, "top_p": 0.88, "presence_penalty": 0.25, "frequency_penalty": 0.45, "penalty_decay": 0.996},
        {"name": "greedy_soft_pen", "temperature": 0.0, "top_p": 1.00, "presence_penalty": 0.10, "frequency_penalty": 0.20, "penalty_decay": 0.996},
        {"name": "low_temp_mod",    "temperature": 0.2, "top_p": 0.90, "presence_penalty": 0.15, "frequency_penalty": 0.30, "penalty_decay": 0.996},
        {"name": "med_temp_anti",   "temperature": 0.4, "top_p": 0.90, "presence_penalty": 0.35, "frequency_penalty": 0.60, "penalty_decay": 0.996},
        {"name": "high_temp_decay", "temperature": 0.6, "top_p": 0.92, "presence_penalty": 0.30, "frequency_penalty": 0.50, "penalty_decay": 0.998},
        {"name": "low_temp_nopen",  "temperature": 0.3, "top_p": 0.90, "presence_penalty": 0.00, "frequency_penalty": 0.00, "penalty_decay": 0.996},
    ]
    seeds = [42, 123]

    results = []
    for cfg in configs:
        run_seeds = [42] if cfg["temperature"] == 0.0 else seeds
        total_ok = 0
        total_tasks = 0
        total_loops = 0
        total_toks = 0
        total_time = 0.0
        per_run_scores = []

        print(f"\n=== Конфиг: {cfg['name']} {cfg} ===", flush=True)
        for sd in run_seeds:
            random.seed(sd)
            torch.manual_seed(sd)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(sd)
            ok_run = 0
            for task in tasks:
                prompt = f"User: {normalize_problem_text(task['problem'])}\n\nAssistant: <think>\n"
                full_output, n_tok, _, loop_detected, dt = generate_and_force_answer(
                    hybrid=hybrid,
                    tokenizer=rwkv_tok,
                    prompt=prompt,
                    max_tokens=4096,
                    temperature=cfg["temperature"],
                    top_p=cfg["top_p"],
                    presence_penalty=cfg["presence_penalty"],
                    frequency_penalty=cfg["frequency_penalty"],
                    penalty_decay=cfg["penalty_decay"],
                    disable_knowledge_bank=False,
                    device=device,
                    stream_print=False,
                    disable_memory_bus=False,
                )
                pred = extract_aime_answer(full_output)
                is_ok = (pred == int(task["answer"]))
                ok_run += int(is_ok)
                total_ok += int(is_ok)
                total_tasks += 1
                total_loops += int(loop_detected)
                total_toks += n_tok
                total_time += dt
            per_run_scores.append(f"{ok_run}/{len(tasks)}")
            print(f"  seed={sd}: {ok_run}/{len(tasks)}", flush=True)

        avg_acc = total_ok / max(1, total_tasks)
        results.append({
            "name": cfg["name"],
            "cfg": cfg,
            "avg_acc": avg_acc,
            "runs": ", ".join(per_run_scores),
            "loops": total_loops,
            "avg_tok": total_toks / max(1, total_tasks),
            "avg_time": total_time / max(1, total_tasks),
        })

    results.sort(key=lambda r: (r["avg_acc"], -r["loops"], -r["avg_time"]), reverse=True)
    print("\n" + "=" * 90)
    print(" ИТОГОВАЯ ТАБЛИЦА ПОИСКА ГИПЕРПАРАМЕТРОВ (phase3_mb_000200.pt)")
    print("=" * 90)
    print(f"{'Конфиг':<18} | {'Acc':>6} | {'Прогоны':<10} | {'Loops':>5} | {'AvgTok':>6} | {'AvgSec':>6} | Параметры")
    print("-" * 90)
    for r in results:
        c = r["cfg"]
        p_str = f"T={c['temperature']}, p={c['top_p']}, pres={c['presence_penalty']}, freq={c['frequency_penalty']}, dec={c['penalty_decay']}"
        print(f"{r['name']:<18} | {r['avg_acc']*100:5.1f}% | {r['runs']:<10} | {r['loops']:>5} | {r['avg_tok']:>6.0f} | {r['avg_time']:>6.1f} | {p_str}")


if __name__ == "__main__":
    main()
