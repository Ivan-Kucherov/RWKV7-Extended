import json
import os
import shutil
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_CKPT = os.path.join(ROOT, "checkpoints", "phase3_v2", "phase3_mb_002250.pt")
OUT_DIR = os.path.join(ROOT, "release_v2")


def main() -> None:
    if not os.path.exists(SRC_CKPT):
        raise FileNotFoundError(f"Чекпоинт не найден: {SRC_CKPT}")

    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt = torch.load(SRC_CKPT, map_location="cpu", weights_only=True)

    # 1. Копируем верифицированный чекпоинт под релизным именем
    dst_ckpt = os.path.join(OUT_DIR, "rwkv7_extended_v2.pt")
    shutil.copy2(SRC_CKPT, dst_ckpt)
    size_mb = os.path.getsize(dst_ckpt) / (1024 ** 2)

    # 2. Генерируем config.json с параметрами сборки v2.0
    config = {
        "architecture": "HybridRWKV7KnowledgeBank",
        "version": "2.0",
        "base_model": "RWKV/RWKV7-G1k-1.5B-20260930",
        "checkpoint_file": "rwkv7_extended_v2.pt",
        "n_layer": 24,
        "n_embd": 2048,
        "head_size": 64,
        "d_bus": 768,
        "rank": 12,
        "lora_mem_r": 16,
        "lora_main_r": 32,
        "lora_early_layers": 6,
        "enable_memory_bus": True,
        "enable_ukb_v2": True,
        "enable_mac_readout": True,
        "enable_ds_msh": True,
        "enable_vcro": True,
        "enable_pointer_copy": True,
        "mac_layers": [15, 22],
        "train_step": int(ckpt.get("step", 559)),
        "train_microbatch": int(ckpt.get("microbatch_idx", 2250)),
        "included_modules": [k for k in ckpt.keys() if isinstance(ckpt[k], dict)],
    }
    with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # 3. Генерируем Model Card (README.md) для Hugging Face
    readme = """---
library_name: pytorch
base_model: RWKV/RWKV7-G1k-1.5B-20260930
tags:
  - rwkv
  - rwkv7
  - memory-augmented
  - reasoning
  - grpo
---

# RWKV7-Extended 1.5B (v2.0)

Гибридная рекуррентная архитектура поверх **RWKV-7 1.5B** (`RWKV7-G1k-1.5B-20260930`) с многоконтурной сессионной памятью и дообучением GRPO:
- **Dual-LoRA** (`r=16` на слоях `0..5`, `r=32` на слоях `6..23`)
- **Symbolic Contour**: Token ROSA (C++17 suffix automaton) + Shifted Predictive Dynamic Session Engram
- **Semantic & Episodic Memory (v4.6)**: ColBERT M+ (`d_bus=768`), VRAM FIFO, Larimar, VCRO Ring Buffer
- **Readout & Control**: MAC Residual Readout (слои 15, 22), Pointer-Generator Copy Head v2, DS-MSH + CALM-Router

## Benchmark: Simple Test Extended (25 задач, greedy)
- **RWKV7-Extended v2.0 (`BF16`, Reset):** `14/25 (56.0%)`
- **RWKV7-Extended v2.0 (`W8A16`, Reset):** `15/25 (60.0%)`
- **Throughput (RTX 3060 12GB):** `85.1 tok/s` (`B=1`, BF16), `125.4–131.9 tok/s` (`B=1`, W8A16), `564–682 tok/s` (`B=8`)

## Запуск
Требуется базовый чекпоинт `RWKV7-G1k-1.5B-20260930` и код из репозитория проекта:
```bash
python -u benchmarks/eval_simple_test.py \\
  --tasks_json benchmarks/simple_test_extended/tasks.json \\
  --adapter_ckpt rwkv7_extended_v2.pt \\
  --model_name rwkv7_extended_v2 \\
  --skip_baseline --skip_hybrid \\
  --enable_memory_bus --mem_v3 --d_bus 768 --rank 12 \\
  --batch_size 8 --temperature 0.0
```
"""
    with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    print(f"[OK] Релиз v2.0 собран в {OUT_DIR}")
    print(f"     Файл весов: rwkv7_extended_v2.pt ({size_mb:.1f} MB, step={config['train_step']}, mb={config['train_microbatch']})")


if __name__ == "__main__":
    main()
