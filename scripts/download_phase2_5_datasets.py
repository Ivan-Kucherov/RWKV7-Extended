# scripts\download_phase2_5_datasets.py
# download_phase2_5_datasets.py
# =============================================================================
# ВЫБОРОЧНАЯ ЗАГРУЗКА ДАННЫХ ДЛЯ ФАЗЫ 2.5 (БЕЗ ВЫКАЧИВАНИЯ РЕПОЗИТОРИЕВ ЦЕЛИКОМ)
#   1. Agent-Ark/Toucan-1.5M (Kimi-K2/*.parquet) -> строго первые 15 файлов
#   2. nvidia/OpenMathReasoning (data/*.parquet)  -> строго первые 5 файлов
#   3. RMT-team/babilong-train-5k-samples         -> проверка локального G:\datasets\babilong_data
# =============================================================================
import os
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

import argparse
from huggingface_hub import HfApi, hf_hub_download


def download_first_n_parquets(
    repo_id: str,
    prefix: str,
    n_files: int,
    local_dir: str,
):
    os.makedirs(local_dir, exist_ok=True)
    api = HfApi()
    print(f"[HF] Получение списка файлов из {repo_id} (префикс '{prefix}')...", flush=True)
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    parquet_files = sorted(
        f for f in all_files
        if f.startswith(prefix) and f.endswith(".parquet")
    )
    selected = parquet_files[:n_files]
    print(f"[HF] Найдено {len(parquet_files)} parquet-файлов, выбрано строго первых {len(selected)}:", flush=True)
    for idx, rel_path in enumerate(selected, 1):
        print(f"  [{idx}/{len(selected)}] Скачивание {rel_path} -> {local_dir} ...", flush=True)
        out_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=rel_path,
            local_dir=local_dir,
        )
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"      OK ({size_mb:.1f} MB): {out_path}", flush=True)
    return selected


def check_babilong(local_dir: str):
    if not os.path.exists(local_dir):
        print(f"[!] Локальная папка BABILong не найдена: {local_dir}", flush=True)
        return
    found = []
    for root, _, files in os.walk(local_dir):
        for fn in sorted(files):
            if fn.endswith((".parquet", ".json", ".jsonl", ".arrow")):
                found.append(os.path.join(root, fn))
    print(f"[BABILong] Локальная директория {local_dir}: найдено {len(found)} файлов данных.", flush=True)
    for p in found[:10]:
        print(f"  - {p}", flush=True)
    if len(found) > 10:
        print(f"  ... и ещё {len(found) - 10} файлов.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Выборочная загрузка Parquet-срезов для Фазы 2.5")
    parser.add_argument("--babilong_dir", type=str, default=r"G:\datasets\babilong_data")
    parser.add_argument("--toucan_dir", type=str, default=r"G:\datasets\toucan_kimi_k2")
    parser.add_argument("--openmath_dir", type=str, default=r"G:\datasets\openmath_reasoning")
    parser.add_argument("--toucan_n", type=int, default=15)
    parser.add_argument("--openmath_n", type=int, default=5)
    args = parser.parse_args()

    check_babilong(args.babilong_dir)
    download_first_n_parquets(
        repo_id="Agent-Ark/Toucan-1.5M",
        prefix="Kimi-K2/",
        n_files=args.toucan_n,
        local_dir=args.toucan_dir,
    )
    download_first_n_parquets(
        repo_id="nvidia/OpenMathReasoning",
        prefix="data/",
        n_files=args.openmath_n,
        local_dir=args.openmath_dir,
    )
    print("\n[Done] Выборочная загрузка данных Фазы 2.5 завершена.", flush=True)


if __name__ == "__main__":
    main()
