# scripts\prepare_phase3_arith.py
# prepare_phase3_arith.py
# =============================================================================
# ПОДГОТОВКА ДАТАСЕТА PHASE3_ARITH (DEEPMIND MATH + PHASE3 UNIFIED ~70/30)
# =============================================================================
import os
import sys
import argparse
from typing import Any, Dict, List, Tuple

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.download_phase3_datasets import make_messages


def process_deepmind_math(
    parquet_path: str = r"G:\datasets\deepmind_math_large.parquet",
    allowed_types: Tuple[str, ...] = ("train-easy", "train-medium"),
    max_rows: int = 80000,
) -> List[Dict[str, Any]]:
    print(f"[DeepMind Math] Загрузка {parquet_path}...")
    df = pd.read_parquet(parquet_path, columns=["question-type", "subcategory", "question", "answer"])
    if allowed_types:
        df = df[df["question-type"].isin(allowed_types)]

    num_subcats = (
        "arithmetic__", "numbers__", "algebra__linear", "comparison__", "measurement__"
    )
    df = df[df["subcategory"].str.startswith(num_subcats, na=False)]

    if max_rows > 0 and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)

    rows = []
    for rec in df.to_dict(orient="records"):
        q = str(rec.get("question", "")).strip()
        ans = str(rec.get("answer", "")).strip()
        if not q or not ans:
            continue
        rows.append({
            "prompt": make_messages(q, "en"),
            "reference_text": ans,
            "exact_target": ans,
            "eval_mode": "exact",
            "lang": "en",
            "source": f"dm_{rec.get('question-type', 'easy')}",
        })
    print(f"  -> Отобрано {len(rows)} примеров из DeepMind Math")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Сборка датасета phase3_arith_unified.parquet")
    parser.add_argument("--dm_parquet", type=str, default=r"G:\datasets\deepmind_math_large.parquet")
    parser.add_argument("--base_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_unified.parquet")
    parser.add_argument("--out_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_arith_dm_only.parquet")
    parser.add_argument("--dm_max_rows", type=int, default=80000)
    parser.add_argument("--base_max_rows", type=int, default=0)
    args = parser.parse_args()

    dm_rows = process_deepmind_math(args.dm_parquet, max_rows=args.dm_max_rows)
    all_rows = list(dm_rows)

    if args.base_max_rows > 0 and os.path.exists(args.base_parquet):
        print(f"[Base Phase3] Загрузка {args.base_parquet}...")
        base_df = pd.read_parquet(args.base_parquet)
        if len(base_df) > args.base_max_rows:
            base_df = base_df.sample(n=args.base_max_rows, random_state=42)
        all_rows.extend(base_df.to_dict(orient="records"))
        print(f"  -> Добавлено {len(base_df)} примеров из базового датасета Фазы 3")

    out_df = pd.DataFrame(all_rows)
    os.makedirs(os.path.dirname(args.out_parquet), exist_ok=True)
    out_df.to_parquet(args.out_parquet, index=False)
    print(f"[Done] Сохранено {len(out_df):,} примеров -> {args.out_parquet}")


if __name__ == "__main__":
    main()
