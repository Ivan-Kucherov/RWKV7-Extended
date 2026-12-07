# scripts\build_babilong_0_4k.py
# build_babilong_0_4k.py
# =============================================================================
# Быстрая сборка корпуса babilong_0_4k (qa1, qa2, qa3, qa5, qa7, qa8; 0k-4k)
# Полностью идентична build_babilong_episode из prepare_phase2_5_manifest.py
# (RWKV_TOKENIZER + multiprocessing), но без min_len=2048.
# =============================================================================
import os
import json
import random
import multiprocessing as mp
import numpy as np
import pandas as pd

from scripts.prepare_phase2_5_manifest import build_babilong_episode
from data_utils import RWKV_TOKENIZER

_W_TOK = None


def _init_w(vocab_path: str):
    global _W_TOK
    _W_TOK = RWKV_TOKENIZER(vocab_path)


def _proc_batch(items):
    out = []
    for qa, sz, rec in items:
        built = build_babilong_episode(rec, _W_TOK)
        if built is None:
            continue
        ids, msk = built
        if len(ids) < 8 or sum(msk) == 0:
            continue
        out.append((f"babilong_{qa}_{sz}", np.asarray(ids, dtype=np.uint16), np.asarray(msk, dtype=np.uint8)))
    return out


def main():
    src_root = r"G:\datasets\babilong_data\data"
    out_dir = r"G:\datasets"
    vocab_path = "rwkv_vocab_v20230424.txt"

    qas = ["qa1", "qa2", "qa3", "qa5", "qa7", "qa8"]
    files = []
    for qa in qas:
        for sz in ["0k.json", "1k.json", "2k.json", "4k.json"]:
            fp = os.path.join(src_root, qa, sz)
            if os.path.exists(fp):
                files.append((qa, sz.replace(".json", ""), fp))

    samples = []
    for qa, sz, fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        for rec in data:
            samples.append((qa, sz, rec))

    rng = random.Random(42)
    rng.shuffle(samples)
    print(f"[Build babilong_0_4k] Файлов: {len(files)} | Примеров: {len(samples):,}. Запуск 8 воркеров...", flush=True)

    batches = [samples[i : i + 512] for i in range(0, len(samples), 512)]
    tokens_path = os.path.join(out_dir, "babilong_0_4k_tokens_seed42.bin")
    mask_path = os.path.join(out_dir, "babilong_0_4k_loss_mask_seed42.bin")
    manifest_path = os.path.join(out_dir, "babilong_0_4k_manifest_seed42.parquet")

    rows = []
    offset = 0
    done = 0
    with mp.Pool(processes=8, initializer=_init_w, initargs=(vocab_path,)) as pool, \
         open(tokens_path, "wb") as ft, open(mask_path, "wb") as fm:
        for res in pool.imap(_proc_batch, batches, chunksize=1):
            for src_id, ids_arr, msk_arr in res:
                ids_arr.tofile(ft)
                msk_arr.tofile(fm)
                n = int(len(ids_arr))
                rows.append({"source_id": src_id, "offset_tokens": offset, "token_length": n})
                offset += n
            done += len(res)
            if done % 20480 < 512:
                print(f"  Готово: {done:,} / {len(samples):,} (токенов: {offset:,})", flush=True)

    pd.DataFrame(rows).to_parquet(manifest_path, index=False)
    print(f"[Done] Сохранено: {manifest_path} ({len(rows):,} эпизодов, {offset:,} токенов)", flush=True)


if __name__ == "__main__":
    main()
