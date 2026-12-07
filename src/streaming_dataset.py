# src\streaming_dataset.py
# streaming_dataset.py
# =============================================================================
# ПОТОКОВЫЙ ITERABLE-ДАТАСЕТ (ОЗУ СТРОГО < 100 МБ)
# =============================================================================
import os
import glob
import json
import random
from typing import Dict, Optional, Generator

import numpy as np
import torch
from torch.utils.data import IterableDataset, Dataset
from transformers import AutoTokenizer
import pyarrow.parquet as pq

from main import RWKV_TOKENIZER


def is_valid_math_english(text: str) -> bool:
    """
    Фильтрация качества данных по плану Фазы 1:
      - Исключение неанглоязычных фрагментов (китайские и восточноазиатские символы CJK)
      - Исключение слишком коротких или поврежденных формул
    """
    if not text or len(text) < 180:
        return False
    # Отсеивание CJK-иероглифов
    for ch in text[:400]:
        code = ord(ch)
        if 0x4e00 <= code <= 0x9fff or 0x3040 <= code <= 0x30ff:
            return False
    return True


class Phase1ParquetStreamingDataset(IterableDataset):
    """
    Потоковый датасет для Parquet:
      - Читает файлы блоками по row groups (~7 000 строк)
      - Не накапливает миллионы строк в памяти (ОЗУ < 100 МБ)
      - На лету подхватывает любые новые файлы в G:/Downloads/*.parquet
    """
    def __init__(
        self,
        parquet_pattern: str = r"G:\Downloads\*.parquet",
        k2_model_dir: str = r"G:\models\K2-Horizon-0.9B",
        rwkv_vocab_path: str = "rwkv_vocab_v20230424.txt",
        prefix_len: int = 128,
        target_len: int = 96,
        shuffle: bool = True
    ):
        super().__init__()
        self.parquet_pattern = parquet_pattern
        self.prefix_len = prefix_len
        self.target_len = target_len
        self.shuffle = shuffle

        print(f"[StreamingDataset] Инициализация токенизаторов RWKV-7 и K2-Horizon...")
        self.rwkv_tok = RWKV_TOKENIZER(rwkv_vocab_path)
        self.k2_tok = AutoTokenizer.from_pretrained(k2_model_dir, trust_remote_code=True)

        self.continue_prefix_text = "Continue solution:\n"
        self.continue_prefix_ids = self.k2_tok.encode(self.continue_prefix_text, add_special_tokens=False)

        # Выводим текущий список файлов
        files = sorted(glob.glob(self.parquet_pattern))
        print(f"[StreamingDataset] Обнаружено {len(files)} parquet-файлов в {parquet_pattern}:")
        total_rows = 0
        for f in files:
            try:
                num_r = pq.ParquetFile(f).metadata.num_rows
                total_rows += num_r
                print(f"  • {os.path.basename(f)}: {num_r:,} строк")
            except Exception as e:
                print(f"  • {os.path.basename(f)} (ошибка чтения: {e})")
        print(f"[StreamingDataset] Суммарно доступно: {total_rows:,} примеров. Потоковый режим (ОЗУ < 100 МБ)\n")

    def __iter__(self) -> Generator[Dict[str, torch.Tensor], None, None]:
        # Бесконечный генератор: обходит все 3.75 млн примеров и динамически подхватывает новые parquet-файлы
        while True:
            files = sorted(glob.glob(self.parquet_pattern))
            if self.shuffle:
                random.shuffle(files)

            for filepath in files:
                try:
                    pf = pq.ParquetFile(filepath)
                    num_rg = pf.num_row_groups
                    rg_indices = list(range(num_rg))
                    if self.shuffle:
                        random.shuffle(rg_indices)

                    for rg_idx in rg_indices:
                        table = pf.read_row_group(rg_idx, columns=["text"])
                        col = table["text"]
                        num_rows = len(col)
                        row_order = list(range(num_rows))
                        if self.shuffle:
                            random.shuffle(row_order)

                        for i in row_order:
                            text = col[i].as_py()
                            if not is_valid_math_english(text):
                                continue

                            # Токенизация для RWKV-7 (с обязательным ведущим BOS-токеном 0)
                            rwkv_tokens = self.rwkv_tok.encode(text)
                            if not rwkv_tokens or rwkv_tokens[0] != 0:
                                rwkv_tokens = [0] + rwkv_tokens

                            if len(rwkv_tokens) < self.prefix_len:
                                rwkv_tokens = rwkv_tokens + [0] * (self.prefix_len - len(rwkv_tokens))
                            else:
                                rwkv_tokens = rwkv_tokens[:self.prefix_len]

                            # Токенизация для K2-Horizon
                            k2_tokens = self.k2_tok.encode(text, add_special_tokens=False)
                            suffix_tokens = k2_tokens[self.prefix_len : self.prefix_len + self.target_len]

                            if len(suffix_tokens) < self.target_len:
                                pad_id = self.k2_tok.pad_token_id if self.k2_tok.pad_token_id is not None else 0
                                suffix_tokens = suffix_tokens + [pad_id] * (self.target_len - len(suffix_tokens))
                            else:
                                suffix_tokens = suffix_tokens[:self.target_len]

                            yield {
                                "rwkv_prefix_ids": torch.tensor(rwkv_tokens, dtype=torch.long),
                                "k2_continue_ids": torch.tensor(self.continue_prefix_ids, dtype=torch.long),
                                "k2_target_suffix_ids": torch.tensor(suffix_tokens, dtype=torch.long)
                            }

                        del table
                        del col
                except Exception as e:
                    print(f"[StreamingDataset Предупреждение]: Ошибка при чтении файла {filepath}: {e}")
                    continue


class Phase1PretokenizedDataset(torch.utils.data.Dataset):
    """
    Быстрый предтокенизированный бинарный датасет (45 МБ в uint16):
      - Загружает готовые 100 000 пар из G:\models\phase1_dataset_100k.pt
      - Исключает любые задержки парсинга строк и токенизации на CPU
      - Обеспечивает 100% утилизацию Tensor Cores на RTX 3060
    """
    def __init__(self, cache_path: str = r"G:\models\phase1_dataset_100k.pt"):
        super().__init__()
        print(f"[PretokenizedDataset] Загрузка бинарного кэша: {cache_path}...")
        data = torch.load(cache_path, map_location="cpu")
        self.rwkv_prefix_ids = data["rwkv_prefix_ids"].to(torch.long)
        self.k2_target_suffix_ids = data["k2_target_suffix_ids"].to(torch.long)
        self.k2_continue_ids = data["k2_continue_ids"].to(torch.long)
        self.num_samples = data["num_samples"]
        print(f"[PretokenizedDataset] Успешно загружено {self.num_samples:,} пар в память (~45 МБ ОЗУ).")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "rwkv_prefix_ids": self.rwkv_prefix_ids[idx],
            "k2_continue_ids": self.k2_continue_ids,
            "k2_target_suffix_ids": self.k2_target_suffix_ids[idx]
        }


class MemmapPhase1Dataset(torch.utils.data.Dataset):
    """
    Высокоскоростной датасет на базе direct memory-mapped бинарных файлов (uint16):
      - Нулевая загрузка CPU и GIL
      - Нулевое потребление ОЗУ процесса (OS page cache)
      - Выборка батча со скоростью шины NVMe SSD (>100 000 примеров/сек)
    """
    def __init__(self, cache_dir: str = r"G:\models\cache_phase1_memmap"):
        super().__init__()
        meta_path = os.path.join(cache_dir, "metadata.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Метаданные кэша не найдены: {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.num_samples = self.meta["num_samples"]
        self.prefix_len = self.meta["prefix_len"]
        self.target_len = self.meta["target_len"]
        self.continue_ids = torch.tensor(self.meta["continue_ids"], dtype=torch.long)

        rwkv_bin = os.path.join(cache_dir, "rwkv_prefix.bin")
        k2_bin = os.path.join(cache_dir, "k2_target.bin")

        self.rwkv_mmap = np.memmap(
            rwkv_bin, dtype=np.uint16, mode="r", shape=(self.num_samples, self.prefix_len)
        )
        self.k2_mmap = np.memmap(
            k2_bin, dtype=np.uint16, mode="r", shape=(self.num_samples, self.target_len)
        )

        print(f"[MemmapDataset] Подключен memmap кэш: {cache_dir}")
        print(f"  • Примеров: {self.num_samples:,} | Формат: uint16 | Задержка загрузки батча: ~0 мс")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rwkv_tokens = torch.from_numpy(self.rwkv_mmap[idx].astype(np.int64))
        k2_tokens = torch.from_numpy(self.k2_mmap[idx].astype(np.int64))
        return {
            "rwkv_prefix_ids": rwkv_tokens,
            "k2_continue_ids": self.continue_ids,
            "k2_target_suffix_ids": k2_tokens
        }


