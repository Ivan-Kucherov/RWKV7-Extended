# data_utils.py
# Модуль подготовки данных и токенизации для гибридной системы RWKV-7 + K2-Horizon
import os
import glob
import random
from typing import List, Dict, Tuple, Optional, Generator, Any

import torch
from torch.utils.data import Dataset, DataLoader
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from main import RWKV_TOKENIZER


class Phase1MathDataset(Dataset):
    """
    Датасет для Фазы 1 (Прогрев софт-промпта S -> E):
      - Источник: G:/Downloads/math_rewrite_dataset.chunk0-1fc861c5c5-0000*.parquet
      - Формирует пары:
          X_c: префикс чанка (128 токенов) для рекуррентного ядра RWKV-7 (RWKV World vocab_size = 65 536)
          X_{c+1}: целевой суффикс продолжения (L_tgt = 96 токенов) для K2-Horizon (vocab_size = 64 256)
    """
    def __init__(
        self,
        parquet_dir_or_pattern: str = r"G:\Downloads\math_rewrite_dataset.chunk0-1fc861c5c5-0000*.parquet",
        k2_model_dir: str = r"G:\models\K2-Horizon-0.9B",
        rwkv_vocab_path: str = "rwkv_vocab_v20230424.txt",
        max_samples: int = 100000,
        prefix_len: int = 128,
        target_len: int = 96,
    ):
        self.prefix_len = prefix_len
        self.target_len = target_len
        self.max_samples = max_samples

        print(f"[Phase1Dataset] Инициализация токенизаторов...")
        self.rwkv_tok = RWKV_TOKENIZER(rwkv_vocab_path)
        self.k2_tok = AutoTokenizer.from_pretrained(k2_model_dir, trust_remote_code=True)

        # Текстовый маркер продолжения для K2-Horizon
        self.continue_prefix_text = "Continue solution:\n"
        self.continue_prefix_ids = self.k2_tok.encode(self.continue_prefix_text, add_special_tokens=False)

        print(f"[Phase1Dataset] Поиск паркет-файлов: {parquet_dir_or_pattern}")
        files = glob.glob(parquet_dir_or_pattern)
        if not files:
            raise FileNotFoundError(f"Не найдены файлы по маске: {parquet_dir_or_pattern}")

        self.records = []
        print(f"[Phase1Dataset] Загрузка строк из {len(files)} паркет-файлов...")
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=8192, columns=["text"]):
                texts = batch["text"].to_pylist()
                for t in texts:
                    if len(t) > 200:  # отбираем содержательные цепочки рассуждений
                        self.records.append(t)
                    if len(self.records) >= max_samples:
                        break
                if len(self.records) >= max_samples:
                    break
            if len(self.records) >= max_samples:
                break

        print(f"[Phase1Dataset] Загружено {len(self.records)} примеров.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.records[idx]

        # 1. Токенизация для входа RWKV-7 (префикс чанка 128 токенов)
        rwkv_tokens = self.rwkv_tok.encode(text)
        if not rwkv_tokens or rwkv_tokens[0] != 0:
            rwkv_tokens = [0] + rwkv_tokens  # ведущий BOS для закрепления состояний

        if len(rwkv_tokens) < self.prefix_len:
            rwkv_tokens = rwkv_tokens + [0] * (self.prefix_len - len(rwkv_tokens))
        else:
            rwkv_tokens = rwkv_tokens[:self.prefix_len]

        # 2. Токенизация для таргета K2-Horizon (суффикс продолжения 96 токенов)
        k2_tokens = self.k2_tok.encode(text, add_special_tokens=False)
        # Берем суффикс после начальной части
        suffix_tokens = k2_tokens[self.prefix_len : self.prefix_len + self.target_len]
        if len(suffix_tokens) < self.target_len:
            pad_id = self.k2_tok.pad_token_id if self.k2_tok.pad_token_id is not None else 0
            suffix_tokens = suffix_tokens + [pad_id] * (self.target_len - len(suffix_tokens))
        else:
            suffix_tokens = suffix_tokens[:self.target_len]

        return {
            "rwkv_prefix_ids": torch.tensor(rwkv_tokens, dtype=torch.long),
            "k2_continue_ids": torch.tensor(self.continue_prefix_ids, dtype=torch.long),
            "k2_target_suffix_ids": torch.tensor(suffix_tokens, dtype=torch.long)
        }


class Phase2TBPTTDataset(Dataset):
    """
    Датасет для Фазы 2 и Фазы 3:
      - Окна Truncated BPTT по 512–1024 токена (4–8 чанков)
      - Варьирование длины первого чанка C_0 ~ Uniform(32, 128)
      - Токенизация токенизатором RWKV World (vocab 65 536)
    """
    def __init__(
        self,
        samples: List[str],
        tokenizer: Optional[RWKV_TOKENIZER] = None,
        chunk_size: int = 128,
        num_chunks: int = 4,
        vary_first_chunk: bool = True
    ):
        self.samples = samples
        self.chunk_size = chunk_size
        self.num_chunks = num_chunks
        self.vary_first_chunk = vary_first_chunk
        self.tokenizer = tokenizer if tokenizer is not None else RWKV_TOKENIZER()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        text = self.samples[idx]
        tokens = self.tokenizer.encode(text)

        if not tokens or tokens[0] != 0:
            tokens = [0] + tokens

        total_len = self.chunk_size * self.num_chunks + 1
        if len(tokens) < total_len:
            tokens = tokens + [0] * (total_len - len(tokens))
        else:
            tokens = tokens[:total_len]

        tokens_tensor = torch.tensor(tokens, dtype=torch.long)
        input_ids = tokens_tensor[:-1]
        target_ids = tokens_tensor[1:]

        # Если включено варьирование первого чанка C_0:
        c0 = random.randint(32, self.chunk_size) if self.vary_first_chunk else self.chunk_size

        input_chunks = []
        target_chunks = []

        # Первый чанк
        input_chunks.append(input_ids[:c0])
        target_chunks.append(target_ids[:c0])

        offset = c0
        while offset + self.chunk_size <= len(input_ids) and len(input_chunks) < self.num_chunks:
            input_chunks.append(input_ids[offset : offset + self.chunk_size])
            target_chunks.append(target_ids[offset : offset + self.chunk_size])
            offset += self.chunk_size

        return {
            "input_chunks": input_chunks,
            "target_chunks": target_chunks
        }
