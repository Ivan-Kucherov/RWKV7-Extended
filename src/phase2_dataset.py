# =============================================================================
# ДАТАСЕТ ФАЗЫ 2: NUMINAMATH-COT ДЛЯ TRUNCATED BPTT (4 ЧАНКА ПО 128 ТОКЕНОВ)
# =============================================================================
import os
import json
import random
from typing import Dict, Any, Optional, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class NuminaMathTBPTTDataset(Dataset):
    """
    Датасет для Фазы 2:
      - Читает окна контекста 512 токенов напрямую из Memmap numinamath_rwkv_512.bin
      - При наличии кэша логитов учителя teacher_top64_cache.pt загружает top-64
      - Предоставляет сырые окна для пакетирования через TBPTTCollateFn
    """
    def __init__(
        self,
        memmap_dir: str = r"G:\datasets\NuminaMath-CoT\memmap_phase2",
        teacher_cache_path: Optional[str] = r"G:\datasets\NuminaMath-CoT\teacher_top64_cache.pt",
        randomize_c0: bool = True,
        max_samples: int = 0
    ):
        super().__init__()
        self.randomize_c0 = randomize_c0
        meta_path = os.path.join(memmap_dir, "metadata.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Не найден файл метаданных: {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        total_avail = self.meta["num_samples"]
        self.num_samples = total_avail if (max_samples <= 0 or max_samples > total_avail) else max_samples
        self.window_len = self.meta["window_len"]

        # 1. Монтирование бинарных окон RWKV-7 через Memmap
        rwkv_bin = os.path.join(memmap_dir, "numinamath_rwkv_512.bin")
        self.rwkv_mmap = np.memmap(
            rwkv_bin, dtype=np.uint16, mode="r", shape=(total_avail, self.window_len)
        )

        # 2. Подключение кэша учителя K2-Horizon (если предрассчитан)
        self.has_teacher_cache = False
        self.teacher_indices = None
        self.teacher_probs = None
        if teacher_cache_path and os.path.exists(teacher_cache_path):
            print(f"[Phase2Dataset] Подключение кэша логитов учителя: {teacher_cache_path}...")
            cache_data = torch.load(teacher_cache_path, map_location="cpu")
            self.teacher_indices = cache_data["indices_uint16"]
            self.teacher_probs = cache_data["probs_fp16"]
            self.has_teacher_cache = True
            print(f"  ✓ Кэш учителя подключен: {self.teacher_indices.shape}")
        else:
            print("[Phase2Dataset] Кэш учителя не обнаружен. Будет использоваться прямой инференс K2-Horizon или чистая CE.")

        print(f"[Phase2Dataset] Датасет инициализирован: {self.num_samples:,} примеров (Окно: 512 токенов).")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Чтение окна 512 токенов из Memmap в виде int64
        raw_tokens = self.rwkv_mmap[idx].astype(np.int64)
        return {
            "idx": idx,
            "raw_tokens": torch.from_numpy(raw_tokens)
        }


class TBPTTCollateFn:
    """
    Collate-функция для Truncated BPTT:
      - Сэмплирует единый C_0 ~ Uniform(32, 128) на весь батч
      - Нарезает все последовательности в батче на согласованные чанки: [B, C0], [B, 128], [B, 128], [B, 128]
      - Формирует full_tokens [B, C0 + 384]
    """
    def __init__(self, randomize_c0: bool = True, dataset: Optional[NuminaMathTBPTTDataset] = None):
        self.randomize_c0 = randomize_c0
        self.dataset = dataset

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        c0 = random.randint(32, 128) if self.randomize_c0 else 128
        start_offset = 128 - c0
        total_len = c0 + 3 * 128

        chunk0_list, chunk1_list, chunk2_list, chunk3_list, full_list = [], [], [], [], []
        t_probs_list = []

        for item in batch:
            raw = item["raw_tokens"]
            sliced = raw[start_offset : start_offset + total_len]
            if len(sliced) < total_len:
                sliced = F.pad(sliced, (0, total_len - len(sliced)), value=0)

            chunk0_list.append(sliced[:c0])
            chunk1_list.append(sliced[c0 : c0 + 128])
            chunk2_list.append(sliced[c0 + 128 : c0 + 256])
            chunk3_list.append(sliced[c0 + 256 : c0 + 384])
            full_list.append(sliced)

            idx = item["idx"]
            if self.dataset and self.dataset.has_teacher_cache and idx < len(self.dataset.teacher_probs):
                t_probs_list.append(self.dataset.teacher_probs[idx][start_offset : start_offset + total_len])

        res = {
            "token_chunks": [
                torch.stack(chunk0_list),
                torch.stack(chunk1_list),
                torch.stack(chunk2_list),
                torch.stack(chunk3_list),
            ],
            "full_tokens": torch.stack(full_list)
        }
        if t_probs_list and len(t_probs_list) == len(batch):
            res["teacher_probs"] = torch.stack(t_probs_list)

        return res
