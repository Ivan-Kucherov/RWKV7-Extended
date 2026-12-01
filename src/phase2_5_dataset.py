# =============================================================================
# ДАТАСЕТ ФАЗЫ 2.5: ПОСЛЕДОВАТЕЛЬНЫЙ TBPTT ПО ДЛИННЫМ ЭПИЗОДАМ (2048-16384+)
# =============================================================================
# Читает статический детерминированный манифест phase2_5_manifest_seed42.parquet
# и предварительно токенизированный memmap phase2_5_tokens_seed42.bin (uint16).
# Обеспечивает:
#   - O(1) пропуск пройденных эпизодов (Fast-Forward Skip)
#   - Строгую детерминированность порядка эпизодов (seed=42)
#   - Прогрев длины (Curriculum): первые 20% шагов преимущественно 2048-4096
#   - Нарезку эпизода на последовательные окна 512 токенов (4 чанка по 128)
# =============================================================================
import os
from typing import Dict, Any, List, Optional, Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset


class Phase25SequentialDataset(IterableDataset):
    """
    Потоковый детерминированный датасет для обучения контуров памяти (Фаза 2.5).
    Выдаёт последовательные TBPTT-окна по 512 токенов (4 чанка x 128) с флагами границ эпизода.
    """
    def __init__(
        self,
        manifest_path: str = r"G:\datasets\phase2_5_manifest_seed42.parquet",
        tokens_bin_path: str = r"G:\datasets\phase2_5_tokens_seed42.bin",
        loss_mask_bin_path: Optional[str] = r"G:\datasets\phase2_5_loss_mask_seed42.bin",
        chunk_len: int = 128,
        chunks_per_window: int = 4,
        start_episode_idx: int = 0,
        curriculum_episodes: int = 0,
        curriculum_max_len: int = 4096,
        max_episodes: int = 0,
    ):
        super().__init__()
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Не найден статический манифест Фазы 2.5: {manifest_path}")
        if not os.path.exists(tokens_bin_path):
            raise FileNotFoundError(f"Не найден бинарный файл токенов Фазы 2.5: {tokens_bin_path}")

        self.manifest_path = manifest_path
        self.tokens_bin_path = tokens_bin_path
        self.chunk_len = chunk_len
        self.chunks_per_window = chunks_per_window
        self.window_len = chunk_len * chunks_per_window  # 512 токенов
        self.start_episode_idx = max(0, int(start_episode_idx))
        self.curriculum_episodes = max(0, int(curriculum_episodes))
        self.curriculum_max_len = int(curriculum_max_len)

        df = pd.read_parquet(manifest_path)
        if max_episodes > 0:
            df = df.iloc[:max_episodes].reset_index(drop=True)

        self.manifest = df
        self.total_episodes = len(df)

        total_tokens = os.path.getsize(tokens_bin_path) // 2  # uint16 = 2 байта
        self.tokens_mmap = np.memmap(tokens_bin_path, dtype=np.uint16, mode="r", shape=(total_tokens,))
        if loss_mask_bin_path and os.path.exists(loss_mask_bin_path):
            self.mask_mmap = np.memmap(loss_mask_bin_path, dtype=np.uint8, mode="r", shape=(total_tokens,))
        else:
            self.mask_mmap = None

        # Упорядочивание с учётом Curriculum (без нарушения детерминированности):
        # первые curriculum_episodes идут из бакетов <= curriculum_max_len, затем остальные в фиксированном порядке
        indices = np.arange(self.total_episodes, dtype=np.int64)
        if self.curriculum_episodes > 0:
            lengths = df["token_length"].to_numpy()
            short_mask = lengths <= self.curriculum_max_len
            short_idx = indices[short_mask]
            long_idx = indices[~short_mask]
            head = short_idx[: self.curriculum_episodes]
            tail_short = short_idx[self.curriculum_episodes :]
            # Вторую фазу (остаток short + long) объединяем в их исходном детерминированном порядке
            rem_mask = np.ones(self.total_episodes, dtype=bool)
            rem_mask[head] = False
            tail = indices[rem_mask]
            self.ordered_indices = np.concatenate([head, tail])
        else:
            self.ordered_indices = indices

    def get_episode_tokens_and_mask(self, manifest_row_idx: int):
        row = self.manifest.iloc[int(manifest_row_idx)]
        off = int(row["offset_tokens"])
        length = int(row["token_length"])
        toks = np.asarray(self.tokens_mmap[off : off + length], dtype=np.int64)
        if self.mask_mmap is not None:
            mask = np.asarray(self.mask_mmap[off : off + length], dtype=np.uint8)
        else:
            mask = np.ones(length, dtype=np.uint8)
        return toks, mask

    def _split_episode_into_windows(
        self, raw_tokens: np.ndarray, loss_mask: np.ndarray, ep_pos: int, source_id: str
    ) -> List[Dict[str, Any]]:
        """
        Разрезает эпизод (начинающийся с токена 0) на окна по 512 токенов (4x128)
        с применением по-токенной маски лосса (замаскированные позиции -> -100).
        """
        n = len(raw_tokens)
        # Маскируем целевые токены, где loss_mask == 0
        masked_targets = np.where(loss_mask > 0, raw_tokens, -100).astype(np.int64)

        num_windows = max(1, (n - 1 + self.window_len - 1) // self.window_len)
        needed_len = num_windows * self.window_len + 1
        if n < needed_len:
            pad_len = needed_len - n
            padded_in = np.pad(raw_tokens, (0, pad_len), mode="constant", constant_values=0)
            padded_tgt = np.pad(masked_targets, (0, pad_len), mode="constant", constant_values=-100)
        else:
            padded_in = raw_tokens
            padded_tgt = masked_targets

        windows = []
        for w in range(num_windows):
            s = w * self.window_len
            e = s + self.window_len
            win_in = torch.from_numpy(padded_in[s:e].copy())
            win_tgt = torch.from_numpy(padded_tgt[s + 1 : e + 1].copy())

            t_chunks = [win_in[i * self.chunk_len : (i + 1) * self.chunk_len] for i in range(self.chunks_per_window)]
            y_chunks = [win_tgt[i * self.chunk_len : (i + 1) * self.chunk_len] for i in range(self.chunks_per_window)]

            windows.append({
                "episode_pos": ep_pos,
                "source_id": source_id,
                "window_idx": w,
                "num_windows": num_windows,
                "is_episode_start": (w == 0),
                "is_episode_end": (w == num_windows - 1),
                "token_chunks": t_chunks,
                "target_chunks": y_chunks,
            })
        return windows

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        # O(1) пропуск пройденных эпизодов по статическому индексу
        for ep_pos in range(self.start_episode_idx, len(self.ordered_indices)):
            real_idx = int(self.ordered_indices[ep_pos])
            row = self.manifest.iloc[real_idx]
            raw, mask = self.get_episode_tokens_and_mask(real_idx)
            windows = self._split_episode_into_windows(raw, mask, ep_pos=ep_pos, source_id=str(row["source_id"]))
            for win in windows:
                yield win


def phase25_collate_single(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Коллатор для batch_size=1 (последовательный TBPTT с переносом состояния без рассинхронизации).
    """
    item = batch[0]
    return {
        "episode_pos": item["episode_pos"],
        "source_id": item["source_id"],
        "window_idx": item["window_idx"],
        "num_windows": item["num_windows"],
        "is_episode_start": item["is_episode_start"],
        "is_episode_end": item["is_episode_end"],
        "reset_mask": [bool(item["is_episode_start"])],
        "token_chunks": [c.unsqueeze(0) for c in item["token_chunks"]],
        "target_chunks": [c.unsqueeze(0) for c in item["target_chunks"]],
    }


class Phase25BatchStreamDataset(IterableDataset):
    """
    Многопоточный батчевый датасет (произвольный batch_size=B):
      - Ведёт B независимых потоков эпизодов из статического детерминированного манифеста.
      - На каждом шаге выдаёт батч из B 512-токенных окон и булеву маску reset_mask[b],
        указывающую, для каких слотов батча начался новый эпизод.
    """
    def __init__(self, base_dataset: Phase25SequentialDataset, batch_size: int = 4):
        super().__init__()
        self.base = base_dataset
        self.batch_size = max(1, int(batch_size))

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        B = self.batch_size
        ordered = self.base.ordered_indices
        total = len(ordered)
        cursor = self.base.start_episode_idx

        # B независимых очередей окон: для каждого слота b хранится список оставшихся окон текущего эпизода
        queues: List[List[Dict[str, Any]]] = [[] for _ in range(B)]

        def _refill_slot(b: int) -> bool:
            nonlocal cursor
            if cursor >= total:
                return False
            real_idx = int(ordered[cursor])
            row = self.base.manifest.iloc[real_idx]
            raw, mask = self.base.get_episode_tokens_and_mask(real_idx)
            queues[b] = self.base._split_episode_into_windows(
                raw, mask, ep_pos=cursor, source_id=str(row["source_id"])
            )
            cursor += 1
            return True

        for b in range(B):
            if not _refill_slot(b):
                return

        while True:
            items_b = []
            reset_mask = []
            max_ep_pos = 0
            for b in range(B):
                if not queues[b]:
                    if not _refill_slot(b):
                        return
                win = queues[b].pop(0)
                items_b.append(win)
                reset_mask.append(bool(win["is_episode_start"]))
                if win["episode_pos"] > max_ep_pos:
                    max_ep_pos = int(win["episode_pos"])

            t_chunks = [
                torch.stack([items_b[b]["token_chunks"][c] for b in range(B)], dim=0)
                for c in range(self.base.chunks_per_window)
            ]
            y_chunks = [
                torch.stack([items_b[b]["target_chunks"][c] for b in range(B)], dim=0)
                for c in range(self.base.chunks_per_window)
            ]
            yield {
                "episode_pos": max_ep_pos,
                "reset_mask": reset_mask,
                "token_chunks": t_chunks,
                "target_chunks": y_chunks,
            }
