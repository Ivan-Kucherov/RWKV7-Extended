# src\phase2_dataset.py
# phase2_dataset.py
# =============================================================================
# ДАТАСЕТ ФАЗЫ 2: NUMINAMATH-COT ДЛЯ TRUNCATED BPTT (4 ЧАНКА ПО 128 ТОКЕНОВ)
# =============================================================================
import os
import json
import random
from typing import Dict, Any, Optional, List, Iterator

import glob
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, IterableDataset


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
        # Строго кратно 16 (32..128), чтобы первый чанк всегда выполнялся в быстром CUDA-ядре Ampere
        c0 = random.choice([32, 48, 64, 80, 96, 112, 128]) if self.randomize_c0 else 128
        start_offset = 128 - c0
        total_len = c0 + 3 * 128

        chunk0_list, chunk1_list, chunk2_list, chunk3_list, full_list = [], [], [], [], []
        t_chunk0_list, t_chunk1_list, t_chunk2_list, t_chunk3_list = [], [], [], []
        t_probs_list = []

        for item in batch:
            raw = item["raw_tokens"]
            sliced = raw[start_offset : start_offset + total_len]
            if len(sliced) < total_len:
                sliced = F.pad(sliced, (0, total_len - len(sliced)), value=0)

            # Каузальный сдвиг таргетов на +1 токен (предсказание t+1 по токену t)
            target_sliced = raw[start_offset + 1 : start_offset + total_len + 1]
            if len(target_sliced) < total_len:
                target_sliced = F.pad(target_sliced, (0, total_len - len(target_sliced)), value=-100)

            chunk0_list.append(sliced[:c0])
            chunk1_list.append(sliced[c0 : c0 + 128])
            chunk2_list.append(sliced[c0 + 128 : c0 + 256])
            chunk3_list.append(sliced[c0 + 256 : c0 + 384])
            full_list.append(sliced)

            t_chunk0_list.append(target_sliced[:c0])
            t_chunk1_list.append(target_sliced[c0 : c0 + 128])
            t_chunk2_list.append(target_sliced[c0 + 128 : c0 + 256])
            t_chunk3_list.append(target_sliced[c0 + 256 : c0 + 384])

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
            "target_chunks": [
                torch.stack(t_chunk0_list),
                torch.stack(t_chunk1_list),
                torch.stack(t_chunk2_list),
                torch.stack(t_chunk3_list),
            ],
            "full_tokens": torch.stack(full_list)
        }
        if t_probs_list and len(t_probs_list) == len(batch):
            res["teacher_probs"] = torch.stack(t_probs_list)

        return res


class NuminaMathContinuousStreamDataset(IterableDataset):
    """
    Непрерывный потоковый датасет поверх полных parquet-файлов NuminaMath-CoT.
    Разбивает каждое решение на окна по 512 токенов (4 чанка по 128) и ведёт
    B независимых потоков, выставляя reset_mask[b]=True только на начале нового примера.
    """

    def __init__(
        self,
        data_dir: str = r"G:\datasets\NuminaMath-CoT\data",
        tokenizer=None,
        batch_size: int = 4,
        window_len: int = 512,
        chunk_size: int = 128,
        seed: int = 42,
        skip_episodes: int = 0,
        copy_aug_prob: float = 0.0,
        babilong_override_manifest: Optional[str] = None,
        babilong_override_tokens: Optional[str] = None,
        babilong_override_mask: Optional[str] = None,
        train_arith: bool = False,
        arith_aug_prob: float = 0.65,
        no_think_prob: float = 0.5,
        drill_data_dir: Optional[str] = None,
        drill_ratio: float = 0.0,
    ):
        super().__init__()
        self.files = sorted(glob.glob(os.path.join(data_dir, "train-*.parquet")))
        if not self.files:
            raise FileNotFoundError(f"Не найдены train-*.parquet в {data_dir}")
        self.drill_ratio = max(0.0, min(1.0, float(drill_ratio)))
        self.drill_files = (
            sorted(glob.glob(os.path.join(drill_data_dir, "train-*.parquet")))
            if (drill_data_dir and os.path.isdir(drill_data_dir) and self.drill_ratio > 0.0)
            else []
        )
        if self.drill_files:
            print(f"[NuminaStream] По-эпизодный микс: {len(self.files)} осн. файлов + {len(self.drill_files)} Math Drill (ratio={self.drill_ratio:.2f})")
        self.tokenizer = tokenizer
        self.batch_size = max(1, int(batch_size))
        self.window_len = int(window_len)
        self.chunk_size = int(chunk_size)
        self.num_chunks = self.window_len // self.chunk_size
        self.seed = int(seed)
        self.skip_episodes = max(0, int(skip_episodes))
        self.copy_aug_prob = max(0.0, min(1.0, float(copy_aug_prob)))
        self.train_arith = bool(train_arith)
        self.arith_aug_prob = max(0.0, min(1.0, float(arith_aug_prob)))
        self.no_think_prob = 0.0 if self.train_arith else max(0.0, min(1.0, float(no_think_prob)))
        self.arith_processor = None
        if self.train_arith and self.tokenizer is not None:
            from src.arith_module import UnifiedArithmeticDatasetProcessor
            self.arith_processor = UnifiedArithmeticDatasetProcessor(
                self.tokenizer, inject_synthetic=True, numeric_prob=0.65
            )

    @staticmethod
    def _extract_last_boxed(text: str) -> Optional[str]:
        pos = text.rfind(r"\boxed{")
        if pos == -1:
            return None
        i = pos + len(r"\boxed{")
        depth = 1
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        return text[pos:i] if depth == 0 else None

    def _iter_drill_pairs(self, seed_val: int):
        rng_d = random.Random(seed_val)
        while True:
            fl = list(self.drill_files)
            rng_d.shuffle(fl)
            for fp in fl:
                df_d = pd.read_parquet(fp, columns=["problem", "solution"])
                idxs_d = list(range(len(df_d)))
                rng_d.shuffle(idxs_d)
                for r_i in idxs_d:
                    r_d = df_d.iloc[r_i]
                    yield str(r_d["problem"]).strip(), str(r_d["solution"]).strip()

    def _iter_episodes(self) -> Iterator[Dict[str, Any]]:
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = random.Random(self.seed + wid)
        drill_gen = self._iter_drill_pairs(self.seed + 5555 + wid) if (self.drill_files and self.drill_ratio > 0.0) else None
        eos_id = getattr(self.tokenizer, "eos_token_id", None) or 0
        seen = 0
        while True:
            file_list = list(self.files)
            rng.shuffle(file_list)
            for fp in file_list:
                df = pd.read_parquet(fp, columns=["problem", "solution"])
                idxs = list(range(len(df)))
                rng.shuffle(idxs)
                for row_i in idxs:
                    if seen < self.skip_episodes:
                        seen += 1
                        continue
                    seen += 1
                    if drill_gen is not None and rng.random() < self.drill_ratio:
                        prob_str, sol_str = next(drill_gen)
                    else:
                        row = df.iloc[row_i]
                        prob_str = str(row["problem"]).strip()
                        sol_str = str(row["solution"]).strip()
                    boxed = self._extract_last_boxed(sol_str)
                    ep_events: List[Dict[str, Any]] = []

                    if boxed is not None and self.no_think_prob > 0.0 and rng.random() < self.no_think_prob:
                        # Короткий режим: <think></think> -> Answer: $\boxed{...}$<eos>
                        prompt_str = f"User: {prob_str}\n\nAssistant: <think></think>\n"
                        ans_str = f"Answer: ${boxed}$"
                        p_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
                        s_ids = self.tokenizer.encode(ans_str, add_special_tokens=False) + [eos_id]
                        full = p_ids + s_ids
                        if len(full) < 8:
                            continue
                        x_full = full[:-1]
                        y_full = ([-100] * max(0, len(p_ids) - 1)) + s_ids
                    elif boxed is not None:
                        # Полный CoT: в 50% добавляем System-префикс (совпадение с форматом eval и GRPO)
                        if rng.random() < 0.5:
                            sys_p = (
                                "You are a mathematical reasoning assistant. Solve the problem step by step inside <think>...</think>. "
                                "After </think>, write only the concise final answer inside \\boxed{answer}."
                            )
                            prompt_str = f"System: {sys_p}\n\nUser: {prob_str}\n\nAssistant: <think>\n"
                        else:
                            prompt_str = f"User: {prob_str}\n\nAssistant: <think>\n"
                        p_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
                        if self.arith_processor is not None:
                            self.arith_processor.inject_synthetic = (rng.random() < self.arith_aug_prob)
                            aug = self.arith_processor.process_sample(sol_str, max_seq_len=3072, initial_offset=len(p_ids))
                            lead_pad = int(aug.get("lead_pad", 0))
                            if lead_pad > 0:
                                p_ids = ([0] * lead_pad) + p_ids
                            tail_ids = self.tokenizer.encode(f"\n</think>\nAnswer: ${boxed}$", add_special_tokens=False) + [eos_id]
                            s_ids = aug["token_ids"] + tail_ids
                            p_off = len(p_ids)
                            ep_events = [{**ev, "pos": ev["pos"] + p_off} for ev in aug["events"]]
                        else:
                            full_sol = f"{sol_str}\n</think>\nAnswer: ${boxed}$"
                            s_ids = self.tokenizer.encode(full_sol, add_special_tokens=False) + [eos_id]
                        full = p_ids + s_ids
                        if len(full) < 8:
                            continue
                        x_full = full[:-1]
                        y_full = ([-100] * max(0, len(p_ids) - 1)) + s_ids
                    else:
                        # 2.5% доказательств без \boxed{...}: требуем \n</think>, <eos> маскируем
                        prompt_str = f"User: {prob_str}\n\nAssistant: <think>\n"
                        p_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
                        if self.arith_processor is not None:
                            self.arith_processor.inject_synthetic = (rng.random() < self.arith_aug_prob)
                            aug = self.arith_processor.process_sample(sol_str, max_seq_len=3072, initial_offset=len(p_ids))
                            lead_pad = int(aug.get("lead_pad", 0))
                            if lead_pad > 0:
                                p_ids = ([0] * lead_pad) + p_ids
                            tail_ids = self.tokenizer.encode("\n</think>", add_special_tokens=False)
                            s_ids = aug["token_ids"] + tail_ids
                            p_off = len(p_ids)
                            ep_events = [{**ev, "pos": ev["pos"] + p_off} for ev in aug["events"]]
                        else:
                            s_ids = self.tokenizer.encode(f"{sol_str}\n</think>", add_special_tokens=False)
                        full = p_ids + s_ids + [eos_id]
                        if len(full) < 8:
                            continue
                        x_full = full[:-1]
                        y_full = ([-100] * max(0, len(p_ids) - 1)) + s_ids + [-100]

                    y_full = y_full[: len(x_full)]
                    if ep_events:
                        ep_events = [ev for ev in ep_events if 0 <= ev["pos"] < len(x_full)]
                    yield {"x": x_full, "y": y_full, "events": ep_events}

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        ep_iter = self._iter_episodes()
        B = self.batch_size
        streams: List[Optional[Dict[str, Any]]] = [None] * B
        offsets = [0] * B
        is_starts = [True] * B

        while True:
            tok_win = torch.zeros((B, self.window_len), dtype=torch.long)
            tgt_win = torch.full((B, self.window_len), -100, dtype=torch.long)
            reset_mask = [False] * B

            for b in range(B):
                if streams[b] is None or offsets[b] >= len(streams[b]["x"]):
                    streams[b] = next(ep_iter)
                    offsets[b] = 0
                    is_starts[b] = True

                ep = streams[b]
                off = offsets[b]
                reset_mask[b] = bool(is_starts[b])
                is_starts[b] = False

                x_slice = ep["x"][off : off + self.window_len]
                y_slice = ep["y"][off : off + self.window_len]
                n_cur = len(x_slice)
                if n_cur > 0:
                    tok_win[b, :n_cur] = torch.tensor(x_slice, dtype=torch.long)
                    tgt_win[b, :n_cur] = torch.tensor(y_slice, dtype=torch.long)
                offsets[b] = off + self.window_len

            out_batch = {
                "token_chunks": [
                    tok_win[:, c * self.chunk_size : (c + 1) * self.chunk_size]
                    for c in range(self.num_chunks)
                ],
                "target_chunks": [
                    tgt_win[:, c * self.chunk_size : (c + 1) * self.chunk_size]
                    for c in range(self.num_chunks)
                ],
                "reset_mask": reset_mask,
                "domains": ["math"] * B,
                "is_memory_mask": torch.zeros(B, dtype=torch.float32),
            }
            if self.train_arith:
                from src.arith_module import build_chunk_eq_events
                win_events_per_b: List[List[Dict[str, Any]]] = []
                for b in range(B):
                    ep_off = offsets[b] - self.window_len
                    evs = streams[b].get("events", [])
                    win_events_per_b.append([
                        {**ev, "pos": ev["pos"] - ep_off}
                        for ev in evs
                        if ep_off <= ev["pos"] < ep_off + self.window_len
                    ])
                out_batch["chunk_trigger_events"] = [
                    build_chunk_eq_events(
                        win_events_per_b,
                        c * self.chunk_size,
                        self.chunk_size,
                        device=torch.device("cpu"),
                    )
                    for c in range(self.num_chunks)
                ]
            yield out_batch


class Phase25ContinuousStreamDataset(IterableDataset):
    """
    Непрерывный потоковый датасет поверх предтокенизированного корпуса памяти
    (babilong, toucan, openmath из phase2_5_manifest_seed42.parquet + .bin).
    Ведёт B независимых потоков, выставляя reset_mask[b]=True только на начале нового эпизода.
    """

    def __init__(
        self,
        manifest_path: str = r"G:\datasets\phase2_5_manifest_seed42.parquet",
        tokens_bin_path: str = r"G:\datasets\phase2_5_tokens_seed42.bin",
        loss_mask_bin_path: Optional[str] = r"G:\datasets\phase2_5_loss_mask_seed42.bin",
        sources: Optional[List[str]] = None,
        batch_size: int = 4,
        window_len: int = 512,
        chunk_size: int = 128,
        seed: int = 42,
        skip_episodes: int = 0,
        copy_aug_prob: float = 0.0,
        babilong_override_manifest: Optional[str] = None,
        babilong_override_tokens: Optional[str] = None,
        babilong_override_mask: Optional[str] = None,
        tokenizer=None,
        train_arith: bool = False,
        arith_aug_prob: float = 0.65,
        max_episode_tokens: int = 4096,
    ):
        super().__init__()
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Не найден манифест памяти: {manifest_path}")
        if not os.path.exists(tokens_bin_path):
            raise FileNotFoundError(f"Не найден файл токенов памяти: {tokens_bin_path}")

        df = pd.read_parquet(manifest_path)
        if sources:
            allowed = {s.strip() for s in sources if s.strip()}
            df = df[df["source_id"].isin(allowed)].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"После фильтра sources={sources} в {manifest_path} не осталось эпизодов")

        if max_episode_tokens > 0 and (not babilong_override_manifest) and "token_length" in df.columns:
            short_df = df[df["token_length"] <= int(max_episode_tokens)].reset_index(drop=True)
            if len(short_df) > 0:
                print(f"[Phase25Stream] Фильтр 0..{max_episode_tokens} токенов: оставлено {len(short_df)}/{len(df)} эпизодов")
                df = short_df
            else:
                min_l = int(df["token_length"].min())
                print(
                    f"[Phase25Stream Предупреждение] В манифесте нет эпизодов <= {max_episode_tokens} токенов "
                    f"(мин. длина: {min_l}). Укажите --babilong_override_manifest с 0-4k набором!"
                )

        self.manifest = df
        self.total_episodes = len(df)
        total_tokens = os.path.getsize(tokens_bin_path) // 2
        self.tokens_mmap = np.memmap(tokens_bin_path, dtype=np.uint16, mode="r", shape=(total_tokens,))
        if loss_mask_bin_path and os.path.exists(loss_mask_bin_path):
            self.mask_mmap = np.memmap(loss_mask_bin_path, dtype=np.uint8, mode="r", shape=(total_tokens,))
        else:
            self.mask_mmap = None

        self.batch_size = max(1, int(batch_size))
        self.window_len = int(window_len)
        self.chunk_size = int(chunk_size)
        self.num_chunks = self.window_len // self.chunk_size
        self.seed = int(seed)
        self.skip_episodes = max(0, int(skip_episodes))
        self.copy_aug_prob = max(0.0, min(1.0, float(copy_aug_prob)))

        # Отдельный буфер babilong_0_4k для замены 32k babilong без сбивания шафла toucan/openmath
        self.bb_manifest = None
        self.bb_tokens_mmap = None
        self.bb_mask_mmap = None
        if babilong_override_manifest and babilong_override_tokens and os.path.exists(babilong_override_manifest):
            self.bb_manifest = pd.read_parquet(babilong_override_manifest)
            bb_tot = os.path.getsize(babilong_override_tokens) // 2
            self.bb_tokens_mmap = np.memmap(babilong_override_tokens, dtype=np.uint16, mode="r", shape=(bb_tot,))
            if babilong_override_mask and os.path.exists(babilong_override_mask):
                self.bb_mask_mmap = np.memmap(babilong_override_mask, dtype=np.uint8, mode="r", shape=(bb_tot,))

        self.tokenizer = tokenizer
        self.train_arith = bool(train_arith)
        self.arith_aug_prob = max(0.0, min(1.0, float(arith_aug_prob)))
        self._trig_tok_ids: Optional[np.ndarray] = None
        self._arith_augmenter = None
        if self.train_arith and self.tokenizer is not None:
            from src.arith_module import ArithmeticDatasetAugmenter
            self._arith_augmenter = ArithmeticDatasetAugmenter(self.tokenizer, numeric_prob=0.65)
            v_size = getattr(self.tokenizer, "vocab_size", 65536)
            trig_ids = []
            for tid in range(min(65536, int(v_size))):
                try:
                    s = self.tokenizer.decode([tid], skip_special_tokens=False)
                except Exception:
                    continue
                if ")" in s or any(ch.isdigit() for ch in s):
                    trig_ids.append(tid)
            self._trig_tok_ids = np.array(trig_ids, dtype=np.int64)

    def _iter_babilong_override(self):
        rng_bb = random.Random(self.seed + 101)
        n_bb = len(self.bb_manifest)
        while True:
            bb_idxs = list(range(n_bb))
            rng_bb.shuffle(bb_idxs)
            for bi in bb_idxs:
                row = self.bb_manifest.iloc[bi]
                off = int(row["offset_tokens"])
                length = int(row["token_length"])
                if length < 8:
                    continue
                raw_t = np.asarray(self.bb_tokens_mmap[off : off + length], dtype=np.int64)
                raw_m = (
                    np.asarray(self.bb_mask_mmap[off : off + length], dtype=np.uint8)
                    if self.bb_mask_mmap is not None
                    else np.ones(length, dtype=np.uint8)
                )
                yield raw_t, raw_m

    def _iter_episodes(self) -> Iterator[Dict[str, Any]]:
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (wi.id if wi is not None else 0))
        bb_iter = self._iter_babilong_override() if self.bb_manifest is not None else None
        seen = 0
        while True:
            idxs = list(range(self.total_episodes))
            rng.shuffle(idxs)
            for row_i in idxs:
                if seen < self.skip_episodes:
                    seen += 1
                    continue
                seen += 1
                row = self.manifest.iloc[row_i]
                if bb_iter is not None and str(row.get("source_id", "")) == "babilong":
                    raw_tokens, mask = next(bb_iter)
                else:
                    off = int(row["offset_tokens"])
                    length = int(row["token_length"])
                    if length < 8:
                        continue
                    raw_tokens = np.asarray(self.tokens_mmap[off : off + length], dtype=np.int64)
                    if self.mask_mmap is not None:
                        mask = np.asarray(self.mask_mmap[off : off + length], dtype=np.uint8)
                    else:
                        mask = np.ones(length, dtype=np.uint8)

                x_full = raw_tokens[:-1]
                y_raw = raw_tokens[1:]
                m_raw = mask[1:]
                y_full = np.where(m_raw > 0, y_raw, -100).astype(np.int64)

                # Умеренная аугментация Copy-Paste / Long-Range Recall для ROSA и Engram
                if self.copy_aug_prob > 0.0 and len(raw_tokens) >= 512 and rng.random() < self.copy_aug_prob:
                    src_max = max(32, len(raw_tokens) // 2)
                    frag_len = rng.randint(16, 40)
                    if src_max > frag_len + 4:
                        src_pos = rng.randint(0, src_max - frag_len)
                        frag = raw_tokens[src_pos : src_pos + frag_len]
                        trig_len = 4
                        x_full = np.concatenate([x_full, frag[:-1]])
                        y_aug = np.concatenate([
                            np.full(trig_len - 1, -100, dtype=np.int64),
                            frag[trig_len:].astype(np.int64),
                        ])
                        y_full = np.concatenate([y_full, y_aug])

                ep_events: List[Dict[str, Any]] = []
                if self.train_arith and self.tokenizer is not None:
                    from src.arith_module import NaturalArithmeticParser
                    if self._trig_tok_ids is not None and len(self._trig_tok_ids) > 0:
                        cand_pos = np.flatnonzero(np.isin(x_full, self._trig_tok_ids))
                        for p in cand_pos[:64]:
                            p_i = int(p)
                            win_start = max(0, p_i - 16)
                            win_txt = self.tokenizer.decode(x_full[win_start : p_i + 1].tolist(), skip_special_tokens=False)
                            spans = NaturalArithmeticParser.find_spans(win_txt)
                            if spans and spans[-1]["trigger_end"] >= len(win_txt) - 1:
                                sp = spans[-1]
                                ep_events.append({
                                    "pos": p_i,
                                    "gate": sp["gate"],
                                    "op": sp["op"],
                                    "a": sp["a"],
                                    "b": sp["b"],
                                })
                    if ep_events:
                        lead_pad = (16 - ((ep_events[0]["pos"] + 1) % 16)) % 16
                        if lead_pad > 0:
                            x_full = np.concatenate([np.zeros(lead_pad, dtype=np.int64), x_full])
                            y_full = np.concatenate([np.full(lead_pad, -100, dtype=np.int64), y_full])
                            for ev in ep_events:
                                ev["pos"] += lead_pad

                    if self._arith_augmenter is not None and rng.random() < self.arith_aug_prob:
                        for _ in range(rng.randint(1, 2)):
                            frag = self._arith_augmenter.sample_fragment()
                            pref_ids = self._arith_augmenter._encode(frag["prefix_with_trigger"])
                            tail_ids = self._arith_augmenter._encode(frag["tail"]) if frag["tail"] else []
                            add_ids = np.array(pref_ids + tail_ids, dtype=np.int64)
                            if pref_ids and len(add_ids) >= 2:
                                need_pad = (16 - ((len(x_full) + len(pref_ids)) % 16)) % 16
                                if need_pad > 0:
                                    x_full = np.concatenate([x_full, np.zeros(need_pad, dtype=np.int64)])
                                    y_full = np.concatenate([y_full, np.full(need_pad, -100, dtype=np.int64)])
                                base_pos = len(x_full)
                                # Корректный каузальный сдвиг +1
                                x_full = np.concatenate([x_full, add_ids[:-1]])
                                y_full = np.concatenate([y_full, add_ids[1:]])
                                trig_pos = base_pos + len(pref_ids) - 1
                                if trig_pos < len(x_full):
                                    ep_events.append({
                                        "pos": trig_pos,
                                        "gate": frag["gate"],
                                        "op": frag["op"],
                                        "a": frag["a"],
                                        "b": frag["b"],
                                    })

                src_id = str(row.get("source_id", "memory"))
                yield {"x": x_full, "y": y_full, "events": ep_events, "source_id": src_id}

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        ep_iter = self._iter_episodes()
        B = self.batch_size
        streams: List[Optional[Dict[str, Any]]] = [None] * B
        offsets = [0] * B
        is_starts = [True] * B

        while True:
            tok_win = torch.zeros((B, self.window_len), dtype=torch.long)
            tgt_win = torch.full((B, self.window_len), -100, dtype=torch.long)
            reset_mask = [False] * B

            for b in range(B):
                if streams[b] is None or offsets[b] >= len(streams[b]["x"]):
                    streams[b] = next(ep_iter)
                    offsets[b] = 0
                    is_starts[b] = True

                ep = streams[b]
                off = offsets[b]
                reset_mask[b] = bool(is_starts[b])
                is_starts[b] = False

                x_slice = ep["x"][off : off + self.window_len]
                y_slice = ep["y"][off : off + self.window_len]
                n_cur = len(x_slice)
                if n_cur > 0:
                    tok_win[b, :n_cur] = torch.from_numpy(x_slice.copy())
                    tgt_win[b, :n_cur] = torch.from_numpy(y_slice.copy())
                offsets[b] = off + self.window_len

            out_batch = {
                "token_chunks": [
                    tok_win[:, c * self.chunk_size : (c + 1) * self.chunk_size]
                    for c in range(self.num_chunks)
                ],
                "target_chunks": [
                    tgt_win[:, c * self.chunk_size : (c + 1) * self.chunk_size]
                    for c in range(self.num_chunks)
                ],
                "reset_mask": reset_mask,
                "domains": [str(streams[b].get("source_id", "memory")) for b in range(B)],
                "is_memory_mask": torch.ones(B, dtype=torch.float32),
            }
            if self.train_arith:
                from src.arith_module import build_chunk_eq_events
                win_events_per_b: List[List[Dict[str, Any]]] = []
                for b in range(B):
                    ep_off = offsets[b] - self.window_len
                    evs = streams[b].get("events", [])
                    win_events_per_b.append([
                        {**ev, "pos": ev["pos"] - ep_off}
                        for ev in evs
                        if ep_off <= ev["pos"] < ep_off + self.window_len
                    ])
                out_batch["chunk_trigger_events"] = [
                    build_chunk_eq_events(
                        win_events_per_b,
                        c * self.chunk_size,
                        self.chunk_size,
                        device=torch.device("cpu"),
                    )
                    for c in range(self.num_chunks)
                ]
            yield out_batch


class MixedContinuousStreamDataset(IterableDataset):
    """
    Непрерывный мультидоменный поток для режима joint:
      - Ведёт B независимых непрерывных слотов.
      - Каждый слот ДОЧИТЫВАЕТ текущий эпизод (0-4k babilong или полный CoT NuminaMath)
        до конца без прерывания состояния S_l / ROSA / Engram.
      - Только при завершении эпизода (reset_mask[b]=True) слот выбирает следующий эпизод
        из memory-потока с вероятностью memory_ratio или из math-потока с вероятностью 1 - memory_ratio.
    """

    def __init__(
        self,
        math_stream: NuminaMathContinuousStreamDataset,
        mem_stream: Phase25ContinuousStreamDataset,
        batch_size: int = 2,
        memory_ratio: float = 0.35,
        window_len: int = 512,
        chunk_size: int = 128,
        seed: int = 42,
        code_stream: Optional[Phase25ContinuousStreamDataset] = None,
        code_ratio: float = 0.0,
    ):
        super().__init__()
        self.math_stream = math_stream
        self.mem_stream = mem_stream
        self.code_stream = code_stream
        self.batch_size = max(1, int(batch_size))
        self.memory_ratio = float(min(max(memory_ratio, 0.0), 1.0))
        self.code_ratio = float(min(max(code_ratio, 0.0), max(0.0, 1.0 - self.memory_ratio))) if code_stream is not None else 0.0
        self.window_len = int(window_len)
        self.chunk_size = int(chunk_size)
        self.num_chunks = self.window_len // self.chunk_size
        self.seed = int(seed)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        wi = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + 777 + (wi.id if wi is not None else 0))
        math_iter = self.math_stream._iter_episodes()
        mem_iter = self.mem_stream._iter_episodes()
        code_iter = self.code_stream._iter_episodes() if self.code_stream is not None else None

        B = self.batch_size
        streams: List[Optional[Dict[str, Any]]] = [None] * B
        slot_domains: List[str] = ["math"] * B
        offsets = [0] * B
        is_starts = [True] * B

        while True:
            tok_win = torch.zeros((B, self.window_len), dtype=torch.long)
            tgt_win = torch.full((B, self.window_len), -100, dtype=torch.long)
            reset_mask = [False] * B

            for b in range(B):
                if streams[b] is None or offsets[b] >= len(streams[b]["x"]):
                    r_pick = rng.random()
                    if r_pick < self.memory_ratio:
                        streams[b] = next(mem_iter)
                        slot_domains[b] = str(streams[b].get("source_id", "memory"))
                    elif code_iter is not None and r_pick < (self.memory_ratio + self.code_ratio):
                        streams[b] = next(code_iter)
                        slot_domains[b] = str(streams[b].get("source_id", "code"))
                    else:
                        streams[b] = next(math_iter)
                        slot_domains[b] = "math"
                    offsets[b] = 0
                    is_starts[b] = True

                ep = streams[b]
                off = offsets[b]
                reset_mask[b] = bool(is_starts[b])
                is_starts[b] = False

                x_slice = ep["x"][off : off + self.window_len]
                y_slice = ep["y"][off : off + self.window_len]
                n_cur = len(x_slice)
                if n_cur > 0:
                    x_t = torch.from_numpy(x_slice.copy()) if isinstance(x_slice, np.ndarray) else torch.tensor(x_slice, dtype=torch.long)
                    y_t = torch.from_numpy(y_slice.copy()) if isinstance(y_slice, np.ndarray) else torch.tensor(y_slice, dtype=torch.long)
                    tok_win[b, :n_cur] = x_t
                    tgt_win[b, :n_cur] = y_t
                offsets[b] = off + self.window_len

            yield {
                "token_chunks": [
                    tok_win[:, c * self.chunk_size : (c + 1) * self.chunk_size]
                    for c in range(self.num_chunks)
                ],
                "target_chunks": [
                    tgt_win[:, c * self.chunk_size : (c + 1) * self.chunk_size]
                    for c in range(self.num_chunks)
                ],
                "reset_mask": reset_mask,
                "domains": list(slot_domains),
                "is_memory_mask": torch.tensor([0.0 if d == "math" else 1.0 for d in slot_domains], dtype=torch.float32),
            }
