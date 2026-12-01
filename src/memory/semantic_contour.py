# =============================================================================
# СЕМАНТИЧЕСКИЙ КОНТУР (СЛОИ 3-23): VRAM FIFO + M+ АРХИВ + MEMDEFRAG
# =============================================================================
# Поддерживает произвольный batch_size=B с полной изоляцией слотов b = 0..B-1
# и сохранением 100% обратной совместимости со старыми чекпоинтами и B=1.
# =============================================================================
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_SEMANTIC_LAYERS = (9, 11, 13, 15, 17, 19, 20, 21, 22)


class VRAMFifoBuffer(nn.Module):
    """
    Оперативный дифференцируемый FIFO / RLA буфер в VRAM.
    Хранит сжатые состояния последних 4 чанков (~512 токенов) по 4 слота
    размерности 512 (BF16) на 9 целевых слоях = 144.00 КиБ VRAM на 1 слот батча.
    """
    def __init__(
        self,
        target_layers: Tuple[int, ...] = DEFAULT_SEMANTIC_LAYERS,
        max_chunks: int = 4,
        slots_per_layer: int = 4,
        slot_dim: int = 512,
        n_probes: int = 8,
        in_dim: int = 2048,
    ):
        super().__init__()
        self.target_layers = target_layers
        self.num_layers = len(target_layers)
        self.max_chunks = max_chunks
        self.slots_per_layer = slots_per_layer
        self.slot_dim = slot_dim

        # Энкодер сжатия R_l [B, 9, 8, 2048] -> [B, 9, 4, 512]
        self.compress_proj = nn.Linear(in_dim, slot_dim, bias=False)
        self.slot_mixer = nn.Linear(n_probes, slots_per_layer, bias=False)

        # Базовый кольцевой буфер для b=0: [4, 9, 4, 512] BF16 = 144 КиБ
        self.register_buffer(
            "fifo_vram",
            torch.zeros((max_chunks, self.num_layers, slots_per_layer, slot_dim), dtype=torch.bfloat16),
            persistent=False,
        )
        self._fifo_batch: Optional[torch.Tensor] = None  # [B, 4, 9, 4, 512] при B > 1
        self._fifo_counts: List[int] = [0]

    @property
    def fifo_count(self) -> int:
        return self._fifo_counts[0] if self._fifo_counts else 0

    @fifo_count.setter
    def fifo_count(self, val: int):
        if not self._fifo_counts:
            self._fifo_counts = [int(val)]
        else:
            self._fifo_counts[0] = int(val)

    def _ensure_batch(self, batch_size: int):
        while len(self._fifo_counts) < batch_size:
            self._fifo_counts.append(0)
        if batch_size > 1:
            if (
                self._fifo_batch is None
                or self._fifo_batch.shape[0] < batch_size
                or self._fifo_batch.device != self.fifo_vram.device
            ):
                new_buf = torch.zeros(
                    (batch_size, self.max_chunks, self.num_layers, self.slots_per_layer, self.slot_dim),
                    dtype=self.fifo_vram.dtype,
                    device=self.fifo_vram.device,
                )
                new_buf[0].copy_(self.fifo_vram)
                self._fifo_batch = new_buf

    def _get_slot_buf(self, b: int) -> torch.Tensor:
        if b == 0 and self._fifo_batch is None:
            return self.fifo_vram
        return self._fifo_batch[b]

    def reset_session(self):
        self.fifo_vram.zero_()
        if self._fifo_batch is not None:
            self._fifo_batch.zero_()
        self._fifo_counts = [0 for _ in self._fifo_counts] or [0]
        self._live_slices = [[] for _ in getattr(self, "_live_slices", [[]])]

    def detach_session(self):
        """Отсоединяет граф градиентов между TBPTT-окнами, сохраняя значения в VRAM FIFO."""
        if hasattr(self, "_live_slices"):
            self._live_slices = [[t.detach() for t in row] for row in self._live_slices]

    def reset_slots(self, reset_mask: List[bool]):
        self._ensure_batch(len(reset_mask))
        if not hasattr(self, "_live_slices"):
            self._live_slices = [[]]
        while len(self._live_slices) < len(reset_mask):
            self._live_slices.append([])
        for b, do_reset in enumerate(reset_mask):
            if do_reset:
                self._get_slot_buf(b).zero_()
                if b == 0 and self._fifo_batch is not None:
                    self.fifo_vram.zero_()
                self._fifo_counts[b] = 0
                self._live_slices[b].clear()

    def slice_batch(self, keep_indices: List[int]):
        if not keep_indices:
            return
        self._ensure_batch(max(keep_indices) + 1)
        self._fifo_counts = [self._fifo_counts[i] for i in keep_indices]
        if hasattr(self, "_live_slices") and self._live_slices:
            while len(self._live_slices) < max(keep_indices) + 1:
                self._live_slices.append([])
            self._live_slices = [self._live_slices[i] for i in keep_indices]
        if self._fifo_batch is not None:
            sel = self._fifo_batch[keep_indices].clone()
            self.fifo_vram.copy_(sel[0])
            self._fifo_batch = sel if len(keep_indices) > 1 else None

    def encode_slice(self, r_all_layers: torch.Tensor) -> torch.Tensor:
        """Сжимает срез 9 целевых слоёв из R_l [B, 24, 8, 2048] -> [B, 9, 4, 512]."""
        idx = torch.tensor(self.target_layers, device=r_all_layers.device, dtype=torch.long)
        r_sub = r_all_layers.index_select(1, idx)  # [B, 9, 8, 2048]
        proj = self.compress_proj(r_sub)           # [B, 9, 8, 512]
        mixed = self.slot_mixer(proj.transpose(-1, -2)).transpose(-1, -2)
        return mixed

    def push_chunk(self, encoded_slice: torch.Tensor) -> List[Optional[torch.Tensor]]:
        """
        Добавляет срез [B, 9, 4, 512] в изолированные VRAM-буферы слотов b=0..B-1.
        Возвращает список длины B вытесняемых самых старых срезов [9, 4, 512] для сброса в M+.
        """
        B = encoded_slice.shape[0]
        self._ensure_batch(B)
        if not hasattr(self, "_live_slices"):
            self._live_slices = [[]]
        while len(self._live_slices) < B:
            self._live_slices.append([])
        evicted_list: List[Optional[torch.Tensor]] = []
        for b in range(B):
            buf = self._get_slot_buf(b)
            cnt = self._fifo_counts[b]
            evicted = None
            if cnt >= self.max_chunks:
                evicted = buf[0].detach().clone()
                with torch.no_grad():
                    buf[:-1].copy_(buf[1:].clone())
                pos = self.max_chunks - 1
                if self._live_slices[b]:
                    self._live_slices[b].pop(0)
            else:
                pos = cnt
                self._fifo_counts[b] = cnt + 1
            with torch.no_grad():
                buf[pos].copy_(encoded_slice[b].detach().to(buf.dtype))
                if b == 0 and self._fifo_batch is not None:
                    self.fifo_vram.copy_(buf)
            if self.training and encoded_slice.requires_grad:
                self._live_slices[b].append(encoded_slice[b])
            else:
                self._live_slices[b].append(encoded_slice[b].detach())
            evicted_list.append(evicted)
        return evicted_list


@dataclass
class _SlotArchive:
    chunks_cpu: List[torch.Tensor] = field(default_factory=list)
    keys_cpu: List[torch.Tensor] = field(default_factory=list)
    chunk_tags: List[int] = field(default_factory=list)
    importance_scores: List[float] = field(default_factory=list)
    tombstones: List[bool] = field(default_factory=list)

    def clear(self):
        self.chunks_cpu.clear()
        self.keys_cpu.clear()
        self.chunk_tags.clear()
        self.importance_scores.clear()
        self.tombstones.clear()


class LatentArchiveMemDefrag(nn.Module):
    """
    Растущий латентный архив M+ в CPU RAM с изоляцией по слотам батча b = 0..B-1:
      - Age Embedding (эмбеддинг относительного возраста чанка)
      - Ко-обученный MLP-ретривер для отбора топ-K=16 фрагментов
      - Когерентное вытеснение MemDefrag
      - Tombstone-маскирование для атомарного отката
    """
    def __init__(
        self,
        num_layers: int = 9,
        slots_per_layer: int = 4,
        slot_dim: int = 512,
        max_archive_chunks: int = 8192,
        top_k: int = 16,
        max_age_buckets: int = 64,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.slots_per_layer = slots_per_layer
        self.slot_dim = slot_dim
        self.max_archive_chunks = max_archive_chunks
        self.top_k = top_k

        self.query_mlp = nn.Sequential(
            nn.Linear(slot_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
        )
        self.key_mlp = nn.Sequential(
            nn.Linear(slot_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
        )
        self.age_embed = nn.Embedding(max_age_buckets, slot_dim)

        self._archives: List[_SlotArchive] = [_SlotArchive()]
        # Alias на слот b=0 для обратной совместимости
        self._bind_slot0_aliases()

    def _bind_slot0_aliases(self):
        a0 = self._archives[0]
        self.chunks_cpu = a0.chunks_cpu
        self.keys_cpu = a0.keys_cpu
        self.chunk_tags = a0.chunk_tags
        self.importance_scores = a0.importance_scores
        self.tombstones = a0.tombstones

    def _ensure_batch(self, batch_size: int):
        while len(self._archives) < batch_size:
            self._archives.append(_SlotArchive())

    def reset_session(self):
        for a in self._archives:
            a.clear()

    def reset_slots(self, reset_mask: List[bool]):
        self._ensure_batch(len(reset_mask))
        for b, do_reset in enumerate(reset_mask):
            if do_reset:
                self._archives[b].clear()

    def slice_batch(self, keep_indices: List[int]):
        if not keep_indices:
            return
        self._ensure_batch(max(keep_indices) + 1)
        self._archives = [self._archives[i] for i in keep_indices]
        self._bind_slot0_aliases()

    def archive_chunk(self, slice_9x4x512: torch.Tensor, chunk_tag: int, trace_score: float = 1.0, slot_idx: int = 0):
        self._ensure_batch(slot_idx + 1)
        arch = self._archives[slot_idx]
        cpu_slice = slice_9x4x512.detach().to("cpu", dtype=torch.bfloat16)
        mid_repr = cpu_slice[min(2, self.num_layers - 1)].mean(dim=0, keepdim=True)  # [1, 512]
        with torch.no_grad():
            k_vec = self.key_mlp(mid_repr.to(self.key_mlp[0].weight.device, self.key_mlp[0].weight.dtype))
            k_cpu = k_vec.squeeze(0).detach().to("cpu", dtype=torch.float32)

        arch.chunks_cpu.append(cpu_slice)
        arch.keys_cpu.append(k_cpu)
        arch.chunk_tags.append(chunk_tag)
        arch.importance_scores.append(float(trace_score))
        arch.tombstones.append(False)

        if len(arch.chunks_cpu) > self.max_archive_chunks:
            self._run_memdefrag(arch)

    def _run_memdefrag(self, arch: _SlotArchive):
        alive_indices = [i for i, dead in enumerate(arch.tombstones) if not dead]
        if len(alive_indices) > self.max_archive_chunks:
            keep_limit = int(self.max_archive_chunks * 0.9)
            scored = sorted(
                alive_indices,
                key=lambda i: arch.importance_scores[i] + 0.01 * i,
                reverse=True,
            )
            alive_indices = sorted(scored[:keep_limit])

        arch.chunks_cpu[:] = [arch.chunks_cpu[i] for i in alive_indices]
        arch.keys_cpu[:] = [arch.keys_cpu[i] for i in alive_indices]
        arch.chunk_tags[:] = [arch.chunk_tags[i] for i in alive_indices]
        arch.importance_scores[:] = [arch.importance_scores[i] for i in alive_indices]
        arch.tombstones[:] = [arch.tombstones[i] for i in alive_indices]

    def tombstone_from_tag(self, chunk_tag: int):
        for arch in self._archives:
            for i, tag in enumerate(arch.chunk_tags):
                if tag >= chunk_tag:
                    arch.tombstones[i] = True

    def retrieve_top_k(self, query_512: torch.Tensor, current_chunk_tag: int) -> Optional[torch.Tensor]:
        """
        Опрашивает изолированные архивы для всего батча [B, 24, 512]:
        Возвращает [B, max_k * 4, 512] или None, если архивы пусты у всех элементов батча.
        """
        B = query_512.shape[0]
        self._ensure_batch(B)
        dev = query_512.device
        dt = query_512.dtype
        q_mlp_dtype = self.query_mlp[0].weight.dtype

        q_grad_all = self.query_mlp(query_512.mean(dim=1).to(dtype=q_mlp_dtype)).float()  # [B, 128]
        q_det_cpu = q_grad_all.detach().to("cpu", dtype=torch.float32)

        layer_idx = min(2, self.num_layers - 1)
        max_bucket = self.age_embed.num_embeddings - 1

        per_b_frags: List[List[torch.Tensor]] = []
        per_b_ages: List[List[int]] = []
        max_k = 0

        for b in range(B):
            arch = self._archives[b]
            valid_idx = [i for i, dead in enumerate(arch.tombstones) if not dead]
            if not valid_idx:
                per_b_frags.append([])
                per_b_ages.append([])
                continue

            with torch.no_grad():
                keys_mat = torch.stack([arch.keys_cpu[i] for i in valid_idx], dim=0)  # [N_valid, 128]
                scores = torch.matmul(keys_mat, q_det_cpu[b])
                k = min(self.top_k, len(valid_idx))
                top_pos = torch.topk(scores, k=k).indices.tolist()

            frags_b = []
            ages_b = []
            for pos in top_pos:
                real_i = valid_idx[pos]
                age = max(0, current_chunk_tag - arch.chunk_tags[real_i])
                age_bucket = min(max_bucket, int(math.log2(float(age + 1)) * 4))
                frags_b.append(arch.chunks_cpu[real_i][layer_idx])
                ages_b.append(age_bucket)
            per_b_frags.append(frags_b)
            per_b_ages.append(ages_b)
            if len(frags_b) > max_k:
                max_k = len(frags_b)

        if max_k == 0:
            return None

        # Собираем единый батчевый тензор [B, max_k, 4, 512] с нулевым паддингом
        zero_frag = torch.zeros((self.slots_per_layer, self.slot_dim), dtype=torch.bfloat16)
        frags_padded = []
        ages_padded = []
        valid_mask = []
        for b in range(B):
            cur_k = len(per_b_frags[b])
            pad_k = max_k - cur_k
            frags_padded.append(torch.stack(per_b_frags[b] + [zero_frag] * pad_k, dim=0))
            ages_padded.append(per_b_ages[b] + [0] * pad_k)
            valid_mask.append([True] * cur_k + [False] * pad_k)

        frags_dev = torch.stack(frags_padded, dim=0).to(device=dev, dtype=dt, non_blocking=True)  # [B, max_k, 4, 512]
        buckets_dev = torch.tensor(ages_padded, device=dev, dtype=torch.long)  # [B, max_k]
        mask_dev = torch.tensor(valid_mask, device=dev, dtype=torch.bool)  # [B, max_k]

        age_vecs = self.age_embed(buckets_dev).to(dtype=dt).unsqueeze(2)  # [B, max_k, 1, 512]
        selected_frags = frags_dev + age_vecs

        k_mlp_dtype = self.key_mlp[0].weight.dtype
        mid_reprs = frags_dev.mean(dim=2).to(dtype=k_mlp_dtype)  # [B, max_k, 512]
        k_grad = self.key_mlp(mid_reprs).float()  # [B, max_k, 128]
        raw_sim = torch.bmm(k_grad, q_grad_all.unsqueeze(-1)).squeeze(-1) / (128.0 ** 0.5)  # [B, max_k]
        raw_sim = raw_sim.masked_fill(~mask_dev, -1e9)
        counts_b = mask_dev.sum(dim=1, keepdim=True).clamp(min=1).float()
        sim_weights = (F.softmax(raw_sim, dim=1) * counts_b) * mask_dev.float()

        weighted = selected_frags * sim_weights.to(dtype=dt).unsqueeze(-1).unsqueeze(-1)
        return weighted.reshape(B, max_k * self.slots_per_layer, self.slot_dim)


class SemanticMemoryContour(nn.Module):
    """
    Объединённый семантический контур: VRAM FIFO + CPU Архив M+/MemDefrag (батчевый).
    """
    def __init__(self, target_layers: Tuple[int, ...] = DEFAULT_SEMANTIC_LAYERS):
        super().__init__()
        self.fifo = VRAMFifoBuffer(target_layers=target_layers)
        self.archive = LatentArchiveMemDefrag(num_layers=len(target_layers))

    def reset_session(self):
        self.fifo.reset_session()
        self.archive.reset_session()

    def reset_slots(self, reset_mask: List[bool]):
        self.fifo.reset_slots(reset_mask)
        self.archive.reset_slots(reset_mask)

    def slice_batch(self, keep_indices: List[int]):
        self.fifo.slice_batch(keep_indices)
        self.archive.slice_batch(keep_indices)

    def rollback_to_chunk(self, chunk_tag: int):
        self.archive.tombstone_from_tag(chunk_tag)

    def step_and_retrieve(
        self,
        r_all_layers: torch.Tensor,
        query_512: torch.Tensor,
        chunk_tag: int,
    ) -> Optional[torch.Tensor]:
        B = r_all_layers.shape[0]
        encoded = self.fifo.encode_slice(r_all_layers)  # [B, 9, 4, 512]
        evicted_list = self.fifo.push_chunk(encoded)
        layer_idx = min(2, self.fifo.num_layers - 1)

        for b, evicted in enumerate(evicted_list):
            if evicted is not None:
                trace_score = float(evicted[layer_idx].float().norm().item())
                self.archive.archive_chunk(
                    evicted,
                    chunk_tag=max(0, chunk_tag - self.fifo.max_chunks),
                    trace_score=trace_score,
                    slot_idx=b,
                )

        # Собираем оперативные слоты из VRAM FIFO для каждого элемента батча b
        parts = []
        max_prev = max((max(0, self.fifo._fifo_counts[b] - 1) for b in range(B)), default=0)
        if max_prev > 0:
            prev_list = []
            for b in range(B):
                buf = self.fifo._get_slot_buf(b)
                cnt_prev = max(0, self.fifo._fifo_counts[b] - 1)
                live_b = getattr(self.fifo, "_live_slices", [])
                if self.training and cnt_prev > 0 and b < len(live_b) and len(live_b[b]) > cnt_prev:
                    active = torch.stack(live_b[b][:cnt_prev], dim=0)[:, layer_idx].reshape(-1, self.fifo.slot_dim)
                else:
                    active = buf[:cnt_prev, layer_idx].reshape(-1, self.fifo.slot_dim)
                if cnt_prev < max_prev:
                    pad = torch.zeros(
                        ((max_prev - cnt_prev) * self.fifo.slots_per_layer, self.fifo.slot_dim),
                        dtype=active.dtype,
                        device=active.device,
                    )
                    active = torch.cat([active, pad], dim=0)
                prev_list.append(active)
            parts.append(torch.stack(prev_list, dim=0).to(query_512.dtype))

        # Текущий чанк с градиентами для обучения compress_proj и slot_mixer
        parts.append(encoded[:, layer_idx].to(query_512.dtype))

        # Ретрив из CPU-архива M+
        arch_ret = self.archive.retrieve_top_k(query_512, current_chunk_tag=chunk_tag)
        if arch_ret is not None:
            parts.append(arch_ret)

        return torch.cat(parts, dim=1)
