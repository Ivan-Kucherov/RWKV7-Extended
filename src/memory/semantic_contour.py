# src\memory\semantic_contour.py
# =============================================================================
# СЕМАНТИЧЕСКИЙ КОНТУР v4.0: TOKEN-AWARE COMPRESSOR + 16-KEY COLBERT M+ (d_bus=768)
#   - 20 слотов на чанк [20, 768]:
#       16 упорядоченных контент-слотов (TokenAwareChunkCompressor по слоям 2, 8, 15, 22)
#     +  4 кумулятивных state-слота (по 1 на группу слоёв RWKV-7)
#   - VRAMFifoBuffer: 4 чанка (512 ток.) = 80 слотов в VRAM
#   - LatentArchiveMemDefrag (M+): 16 ключей [16, 256] x 8 запросов [8, 256] (MaxSim),
#     coarse-фильтр для > 512 чанков, Write-Redundancy Penalty и live_slot для Write-Reconstruction
# =============================================================================
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.memory.virtual_wkv_writer import (
    TokenAwareChunkCompressor,
    ColBERTKeyEncoder,
    ColBERTQueryEncoder,
    DEFAULT_TOKEN_ANCHOR_LAYERS,
)


DEFAULT_SEMANTIC_LAYER_GROUPS: Tuple[Tuple[int, ...], ...] = (
    (2, 3, 4, 5),
    (7, 9, 11, 13),
    (15, 17, 19, 20),
    (21, 22, 23),
)
DEFAULT_SEMANTIC_LAYERS: Tuple[int, ...] = tuple(l for g in DEFAULT_SEMANTIC_LAYER_GROUPS for l in g)


def _resolve_layer_groups(
    target_layers: Tuple[int, ...],
    layer_groups: Optional[Tuple[Tuple[int, ...], ...]] = None,
    num_groups: int = 4,
) -> Tuple[Tuple[int, ...], ...]:
    if layer_groups is not None and len(layer_groups) == num_groups:
        return layer_groups
    max_l = max(target_layers) if target_layers else 23
    if max_l >= 23:
        return DEFAULT_SEMANTIC_LAYER_GROUPS
    uniq = sorted(set(target_layers)) if target_layers else list(range(max_l + 1))
    g_out: List[Tuple[int, ...]] = []
    for g in range(num_groups):
        s = (g * len(uniq)) // num_groups
        e = max(s + 1, ((g + 1) * len(uniq)) // num_groups)
        g_out.append(tuple(uniq[s : min(e, len(uniq))]))
    return tuple(g_out)


class VRAMFifoBuffer(nn.Module):
    """
    Оперативный дифференцируемый FIFO-буфер v4.0 (4 чанка = 512 токенов, 20 слотов/чанк):
      - 16 упорядоченных токен-слотов из TokenAwareChunkCompressor
      - 4 кумулятивных state-слота из 4 диапазонов слоёв RWKV-7
    """

    def __init__(
        self,
        target_layers: Tuple[int, ...] = DEFAULT_SEMANTIC_LAYERS,
        layer_groups: Optional[Tuple[Tuple[int, ...], ...]] = None,
        max_chunks: int = 4,
        n_content_slots: int = 16,
        slot_dim: int = 768,
        n_probes: int = 8,
        in_dim: int = 2048,
    ):
        super().__init__()
        self.layer_groups = _resolve_layer_groups(target_layers, layer_groups, num_groups=4)
        self.num_groups = len(self.layer_groups)
        self.target_layers = tuple(l for g in self.layer_groups for l in g)
        self.max_chunks = int(max_chunks)
        self.n_content_slots = int(n_content_slots)
        self.slots_per_layer = self.n_content_slots + self.num_groups  # 16 + 4 = 20
        self.slot_dim = int(slot_dim)

        self.token_compressor = TokenAwareChunkCompressor(
            hidden_size=in_dim,
            d_bus=slot_dim,
            n_anchor_layers=len(DEFAULT_TOKEN_ANCHOR_LAYERS),
            n_content_slots=self.n_content_slots,
            max_chunk_len=128,
            num_heads=12 if (slot_dim % 12 == 0) else 8,
            n_blocks=2,
        )

        # Кумулятивная ветка (4 state-слота поверх DynamicMemoryProbes)
        self.compress_proj = nn.Linear(in_dim, slot_dim, bias=False)
        self.group_slot_mixers = nn.ModuleList([
            nn.Linear(n_probes, 1, bias=False) for _ in range(self.num_groups)
        ])
        self.group_layer_mix_logits = nn.ParameterList([
            nn.Parameter(torch.zeros(len(grp), dtype=torch.float32)) for grp in self.layer_groups
        ])
        self.slot_kind_embed = nn.Parameter(torch.randn(2, 1, slot_dim) * 0.02)  # 0=content, 1=state

        self.register_buffer(
            "fifo_vram",
            torch.zeros((self.max_chunks, self.slots_per_layer, self.slot_dim), dtype=torch.bfloat16),
            persistent=False,
        )
        self._fifo_batch: Optional[torch.Tensor] = None
        self._fifo_counts: List[int] = [0]
        self._live_slices: List[List[torch.Tensor]] = [[]]
        self.last_content_slots: Optional[torch.Tensor] = None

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
        while len(self._live_slices) < batch_size:
            self._live_slices.append([])
        if batch_size > 1:
            if (
                self._fifo_batch is None
                or self._fifo_batch.shape[0] < batch_size
                or self._fifo_batch.device != self.fifo_vram.device
            ):
                new_buf = torch.zeros(
                    (batch_size, self.max_chunks, self.slots_per_layer, self.slot_dim),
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
        self._live_slices = [[] for _ in self._live_slices] or [[]]
        self.last_content_slots = None

    def detach_session(self):
        self._live_slices = [[t.detach() for t in row] for row in self._live_slices]
        if self.last_content_slots is not None:
            self.last_content_slots = self.last_content_slots.detach()

    def reset_slots(self, reset_mask: List[bool]):
        self._ensure_batch(len(reset_mask))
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
        self._live_slices = [self._live_slices[i] for i in keep_indices]
        if self._fifo_batch is not None:
            sel = self._fifo_batch[keep_indices].clone()
            self.fifo_vram.copy_(sel[0])
            self._fifo_batch = sel if len(keep_indices) > 1 else None

    def encode_slice(
        self,
        r_all_layers: torch.Tensor,
        token_hiddens: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Возвращает:
          full_slice:    [B, 20, 768] (16 контент-слотов + 4 кумулятивных state-слота)
          content_slots: [B, 16, 768] (чисто локальные слоты чанка для ColBERT M+)
        """
        dev = r_all_layers.device
        n_l = int(r_all_layers.shape[1])
        dt = self.compress_proj.weight.dtype

        if token_hiddens is not None and len(token_hiddens) > 0:
            content_slots = self.token_compressor(token_hiddens).to(dtype=dt)
        else:
            # Безопасный fallback, если вызвано без потокенного буфера
            B = r_all_layers.shape[0]
            fallback_toks = [r_all_layers[:, min(l, n_l - 1), :, :] for l in DEFAULT_TOKEN_ANCHOR_LAYERS]
            content_slots = self.token_compressor(fallback_toks).to(dtype=dt)

        state_outs: List[torch.Tensor] = []
        for g_idx, grp in enumerate(self.layer_groups):
            valid_l = [min(l, n_l - 1) for l in grp]
            idx = torch.tensor(valid_l, device=dev, dtype=torch.long)
            r_sub = r_all_layers.index_select(1, idx).to(dtype=dt)
            proj = self.compress_proj(r_sub)  # [B, L_g, M, 768]
            mixed = self.group_slot_mixers[g_idx](proj.transpose(-1, -2)).transpose(-1, -2)  # [B, L_g, 1, 768]
            l_w = F.softmax(self.group_layer_mix_logits[g_idx].float(), dim=0).to(dtype=dt).view(1, -1, 1, 1)
            state_outs.append((mixed * l_w).sum(dim=1))

        state_slots = torch.cat(state_outs, dim=1)  # [B, 4, 768]
        state_slots = (50.0 * torch.tanh(torch.nan_to_num(state_slots.float(), nan=0.0, posinf=50.0, neginf=-50.0) / 50.0)).to(dtype=dt)
        full_slice = torch.cat([
            content_slots + self.slot_kind_embed[0].unsqueeze(0).to(dtype=dt),
            state_slots + self.slot_kind_embed[1].unsqueeze(0).to(dtype=dt),
        ], dim=1)
        self.last_content_slots = content_slots
        return full_slice, content_slots

    def push_chunk(self, encoded_slice: torch.Tensor) -> List[Optional[torch.Tensor]]:
        B = encoded_slice.shape[0]
        self._ensure_batch(B)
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
class _ContigSlotArchive:
    """
    Непрерывное growable-хранилище M+ v4.0 в CPU RAM:
      - chunks_contig: [cap, 20, 768] bf16 (30 КиБ на чанк)
      - keys_contig:   [cap, 16, 256] fp16/fp32 (16 ColBERT-ключей на чанк)
      - coarse_keys:   [cap, 256] fp32 (быстрый coarse GEMV предфильтр при N > 512)
      - live_frags:    опциональный dict {idx -> GPU Tensor с градиентом} для Write-Reconstruction
    """
    slots_per_frag: int = 20
    slot_dim: int = 768
    num_keys: int = 16
    key_dim: int = 256

    n_items: int = 0
    cap: int = 0
    chunks_contig: Optional[torch.Tensor] = None           # [cap, 20, 768] bf16
    keys_contig: Optional[torch.Tensor] = None             # [cap, 16, 256] fp32
    coarse_keys: Optional[torch.Tensor] = None             # [cap, 256] fp32
    alive_mask: Optional[torch.Tensor] = None              # [cap] bool
    tags_contig: Optional[torch.Tensor] = None             # [cap] int64
    imp_contig: Optional[torch.Tensor] = None              # [cap] fp32
    attn_ema_contig: Optional[torch.Tensor] = None         # [cap] fp32
    write_redundancy_contig: Optional[torch.Tensor] = None # [cap] fp32

    live_frags: Dict[int, torch.Tensor] = field(default_factory=dict)
    tag_coverage: Dict[int, float] = field(default_factory=dict)
    last_retrieved_tags: List[int] = field(default_factory=list)
    last_retrieved_indices: List[int] = field(default_factory=list)

    def ensure_capacity(self, needed: int):
        if needed <= self.cap:
            return
        new_cap = max(256, self.cap * 2 if self.cap > 0 else 256)
        while new_cap < needed:
            new_cap *= 2

        new_ch = torch.zeros((new_cap, self.slots_per_frag, self.slot_dim), dtype=torch.bfloat16, device="cpu")
        new_k = torch.zeros((new_cap, self.num_keys, self.key_dim), dtype=torch.float32, device="cpu")
        new_ck = torch.zeros((new_cap, self.key_dim), dtype=torch.float32, device="cpu")
        new_al = torch.zeros((new_cap,), dtype=torch.bool, device="cpu")
        new_tg = torch.zeros((new_cap,), dtype=torch.int64, device="cpu")
        new_im = torch.zeros((new_cap,), dtype=torch.float32, device="cpu")
        new_ae = torch.zeros((new_cap,), dtype=torch.float32, device="cpu")
        new_wr = torch.zeros((new_cap,), dtype=torch.float32, device="cpu")

        if self.n_items > 0 and self.chunks_contig is not None:
            n = self.n_items
            new_ch[:n].copy_(self.chunks_contig[:n])
            new_k[:n].copy_(self.keys_contig[:n])
            new_ck[:n].copy_(self.coarse_keys[:n])
            new_al[:n].copy_(self.alive_mask[:n])
            new_tg[:n].copy_(self.tags_contig[:n])
            new_im[:n].copy_(self.imp_contig[:n])
            new_ae[:n].copy_(self.attn_ema_contig[:n])
            new_wr[:n].copy_(self.write_redundancy_contig[:n])

        self.chunks_contig = new_ch
        self.keys_contig = new_k
        self.coarse_keys = new_ck
        self.alive_mask = new_al
        self.tags_contig = new_tg
        self.imp_contig = new_im
        self.attn_ema_contig = new_ae
        self.write_redundancy_contig = new_wr
        self.cap = new_cap

    def append(
        self,
        frag: torch.Tensor,
        k_unit_16x256: torch.Tensor,
        tag: int,
        imp: float,
        write_redundancy: float = 0.0,
        live_grad_frag: Optional[torch.Tensor] = None,
    ) -> int:
        idx = self.n_items
        self.ensure_capacity(idx + 1)
        self.chunks_contig[idx].copy_(frag)
        self.keys_contig[idx].copy_(k_unit_16x256)
        self.coarse_keys[idx].copy_(F.normalize(k_unit_16x256.mean(dim=0), dim=0, eps=1e-6))
        self.alive_mask[idx] = True
        self.tags_contig[idx] = int(tag)
        self.imp_contig[idx] = float(imp)
        self.attn_ema_contig[idx] = 0.05
        self.write_redundancy_contig[idx] = float(write_redundancy)
        if live_grad_frag is not None:
            self.live_frags[idx] = live_grad_frag
        self.n_items = idx + 1
        return idx

    def rebuild_macro_index(self):
        if self.n_items == 0 or self.keys_contig is None or self.coarse_keys is None:
            return
        n = self.n_items
        self.coarse_keys[:n].copy_(F.normalize(self.keys_contig[:n].mean(dim=1), dim=-1, eps=1e-6))

    def clear(self):
        self.n_items = 0
        if self.alive_mask is not None:
            self.alive_mask.zero_()
        if self.write_redundancy_contig is not None:
            self.write_redundancy_contig.zero_()
        self.live_frags.clear()
        self.tag_coverage.clear()
        self.last_retrieved_tags.clear()
        self.last_retrieved_indices.clear()

    def detach_live(self):
        self.live_frags.clear()

    def clone_from(self, other: "_ContigSlotArchive"):
        self.clear()
        if other.n_items > 0:
            self.ensure_capacity(other.n_items)
            n = other.n_items
            self.chunks_contig[:n].copy_(other.chunks_contig[:n])
            self.keys_contig[:n].copy_(other.keys_contig[:n])
            self.coarse_keys[:n].copy_(other.coarse_keys[:n])
            self.alive_mask[:n].copy_(other.alive_mask[:n])
            self.tags_contig[:n].copy_(other.tags_contig[:n])
            self.imp_contig[:n].copy_(other.imp_contig[:n])
            self.attn_ema_contig[:n].copy_(other.attn_ema_contig[:n])
            if other.write_redundancy_contig is not None:
                self.write_redundancy_contig[:n].copy_(other.write_redundancy_contig[:n])
            self.n_items = n
        self.tag_coverage = dict(other.tag_coverage)


class LatentArchiveMemDefrag(nn.Module):
    """
    Латентный архив M+ v4.0 (ColBERT 16x256 MaxSim):
      - key_encoder:   [B, 16, 768] -> [B, 16, 256]
      - query_encoder: [B, 16, 768] -> [B, 8, 256]
      - Top-8 чанков (8 x 20 = 160 слотов в UKB Decoder v4)
    """

    def __init__(
        self,
        slots_per_layer: int = 20,
        n_content_slots: int = 16,
        slot_dim: int = 768,
        key_dim: int = 256,
        n_queries: int = 8,
        max_archive_chunks: int = 781_250,
        top_k: int = 4,
        max_age_buckets: int = 64,
        coarse_top_cands: int = 64,
        write_dup_thresh: float = 0.88,
    ):
        super().__init__()
        self.slots_per_layer = int(slots_per_layer)
        self.n_content_slots = int(n_content_slots)
        self.slot_dim = int(slot_dim)
        self.key_dim = int(key_dim)
        self.n_queries = int(n_queries)
        self.max_archive_chunks = int(max_archive_chunks)
        self.top_k = int(top_k)
        self.coarse_top_cands = int(coarse_top_cands)
        self.write_dup_thresh = float(write_dup_thresh)

        n_heads = 12 if (slot_dim % 12 == 0) else 8
        self.key_encoder = ColBERTKeyEncoder(d_bus=slot_dim, key_dim=key_dim, n_keys=n_content_slots, num_heads=n_heads)
        self.query_encoder = ColBERTQueryEncoder(d_bus=slot_dim, key_dim=key_dim, n_queries=n_queries, num_heads=n_heads)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))
        self.age_embed = nn.Embedding(max_age_buckets, slot_dim)
        nn.init.normal_(self.age_embed.weight, std=0.02)

        self._archives: List[_ContigSlotArchive] = [
            _ContigSlotArchive(
                slots_per_frag=self.slots_per_layer,
                slot_dim=self.slot_dim,
                num_keys=self.n_content_slots,
                key_dim=self.key_dim,
            )
        ]
        self.last_write_redundancy: float = 0.0
        self.last_retrieval_log_bias: Optional[torch.Tensor] = None

    def _ensure_batch(self, batch_size: int):
        while len(self._archives) < batch_size:
            self._archives.append(
                _ContigSlotArchive(
                    slots_per_frag=self.slots_per_layer,
                    slot_dim=self.slot_dim,
                    num_keys=self.n_content_slots,
                    key_dim=self.key_dim,
                )
            )

    def reset_session(self):
        for a in self._archives:
            a.clear()
        self.last_write_redundancy = 0.0
        self.last_retrieval_log_bias = None

    def detach_session(self):
        for a in self._archives:
            a.detach_live()
        self.last_retrieval_log_bias = None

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

    @staticmethod
    def _maxsim_cpu(q_QxD: torch.Tensor, k_NxKxD: torch.Tensor) -> torch.Tensor:
        sim = torch.einsum("qd,nkd->nqk", q_QxD, k_NxKxD)
        return sim.max(dim=-1).values.mean(dim=-1)

    def _compute_write_redundancy(self, arch: _ContigSlotArchive, k_unit_16x256: torch.Tensor) -> float:
        n_tot = arch.n_items
        if n_tot == 0:
            return 0.0
        with torch.no_grad():
            if n_tot <= 512:
                al = arch.alive_mask[:n_tot]
                if not al.any():
                    return 0.0
                sims = self._maxsim_cpu(k_unit_16x256, arch.keys_contig[:n_tot]).masked_fill(~al, -1.0)
            else:
                al = arch.alive_mask[:n_tot]
                if not al.any():
                    return 0.0
                q_c = F.normalize(k_unit_16x256.mean(dim=0), dim=0, eps=1e-6)
                c_sc = torch.mv(arch.coarse_keys[:n_tot], q_c).masked_fill(~al, -1e9)
                cand = torch.topk(c_sc, k=min(64, int(al.sum().item()))).indices
                sims = self._maxsim_cpu(k_unit_16x256, arch.keys_contig[cand])

            close = sims >= self.write_dup_thresh
            if not close.any():
                return 0.0
            n_close = int(close.sum().item())
            excess = (sims[close] - self.write_dup_thresh) / max(1e-4, 1.0 - self.write_dup_thresh)
            return min(5.0, 0.5 * float(n_close) + float(excess.sum().item()))

    def archive_chunk(
        self,
        slice_20x768: torch.Tensor,
        chunk_tag: int,
        trace_score: float = 1.0,
        slot_idx: int = 0,
        keep_live_grad: bool = False,
    ):
        self._ensure_batch(slot_idx + 1)
        arch = self._archives[slot_idx]
        raw_t = slice_20x768[0] if slice_20x768.ndim == 3 else slice_20x768
        frag_cpu = raw_t.detach().to(device="cpu", dtype=torch.bfloat16)

        k_dev = self.key_encoder.out_proj.weight.device
        k_dt = self.key_encoder.out_proj.weight.dtype
        with torch.no_grad():
            k_in = frag_cpu[: self.n_content_slots].unsqueeze(0).to(device=k_dev, dtype=k_dt)  # [1, 16, 768]
            k_vec = self.key_encoder(k_in)  # [1, 16, 256]
            k_unit = F.normalize(k_vec.squeeze(0).detach().float(), dim=-1, eps=1e-6).to("cpu")

        write_red = self._compute_write_redundancy(arch, k_unit)
        self.last_write_redundancy = write_red
        live_ref = raw_t if (keep_live_grad and raw_t.requires_grad) else None
        arch.append(frag_cpu, k_unit, tag=chunk_tag, imp=trace_score, write_redundancy=write_red, live_grad_frag=live_ref)
        if arch.n_items > self.max_archive_chunks:
            self._run_memdefrag(arch)

    def _run_memdefrag(self, arch: _ContigSlotArchive):
        n = arch.n_items
        alive_idx = torch.nonzero(arch.alive_mask[:n], as_tuple=False).squeeze(-1)
        keep_limit = int(self.max_archive_chunks * 0.9)
        if alive_idx.numel() > keep_limit:
            tags_al = arch.tags_contig[alive_idx]
            anchor_bonus = (tags_al < 4).float() * 10.0
            a_ema = arch.attn_ema_contig[alive_idx]
            imp_term = 0.05 * torch.log1p(arch.imp_contig[alive_idx].clamp_min(0.0))
            red_pen = 0.5 * arch.write_redundancy_contig[alive_idx]
            scores = anchor_bonus + a_ema + imp_term - red_pen
            top_pos = torch.topk(scores, k=keep_limit).indices
            keep_idx = torch.sort(alive_idx[top_pos]).values
        else:
            keep_idx = alive_idx

        k_len = int(keep_idx.numel())
        if k_len > 0:
            arch.chunks_contig[:k_len].copy_(arch.chunks_contig[keep_idx])
            arch.keys_contig[:k_len].copy_(arch.keys_contig[keep_idx])
            arch.coarse_keys[:k_len].copy_(arch.coarse_keys[keep_idx])
            arch.tags_contig[:k_len].copy_(arch.tags_contig[keep_idx])
            arch.imp_contig[:k_len].copy_(arch.imp_contig[keep_idx])
            arch.attn_ema_contig[:k_len].copy_(arch.attn_ema_contig[keep_idx])
            arch.write_redundancy_contig[:k_len].copy_(arch.write_redundancy_contig[keep_idx])
            arch.alive_mask[:k_len] = True
        arch.alive_mask[k_len:n] = False
        arch.live_frags.clear()
        arch.n_items = k_len

    def tombstone_from_tag(self, chunk_tag: int):
        for arch in self._archives:
            n = arch.n_items
            if n == 0:
                continue
            bad = arch.alive_mask[:n] & (arch.tags_contig[:n] >= chunk_tag)
            bad_idxs = torch.nonzero(bad, as_tuple=False).squeeze(-1).tolist()
            for i in bad_idxs:
                arch.alive_mask[i] = False
                arch.live_frags.pop(i, None)
                tg = int(arch.tags_contig[i].item())
                arch.tag_coverage.pop(tg, None)

    @torch.no_grad()
    def update_attention_feedback(self, attn_weights_mplus: torch.Tensor):
        B = attn_weights_mplus.shape[0]
        w_cpu = attn_weights_mplus.detach().float().to("cpu")
        for b in range(min(B, len(self._archives))):
            arch = self._archives[b]
            idxs = arch.last_retrieved_indices
            if not idxs:
                continue
            for j, real_i in enumerate(idxs):
                c0 = j * self.slots_per_layer
                c1 = c0 + self.slots_per_layer
                if c1 <= w_cpu.shape[1] and real_i < arch.n_items:
                    w_val = float(w_cpu[b, c0:c1].sum().item())
                    arch.attn_ema_contig[real_i] = 0.9 * float(arch.attn_ema_contig[real_i].item()) + 0.1 * w_val

    def retrieve_top_k(
        self,
        query_context: torch.Tensor,
        current_chunk_tag: int,
        q_colbert_override: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """
        Мульти-векторный поиск ColBERT MaxSim(8 x 16) по архиву в CPU RAM -> [B, K * 20, 768].
        При q_colbert_override использует чистый запрос от QuestionQueryHead (без преамбулы).
        """
        B = query_context.shape[0]
        self._ensure_batch(B)
        dev = query_context.device
        dt = query_context.dtype
        self.last_retrieval_log_bias = None
        if q_colbert_override is not None:
            q_raw = q_colbert_override.float()
        else:
            q_enc_w = self.query_encoder.out_proj.weight
            q_raw = self.query_encoder(query_context.to(device=q_enc_w.device, dtype=q_enc_w.dtype)).to(device=dev).float()  # [B, 8, 256]
        q_unit_all = F.normalize(q_raw, dim=-1, eps=1e-6)
        q_det_cpu = q_unit_all.detach().to("cpu", dtype=torch.float32)
        max_bucket = self.age_embed.num_embeddings - 1

        per_b_frags: List[List[torch.Tensor]] = []
        per_b_ages: List[List[int]] = []
        max_k = 0

        for b in range(B):
            arch = self._archives[b]
            arch.last_retrieved_tags = []
            arch.last_retrieved_indices = []
            n_tot = arch.n_items
            if n_tot == 0:
                per_b_frags.append([])
                per_b_ages.append([])
                continue

            with torch.no_grad():
                al = arch.alive_mask[:n_tot]
                alive_cnt = int(al.sum().item())
                if alive_cnt == 0:
                    per_b_frags.append([])
                    per_b_ages.append([])
                    continue

                if n_tot <= 512:
                    scores = self._maxsim_cpu(q_det_cpu[b], arch.keys_contig[:n_tot]).masked_fill(~al, -1e9)
                    k = min(self.top_k, alive_cnt)
                    top_idx = torch.topk(scores, k=k).indices.tolist()
                else:
                    q_coarse = F.normalize(q_det_cpu[b].mean(dim=0), dim=0, eps=1e-6)
                    c_scores = torch.mv(arch.coarse_keys[:n_tot], q_coarse).masked_fill(~al, -1e9)
                    k_cand = min(self.coarse_top_cands, alive_cnt)
                    top_cands = torch.topk(c_scores, k=k_cand).indices
                    anchors = torch.arange(min(4, n_tot), dtype=torch.long)
                    recent = torch.arange(max(0, n_tot - 32), n_tot, dtype=torch.long)
                    cand = torch.cat([top_cands, anchors, recent]).unique()
                    cand = cand[arch.alive_mask[cand]]
                    f_scores = self._maxsim_cpu(q_det_cpu[b], arch.keys_contig[cand])
                    k = min(self.top_k, int(cand.numel()))
                    top_local = torch.topk(f_scores, k=k).indices
                    top_idx = cand[top_local].tolist()

            frags_b: List[torch.Tensor] = []
            ages_b: List[int] = []
            for real_i in top_idx:
                tag_i = int(arch.tags_contig[real_i].item())
                arch.last_retrieved_tags.append(tag_i)
                arch.last_retrieved_indices.append(real_i)
                age = max(0, current_chunk_tag - tag_i)
                age_bucket = min(max_bucket, int(math.log2(float(age + 1)) * 3.0))
                if real_i in arch.live_frags:
                    frags_b.append(arch.live_frags[real_i].to(device=dev, dtype=dt))
                else:
                    frags_b.append(arch.chunks_contig[real_i].to(device=dev, dtype=dt, non_blocking=True))
                ages_b.append(age_bucket)

            per_b_frags.append(frags_b)
            per_b_ages.append(ages_b)
            if len(frags_b) > max_k:
                max_k = len(frags_b)

        if max_k == 0:
            return None

        zero_frag = torch.zeros((self.slots_per_layer, self.slot_dim), device=dev, dtype=dt)
        frags_padded, ages_padded, valid_mask = [], [], []
        for b in range(B):
            cur_k = len(per_b_frags[b])
            pad_k = max_k - cur_k
            frags_padded.append(torch.stack(per_b_frags[b] + [zero_frag] * pad_k, dim=0))
            ages_padded.append(per_b_ages[b] + [0] * pad_k)
            valid_mask.append([True] * cur_k + [False] * pad_k)

        frags_dev = torch.stack(frags_padded, dim=0)  # [B, K, 20, 768]
        buckets_dev = torch.tensor(ages_padded, device=dev, dtype=torch.long)
        mask_dev = torch.tensor(valid_mask, device=dev, dtype=torch.bool)

        age_vecs = self.age_embed(buckets_dev).to(dtype=dt).unsqueeze(2)
        selected_frags = frags_dev + age_vecs

        # Дифференцируемое MaxSim-взвешивание Top-K чанков
        k_enc_dt = self.key_encoder.out_proj.weight.dtype
        k_in_dev = frags_dev[:, :, : self.n_content_slots, :].to(dtype=k_enc_dt)  # [B, K, 16, 768]
        k_grad = F.normalize(self.key_encoder(k_in_dev).float(), dim=-1, eps=1e-6)  # [B, K, 16, 256]
        scale = self.logit_scale.float().exp().clamp(2.0, 40.0)
        raw_sim = torch.einsum("bqd,bkmd->bkqm", q_unit_all, k_grad).max(dim=-1).values.mean(dim=-1) * scale
        raw_sim = raw_sim.masked_fill(~mask_dev, -1e4)
        counts_b = mask_dev.sum(dim=1, keepdim=True).clamp(min=1).float()
        log_p = F.log_softmax(raw_sim, dim=1)
        valid_bias = (log_p + torch.log(counts_b)).clamp(-20.0, 5.0)
        ret_bias_k = torch.where(mask_dev, valid_bias, torch.full_like(valid_bias, -1e4))
        self.last_retrieval_log_bias = ret_bias_k.unsqueeze(-1).expand(B, max_k, self.slots_per_layer).reshape(B, -1)
        sim_weights = (F.softmax(raw_sim, dim=1) * counts_b) * mask_dev.float()

        weighted = selected_frags * sim_weights.to(dtype=dt).unsqueeze(-1).unsqueeze(-1)
        return weighted.reshape(B, max_k * self.slots_per_layer, self.slot_dim)

    def export_slot0(self) -> Dict[str, Any]:
        a0 = self._archives[0]
        n = a0.n_items
        if n == 0:
            return {"n_items": 0, "tag_coverage": dict(a0.tag_coverage)}
        return {
            "n_items": n,
            "chunks": a0.chunks_contig[:n].clone(),
            "keys": a0.keys_contig[:n].clone(),
            "alive": a0.alive_mask[:n].clone(),
            "tags": a0.tags_contig[:n].clone(),
            "imp": a0.imp_contig[:n].clone(),
            "attn_ema": a0.attn_ema_contig[:n].clone(),
            "write_redundancy": a0.write_redundancy_contig[:n].clone(),
            "tag_coverage": dict(a0.tag_coverage),
        }

    def import_slot0(self, snap: Dict[str, Any]) -> None:
        a0 = self._archives[0]
        a0.clear()
        n = int(snap.get("n_items", 0))
        if n > 0:
            a0.ensure_capacity(n)
            a0.chunks_contig[:n].copy_(snap["chunks"][:n])
            a0.keys_contig[:n].copy_(snap["keys"][:n])
            a0.alive_mask[:n].copy_(snap["alive"][:n])
            a0.tags_contig[:n].copy_(snap["tags"][:n])
            a0.imp_contig[:n].copy_(snap["imp"][:n])
            a0.attn_ema_contig[:n].copy_(snap["attn_ema"][:n])
            if "write_redundancy" in snap and snap["write_redundancy"] is not None:
                a0.write_redundancy_contig[:n].copy_(snap["write_redundancy"][:n])
            a0.n_items = n
            a0.rebuild_macro_index()
        a0.tag_coverage = {int(k): float(v) for k, v in snap.get("tag_coverage", {}).items()}


class SemanticMemoryContour(nn.Module):
    """Объединённый семантический контур v4.0: TokenAwareCompressor + 4-чанковый FIFO + ColBERT M+."""

    def __init__(
        self,
        target_layers: Tuple[int, ...] = DEFAULT_SEMANTIC_LAYERS,
        layer_groups: Optional[Tuple[Tuple[int, ...], ...]] = None,
        slot_dim: int = 768,
        max_archive_chunks: int = 781_250,
        fifo_max_chunks: int = 4,
    ):
        super().__init__()
        resolved_groups = _resolve_layer_groups(target_layers, layer_groups, num_groups=4)
        self.fifo = VRAMFifoBuffer(
            target_layers=target_layers,
            layer_groups=resolved_groups,
            max_chunks=fifo_max_chunks,
            n_content_slots=16,
            slot_dim=slot_dim,
        )
        self.archive = LatentArchiveMemDefrag(
            slots_per_layer=self.fifo.slots_per_layer,
            n_content_slots=16,
            slot_dim=slot_dim,
            key_dim=256,
            n_queries=8,
            max_archive_chunks=max_archive_chunks,
            top_k=4,
        )

    def reset_session(self):
        self.fifo.reset_session()
        self.archive.reset_session()

    def detach_session(self):
        self.fifo.detach_session()
        self.archive.detach_session()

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
        query_fallback: torch.Tensor,
        chunk_tag: int,
        write_gate: Optional[torch.Tensor] = None,
        token_hiddens: Optional[List[torch.Tensor]] = None,
        q_colbert_override: Optional[torch.Tensor] = None,
        write_only: bool = False,
    ) -> Tuple[Optional[torch.Tensor], int, int]:
        B = r_all_layers.shape[0]
        encoded, content_slots = self.fifo.encode_slice(r_all_layers, token_hiddens=token_hiddens)
        evicted_list = self.fifo.push_chunk(encoded)
        for b, evicted in enumerate(evicted_list):
            if evicted is not None:
                if write_gate is not None and float(write_gate[b].item()) < 0.20:
                    continue
                trace_score = float(evicted.float().norm().item())
                self.archive.archive_chunk(
                    evicted,
                    chunk_tag=max(0, chunk_tag - self.fifo.max_chunks),
                    trace_score=trace_score,
                    slot_idx=b,
                )

        if write_only:
            self.archive.last_retrieval_log_bias = None
            return None, 0, 0

        fifo_parts = []
        max_prev = max((max(0, self.fifo._fifo_counts[b] - 1) for b in range(B)), default=0)
        if max_prev > 0:
            prev_list = []
            for b in range(B):
                buf = self.fifo._get_slot_buf(b)
                cnt_prev = max(0, self.fifo._fifo_counts[b] - 1)
                live_b = self.fifo._live_slices
                if self.training and cnt_prev > 0 and b < len(live_b) and len(live_b[b]) > cnt_prev:
                    active = torch.stack(live_b[b][:cnt_prev], dim=0).reshape(-1, self.fifo.slot_dim)
                else:
                    active = buf[:cnt_prev].detach().clone().to(encoded.dtype).reshape(-1, self.fifo.slot_dim)
                if cnt_prev < max_prev:
                    pad = torch.zeros(
                        ((max_prev - cnt_prev) * self.fifo.slots_per_layer, self.fifo.slot_dim),
                        dtype=active.dtype,
                        device=active.device,
                    )
                    active = torch.cat([active, pad], dim=0)
                prev_list.append(active)
            fifo_parts.append(torch.stack(prev_list, dim=0).to(encoded.dtype))

        fifo_parts.append(encoded)
        fifo_tensor = torch.cat(fifo_parts, dim=1)
        n_fifo = int(fifo_tensor.shape[1])

        # Чистые локальные content_slots вопроса напрямую идут в ColBERT QueryEncoder (без 32k-шума S_l)
        arch_ret = self.archive.retrieve_top_k(
            content_slots, current_chunk_tag=chunk_tag, q_colbert_override=q_colbert_override
        )
        if arch_ret is not None:
            n_mplus = int(arch_ret.shape[1])
            return torch.cat([fifo_tensor, arch_ret], dim=1), n_fifo, n_mplus
        return fifo_tensor, n_fifo, 0