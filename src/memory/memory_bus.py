# src\memory\memory_bus.py
# memory_bus.py
# =============================================================================
# ЕДИНАЯ ШИНА ОРКЕСТРАЦИИ ПАМЯТИ v3.0 (MULTI-CONTOUR MEMORY BUS, 10M-100M)
#   1. Символьный контур (слои 0-2): Token ROSA + Dynamic Session Engram
#   2. Семантический контур (слои 3-23): VRAM FIFO + 100M M+ (2-уровневый индекс)
#   3. Стабилизация: Larimar (SPD-safe rollback) + KalmaNet + Span CoveragePenalty
#   4. Реестр experimental_plugins (иерархия 32/128/512/2048, Omega-rule, State Anchors)
# =============================================================================
from __future__ import annotations

import copy
from typing import Optional, Tuple, Dict, Any, List

import torch
import torch.nn as nn

from src.memory.symbolic_contour import SymbolicMemoryContour
from src.memory.semantic_contour import SemanticMemoryContour, DEFAULT_SEMANTIC_LAYERS
from src.memory.stabilization_contour import (
    LarimarEpisodicMemory,
    GatedKalmaNetOrthogonalizer,
    CoveragePenalty,
    ShadowLedgerEntry,
)
from src.memory.vcro_ring import VCRORingBuffer, VCROTokenProjector
from src.memory.experimental_hooks import (
    BaseMemoryContourPlugin,
    HierarchicalPyramidPlugin,
    OmegaSurpriseGatePlugin,
    ContentStateAnchorPlugin,
)


class MultiContourMemoryBus(nn.Module):
    """Полный оркестратор многоконтурной памяти RWKV-7 (готов к 10M–100M токенов)."""
    def __init__(
        self,
        vocab_size: int = 65536,
        hidden_size: int = 2048,
        d_attn: int = 512,
        target_layers: Tuple[int, ...] = DEFAULT_SEMANTIC_LAYERS,
        engram_slots: int = 262144,
        engram_heads: int = 4,
        max_archive_chunks: int = 781_250,
        enable_kalmanet: bool = False,
        enable_vcro: bool = True,
        vcro_top_k: int = 2,
    ):
        super().__init__()
        self.d_attn = d_attn
        self.symbolic = SymbolicMemoryContour(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            engram_slots=engram_slots,
            engram_heads=engram_heads,
        )
        self.semantic = SemanticMemoryContour(
            target_layers=target_layers,
            slot_dim=d_attn,
            max_archive_chunks=max_archive_chunks,
        )
        self.larimar = LarimarEpisodicMemory(key_dim=d_attn, val_dim=d_attn)
        self.kalmanet = GatedKalmaNetOrthogonalizer(dim=d_attn)
        self.coverage = CoveragePenalty()

        self.sess_norm = nn.LayerNorm(d_attn)
        self.source_type_embed = nn.Embedding(2, d_attn)
        nn.init.normal_(self.source_type_embed.weight, std=0.02)

        # Заготовки под будущие эксперименты (выключены по умолчанию -> 0 оверхеда)
        self.experimental_plugins = nn.ModuleDict({
            "hier_pyramid": HierarchicalPyramidPlugin(d_attn=d_attn, periods=(32, 128, 512, 2048), enabled=False),
            "omega_surprise": OmegaSurpriseGatePlugin(d_attn=d_attn, window_tokens=128, enabled=False),
            "state_anchors": ContentStateAnchorPlugin(d_attn=d_attn, anchor_period_tokens=2048, enabled=False),
        })

        self.chunk_counter: int = 0
        self.enable_semantic: bool = True
        self.enable_larimar: bool = True
        self.enable_kalmanet: bool = bool(enable_kalmanet)
        self.enable_vcro: bool = bool(enable_vcro)
        self.vcro_top_k: int = int(vcro_top_k)
        self.vcro = VCRORingBuffer(chunk_size=128, max_tokens=10_000_000, max_postings_per_tok=256)
        self.vcro_proj = VCROTokenProjector(hidden_size=hidden_size, d_bus=d_attn, chunk_size=128, max_chunks=4)
        self._frozen_emb_ref: List[nn.Module] = []
        self.last_vcro_slots: Optional[torch.Tensor] = None
        self.last_vcro_mask: Optional[torch.Tensor] = None
        self.last_vcro_tok_ids: Optional[torch.Tensor] = None
        self.last_vcro_chunk_mask: Optional[torch.Tensor] = None
        self.last_slot_spans: Dict[str, Tuple[int, int]] = {}

    def configure_context_profile(self, profile: str = "train") -> None:
        """
        Переключает размеры CPU-таблиц под режим без изменения весов:
          - 'train': 256K Engram (4h, 2 МиБ Bloom)
          - '10m':   4.19M Engram (2h, 4 МиБ Bloom)
          - '100m':  16.77M Engram (2h, 8 МиБ Bloom)
        """
        p = profile.lower()
        if p == "10m":
            self.symbolic.engram.reconfigure_capacity(4_194_304, num_heads=2, bloom_bits=33_554_432)
        elif p == "100m":
            self.symbolic.engram.reconfigure_capacity(16_777_216, num_heads=2, bloom_bits=67_108_864)
        else:
            self.symbolic.engram.reconfigure_capacity(262_144, num_heads=4, bloom_bits=16_777_216)

    def set_frozen_embed(self, emb: nn.Module) -> None:
        self._frozen_emb_ref = [emb]
        self.symbolic.set_frozen_embed(emb)

    def register_experimental_plugin(self, plugin: BaseMemoryContourPlugin) -> None:
        self.experimental_plugins[plugin.plugin_name] = plugin

    def reset_session(self):
        self.symbolic.reset_session()
        self.semantic.reset_session()
        self.larimar.reset_session()
        self.kalmanet.reset_session()
        self.coverage.reset_session()
        self.vcro.reset_session()
        self.last_vcro_slots = None
        self.last_vcro_mask = None
        self.last_vcro_tok_ids = None
        self.last_vcro_chunk_mask = None
        for pl in self.experimental_plugins.values():
            pl.reset_session()
        self.chunk_counter = 0
        self.last_slot_spans = {}

    def reset_slots(self, reset_mask: List[bool]):
        if not any(reset_mask):
            return
        self.symbolic.reset_slots(reset_mask)
        self.semantic.reset_slots(reset_mask)
        self.larimar.reset_slots(reset_mask)
        self.kalmanet.reset_slots(reset_mask)
        self.coverage.reset_slots(reset_mask)
        self.vcro.reset_slots(reset_mask)
        for pl in self.experimental_plugins.values():
            pl.reset_slots(reset_mask)

    def slice_batch(self, keep_indices: List[int]):
        self.symbolic.slice_batch(keep_indices)
        self.semantic.slice_batch(keep_indices)
        self.larimar.slice_batch(keep_indices)
        self.kalmanet.slice_batch(keep_indices)
        self.coverage.slice_batch(keep_indices)
        self.vcro.slice_batch(keep_indices)
        for pl in self.experimental_plugins.values():
            pl.slice_batch(keep_indices)

    def atomic_rollback(self, target_chunk_tag: int):
        self.larimar.rollback_from_ledger(target_chunk_tag)
        self.symbolic.rollback_to_chunk(target_chunk_tag)
        self.semantic.rollback_to_chunk(target_chunk_tag)
        self.semantic.fifo.reset_session()
        self.kalmanet.reset_session()
        self.vcro.rollback_to_chunk(target_chunk_tag)
        for pl in self.experimental_plugins.values():
            pl.rollback_to_chunk(target_chunk_tag)

    def apply_symbolic_step(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        tok_cpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.symbolic(hidden, token_ids, chunk_tag=self.chunk_counter, tok_cpu=tok_cpu)

    def on_micro_step(self, bottleneck_state: torch.Tensor, token_pos: int, entropy: float = 0.0) -> None:
        """
        Хук для будущего выделенного bottleneck RWKV-слоя (после слоёв 2..6).
        Вызывает только активные экспериментальные плагины (периоды 32, 128, 512, 2048).
        """
        for pl in self.experimental_plugins.values():
            if pl.enabled:
                pl.on_micro_step(bottleneck_state, token_pos=token_pos, entropy=entropy)

    def build_session_kv_and_update(
        self,
        r_all_layers: torch.Tensor,
        query_q: torch.Tensor,
        last_entropy: float = 0.0,
        token_hiddens: Optional[List[torch.Tensor]] = None,
        q_colbert_override: Optional[torch.Tensor] = None,
        query_tok_cpu: Optional[torch.Tensor] = None,
        chunk_tok_cpu: Optional[torch.Tensor] = None,
        skip_vcro_append: bool = False,
        write_only: bool = False,
    ) -> Optional[torch.Tensor]:
        """
        Собирает session_kv [B, M_sess, 512] и фиксирует точные границы источников в self.last_slot_spans.
        """
        self.chunk_counter += 1
        tag = self.chunk_counter
        self.last_slot_spans = {}

        has_active_ext = any(pl.enabled for pl in self.experimental_plugins.values())
        if (not self.enable_semantic) and (not self.enable_larimar) and (not has_active_ext):
            return None

        if self.enable_larimar and last_entropy > 0.0:
            dead_tag = self.larimar.detect_dead_end(query_q, current_entropy=last_entropy)
            if dead_tag is not None:
                self.atomic_rollback(dead_tag)

        # Опциональный гейт записи Omega-Rule (при enabled=False всегда 1.0)
        omega_pl = self.experimental_plugins["omega_surprise"]
        write_gate = omega_pl.compute_write_gate(query_q.mean(dim=1), window_entropy=last_entropy)

        sem_slots = None
        n_fifo, n_mplus = 0, 0
        if self.enable_semantic:
            sem_slots, n_fifo, n_mplus = self.semantic.step_and_retrieve(
                r_all_layers, query_q, chunk_tag=tag,
                write_gate=write_gate if omega_pl.enabled else None,
                token_hiddens=token_hiddens,
                q_colbert_override=q_colbert_override,
                write_only=write_only,
            )

        # Каузальный VCRO: при write_only пропускаем поиск/проекцию и только дописываем сырые токены
        self.last_vcro_slots = None
        self.last_vcro_mask = None
        self.last_vcro_tok_ids = None
        self.last_vcro_chunk_mask = None
        if self.enable_vcro:
            if (not write_only) and self._frozen_emb_ref:
                q_tok_src = query_tok_cpu if query_tok_cpu is not None else chunk_tok_cpu
                if q_tok_src is not None:
                    arch_list = getattr(self.semantic.archive, "_archives", [])
                    dense_tags = [list(getattr(a, "last_retrieved_tags", [])) for a in arch_list]
                    v_toks_cpu, v_mask_cpu, _ = self.vcro.retrieve_hybrid_tokens(
                        q_tok_src, dense_tags_per_b=dense_tags, top_k=self.vcro_top_k
                    )
                    if v_mask_cpu.any():
                        dev = query_q.device
                        v_toks_gpu = v_toks_cpu.to(device=dev, non_blocking=True)
                        v_cmask_gpu = v_mask_cpu.to(device=dev, non_blocking=True)
                        v_slots, v_slot_mask = self.vcro_proj(
                            v_toks_gpu,
                            self._frozen_emb_ref[0],
                            chunk_valid_mask=v_cmask_gpu,
                        )
                        self.last_vcro_slots = v_slots
                        self.last_vcro_mask = v_slot_mask
                        self.last_vcro_tok_ids = v_toks_gpu
                        self.last_vcro_chunk_mask = v_cmask_gpu
            if chunk_tok_cpu is not None and (not skip_vcro_append):
                self.vcro.append_batch_chunks(chunk_tok_cpu, chunk_tag=tag)

        if write_only:
            if self.enable_larimar:
                q_summary = query_q.mean(dim=1)
                c_last = self.semantic.fifo.last_content_slots if self.enable_semantic else None
                v_summary = c_last.mean(dim=1) if (c_last is not None and c_last.shape[0] == q_summary.shape[0]) else q_summary
                self.larimar.record_step(
                    tag, q_summary, v_summary, entropy=last_entropy,
                    write_weight=float(write_gate.mean().item()) if omega_pl.enabled else 1.0,
                )
            return None

        parts: List[torch.Tensor] = []
        cursor = 0

        if self.enable_larimar:
            larimar_slots = self.larimar.read_slots(query_q)  # [B, 4, 512]
            q_summary = query_q.mean(dim=1)
            v_summary = sem_slots.mean(dim=1) if sem_slots is not None else q_summary
            self.larimar.record_step(
                tag, q_summary, v_summary, entropy=last_entropy,
                write_weight=float(write_gate.mean().item()) if omega_pl.enabled else 1.0,
            )
            parts.append(larimar_slots)
            self.last_slot_spans["larimar"] = (cursor, cursor + int(larimar_slots.shape[1]))
            cursor += int(larimar_slots.shape[1])

        if sem_slots is not None:
            if parts and sem_slots.shape[0] != parts[0].shape[0]:
                sem_slots = sem_slots.expand(parts[0].shape[0], -1, -1)
            parts.append(sem_slots)
            if n_fifo > 0:
                self.last_slot_spans["fifo"] = (cursor, cursor + n_fifo)
                cursor += n_fifo
            if n_mplus > 0:
                self.last_slot_spans["m_plus"] = (cursor, cursor + n_mplus)
                cursor += n_mplus

        # Подключение активных экспериментальных плагинов (иерархическая пирамида, State Anchors)
        for pname, pl in self.experimental_plugins.items():
            if not pl.enabled:
                continue
            ext_kv = pl.build_kv_slots(query_q, chunk_tag=tag)
            if ext_kv is not None:
                parts.append(ext_kv)
                self.last_slot_spans[f"ext:{pname}"] = (cursor, cursor + int(ext_kv.shape[1]))
                cursor += int(ext_kv.shape[1])

        if not parts:
            return None

        sess_kv = torch.cat(parts, dim=1)
        sess_kv = torch.nan_to_num(sess_kv.float(), nan=0.0, posinf=50.0, neginf=-50.0).to(dtype=sess_kv.dtype)
        if self.enable_larimar and getattr(self, "enable_kalmanet", False):
            sess_kv = self.kalmanet(sess_kv)
        sess_kv = self.sess_norm(sess_kv)

        src_emb = self.source_type_embed.weight[1].view(1, 1, -1).to(dtype=sess_kv.dtype)
        return sess_kv + src_emb

    @torch.no_grad()
    def apply_attention_feedback(self, attn_weights_sess: torch.Tensor) -> None:
        """
        Распределяет реальные веса внимания UKB по точным диапазонам slot_spans:
          - CoveragePenalty (только слоты m_plus)
          - MemDefrag attn_ema (только слоты m_plus)
          - активные экспериментальные плагины (ext:<name>)
        """
        if attn_weights_sess is None or attn_weights_sess.numel() == 0:
            return
        self.coverage.update(
            attn_weights_sess,
            archive=self.semantic.archive,
            slot_spans=self.last_slot_spans,
        )
        m_span = self.last_slot_spans.get("m_plus")
        if m_span is not None and m_span[1] > m_span[0]:
            self.semantic.archive.update_attention_feedback(attn_weights_sess[:, m_span[0] : m_span[1]])
        for pname, pl in self.experimental_plugins.items():
            if not pl.enabled:
                continue
            e_span = self.last_slot_spans.get(f"ext:{pname}")
            if e_span is not None and e_span[1] > e_span[0]:
                pl.on_attention_feedback(attn_weights_sess[:, e_span[0] : e_span[1]])

    def export_session_state(self) -> Dict[str, Any]:
        """Экспорт снимка состояния (работает с native ROSA, dirty Engram и contiguous M+)."""
        rosa_tokens = self.symbolic.rosa.export_tokens()
        idx_t, engram_vecs, engram_bloom = self.symbolic.engram.export_active_slots(slot_b=0)
        prev0 = self.symbolic.engram._prev_tokens_per_b[0]

        fifo = self.semantic.fifo
        lar = self.larimar
        return {
            "chunk_counter": int(self.chunk_counter),
            "rosa_tokens": rosa_tokens,
            "engram_idx": idx_t,
            "engram_vecs": engram_vecs,
            "engram_bloom": engram_bloom,
            "engram_prev": prev0.detach().cpu().clone() if prev0 is not None else None,
            "engram_last_slots": self.symbolic.engram._last_slots_cpu[0:1].clone(),
            "engram_last_bloom": self.symbolic.engram._last_bloom_cpu[0:1].clone(),
            "engram_has_last": self.symbolic.engram._has_last_slot_cpu[0:1].clone(),
            "vcro_slot0": self.vcro.export_slot0(),
            "fifo_count": int(fifo.fifo_count),
            "fifo_vram": fifo.fifo_vram[: fifo.fifo_count].detach().cpu().clone(),
            "archive_slot0": self.semantic.archive.export_slot0(),
            "larimar_M": lar.M_ep.detach().cpu().clone(),
            "larimar_C": lar.C_ep.detach().cpu().clone(),
            "larimar_write_step": int(lar._write_step),
            "larimar_ledger": [
                (e.chunk_tag, e.write_step, e.key_cpu.clone(), e.val_cpu.clone(), e.prev_entropy, float(getattr(e, "write_weight", 1.0)))
                for e in lar.shadow_ledger
            ],
            "kalmanet_R_cov": self.kalmanet.R_cov.detach().cpu().clone(),
        }

    def import_session_state(self, state: Optional[Dict[str, Any]]) -> None:
        self.reset_session()
        if not state:
            return
        self.chunk_counter = int(state.get("chunk_counter", 0))
        self.symbolic.rosa.import_tokens(state.get("rosa_tokens", []))

        engram = self.symbolic.engram
        with engram._lock:
            idx_t = state.get("engram_idx")
            vecs = state.get("engram_vecs")
            if idx_t is not None and vecs is not None and idx_t.numel() > 0:
                engram._tables[0][idx_t] = vecs.to(dtype=engram.table.dtype, device=engram._tables[0].device)
                engram._mark_dirty(0, idx_t)
            bl = state.get("engram_bloom")
            if bl is not None and bl.shape == engram._bloom_per_b[0].shape:
                engram._bloom_per_b[0].copy_(bl)
            engram._prev_tokens_per_b[0] = state.get("engram_prev")
            if state.get("engram_last_slots") is not None:
                engram._last_slots_cpu[0:1].copy_(state["engram_last_slots"])
            if state.get("engram_last_bloom") is not None:
                engram._last_bloom_cpu[0:1].copy_(state["engram_last_bloom"])
            if state.get("engram_has_last") is not None:
                engram._has_last_slot_cpu[0:1].copy_(state["engram_has_last"])

        fifo = self.semantic.fifo
        fc = int(state.get("fifo_count", 0))
        if fc > 0 and state.get("fifo_vram") is not None:
            fc = min(fc, fifo.max_chunks)
            fifo.fifo_vram[:fc].copy_(state["fifo_vram"][:fc].to(device=fifo.fifo_vram.device, dtype=fifo.fifo_vram.dtype))
            fifo.fifo_count = fc

        if "archive_slot0" in state:
            self.semantic.archive.import_slot0(state["archive_slot0"])
        if "vcro_slot0" in state:
            self.vcro.import_slot0(state["vcro_slot0"])

        lar = self.larimar
        if state.get("larimar_M") is not None:
            lar.M_ep.copy_(state["larimar_M"].to(device=lar.M_ep.device, dtype=torch.float32))
        if state.get("larimar_C") is not None:
            lar.C_ep.copy_(state["larimar_C"].to(device=lar.C_ep.device, dtype=torch.float32))
        lar._write_step = int(state.get("larimar_write_step", 0))
        lar.shadow_ledger = [
            ShadowLedgerEntry(
                chunk_tag=row[0], write_step=row[1], key_cpu=row[2].clone(), val_cpu=row[3].clone(),
                prev_entropy=row[4], write_weight=(float(row[5]) if len(row) > 5 else 1.0),
            )
            for row in state.get("larimar_ledger", [])
        ]

        if state.get("kalmanet_R_cov") is not None:
            self.kalmanet.R_cov.copy_(
                state["kalmanet_R_cov"].to(device=self.kalmanet.R_cov.device, dtype=torch.float32)
            )

    def import_broadcast_state(self, state: Optional[Dict[str, Any]], batch_size: int) -> None:
        self.import_session_state(state)
        B = max(1, int(batch_size))
        if B == 1 or not state:
            return

        rosa_rows = self.symbolic.rosa.export_tokens()
        if rosa_rows:
            self.symbolic.rosa.import_tokens([rosa_rows[0]] * B)

        engram = self.symbolic.engram
        with engram._lock:
            engram._ensure_batch_slots(B)
            for b in range(1, B):
                engram._tables[b].copy_(engram._tables[0])
                engram._bloom_per_b[b].copy_(engram._bloom_per_b[0])
                engram._dirty_full_per_b[b] = True
                engram._prev_toks_cpu[b].copy_(engram._prev_toks_cpu[0])
                engram._last_slots_cpu[b].copy_(engram._last_slots_cpu[0])
                engram._last_bloom_cpu[b].copy_(engram._last_bloom_cpu[0])
                engram._has_last_slot_cpu[b] = engram._has_last_slot_cpu[0]

        fifo = self.semantic.fifo
        fifo._ensure_batch(B)
        fc = fifo._fifo_counts[0]
        for b in range(B):
            fifo._fifo_counts[b] = fc
            if fifo._fifo_batch is not None:
                fifo._fifo_batch[b].copy_(fifo.fifo_vram)

        arch = self.semantic.archive
        arch._ensure_batch(B)
        for b in range(1, B):
            arch._archives[b].clone_from(arch._archives[0])
        self.vcro.broadcast_from_slot0(B)

        lar = self.larimar
        lar._ensure_batch(B)
        if lar._M_batch is not None:
            for b in range(B):
                lar._M_batch[b].copy_(lar.M_ep)
                lar._C_batch[b].copy_(lar.C_ep)

        kal = self.kalmanet
        kal._ensure_batch(B)
        if kal._R_cov_batch is not None:
            for b in range(B):
                kal._R_cov_batch[b].copy_(kal.R_cov)