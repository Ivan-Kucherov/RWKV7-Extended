# =============================================================================
# ЕДИНАЯ ШИНА ОРДЕСТРАЦИИ ПАМЯТИ (MULTI-CONTOUR MEMORY BUS)
# =============================================================================
# Объединяет все три контура поверх шины Cross-Attention (KV_bus):
#   1. Символьный контур (слои 0-2): Token ROSA + Dynamic Session Engram
#   2. Семантический контур (слои 3-23): VRAM FIFO (144 КиБ) + CPU M+/MemDefrag
#   3. Трёхбарьерная стабилизация: Larimar + Gated KalmaNet + Coverage Penalty
# Обеспечивает строгий порядок на границе чанка и атомарный 4-шаговый откат.
# =============================================================================
from __future__ import annotations

from typing import Optional, Tuple, Dict, Any, List

import torch
import torch.nn as nn

from src.memory.symbolic_contour import SymbolicMemoryContour
from src.memory.semantic_contour import SemanticMemoryContour, DEFAULT_SEMANTIC_LAYERS
from src.memory.stabilization_contour import (
    LarimarEpisodicMemory,
    GatedKalmaNetOrthogonalizer,
    CoveragePenalty,
)


class MultiContourMemoryBus(nn.Module):
    """
    Полный оркестратор многоконтурной памяти RWKV-7 + K2-Horizon.
    """
    def __init__(
        self,
        vocab_size: int = 65536,
        hidden_size: int = 2048,
        d_attn: int = 512,
        target_layers: Tuple[int, ...] = DEFAULT_SEMANTIC_LAYERS,
    ):
        super().__init__()
        self.d_attn = d_attn
        self.symbolic = SymbolicMemoryContour(vocab_size=vocab_size, hidden_size=hidden_size)
        self.semantic = SemanticMemoryContour(target_layers=target_layers)
        self.larimar = LarimarEpisodicMemory(key_dim=d_attn, val_dim=d_attn)
        self.kalmanet = GatedKalmaNetOrthogonalizer(dim=d_attn)
        self.coverage = CoveragePenalty()

        # Нормализация объединённых сессионных слотов перед cross_attn
        self.sess_norm = nn.LayerNorm(d_attn)

        # Обучаемый Source Type Embedding для единого Softmax на шине KV_bus:
        #   0 -> K2-Horizon (параметрические знания)
        #   1 -> Сессионная память (M+ / FIFO / Larimar)
        self.source_type_embed = nn.Embedding(2, d_attn)
        self.chunk_counter: int = 0

    def reset_session(self):
        """Полный сброс всех контуров перед началом новой сессии."""
        self.symbolic.reset_session()
        self.semantic.reset_session()
        self.larimar.reset_session()
        self.kalmanet.reset_session()
        self.coverage.reset_session()
        self.chunk_counter = 0

    def reset_slots(self, reset_mask: List[bool]):
        """Сбрасывает все контуры памяти строго для тех слотов батча b, где reset_mask[b] == True."""
        if not any(reset_mask):
            return
        self.symbolic.reset_slots(reset_mask)
        self.semantic.reset_slots(reset_mask)
        self.larimar.reset_slots(reset_mask)
        self.kalmanet.reset_slots(reset_mask)
        self.coverage.reset_slots(reset_mask)

    def slice_batch(self, keep_indices: List[int]):
        """Сжимает состояние всех контуров памяти, оставляя только слоты из keep_indices."""
        self.symbolic.slice_batch(keep_indices)
        self.semantic.slice_batch(keep_indices)
        self.larimar.slice_batch(keep_indices)
        self.kalmanet.slice_batch(keep_indices)
        self.coverage.slice_batch(keep_indices)

    def atomic_rollback(self, target_chunk_tag: int):
        """
        Атомарный 4-шаговый откат при срабатывании триггера тупика:
          1. Вычитание ложного эпизода из матрицы Larimar по Shadow Ledger.
          2. Откат графа состояний автомата ROSA по undo-log.
          3. Логическое tombstone-маскирование затронутых слотов в архиве M+.
          4. Очистка затронутых N-грамм в Dynamic Session Engram.
        """
        self.larimar.rollback_from_ledger(target_chunk_tag)
        self.symbolic.rollback_to_chunk(target_chunk_tag)
        self.semantic.rollback_to_chunk(target_chunk_tag)

    def apply_symbolic_step(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Вызывается на ранних слоях 0-2 RWKV-7 для точного воспроизведения чисел и формул."""
        return self.symbolic(hidden, token_ids, chunk_tag=self.chunk_counter)

    def build_session_kv_and_update(
        self,
        r_all_layers: torch.Tensor,
        query_q: torch.Tensor,
        last_entropy: float = 0.0,
    ) -> Optional[torch.Tensor]:
        """
        Вызывается на границе чанка (строго до/при сборке KV_bus):
          1. Опрашивает семантический контур (VRAM FIFO + CPU M+/MemDefrag).
          2. Проверяет триггеры тупика Larimar (и при необходимости выполняет откат).
          3. Считывает эпизодические слоты Larimar и ортогонализирует через KalmaNet.
          4. Добавляет Source Type Embedding (source=1) и возвращает [B, M_sess, 512].
        """
        self.chunk_counter += 1
        tag = self.chunk_counter

        # Проверяем триггер тупика
        if last_entropy > 0.0:
            dead_tag = self.larimar.detect_dead_end(query_q, current_entropy=last_entropy)
            if dead_tag is not None:
                self.atomic_rollback(dead_tag)

        # 1. Семантический контур (VRAM FIFO + CPU M+)
        sem_slots = self.semantic.step_and_retrieve(r_all_layers, query_q, chunk_tag=tag)

        # 2. Эпизодическая матрица Larimar
        larimar_slots = self.larimar.read_slots(query_q)  # [B, 4, 512]
        # Записываем текущее резюме чанка в Larimar и Shadow Ledger
        q_summary = query_q.mean(dim=1)
        v_summary = sem_slots.mean(dim=1) if sem_slots is not None else q_summary
        self.larimar.record_step(tag, q_summary, v_summary, entropy=last_entropy)

        # 3. Объединяем сессионные слоты и прогоняем через второй барьер KalmaNet
        parts = [larimar_slots]
        if sem_slots is not None:
            if sem_slots.shape[0] != larimar_slots.shape[0]:
                sem_slots = sem_slots.expand(larimar_slots.shape[0], -1, -1)
            parts.append(sem_slots)

        sess_kv = torch.cat(parts, dim=1)  # [B, 4 + M_sem, 512]
        sess_kv = self.kalmanet(sess_kv)
        sess_kv = self.sess_norm(sess_kv)

        # 4. Добавляем Source Type Embedding (1 = сессионная память)
        src_emb = self.source_type_embed.weight[1].view(1, 1, -1).to(dtype=sess_kv.dtype)
        return sess_kv + src_emb

    def export_session_state(self) -> Dict[str, Any]:
        """Экспортирует компактный снимок состояния всех контуров памяти для сохранения сессии."""
        with self.symbolic.rosa._lock:
            rosa_tokens = [list(sam.tokens) for sam in self.symbolic.rosa._sams]

        with self.symbolic.engram._lock:
            used_slots = sorted({s for slots in self.symbolic.engram._history_slots_per_b[0].values() for s in slots})
            if used_slots:
                idx_t = torch.tensor(used_slots, dtype=torch.long)
                engram_vecs = self.symbolic.engram._tables[0][idx_t].detach().cpu().clone()
            else:
                idx_t = torch.empty(0, dtype=torch.long)
                engram_vecs = torch.empty((0, self.symbolic.engram.engram_dim), dtype=torch.bfloat16)
            prev0 = self.symbolic.engram._prev_tokens_per_b[0]
            engram_prev = prev0.detach().cpu().clone() if prev0 is not None else None

        fifo = self.semantic.fifo
        arch = self.semantic.archive
        lar = self.larimar
        cov = self.coverage

        return {
            "chunk_counter": int(self.chunk_counter),
            "rosa_tokens": rosa_tokens,
            "engram_idx": idx_t,
            "engram_vecs": engram_vecs,
            "engram_history": {k: list(v) for k, v in self.symbolic.engram._history_slots_per_b[0].items()},
            "engram_prev": engram_prev,
            "fifo_count": int(fifo.fifo_count),
            "fifo_vram": fifo.fifo_vram[: fifo.fifo_count].detach().cpu().clone(),
            "arch_chunks": [t.detach().cpu().clone() for t in arch.chunks_cpu],
            "arch_keys": [t.detach().cpu().clone() for t in arch.keys_cpu],
            "arch_tags": list(arch.chunk_tags),
            "arch_scores": list(arch.importance_scores),
            "arch_tombstones": list(arch.tombstones),
            "larimar_M": lar.M_ep.detach().cpu().clone(),
            "larimar_C": lar.C_ep.detach().cpu().clone(),
            "larimar_ledger": [
                (e.chunk_tag, e.key_cpu.clone(), e.val_cpu.clone(), e.prev_entropy)
                for e in lar.shadow_ledger
            ],
            "kalmanet_R_inv": self.kalmanet.R_inv.detach().cpu().clone(),
            "coverage_counts": cov.coverage_counts.detach().cpu().clone() if cov.coverage_counts is not None else None,
        }

    def import_session_state(self, state: Optional[Dict[str, Any]]) -> None:
        """Восстанавливает состояние всех контуров памяти из снимка сессии."""
        self.reset_session()
        if not state:
            return

        self.chunk_counter = int(state.get("chunk_counter", 0))

        # 1. Восстанавливаем ROSA
        from src.memory.symbolic_contour import _FallbackSuffixAutomaton
        rosa_tokens = state.get("rosa_tokens", [])
        with self.symbolic.rosa._lock:
            self.symbolic.rosa._sams = []
            for row in rosa_tokens:
                sam = _FallbackSuffixAutomaton(max_undo_chunks=32)
                for tok in row:
                    sam.step(int(tok))
                self.symbolic.rosa._sams.append(sam)

        # 2. Восстанавливаем Engram
        engram = self.symbolic.engram
        with engram._lock:
            idx_t = state.get("engram_idx")
            vecs = state.get("engram_vecs")
            if idx_t is not None and vecs is not None and idx_t.numel() > 0:
                engram._tables[0][idx_t] = vecs.to(dtype=engram.table.dtype, device=engram._tables[0].device)
            engram._history_slots_per_b[0] = {int(k): list(v) for k, v in state.get("engram_history", {}).items()}
            prev = state.get("engram_prev")
            engram._prev_tokens_per_b[0] = prev.clone() if prev is not None else None

        # 3. Восстанавливаем VRAM FIFO и CPU M+
        fifo = self.semantic.fifo
        fc = int(state.get("fifo_count", 0))
        if fc > 0 and state.get("fifo_vram") is not None:
            fc = min(fc, fifo.max_chunks)
            fifo.fifo_vram[:fc].copy_(state["fifo_vram"][:fc].to(device=fifo.fifo_vram.device, dtype=fifo.fifo_vram.dtype))
            fifo.fifo_count = fc

        arch = self.semantic.archive
        arch.chunks_cpu = [t.clone() for t in state.get("arch_chunks", [])]
        arch.keys_cpu = [t.clone() for t in state.get("arch_keys", [])]
        arch.chunk_tags = list(state.get("arch_tags", []))
        arch.importance_scores = list(state.get("arch_scores", []))
        arch.tombstones = list(state.get("arch_tombstones", []))

        # 4. Восстанавливаем Larimar, KalmaNet, CoveragePenalty
        from src.memory.stabilization_contour import ShadowLedgerEntry
        lar = self.larimar
        if state.get("larimar_M") is not None:
            lar.M_ep.copy_(state["larimar_M"].to(device=lar.M_ep.device, dtype=lar.M_ep.dtype))
        if state.get("larimar_C") is not None:
            lar.C_ep.copy_(state["larimar_C"].to(device=lar.C_ep.device, dtype=lar.C_ep.dtype))
        lar.shadow_ledger = [
            ShadowLedgerEntry(chunk_tag=t, key_cpu=k.clone(), val_cpu=v.clone(), prev_entropy=ent)
            for t, k, v, ent in state.get("larimar_ledger", [])
        ]

        if state.get("kalmanet_R_inv") is not None:
            self.kalmanet.R_inv.copy_(
                state["kalmanet_R_inv"].to(device=self.kalmanet.R_inv.device, dtype=self.kalmanet.R_inv.dtype)
            )
        if state.get("coverage_counts") is not None:
            cc = state["coverage_counts"]
            self.coverage.coverage_counts = cc.to(device=lar.M_ep.device, dtype=torch.float32).clone()
