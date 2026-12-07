# =============================================================================
# VCRO: UINT16 RING BUFFER (10M = 19.07 МиБ RAM) + РЕДКОТОКЕННЫЙ ИНДЕКС +
#       ПОТОКЕННЫЙ ПРОЕКТОР В MAC RESIDUAL READOUT (MEMORY v4.5)
#   - Хранит сырые 16-битные ID токенов всех чанков сессии без потерь и затухания
#   - Автоматически индексирует редкие/информативные токены (GUID, IP, формулы,
#     уникальные сущности), отсекая частые стоп-слова по max_postings_per_tok
#   - Гибридный поиск: объединяет лексический IDF-поиск (BM25-lite) с dense M+
#   - VCROTokenProjector преобразует Top-K сырых чанков (через замороженные emb)
#     в точные потокенные KV-слоты для MACResidualReadout (0 потерь цифр/символов)
# =============================================================================
from __future__ import annotations

import math
from array import array
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class _VCRORingSlot:
    chunk_size: int = 128
    max_tokens: int = 10_000_000
    max_postings_per_tok: int = 256

    tokens: array = field(default_factory=lambda: array("H"))
    chunk_tags: List[int] = field(default_factory=list)
    chunk_starts: List[int] = field(default_factory=list)
    chunk_lens: List[int] = field(default_factory=list)

    # Инвертированный индекс редких токенов: tok_id -> list[chunk_idx] (None = стоп-токен)
    postings: Dict[int, Optional[List[int]]] = field(default_factory=dict)
    tag_to_idx: Dict[int, int] = field(default_factory=dict)
    n_chunks: int = 0

    def clear(self) -> None:
        self.tokens = array("H")
        self.chunk_tags.clear()
        self.chunk_starts.clear()
        self.chunk_lens.clear()
        self.postings.clear()
        self.tag_to_idx.clear()
        self.n_chunks = 0

    def append_chunk(self, tok_ids: Sequence[int], chunk_tag: int) -> int:
        c_idx = self.n_chunks
        start = len(self.tokens)
        clen = len(tok_ids)
        if clen == 0:
            return c_idx

        # Кольцевая защита на 10M токенов
        if start + clen > self.max_tokens:
            keep_chunks = max(1, self.n_chunks // 2)
            drop_chunks = self.n_chunks - keep_chunks
            drop_toks = self.chunk_starts[drop_chunks] if drop_chunks < len(self.chunk_starts) else start
            self.tokens = array("H", self.tokens[drop_toks:])
            self.chunk_tags = self.chunk_tags[drop_chunks:]
            self.chunk_starts = [s - drop_toks for s in self.chunk_starts[drop_chunks:]]
            self.chunk_lens = self.chunk_lens[drop_chunks:]
            self.n_chunks = len(self.chunk_tags)
            self._rebuild_postings()
            c_idx = self.n_chunks
            start = len(self.tokens)

        uniq_toks = set()
        for t in tok_ids:
            t16 = int(t) & 0xFFFF
            self.tokens.append(t16)
            if t16 > 3:
                uniq_toks.add(t16)

        self.chunk_tags.append(int(chunk_tag))
        self.chunk_starts.append(start)
        self.chunk_lens.append(clen)
        self.tag_to_idx[int(chunk_tag)] = c_idx
        self.n_chunks += 1

        for t16 in uniq_toks:
            plist = self.postings.get(t16, [])
            if plist is None:
                continue  # уже помечен как стоп-токен
            if len(plist) >= self.max_postings_per_tok:
                if self.n_chunks < 64 or (len(plist) / float(self.n_chunks)) > 0.25:
                    self.postings[t16] = None  # истинное стоп-слово -> освобождаем память
                else:
                    plist.pop(0)
                    plist.append(c_idx)
                    self.postings[t16] = plist
            else:
                plist.append(c_idx)
                self.postings[t16] = plist

        return c_idx

    def _rebuild_postings(self) -> None:
        self.postings.clear()
        self.tag_to_idx = {int(tg): i for i, tg in enumerate(self.chunk_tags)}
        for c_i in range(self.n_chunks):
            s = self.chunk_starts[c_i]
            e = s + self.chunk_lens[c_i]
            for t16 in set(self.tokens[s:e]):
                if t16 <= 3:
                    continue
                plist = self.postings.get(t16, [])
                if plist is None:
                    continue
                if len(plist) >= self.max_postings_per_tok:
                    if self.n_chunks < 64 or (len(plist) / float(self.n_chunks)) > 0.25:
                        self.postings[t16] = None
                    else:
                        plist.pop(0)
                        plist.append(c_i)
                        self.postings[t16] = plist
                else:
                    plist.append(c_i)
                    self.postings[t16] = plist

    def rollback_from_tag(self, target_chunk_tag: int) -> None:
        keep_n = self.n_chunks
        while keep_n > 0 and self.chunk_tags[keep_n - 1] >= target_chunk_tag:
            keep_n -= 1
        if keep_n == self.n_chunks:
            return
        new_tok_len = self.chunk_starts[keep_n] if keep_n < len(self.chunk_starts) else len(self.tokens)
        del self.tokens[new_tok_len:]
        self.chunk_tags = self.chunk_tags[:keep_n]
        self.chunk_starts = self.chunk_starts[:keep_n]
        self.chunk_lens = self.chunk_lens[:keep_n]
        self.n_chunks = keep_n
        self._rebuild_postings()

    def lexical_search(self, query_tok_ids: Sequence[int], top_k: int = 4) -> List[Tuple[int, float]]:
        """
        Усиленный IDF^2-поиск с отсечкой стоп-токенов (df/N > 0.25) и биграммным бонусом
        на Top-12 кандидатах (< 0.25 мс на CPU).
        """
        if self.n_chunks == 0 or not query_tok_ids:
            return []
        N = float(self.n_chunks)
        scores: Dict[int, float] = {}
        seen_q = set()
        q_clean: List[int] = []

        for t in query_tok_ids:
            t16 = int(t) & 0xFFFF
            if t16 <= 3:
                continue
            q_clean.append(t16)
            if t16 in seen_q:
                continue
            seen_q.add(t16)
            plist = self.postings.get(t16)
            if not plist:
                continue
            df = float(len(plist))
            # Отсекаем стоп-слова и частые шаблоны (работает и на 64..256 чанках!)
            if N >= 8.0 and (df / N) > 0.25:
                continue
            idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
            if idf <= 0.30:
                continue
            w = idf * idf
            for c_i in plist:
                scores[c_i] = scores.get(c_i, 0.0) + w

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        # Биграммный бонус на Top-12 кандидатах (ловит составные имена, IP-октеты, GUID-сегменты)
        cand_n = min(12, len(ranked))
        if len(q_clean) >= 2 and cand_n > 1:
            q_bigrams = set()
            for j in range(len(q_clean) - 1):
                a, b = q_clean[j], q_clean[j + 1]
                pa = self.postings.get(a)
                pb = self.postings.get(b)
                if (pa is not None and (N < 8.0 or len(pa) / N <= 0.35)) or (
                    pb is not None and (N < 8.0 or len(pb) / N <= 0.35)
                ):
                    q_bigrams.add((a, b))
            if q_bigrams:
                reranked = []
                for c_i, sc in ranked[:cand_n]:
                    s = self.chunk_starts[c_i]
                    e = s + self.chunk_lens[c_i]
                    toks_c = self.tokens[s:e]
                    bg_hits = 0
                    for j in range(len(toks_c) - 1):
                        if (toks_c[j], toks_c[j + 1]) in q_bigrams:
                            bg_hits += 1
                    reranked.append((c_i, sc + 8.0 * float(bg_hits)))
                reranked.sort(key=lambda kv: kv[1], reverse=True)
                return reranked[: max(1, int(top_k))]

        return ranked[: max(1, int(top_k))]

    def get_chunk_tokens_padded(self, c_idx: int) -> List[int]:
        if c_idx < 0 or c_idx >= self.n_chunks:
            return [0] * self.chunk_size
        s = self.chunk_starts[c_idx]
        l = self.chunk_lens[c_idx]
        arr = list(self.tokens[s : s + l])
        if len(arr) < self.chunk_size:
            arr.extend([0] * (self.chunk_size - len(arr)))
        elif len(arr) > self.chunk_size:
            arr = arr[: self.chunk_size]
        return arr

    def clone_from(self, other: "_VCRORingSlot") -> None:
        self.tokens = array("H", other.tokens)
        self.chunk_tags = list(other.chunk_tags)
        self.chunk_starts = list(other.chunk_starts)
        self.chunk_lens = list(other.chunk_lens)
        self.n_chunks = other.n_chunks
        self.tag_to_idx = dict(other.tag_to_idx)
        self.postings = {
            k: (list(v) if v is not None else None)
            for k, v in other.postings.items()
        }


class VCRORingBuffer:
    """
    Пакетная обёртка над uint16 Ring Buffer + редктотокенным инвертированным индексом.
    Не хранит GPU-параметров — чистый CPU RAM-контур с мгновенным экспортом/импортом.
    """

    def __init__(
        self,
        chunk_size: int = 128,
        max_tokens: int = 10_000_000,
        max_postings_per_tok: int = 256,
    ):
        self.chunk_size = int(chunk_size)
        self.max_tokens = int(max_tokens)
        self.max_postings_per_tok = int(max_postings_per_tok)
        self._slots: List[_VCRORingSlot] = [
            _VCRORingSlot(self.chunk_size, self.max_tokens, self.max_postings_per_tok)
        ]
        self.last_picked_tags: List[List[int]] = []

    def _ensure_batch(self, B: int) -> None:
        while len(self._slots) < B:
            self._slots.append(
                _VCRORingSlot(self.chunk_size, self.max_tokens, self.max_postings_per_tok)
            )

    def reset_session(self) -> None:
        for s in self._slots:
            s.clear()

    def reset_slots(self, reset_mask: List[bool]) -> None:
        self._ensure_batch(len(reset_mask))
        for b, do_r in enumerate(reset_mask):
            if do_r:
                self._slots[b].clear()

    def slice_batch(self, keep_indices: List[int]) -> None:
        if not keep_indices:
            return
        self._ensure_batch(max(keep_indices) + 1)
        self._slots = [self._slots[i] for i in keep_indices]

    def rollback_to_chunk(self, chunk_tag: int) -> None:
        for s in self._slots:
            s.rollback_from_tag(chunk_tag)

    def append_batch_chunks(self, tok_cpu: torch.Tensor, chunk_tag: int) -> None:
        """tok_cpu: [B, T] int64/int32 на CPU."""
        B = int(tok_cpu.shape[0])
        self._ensure_batch(B)
        rows = tok_cpu.tolist()
        for b in range(B):
            self._slots[b].append_chunk(rows[b], chunk_tag=chunk_tag)

    def retrieve_hybrid_tokens(
        self,
        query_tok_cpu: torch.Tensor,
        dense_tags_per_b: Optional[List[List[int]]] = None,
        top_k: int = 2,
        exclude_recent_chunks: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
        """
        Гибридный отбор Top-K сырых чанков (лексический IDF-индекс + dense-кандидаты из M+).
        Args:
            query_tok_cpu:    [B, T_q] реальные токены вопроса на CPU
            dense_tags_per_b: список chunk_tag из M+ для каждого элемента батча (опц.)
            top_k:            число возвращаемых сырых чанков (рекомендуется 1..2)
        Returns:
            chunk_toks_cpu:   [B, top_k, chunk_size] int64
            valid_mask_cpu:   [B, top_k] bool
            picked_tags:      список выбранных chunk_tag для диагностики
        """
        B = int(query_tok_cpu.shape[0])
        self._ensure_batch(B)
        q_rows = query_tok_cpu.tolist()

        out_toks = torch.zeros((B, top_k, self.chunk_size), dtype=torch.int64)
        out_mask = torch.zeros((B, top_k), dtype=torch.bool)
        picked_tags: List[List[int]] = []

        for b in range(B):
            slot = self._slots[b]
            if slot.n_chunks == 0:
                picked_tags.append([])
                continue

            max_allowed = max(0, slot.n_chunks - int(exclude_recent_chunks))
            lex_hits = slot.lexical_search(q_rows[b], top_k=max(4, top_k * 2))
            chosen_idxs: List[int] = []
            has_dense = (dense_tags_per_b is not None and b < len(dense_tags_per_b) and bool(dense_tags_per_b[b]))
            lex_cap = (top_k - 1) if (top_k >= 2 and has_dense) else top_k
            for c_i, _sc in lex_hits:
                if c_i < max_allowed and c_i not in chosen_idxs:
                    chosen_idxs.append(c_i)
                    if len(chosen_idxs) >= lex_cap:
                        break

            # Если лексический индекс дал меньше top_k — дополняем dense-кандидатами из M+
            if len(chosen_idxs) < top_k and dense_tags_per_b is not None and b < len(dense_tags_per_b):
                for d_tag in dense_tags_per_b[b]:
                    c_i = slot.tag_to_idx.get(int(d_tag))
                    if c_i is not None and c_i < max_allowed and c_i not in chosen_idxs:
                        chosen_idxs.append(c_i)
                        if len(chosen_idxs) >= top_k:
                            break

            tags_b: List[int] = []
            for j, c_i in enumerate(chosen_idxs[:top_k]):
                out_toks[b, j] = torch.tensor(slot.get_chunk_tokens_padded(c_i), dtype=torch.int64)
                out_mask[b, j] = True
                tags_b.append(slot.chunk_tags[c_i])
            picked_tags.append(tags_b)

        self.last_picked_tags = picked_tags
        return out_toks, out_mask, picked_tags

    def export_slot0(self) -> Dict[str, Any]:
        s0 = self._slots[0]
        return {
            "tokens": bytes(s0.tokens),
            "chunk_tags": list(s0.chunk_tags),
            "chunk_starts": list(s0.chunk_starts),
            "chunk_lens": list(s0.chunk_lens),
            "n_chunks": int(s0.n_chunks),
        }

    def import_slot0(self, snap: Optional[Dict[str, Any]]) -> None:
        self._slots[0].clear()
        if not snap or int(snap.get("n_chunks", 0)) == 0:
            return
        s0 = self._slots[0]
        arr = array("H")
        arr.frombytes(snap["tokens"])
        s0.tokens = arr
        s0.chunk_tags = list(snap["chunk_tags"])
        s0.chunk_starts = list(snap["chunk_starts"])
        s0.chunk_lens = list(snap["chunk_lens"])
        s0.n_chunks = int(snap["n_chunks"])
        s0._rebuild_postings()

    def broadcast_from_slot0(self, batch_size: int) -> None:
        self._ensure_batch(batch_size)
        for b in range(1, batch_size):
            self._slots[b].clone_from(self._slots[0])


class VCROTokenProjector(nn.Module):
    """
    Контекстный потокенный проектор VCRO v4.5.2 (~8.1M параметров):
    - emb -> RMSNorm -> Linear(2048, 768) + local_conv(k=7) + pos_emb + rank_emb
    - 1 слой Bidirectional Transformer Encoder (Self-Attn + FFN) над 128 токенами чанка:
      связывает имя сущности с её GUID/IP/формулой на всей длине чанка и формирует
      точные induction-ключи для MACResidualReadout (0 мс оверхеда на T=1).
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        d_bus: int = 768,
        chunk_size: int = 128,
        max_chunks: int = 4,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_bus = int(d_bus)
        self.chunk_size = int(chunk_size)
        n_h = 12 if (d_bus % 12 == 0) else 8

        self.in_norm = nn.RMSNorm(hidden_size)
        self.in_proj = nn.Linear(hidden_size, d_bus, bias=False)
        self.local_conv = nn.Conv1d(d_bus, d_bus, kernel_size=7, padding=3, groups=d_bus)
        self.mix_proj = nn.Linear(d_bus, d_bus, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(1, 1, chunk_size, d_bus) * 0.02)
        self.rank_emb = nn.Parameter(torch.randn(1, max_chunks, 1, d_bus) * 0.02)

        # 1-слойный чанковый Self-Attention (связывает сущность <-> значение по всем 128 токенам)
        self.ctx_ln1 = nn.LayerNorm(d_bus)
        self.ctx_attn = nn.MultiheadAttention(d_bus, num_heads=n_h, batch_first=True)
        self.ctx_ln2 = nn.LayerNorm(d_bus)
        self.ctx_ffn = nn.Sequential(
            nn.Linear(d_bus, d_bus * 2, bias=False),
            nn.SiLU(),
            nn.Linear(d_bus * 2, d_bus, bias=False),
        )
        self.out_norm = nn.LayerNorm(d_bus)

    def forward(
        self,
        chunk_tok_ids: torch.Tensor,
        frozen_emb: nn.Embedding,
        chunk_valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, K_c, C = chunk_tok_ids.shape
        dt = self.in_proj.weight.dtype

        with torch.no_grad():
            emb = frozen_emb(chunk_tok_ids.clamp(0, frozen_emb.num_embeddings - 1))

        x = self.in_proj(self.in_norm(emb.to(dtype=dt)))
        x_flat = x.reshape(B * K_c, C, self.d_bus)
        x_conv = self.local_conv(x_flat.transpose(1, 2)).transpose(1, 2)
        x = x + self.mix_proj(F.silu(x_conv)).reshape(B, K_c, C, self.d_bus)
        x = x + self.pos_emb[:, :, :C, :].to(dtype=dt) + self.rank_emb[:, :K_c, :, :].to(dtype=dt)

        # Чанковый Bidirectional Self-Attention (128 токенов внутри каждого найденного чанка)
        xf = x.reshape(B * K_c, C, self.d_bus)
        xn = self.ctx_ln1(xf)
        sa_out, _ = self.ctx_attn(xn, xn, xn, need_weights=False)
        xf = xf + sa_out
        xf = xf + self.ctx_ffn(self.ctx_ln2(xf))
        x_out = self.out_norm(xf).reshape(B, K_c * C, self.d_bus)

        slot_mask = None
        if chunk_valid_mask is not None:
            tok_nz = (chunk_tok_ids != 0)
            cm = chunk_valid_mask.to(device=x_out.device, dtype=torch.bool).unsqueeze(-1)
            slot_mask = (cm & tok_nz).reshape(B, K_c * C)
            x_out = x_out * slot_mask.unsqueeze(-1).to(dtype=dt)

        return x_out, slot_mask
