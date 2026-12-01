# =============================================================================
# СИМВОЛЬНЫЙ КОНТУР (СЛОИ 0-2 RWKV-7): TOKEN ROSA + DYNAMIC SESSION ENGRAM
# =============================================================================
# Обеспечивает точное воспроизведение чисел, формул, индексов и переменных
# поверх 16-битных ID токенов словаря RWKV World (65 536) без потерь BF16.
# Поддерживает:
#   - Token ROSA (на базе rosa_soft.RosaSam с нативным fallback + undo-log)
#   - Dynamic Session Engram (8-головая хеш-таблица N-грамм без lowercase/NFKC)
#   - Асинхронный фоновый опрос на CPU + клиппинг активаций
# =============================================================================
from __future__ import annotations

import math
import threading
from collections import deque
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import rosa_soft
    HAS_ROSA_SOFT = True
except ImportError:
    HAS_ROSA_SOFT = False


class _FallbackSuffixAutomaton:
    """
    Компактный суффиксный автомат (резервный CPU-движок при отсутствии rosa_soft._C)
    с поддержкой last_pos (свежее совпадение), occ_count (частота повтора),
    ограничения истории max_sam_tokens и журнала отмен undo-log.
    """
    def __init__(self, max_undo_chunks: int = 32, max_sam_tokens: int = 32768):
        self.max_undo_chunks = max_undo_chunks
        self.max_sam_tokens = max_sam_tokens
        self.reset()

    def reset(self):
        self.tokens: List[int] = []
        # Карта переходов: {state_id: {token_id: next_state}}
        self.next_map: List[Dict[int, int]] = [{}]
        self.link: List[int] = [-1]
        self.length: List[int] = [0]
        self.end_pos: List[int] = [-1]
        self.occ_count: List[int] = [0]
        self.last: int = 0
        self.undo_log: deque = deque(maxlen=self.max_undo_chunks)

    def checkpoint(self, chunk_tag: int):
        """Фиксирует контрольную точку перед записью чанка."""
        self.undo_log.append({
            "tag": chunk_tag,
            "num_tokens": len(self.tokens),
            "num_states": len(self.length),
            "last": self.last,
            "prev_updates": {},  # {state_id: (old_end_pos, old_occ_count)}
        })

    def rollback_to(self, chunk_tag: int) -> bool:
        """Откатывает автомат до указанной контрольной точки."""
        target_snap = None
        reverted_updates: List[Dict[int, Tuple[int, int]]] = []
        while self.undo_log:
            snap = self.undo_log.pop()
            reverted_updates.append(snap["prev_updates"])
            if snap["tag"] <= chunk_tag:
                target_snap = snap
                break
        if target_snap is None:
            return False
        n_tok = target_snap["num_tokens"]
        n_st = target_snap["num_states"]
        self.tokens = self.tokens[:n_tok]
        self.next_map = self.next_map[:n_st]
        self.link = self.link[:n_st]
        self.length = self.length[:n_st]
        self.end_pos = self.end_pos[:n_st]
        self.occ_count = self.occ_count[:n_st]
        self.last = target_snap["last"]
        for upd in reverted_updates:
            for st_id, (old_ep, old_occ) in upd.items():
                if st_id < n_st:
                    self.end_pos[st_id] = old_ep
                    self.occ_count[st_id] = old_occ
        # Очищаем переходы на удалённые состояния
        for d in self.next_map:
            stale = [k for k, v in d.items() if v >= n_st]
            for k in stale:
                del d[k]
        return True

    def _trim_history_if_needed(self):
        if self.max_sam_tokens > 0 and len(self.tokens) > self.max_sam_tokens:
            keep = self.max_sam_tokens // 2
            tail = self.tokens[-keep:]
            self.reset()
            for t in tail:
                self.step(t)

    def step(self, tok: int) -> Tuple[int, int, int]:
        """
        Добавляет токен t в автомат и возвращает:
          (pred_tok_last, match_len, occ_count)
        где pred_tok_last — предсказание по самому свежему прошлому совпадению (ep < pos).
        """
        self._trim_history_if_needed()
        pos = len(self.tokens)
        self.tokens.append(tok)

        # 1. Стандартное расширение SAM за O(1) амортизированно
        new_st = len(self.length)
        self.next_map.append({})
        self.link.append(0)
        self.length.append(self.length[self.last] + 1)
        self.end_pos.append(pos)
        self.occ_count.append(1)

        p = self.last
        while p != -1 and tok not in self.next_map[p]:
            self.next_map[p][tok] = new_st
            p = self.link[p]

        if p == -1:
            self.link[new_st] = 0
        else:
            q = self.next_map[p][tok]
            if self.length[p] + 1 == self.length[q]:
                self.link[new_st] = q
            else:
                clone = len(self.length)
                self.next_map.append(dict(self.next_map[q]))
                self.link.append(self.link[q])
                self.length.append(self.length[p] + 1)
                self.end_pos.append(self.end_pos[q])
                self.occ_count.append(self.occ_count[q])
                while p != -1 and self.next_map[p].get(tok) == q:
                    self.next_map[p][tok] = clone
                    p = self.link[p]
                self.link[q] = clone
                self.link[new_st] = clone

        self.last = new_st

        # 2. Ищем самое длинное прошлое совпадение суффикса по свежему end_pos (ep < pos)
        cur = self.link[self.last]
        pred_tok = -1
        match_len = 0
        occ = 0
        while cur > 0:
            ep = self.end_pos[cur]
            if 0 <= ep < pos:
                pred_tok = self.tokens[ep + 1]
                match_len = self.length[cur]
                occ = self.occ_count[cur]
                break
            cur = self.link[cur]

        # 3. Обновляем end_pos (last_pos) и occ_count вверх по суффиксным ссылкам
        snap_upd = self.undo_log[-1]["prev_updates"] if self.undo_log else None
        u = self.link[self.last]
        steps = 0
        while u > 0 and steps < 32:
            if snap_upd is not None and u not in snap_upd:
                snap_upd[u] = (self.end_pos[u], self.occ_count[u])
            self.end_pos[u] = pos
            self.occ_count[u] += 1
            u = self.link[u]
            steps += 1

        return pred_tok, match_len, occ


class TokenRosaModule(nn.Module):
    """
    Дискретный суффиксный автомат Token ROSA (слои 0-2 RWKV-7).
    Использует C++17 RosaSam из rosa_soft (если скомпилирован) или нативный SAM с undo-log.
    Встраивает найденный токен в скрытое состояние через вентиль, зависящий от длины совпадения L_match:
      - При L_match == 0 поправка строго равна 0.
      - Клиппинг активаций (deepembed_clamp=4.0) предотвращает градиентные взрывы.
    """
    def __init__(
        self,
        vocab_size: int = 65536,
        hidden_size: int = 2048,
        embed_dim: int = 128,
        deepembed_clamp: float = 4.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.deepembed_clamp = deepembed_clamp

        # Компактные эмбеддинги предсказанного ROSA-токена и проекция в hidden_size
        self.rosa_embed = nn.Embedding(vocab_size, embed_dim)
        self.in_proj = nn.Linear(hidden_size, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, hidden_size, bias=False)
        # Разбиваем седловую точку: малый шум вместо нулей, старт гейта приглушён через len_bias=-2.5
        nn.init.normal_(self.out_proj.weight, std=1e-3)
        # Ссылка на замороженный rwkv.emb хранится в списке, чтобы не дублировать в state_dict()
        self._frozen_emb_ref: List[nn.Module] = []
        # Параметры вентиля: sigmoid((0.05 + softplus(len_gain)) * log1p(L) - softplus(occ_scale) * log1p(occ) + len_bias)
        self.len_gain = nn.Parameter(torch.tensor(0.5))
        self.len_bias = nn.Parameter(torch.tensor(-2.5))
        self.occ_scale = nn.Parameter(torch.tensor(0.25))
        self.last_match_lens: Optional[torch.Tensor] = None

        self._sams: List[_FallbackSuffixAutomaton] = []
        self._native_sam = rosa_soft.RosaSam(num_heads=1, symbol_bits=16) if HAS_ROSA_SOFT else None
        self._lock = threading.Lock()

    def set_frozen_embed(self, emb: nn.Module):
        """Привязывает замороженную таблицу эмбеддингов RWKV-7 и отключает градиенты у неиспользуемой rosa_embed."""
        self._frozen_emb_ref = [emb]
        self.rosa_embed.requires_grad_(False)

    def reset_session(self):
        with self._lock:
            self._sams.clear()
            if self._native_sam is not None:
                self._native_sam.reset()

    def reset_slots(self, reset_mask: List[bool]):
        """Сбрасывает автоматы только для элементов батча с reset_mask[b] == True."""
        with self._lock:
            for b, do_reset in enumerate(reset_mask):
                if do_reset and b < len(self._sams):
                    self._sams[b].reset()

    def slice_batch(self, keep_indices: List[int]):
        with self._lock:
            if self._sams:
                self._sams = [self._sams[i] for i in keep_indices if i < len(self._sams)]

    def rollback_session(self, chunk_tag: int):
        """Откатывает состояние автомата до контрольной точки."""
        with self._lock:
            for sam in self._sams:
                sam.rollback_to(chunk_tag)

    def query_and_update_cpu(
        self,
        token_ids: torch.Tensor,
        chunk_tag: int = 0,
        tok_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Выполняет шаг суффиксного автомата на CPU для батча [B, T].
        Возвращает:
          pred_tokens: [B, T] int64 (0 если не найдено)
          match_lens: [B, T] float32 (0.0 если не найдено)
          occ_counts: [B, T] float32 (0.0 если не найдено)
        """
        if tok_cpu is None:
            tok_cpu = token_ids.detach().to("cpu", dtype=torch.int64)
        B, T = tok_cpu.shape
        pred_out = torch.zeros((B, T), dtype=torch.int64)
        len_out = torch.zeros((B, T), dtype=torch.float32)
        occ_out = torch.zeros((B, T), dtype=torch.float32)

        with self._lock:
            while len(self._sams) < B:
                self._sams.append(_FallbackSuffixAutomaton(max_undo_chunks=32))

            for b in range(B):
                sam = self._sams[b]
                sam.checkpoint(chunk_tag)
                row = tok_cpu[b].tolist()
                for t, tok in enumerate(row):
                    p_tok, m_len, m_occ = sam.step(int(tok))
                    if p_tok >= 0 and m_len > 0:
                        pred_out[b, t] = p_tok
                        len_out[b, t] = float(m_len)
                        occ_out[b, t] = float(m_occ)

        return pred_out, len_out, occ_out

    def forward(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        chunk_tag: int = 0,
        tok_cpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Синхронное или предзагруженное добавление ROSA-подсказки в скрытое состояние [B, T, 2048].
        """
        pred_tokens, match_lens, occ_counts = self.query_and_update_cpu(token_ids, chunk_tag=chunk_tag, tok_cpu=tok_cpu)
        pred_tokens = pred_tokens.to(device=hidden.device, non_blocking=True)
        match_lens = match_lens.to(device=hidden.device, dtype=torch.float32, non_blocking=True)
        occ_counts = occ_counts.to(device=hidden.device, dtype=torch.float32, non_blocking=True)
        self.last_match_lens = match_lens.detach()

        # Эмбеддинги: предпочитаем замороженный rwkv.emb + обучаемый in_proj, иначе fallback на rosa_embed
        proj_dtype = self.in_proj.weight.dtype
        if self._frozen_emb_ref:
            with torch.no_grad():
                tok_emb = self._frozen_emb_ref[0](pred_tokens)
            emb = self.in_proj(tok_emb.to(dtype=proj_dtype)).clamp(
                -self.deepembed_clamp, self.deepembed_clamp
            )
        else:
            emb = self.rosa_embed(pred_tokens).to(dtype=proj_dtype).clamp(-self.deepembed_clamp, self.deepembed_clamp)
        delta = self.out_proj(emb)

        # Зависящий от L_match и occ_count вентиль (в float32, без сжатия 0.25* и без BF16 ULP Stall)
        has_match = (match_lens >= 2.0).to(dtype=torch.float32)
        eff_gain = 0.05 + F.softplus(self.len_gain.float())
        eff_occ = F.softplus(self.occ_scale.float())
        gate = torch.sigmoid(
            eff_gain * torch.log1p(match_lens) - eff_occ * torch.log1p(occ_counts) + self.len_bias.float()
        ) * has_match
        add_term = (gate.unsqueeze(-1) * delta.float()).to(dtype=hidden.dtype)
        return hidden + add_term


class DynamicSessionEngram(nn.Module):
    """
    Динамическая 8-головая хеш-таблица N-грамм (n=2, 3) в CPU RAM (64K-256K слотов).
    Ключевые инварианты математического контура:
      - Обнуляется перед каждой новой сессией (или откатывается по списку N-грамм).
      - Приведение к нижнему регистру и NFKC-нормализация ОТКЛЮЧЕНЫ (x != X).
      - Асинхронная предзагрузка с CPU без блокировки GPU.
    """
    def __init__(
        self,
        num_slots: int = 65536,
        num_heads: int = 8,
        engram_dim: int = 256,
        hidden_size: int = 2048,
        key_clamp: float = 12.0,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.engram_dim = engram_dim
        self.hidden_size = hidden_size
        self.key_clamp = key_clamp

        # Независимые таблицы в CPU RAM (BF16) для каждого слота батча b (ленивое выделение)
        # Основная self.table сохраняется как alias для b=0 (обратная совместимость)
        self.table = torch.zeros((num_slots, engram_dim), dtype=torch.bfloat16, device="cpu")
        self._tables: List[torch.Tensor] = [self.table]
        # Проекция извлечённого вектора в скрытое пространство RWKV-7 и обратно для записи
        self.read_proj = nn.Linear(engram_dim, hidden_size, bias=False)
        self.write_proj = nn.Linear(hidden_size, engram_dim, bias=False)
        self.key_proj = nn.Linear(engram_dim, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

        # Мультипликативные простые соли для 8 голов хеширования (храним строго на CPU без GPU->CPU копий)
        self._hash_salts_cpu = torch.tensor(
            [1315423911, 2654435761, 2246822519, 3266489917,
             668265263, 374761393, 1597334677, 2971215073],
            dtype=torch.int64,
            device="cpu",
        )
        self._history_slots_per_b: List[Dict[int, List[int]]] = [{}]
        self._history_slots = self._history_slots_per_b[0]
        self._prev_tokens_per_b: List[Optional[torch.Tensor]] = [None]
        self._pending_writes: List[Tuple[torch.Tensor, torch.Tensor]] = []
        # GPU-буфер живых записей текущего TBPTT-окна (для градиента в write_proj)
        self._win_slots_gpu: List[Optional[torch.Tensor]] = [None]
        self._win_vecs_gpu: List[Optional[torch.Tensor]] = [None]
        self._lock = threading.Lock()

    def _ensure_batch_slots(self, batch_size: int):
        while len(self._tables) < batch_size:
            self._tables.append(torch.zeros((self.num_slots, self.engram_dim), dtype=torch.bfloat16, device="cpu"))
            self._history_slots_per_b.append({})
            self._prev_tokens_per_b.append(None)
            self._win_slots_gpu.append(None)
            self._win_vecs_gpu.append(None)

    def set_frozen_embed(self, emb: nn.Module):
        """Привязывает замороженную таблицу эмбеддингов RWKV-7 без регистрации в state_dict."""
        self._frozen_emb_ref = [emb]

    def detach_session(self):
        """Сбрасывает граф окна для GPU-кэша записей, сохраняя CPU-таблицу сессии."""
        for i in range(len(self._win_slots_gpu)):
            self._win_slots_gpu[i] = None
            self._win_vecs_gpu[i] = None

    def reset_session(self):
        with self._lock:
            for tbl in self._tables:
                tbl.zero_()
            for hs in self._history_slots_per_b:
                hs.clear()
            for i in range(len(self._prev_tokens_per_b)):
                self._prev_tokens_per_b[i] = None
            for i in range(len(self._win_slots_gpu)):
                self._win_slots_gpu[i] = None
                self._win_vecs_gpu[i] = None
            self._pending_writes.clear()

    def reset_slots(self, reset_mask: List[bool]):
        """Сбрасывает таблицы и N-граммный кеш только для указанных слотов батча."""
        with self._lock:
            self._ensure_batch_slots(len(reset_mask))
            for b, do_reset in enumerate(reset_mask):
                if do_reset:
                    self._tables[b].zero_()
                    self._history_slots_per_b[b].clear()
                    self._prev_tokens_per_b[b] = None
                    self._win_slots_gpu[b] = None
                    self._win_vecs_gpu[b] = None

    def slice_batch(self, keep_indices: List[int]):
        if not keep_indices:
            return
        with self._lock:
            self._ensure_batch_slots(max(keep_indices) + 1)
            new_tables = [self._tables[i].clone() for i in keep_indices]
            self.table.copy_(new_tables[0])
            self._tables = [self.table] + new_tables[1:]
            self._history_slots_per_b = [self._history_slots_per_b[i] for i in keep_indices]
            self._history_slots = self._history_slots_per_b[0]
            self._prev_tokens_per_b = [self._prev_tokens_per_b[i] for i in keep_indices]
            self._win_slots_gpu = [self._win_slots_gpu[i] for i in keep_indices]
            self._win_vecs_gpu = [self._win_vecs_gpu[i] for i in keep_indices]

    def _compute_ngram_slots(self, token_ids_cpu: torch.Tensor) -> torch.Tensor:
        """Вычисляет индексы 8 голов для биграмм/триграмм по точным 16-битным ID (без lowercase/NFKC)."""
        B, T = token_ids_cpu.shape
        self._ensure_batch_slots(B)
        out_slots = []
        for b in range(B):
            row = token_ids_cpu[b : b + 1]
            prev = self._prev_tokens_per_b[b]
            combined = torch.cat([prev, row], dim=1) if prev is not None else row
            self._prev_tokens_per_b[b] = combined[:, -2:].detach().clone()

            t_cur = combined
            t_prev1 = F.pad(combined, (1, 0), value=0)[:, :-1]
            t_prev2 = F.pad(combined, (2, 0), value=0)[:, :-2]
            base_hash = ((t_prev2 * 1000003) ^ (t_prev1 * 65537) ^ t_cur)[:, -T:]
            salts = self._hash_salts_cpu.view(1, 1, self.num_heads)
            out_slots.append(((base_hash.unsqueeze(-1) * salts) >> 16).abs() % self.num_slots)
        return torch.cat(out_slots, dim=0)  # [B, T, 8]

    def prefetch_and_update(
        self,
        token_ids: torch.Tensor,
        hidden: torch.Tensor,
        chunk_tag: int = 0,
        tok_cpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Предзагружает N-граммы с CPU, подмешивает в hidden и обновляет таблицу сессии.
        """
        if tok_cpu is None:
            tok_cpu = token_ids.detach().to("cpu", dtype=torch.int64)
        slots_dev = self._compute_ngram_slots(tok_cpu)  # [B, T, 8] на CPU

        B = hidden.shape[0]
        track_history = self.training
        with self._lock:
            # Изолированное чтение 8 голов для каждого слота батча b -> [B, T, engram_dim]
            retrieved_list = []
            for b in range(B):
                retrieved_list.append(self._tables[b][slots_dev[b]].mean(dim=1))
                if track_history:
                    self._history_slots_per_b[b][chunk_tag] = slots_dev[b].reshape(-1).unique().tolist()
            retrieved_cpu = torch.stack(retrieved_list, dim=0)

        proj_dtype = self.read_proj.weight.dtype
        retrieved = retrieved_cpu.to(device=hidden.device, dtype=proj_dtype, non_blocking=True)

        # Прямой градиентный мост (Straight-Through) для совпавших триграмм внутри TBPTT-окна,
        # чтобы write_proj и ранние слои получали честный градиент от LM loss (коэффициент 0.5 от EMA)
        grad_active = self.training and torch.is_grad_enabled() and self.write_proj.weight.requires_grad
        slots_gpu = slots_dev.to(device=hidden.device, non_blocking=True) if grad_active else None
        if grad_active:
            retrieved_live = []
            for b in range(B):
                r_b = retrieved[b]
                prev_s = self._win_slots_gpu[b]
                prev_v = self._win_vecs_gpu[b]
                if prev_s is not None and prev_v is not None and prev_s.shape[0] > 0:
                    cur_s = slots_gpu[b]  # [T, 8]
                    # Проверяем совпадение сразу по 2 головам (0 и 1), чтобы исключить ложные коллизии
                    match = (cur_s[:, 0:1] == prev_s[:, 0].unsqueeze(0))
                    if self.num_heads > 1:
                        match = match & (cur_s[:, 1:2] == prev_s[:, 1].unsqueeze(0))
                    has_m = match.any(dim=1)
                    if has_m.any():
                        idx_arange = torch.arange(prev_s.shape[0], device=hidden.device).unsqueeze(0)
                        last_idx = (match.to(torch.int64) * (idx_arange + 1)).argmax(dim=1)
                        matched_v = prev_v[last_idx].to(dtype=proj_dtype)  # [T, engram_dim]
                        live_bridge = 0.5 * (matched_v - matched_v.detach()) * has_m.unsqueeze(-1).to(dtype=proj_dtype)
                        r_b = r_b + live_bridge
                retrieved_live.append(r_b)
            retrieved = torch.stack(retrieved_live, dim=0)

        # Context-Aware Gating (DeepSeek Engram): подавляет шум от коллизий/полисемии относительно h_t
        key = self.key_proj(retrieved)
        hidden_p = hidden.to(dtype=proj_dtype)
        norm_h = hidden_p * torch.rsqrt(hidden_p.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dtype=proj_dtype)
        norm_k = key * torch.rsqrt(key.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dtype=proj_dtype)
        ctx_raw = (norm_h * norm_k).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        ctx_gate = torch.sigmoid(ctx_raw.abs().clamp_min(1e-6).sqrt() * ctx_raw.sign()).to(dtype=proj_dtype)

        # Клиппинг ключей/активаций (key-clamp=12.0)
        delta = ctx_gate * self.read_proj(retrieved).clamp(-self.key_clamp, self.key_clamp)
        g = torch.tanh(self.gate.float()).to(dtype=proj_dtype)
        out_hidden = hidden + (g * delta).to(dtype=hidden.dtype)

        # Обновляем ВСЕ 8 голов таблицы (write_proj с градиентом на обучении)
        if grad_active:
            write_vec = self.write_proj(hidden_p).clamp(-self.key_clamp, self.key_clamp)
            for b in range(B):
                if self._win_slots_gpu[b] is None:
                    self._win_slots_gpu[b] = slots_gpu[b].detach()
                    self._win_vecs_gpu[b] = write_vec[b]
                else:
                    self._win_slots_gpu[b] = torch.cat([self._win_slots_gpu[b], slots_gpu[b].detach()], dim=0)[-384:]
                    self._win_vecs_gpu[b] = torch.cat([self._win_vecs_gpu[b], write_vec[b]], dim=0)[-384:]
        else:
            with torch.no_grad():
                write_vec = self.write_proj(hidden.detach()).clamp(-self.key_clamp, self.key_clamp)

        with torch.no_grad():
            if (not self.training) and token_ids.shape[1] == 1 and B == 1:
                all_slots = slots_dev[0].reshape(-1)
                all_vecs = write_vec.reshape(1, self.engram_dim).expand(self.num_heads, -1)
                self._pending_writes.append((all_slots, all_vecs))
                if len(self._pending_writes) >= 16:
                    p_slots = torch.cat([s for s, _ in self._pending_writes], dim=0)
                    p_vecs = torch.cat([v for _, v in self._pending_writes], dim=0).to(
                        device="cpu", dtype=self.table.dtype
                    )
                    self._pending_writes.clear()
                    with self._lock:
                        self._tables[0][p_slots] = 0.5 * self._tables[0][p_slots] + 0.5 * p_vecs
            else:
                write_cpu = write_vec.detach().to(device="cpu", dtype=self.table.dtype)
                with self._lock:
                    for b in range(B):
                        ps_all = slots_dev[b].reshape(-1)  # [T * 8]
                        w_all = write_cpu[b].unsqueeze(1).expand(-1, self.num_heads, -1).reshape(-1, self.engram_dim)
                        self._tables[b][ps_all] = 0.5 * self._tables[b][ps_all] + 0.5 * w_all

        return out_hidden

    def rollback_chunk(self, chunk_tag: int):
        """Очищает затронутые N-граммы в таблице Dynamic Session Engram при откате."""
        with self._lock:
            for b, hs in enumerate(self._history_slots_per_b):
                slots = hs.pop(chunk_tag, None)
                if slots:
                    idx = torch.tensor(slots, dtype=torch.int64)
                    self._tables[b][idx] = 0


class SymbolicMemoryContour(nn.Module):
    """
    Объединённый символьный контур (слои 0-2 RWKV-7): Token ROSA + Dynamic Session Engram.
    """
    def __init__(self, vocab_size: int = 65536, hidden_size: int = 2048):
        super().__init__()
        self.rosa = TokenRosaModule(vocab_size=vocab_size, hidden_size=hidden_size)
        self.engram = DynamicSessionEngram(hidden_size=hidden_size)

    def set_frozen_embed(self, emb: nn.Module):
        """Привязывает замороженную таблицу эмбеддингов RWKV-7 без регистрации в state_dict."""
        self._frozen_emb_ref = [emb]

    def reset_session(self):
        self.rosa.reset_session()
        self.engram.reset_session()

    def reset_slots(self, reset_mask: List[bool]):
        self.rosa.reset_slots(reset_mask)
        self.engram.reset_slots(reset_mask)

    def slice_batch(self, keep_indices: List[int]):
        self.rosa.slice_batch(keep_indices)
        self.engram.slice_batch(keep_indices)

    def rollback_to_chunk(self, chunk_tag: int):
        self.rosa.rollback_session(chunk_tag)
        self.engram.rollback_chunk(chunk_tag)

    def forward(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        chunk_tag: int = 0,
    ) -> torch.Tensor:
        # Единый перенос token_ids на CPU для обоих модулей (ROSA + Engram)
        tok_cpu = token_ids.detach().to("cpu", dtype=torch.int64)
        hidden = self.rosa(hidden, token_ids, chunk_tag=chunk_tag, tok_cpu=tok_cpu)
        hidden = self.engram.prefetch_and_update(token_ids, hidden, chunk_tag=chunk_tag, tok_cpu=tok_cpu)
        return hidden
