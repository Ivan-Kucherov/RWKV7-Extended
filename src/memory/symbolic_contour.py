# src\memory\symbolic_contour.py
# symbolic_contour.py
# =============================================================================
# СИМВОЛЬНЫЙ КОНТУР v3.0 (СЛОИ 0-2 RWKV-7): TOKEN ROSA + DYNAMIC SESSION ENGRAM
# Исправления под 10-100M токенов:
#   - Bloom-фильтр индексируется по полному base_hash ДО % num_slots (100% ёмкости)
#   - История ROSA хранится в array('H') (~200 МБ на 100M вместо 3.6 ГБ)
#   - Параметризуемые профили Engram (train: 256K/4h, 10M: 4M/2h, 100M: 16M/2h)
#   - Экспорт/импорт активных слотов работает независимо от enable_undo_log
# =============================================================================
from __future__ import annotations

import math
import threading
from array import array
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

_SYM_CPU_FAST_STATE: Dict[str, Any] = {"loaded": False, "mod": None}


def _get_symbolic_cpu_fast():
    if _SYM_CPU_FAST_STATE["loaded"]:
        return _SYM_CPU_FAST_STATE["mod"]
    _SYM_CPU_FAST_STATE["loaded"] = True
    import os
    from torch.utils.cpp_extension import load as _cpp_load
    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cpp_path = os.path.join(root_dir, "rwkv_cuda", "symbolic_cpu_fast.cpp")
    if not os.path.exists(cpp_path):
        return None
    try:
        cflags = ["/O2", "/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH=1", "/Zc:preprocessor", "/permissive"] if os.name == "nt" else ["-O3", "-std=c++17"]
        _SYM_CPU_FAST_STATE["mod"] = _cpp_load(
            name="symbolic_cpu_fast_lib",
            sources=[cpp_path],
            extra_cflags=cflags,
            is_python_module=True,
            verbose=False,
        )
    except Exception:
        _SYM_CPU_FAST_STATE["mod"] = None
    return _SYM_CPU_FAST_STATE["mod"]


class _FallbackSuffixAutomaton:
    """Резервный CPU-автомат с array('H') для токенов и отключаемым undo-log."""
    def __init__(self, max_undo_chunks: int = 32, max_sam_tokens: int = 0, enable_undo_log: bool = True):
        self.max_undo_chunks = max_undo_chunks
        self.max_sam_tokens = max_sam_tokens
        self.enable_undo_log = enable_undo_log
        self.reset()

    def reset(self):
        self.tokens = array("H")
        self.next_map: List[Dict[int, int]] = [{}]
        self.link: List[int] = [-1]
        self.length: List[int] = [0]
        self.end_pos: List[int] = [-1]
        self.occ_count: List[int] = [0]
        self.last: int = 0
        self.undo_log: deque = deque(maxlen=self.max_undo_chunks)
        self._last_chk_tag: Optional[int] = None

    def checkpoint(self, chunk_tag: int):
        if not self.enable_undo_log:
            return
        if self._last_chk_tag == chunk_tag and self.undo_log:
            return
        self._last_chk_tag = chunk_tag
        self.undo_log.append({
            "tag": chunk_tag,
            "num_tokens": len(self.tokens),
            "num_states": len(self.length),
            "last": self.last,
            "prev_updates": {},
        })

    def rollback_to(self, chunk_tag: int) -> bool:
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
        del self.tokens[n_tok:]
        self.next_map = self.next_map[:n_st]
        self.link = self.link[:n_st]
        self.length = self.length[:n_st]
        self.end_pos = self.end_pos[:n_st]
        self.occ_count = self.occ_count[:n_st]
        self.last = target_snap["last"]
        self._last_chk_tag = self.undo_log[-1]["tag"] if self.undo_log else None
        for upd in reverted_updates:
            for st_id, (old_ep, old_occ) in upd.items():
                if st_id < n_st:
                    self.end_pos[st_id] = old_ep
                    self.occ_count[st_id] = old_occ
        for d in self.next_map:
            stale = [k for k, v in d.items() if v >= n_st]
            for k in stale:
                del d[k]
        return True

    def _trim_history_if_needed(self):
        if self.max_sam_tokens > 0 and len(self.tokens) > self.max_sam_tokens:
            keep = self.max_sam_tokens // 2
            tail = list(self.tokens[-keep:])
            self.reset()
            for t in tail:
                self.step(t)

    def step(self, tok: int) -> Tuple[int, int, int]:
        if self.max_sam_tokens > 0:
            self._trim_history_if_needed()
        tok = int(tok) & 0xFFFF
        tokens = self.tokens
        next_map = self.next_map
        link = self.link
        length = self.length
        end_pos = self.end_pos
        occ_count = self.occ_count

        pos = len(tokens)
        tokens.append(tok)

        new_st = len(length)
        next_map.append({})
        link.append(0)
        length.append(length[self.last] + 1)
        end_pos.append(pos)
        occ_count.append(1)

        p = self.last
        while p != -1 and tok not in next_map[p]:
            next_map[p][tok] = new_st
            p = link[p]

        if p == -1:
            link[new_st] = 0
        else:
            q = next_map[p][tok]
            if length[p] + 1 == length[q]:
                link[new_st] = q
            else:
                clone = len(length)
                next_map.append(next_map[q].copy())
                link.append(link[q])
                length.append(length[p] + 1)
                end_pos.append(end_pos[q])
                occ_count.append(occ_count[q])
                while p != -1 and next_map[p].get(tok) == q:
                    next_map[p][tok] = clone
                    p = link[p]
                link[q] = clone
                link[new_st] = clone

        self.last = new_st

        cur = link[new_st]
        pred_tok = -1
        match_len = 0
        occ = 0
        while cur > 0:
            ep = end_pos[cur]
            if 0 <= ep < pos:
                pred_tok = tokens[ep + 1]
                match_len = length[cur]
                occ = occ_count[cur]
                break
            cur = link[cur]

        snap_upd = self.undo_log[-1]["prev_updates"] if (self.enable_undo_log and self.undo_log) else None
        u = link[new_st]
        steps = 0
        if snap_upd is None:
            while u > 0 and steps < 32:
                end_pos[u] = pos
                occ_count[u] += 1
                u = link[u]
                steps += 1
        else:
            while u > 0 and steps < 32:
                if u not in snap_upd:
                    snap_upd[u] = (end_pos[u], occ_count[u])
                end_pos[u] = pos
                occ_count[u] += 1
                u = link[u]
                steps += 1

        return pred_tok, match_len, occ


class TokenRosaModule(nn.Module):
    """
    Дискретный суффиксный автомат Token ROSA (слои 0-2 RWKV-7) с поддержкой C++17 rosa_soft
    и компактным буфером array('H') для контекстов до 100M токенов.
    """
    def __init__(
        self,
        vocab_size: int = 65536,
        hidden_size: int = 2048,
        embed_dim: int = 128,
        deepembed_clamp: float = 4.0,
        max_native_rollback_replay: int = 131072,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.deepembed_clamp = deepembed_clamp
        self.max_native_rollback_replay = int(max_native_rollback_replay)

        self.rosa_embed = nn.Embedding(vocab_size, embed_dim)
        self.in_proj = nn.Linear(hidden_size, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, hidden_size, bias=False)
        nn.init.normal_(self.out_proj.weight, std=1e-3)
        self._frozen_emb_ref: List[nn.Module] = []

        self.len_gain = nn.Parameter(torch.tensor(0.5))
        self.len_bias = nn.Parameter(torch.tensor(-2.5))
        self.occ_scale = nn.Parameter(torch.tensor(0.25))
        self.last_match_lens: Optional[torch.Tensor] = None

        self.enable_undo_log: bool = True
        self._sams: List[_FallbackSuffixAutomaton] = []
        self._native_sams: List[Any] = []
        self._native_tokens: List[array] = []
        self._native_undo: List[deque] = []
        self._native_sam = rosa_soft.RosaSam(num_heads=1, symbol_bits=16) if HAS_ROSA_SOFT else None
        self._native_supported: Optional[bool] = None
        self._pin_bufs: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None
        self._pin_b: int = 0
        self._pin_idx: int = 0
        self._lock = threading.Lock()

    def set_frozen_embed(self, emb: nn.Module):
        self._frozen_emb_ref = [emb]
        self.rosa_embed.requires_grad_(False)

    def _get_t1_bufs(self, B: int, use_cuda: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._pin_bufs is None or self._pin_b != B:
            self._pin_b = B
            self._pin_bufs = []
            for _ in range(2):
                p = torch.zeros((B, 1), dtype=torch.int64)
                l = torch.zeros((B, 1), dtype=torch.float32)
                o = torch.zeros((B, 1), dtype=torch.float32)
                if use_cuda:
                    p, l, o = p.pin_memory(), l.pin_memory(), o.pin_memory()
                self._pin_bufs.append((p, l, o))
        self._pin_idx ^= 1
        p, l, o = self._pin_bufs[self._pin_idx]
        p.zero_()
        l.zero_()
        o.zero_()
        return p, l, o

    def _native_step_token(self, nsam: Any, tok: int) -> Tuple[int, int, int]:
        if hasattr(nsam, "step"):
            res = nsam.step(int(tok))
        elif hasattr(nsam, "append"):
            res = nsam.append(int(tok))
        elif hasattr(nsam, "update"):
            res = nsam.update(int(tok))
        else:
            raise AttributeError("RosaSam has no step/append/update")
        if isinstance(res, tuple):
            if len(res) >= 3:
                return int(res[0]), int(res[1]), int(res[2])
            if len(res) == 2:
                return int(res[0]), int(res[1]), 1
        return int(res), (1 if int(res) >= 0 else 0), 1

    def reset_session(self):
        with self._lock:
            self._sams.clear()
            for nsam in self._native_sams:
                nsam.reset()
            self._native_sams.clear()
            self._native_tokens.clear()
            self._native_undo.clear()
            if self._native_sam is not None:
                self._native_sam.reset()

    def reset_slots(self, reset_mask: List[bool]):
        with self._lock:
            for b, do_reset in enumerate(reset_mask):
                if not do_reset:
                    continue
                if b < len(self._sams):
                    self._sams[b].reset()
                if b < len(self._native_sams):
                    self._native_sams[b].reset()
                    self._native_tokens[b] = array("H")
                    self._native_undo[b].clear()

    def slice_batch(self, keep_indices: List[int]):
        with self._lock:
            if self._sams:
                self._sams = [self._sams[i] for i in keep_indices if i < len(self._sams)]
            if self._native_sams:
                self._native_sams = [self._native_sams[i] for i in keep_indices if i < len(self._native_sams)]
                self._native_tokens = [self._native_tokens[i] for i in keep_indices if i < len(self._native_tokens)]
                self._native_undo = [self._native_undo[i] for i in keep_indices if i < len(self._native_undo)]

    def export_tokens(self) -> List[List[int]]:
        with self._lock:
            if self._native_tokens:
                return [list(arr) for arr in self._native_tokens]
            return [list(sam.tokens) for sam in self._sams]

    def import_tokens(self, token_rows: List[List[int]]) -> None:
        self.reset_session()
        if not token_rows:
            return
        with self._lock:
            if HAS_ROSA_SOFT and self._native_supported is not False:
                try:
                    for b, row in enumerate(token_rows):
                        ns = (
                            self._native_sam
                            if (b == 0 and self._native_sam is not None)
                            else rosa_soft.RosaSam(num_heads=1, symbol_bits=16)
                        )
                        ns.reset()
                        arr = array("H")
                        for tk in row:
                            t16 = int(tk) & 0xFFFF
                            arr.append(t16)
                            self._native_step_token(ns, t16)
                        self._native_sams.append(ns)
                        self._native_tokens.append(arr)
                        self._native_undo.append(deque(maxlen=32))
                    self._native_supported = True
                    return
                except Exception:
                    self._native_supported = False
                    self._native_sams.clear()
                    self._native_tokens.clear()
                    self._native_undo.clear()

            for row in token_rows:
                sam = _FallbackSuffixAutomaton(max_undo_chunks=32, max_sam_tokens=0, enable_undo_log=self.enable_undo_log)
                for tk in row:
                    sam.step(int(tk))
                self._sams.append(sam)

    def get_slot_token_len(self, slot_b: int = 0) -> int:
        with self._lock:
            if slot_b < len(self._native_tokens):
                return len(self._native_tokens[slot_b])
            if slot_b < len(self._sams):
                return len(self._sams[slot_b].tokens)
            return 0

    def trim_slot_to_len(self, slot_b: int, target_len: int) -> None:
        """Точный откат слота ROSA к длине target_len после частичного принятия спекулятивного драфта."""
        with self._lock:
            if slot_b < len(self._native_sams):
                arr = self._native_tokens[slot_b]
                if len(arr) <= target_len:
                    return
                del arr[target_len:]
                if hasattr(self._native_sams[slot_b], "rollback_to"):
                    self._native_sams[slot_b].rollback_to(target_len)
                else:
                    start_i = max(0, len(arr) - self.max_native_rollback_replay)
                    self._native_sams[slot_b].reset()
                    for tk in arr[start_i:]:
                        self._native_step_token(self._native_sams[slot_b], tk)
                return
            if slot_b < len(self._sams):
                sam = self._sams[slot_b]
                if len(sam.tokens) <= target_len:
                    return
                kept = list(sam.tokens[:target_len])
                sam.reset()
                for tk in kept:
                    sam.step(tk)

    def rollback_session(self, chunk_tag: int):
        """Откат автомата: на сверхдлинном контексте C++ пересобирает только хвост до max_native_rollback_replay."""
        with self._lock:
            for sam in self._sams:
                sam.rollback_to(chunk_tag)
            for b in range(len(self._native_sams)):
                ulog = self._native_undo[b]
                target_len = None
                while ulog:
                    tag_i, n_tok_i = ulog.pop()
                    if tag_i <= chunk_tag:
                        target_len = n_tok_i
                        break
                if target_len is not None:
                    del self._native_tokens[b][target_len:]
                    if hasattr(self._native_sams[b], "rollback_to"):
                        self._native_sams[b].rollback_to(target_len)
                    else:
                        # Защита от зависания на 100M токенах: пересобираем окно последних max_native_rollback_replay
                        start_i = max(0, len(self._native_tokens[b]) - self.max_native_rollback_replay)
                        self._native_sams[b].reset()
                        for tk in self._native_tokens[b][start_i:]:
                            self._native_step_token(self._native_sams[b], tk)

    def query_and_update_cpu(
        self,
        token_ids: torch.Tensor,
        chunk_tag: int = 0,
        tok_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        if tok_cpu is None:
            tok_cpu = token_ids.detach().to("cpu", dtype=torch.int64)
        B, T = tok_cpu.shape
        if T == 1:
            pred_out, len_out, occ_out = self._get_t1_bufs(B, use_cuda=token_ids.is_cuda)
        else:
            pred_out = torch.zeros((B, T), dtype=torch.int64)
            len_out = torch.zeros((B, T), dtype=torch.float32)
            occ_out = torch.zeros((B, T), dtype=torch.float32)

        any_match = False
        rows = tok_cpu.tolist()

        with self._lock:
            if HAS_ROSA_SOFT and self._native_supported is not False:
                try:
                    while len(self._native_sams) < B:
                        ns = (
                            self._native_sam
                            if (len(self._native_sams) == 0 and self._native_sam is not None)
                            else rosa_soft.RosaSam(num_heads=1, symbol_bits=16)
                        )
                        self._native_sams.append(ns)
                        self._native_tokens.append(array("H"))
                        self._native_undo.append(deque(maxlen=32))
                    for b in range(B):
                        nsam = self._native_sams[b]
                        if self.enable_undo_log and (T > 1 or chunk_tag > 0):
                            if not self._native_undo[b] or self._native_undo[b][-1][0] != chunk_tag:
                                self._native_undo[b].append((chunk_tag, len(self._native_tokens[b])))
                        arr_b = self._native_tokens[b]
                        for t, tok in enumerate(rows[b]):
                            tk = int(tok) & 0xFFFF
                            arr_b.append(tk)
                            p_tok, m_len, m_occ = self._native_step_token(nsam, tk)
                            if 0 <= p_tok < self.vocab_size and m_len >= 2:
                                pred_out[b, t] = p_tok
                                len_out[b, t] = float(m_len)
                                occ_out[b, t] = float(max(1, m_occ))
                                any_match = True
                    self._native_supported = True
                    return pred_out, len_out, occ_out, any_match
                except Exception:
                    self._native_supported = False
                    self._native_sams.clear()
                    self._native_tokens.clear()
                    self._native_undo.clear()

            while len(self._sams) < B:
                self._sams.append(
                    _FallbackSuffixAutomaton(max_undo_chunks=32, max_sam_tokens=0, enable_undo_log=self.enable_undo_log)
                )

            for b in range(B):
                sam = self._sams[b]
                sam.enable_undo_log = self.enable_undo_log
                if self.enable_undo_log:
                    sam.checkpoint(chunk_tag)
                for t, tok in enumerate(rows[b]):
                    p_tok, m_len, m_occ = sam.step(int(tok))
                    if 0 <= p_tok < self.vocab_size and m_len >= 2:
                        pred_out[b, t] = p_tok
                        len_out[b, t] = float(m_len)
                        occ_out[b, t] = float(max(1, m_occ))
                        any_match = True

        return pred_out, len_out, occ_out, any_match

    def forward(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        chunk_tag: int = 0,
        tok_cpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pred_tokens, match_lens, occ_counts, any_match = self.query_and_update_cpu(
            token_ids, chunk_tag=chunk_tag, tok_cpu=tok_cpu
        )
        if (not any_match) and (not torch.is_grad_enabled()):
            self.last_match_lens = None
            return hidden

        use_nb = hidden.shape[1] > 1
        pred_tokens = pred_tokens.to(device=hidden.device, non_blocking=use_nb)
        match_lens = match_lens.to(device=hidden.device, dtype=torch.float32, non_blocking=use_nb)
        occ_counts = occ_counts.to(device=hidden.device, dtype=torch.float32, non_blocking=use_nb)
        self.last_match_lens = match_lens.detach()

        proj_dtype = self.in_proj.weight.dtype
        if self._frozen_emb_ref:
            v_lim = int(self._frozen_emb_ref[0].num_embeddings) - 1
            with torch.no_grad():
                tok_emb = self._frozen_emb_ref[0](pred_tokens.clamp(0, v_lim))
            emb = self.in_proj(tok_emb.to(dtype=proj_dtype)).clamp(
                -self.deepembed_clamp, self.deepembed_clamp
            )
        else:
            v_lim = int(self.rosa_embed.num_embeddings) - 1
            emb = self.rosa_embed(pred_tokens.clamp(0, v_lim)).to(dtype=proj_dtype).clamp(-self.deepembed_clamp, self.deepembed_clamp)
        delta = self.out_proj(emb)

        has_match = (match_lens >= 2.0).to(dtype=torch.float32)
        eff_gain = 0.05 + F.softplus(self.len_gain.float())
        eff_occ = F.softplus(self.occ_scale.float())
        gate = torch.sigmoid(
            eff_gain * torch.log1p(match_lens) - eff_occ * torch.log1p(occ_counts) + self.len_bias.float()
        ) * has_match
        add_term = (gate.unsqueeze(-1) * delta.float()).to(dtype=hidden.dtype)
        return hidden + add_term

    def apply_gpu_from_bufs(
        self,
        hidden: torch.Tensor,
        pred_tokens: torch.Tensor,
        match_lens: torch.Tensor,
        occ_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Чистая GPU-часть TokenRosa для захвата внутрь Единого CUDA Graph."""
        proj_dtype = self.in_proj.weight.dtype
        if self._frozen_emb_ref:
            v_lim = int(self._frozen_emb_ref[0].num_embeddings) - 1
            tok_emb = self._frozen_emb_ref[0](pred_tokens.clamp(0, v_lim))
            emb = self.in_proj(tok_emb.to(dtype=proj_dtype)).clamp(-self.deepembed_clamp, self.deepembed_clamp)
        else:
            v_lim = int(self.rosa_embed.num_embeddings) - 1
            emb = self.rosa_embed(pred_tokens.clamp(0, v_lim)).to(dtype=proj_dtype).clamp(-self.deepembed_clamp, self.deepembed_clamp)
        delta = self.out_proj(emb)
        has_match = (match_lens >= 2.0).to(dtype=torch.float32)
        eff_gain = 0.05 + F.softplus(self.len_gain.float())
        eff_occ = F.softplus(self.occ_scale.float())
        gate = torch.sigmoid(
            eff_gain * torch.log1p(match_lens) - eff_occ * torch.log1p(occ_counts) + self.len_bias.float()
        ) * has_match
        return hidden + (gate.unsqueeze(-1) * delta.float()).to(dtype=hidden.dtype)


class _PrevTokensProxy:
    """Прокси поверх _prev_toks_cpu для обратной совместимости."""
    def __init__(self, engram: "DynamicSessionEngram"):
        self._engram = engram

    def __len__(self) -> int:
        return int(self._engram._prev_toks_cpu.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        self._engram._ensure_batch_slots(idx + 1)
        return self._engram._prev_toks_cpu[idx : idx + 1].clone()

    def __setitem__(self, idx: int, val: Optional[torch.Tensor]) -> None:
        self._engram._ensure_batch_slots(idx + 1)
        if val is None:
            self._engram._prev_toks_cpu[idx].zero_()
        else:
            v = val.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
            self._engram._prev_toks_cpu[idx].zero_()
            n = min(2, int(v.numel()))
            if n > 0:
                self._engram._prev_toks_cpu[idx, -n:] = v[-n:]


class DynamicSessionEngram(nn.Module):
    """
    Shifted Predictive DynamicSessionEngram v4.5 (фикс темпорального сдвига):
    - На шаге t читаем из слота текущего 3-грамма s_cur = hash(t-2, t-1, t),
      где лежит сохранённое представление токена, который ранее ШЁЛ ПОСЛЕ этого префикса.
    - Текущее значение v_t = write_proj(0.5*hidden_t + 0.5*emb(tok_t)) записывается
      в ПРЕДЫДУЩИЙ слот s_prev = hash(t-3, t-2, t-1) по Delta-правилу.
    """
    def __init__(
        self,
        num_slots: int = 262144,
        num_heads: int = 4,
        engram_dim: int = 256,
        hidden_size: int = 2048,
        key_clamp: float = 12.0,
        bloom_bits: int = 16_777_216,
    ):
        super().__init__()
        self.num_slots = int(num_slots)
        self.num_heads = int(num_heads)
        self.engram_dim = int(engram_dim)
        self.hidden_size = int(hidden_size)
        self.key_clamp = float(key_clamp)
        self._bloom_bits = int(bloom_bits)

        self.table = torch.zeros((self.num_slots, self.engram_dim), dtype=torch.bfloat16, device="cpu")
        self._tables: List[torch.Tensor] = [self.table]
        self.read_proj = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.write_proj = nn.Linear(self.hidden_size, self.engram_dim, bias=False)
        self.key_proj = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        self._frozen_emb_ref: List[nn.Module] = []

        self._hash_salts_cpu = torch.tensor(
            [1315423911, 2654435761, 2246822519, 3266489917,
             668265263, 374761393, 1597334677, 2971215073],
            dtype=torch.int64,
            device="cpu",
        )
        self._bloom_salts_cpu = torch.tensor(
            [2654435769, 2246822507, 3266489909, 668265261],
            dtype=torch.int64,
            device="cpu",
        )
        self._bloom_per_b: List[torch.Tensor] = [torch.zeros((self._bloom_bits // 8,), dtype=torch.uint8, device="cpu")]
        self._dirty_slots_per_b: List[List[torch.Tensor]] = [[]]
        self._dirty_count_per_b: List[int] = [0]
        self._dirty_full_per_b: List[bool] = [False]

        self.enable_undo_log: bool = True
        self._history_slots_per_b: List[Dict[int, List[int]]] = [{}]
        self._history_slots = self._history_slots_per_b[0]
        self._prev_toks_cpu = torch.zeros((1, 2), dtype=torch.int64, device="cpu")
        self._prev_tokens_per_b = _PrevTokensProxy(self)

        # Буфер предыдущего слота для отложенной (shifted) записи v_t -> s_prev
        self._last_slots_cpu = torch.zeros((1, self.num_heads), dtype=torch.int64, device="cpu")
        self._last_bloom_cpu = torch.zeros((1, 4), dtype=torch.int64, device="cpu")
        self._has_last_slot_cpu = torch.zeros((1,), dtype=torch.bool, device="cpu")

        self._pending_writes: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._win_slots_gpu: List[Optional[torch.Tensor]] = [None]
        self._win_vecs_gpu: List[Optional[torch.Tensor]] = [None]

        self._ret_pin_bufs: Optional[List[torch.Tensor]] = None
        self._ret_pin_b: int = 0
        self._ret_pin_idx: int = 0
        self._lock = threading.Lock()

    def reconfigure_capacity(self, num_slots: int, num_heads: int, bloom_bits: int) -> None:
        with self._lock:
            self.num_slots = int(num_slots)
            self.num_heads = int(num_heads)
            self._bloom_bits = int(bloom_bits)
            self.table = torch.zeros((self.num_slots, self.engram_dim), dtype=torch.bfloat16, device="cpu")
            self._tables = [self.table]
            self._bloom_per_b = [torch.zeros((self._bloom_bits // 8,), dtype=torch.uint8, device="cpu")]
            self._dirty_slots_per_b = [[]]
            self._dirty_count_per_b = [0]
            self._dirty_full_per_b = [False]
            self._history_slots_per_b = [{}]
            self._history_slots = self._history_slots_per_b[0]
            self._prev_toks_cpu = torch.zeros((1, 2), dtype=torch.int64, device="cpu")
            self._last_slots_cpu = torch.zeros((1, self.num_heads), dtype=torch.int64, device="cpu")
            self._last_bloom_cpu = torch.zeros((1, 4), dtype=torch.int64, device="cpu")
            self._has_last_slot_cpu = torch.zeros((1,), dtype=torch.bool, device="cpu")
            self._pending_writes.clear()
            self._win_slots_gpu = [None]
            self._win_vecs_gpu = [None]

    def _ensure_batch_slots(self, batch_size: int):
        while len(self._tables) < batch_size:
            self._tables.append(torch.zeros((self.num_slots, self.engram_dim), dtype=torch.bfloat16, device="cpu"))
            self._bloom_per_b.append(torch.zeros((self._bloom_bits // 8,), dtype=torch.uint8, device="cpu"))
            self._dirty_slots_per_b.append([])
            self._dirty_count_per_b.append(0)
            self._dirty_full_per_b.append(False)
            self._history_slots_per_b.append({})
            self._win_slots_gpu.append(None)
            self._win_vecs_gpu.append(None)
        if self._prev_toks_cpu.shape[0] < batch_size:
            pad_n = batch_size - self._prev_toks_cpu.shape[0]
            self._prev_toks_cpu = torch.cat(
                [self._prev_toks_cpu, torch.zeros((pad_n, 2), dtype=torch.int64, device="cpu")], dim=0
            )
            self._last_slots_cpu = torch.cat(
                [self._last_slots_cpu, torch.zeros((pad_n, self.num_heads), dtype=torch.int64, device="cpu")], dim=0
            )
            self._last_bloom_cpu = torch.cat(
                [self._last_bloom_cpu, torch.zeros((pad_n, 4), dtype=torch.int64, device="cpu")], dim=0
            )
            self._has_last_slot_cpu = torch.cat(
                [self._has_last_slot_cpu, torch.zeros((pad_n,), dtype=torch.bool, device="cpu")], dim=0
            )

    def _get_ret_t1_buf(self, B: int, use_cuda: bool) -> torch.Tensor:
        if self._ret_pin_bufs is None or self._ret_pin_b != B:
            self._ret_pin_b = B
            self._ret_pin_bufs = []
            for _ in range(2):
                buf = torch.zeros((B, 1, self.engram_dim), dtype=self.table.dtype, device="cpu")
                if use_cuda:
                    buf = buf.pin_memory()
                self._ret_pin_bufs.append(buf)
        self._ret_pin_idx ^= 1
        buf = self._ret_pin_bufs[self._ret_pin_idx]
        buf.zero_()
        return buf

    def _mark_dirty(self, b: int, flat_slots: torch.Tensor):
        if self._dirty_full_per_b[b]:
            return
        self._dirty_slots_per_b[b].append(flat_slots)
        self._dirty_count_per_b[b] += int(flat_slots.numel())
        if self._dirty_count_per_b[b] > (self.num_slots // 4):
            self._dirty_full_per_b[b] = True
            self._dirty_slots_per_b[b].clear()

    def _clear_slot_table(self, b: int):
        if self._dirty_full_per_b[b]:
            self._tables[b].zero_()
        elif self._dirty_slots_per_b[b]:
            idx = torch.cat(self._dirty_slots_per_b[b])
            self._tables[b][idx] = 0
        self._dirty_slots_per_b[b].clear()
        self._dirty_count_per_b[b] = 0
        self._dirty_full_per_b[b] = False

    def export_active_slots(self, slot_b: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.flush_pending_writes()
        with self._lock:
            tbl = self._tables[slot_b]
            if self._dirty_full_per_b[slot_b]:
                idx_t = torch.nonzero(tbl.abs().sum(dim=-1) > 0, as_tuple=False).squeeze(-1)
            elif self._dirty_slots_per_b[slot_b]:
                idx_t = torch.cat(self._dirty_slots_per_b[slot_b]).unique()
            else:
                idx_t = torch.empty(0, dtype=torch.long)
            vecs = tbl[idx_t].detach().cpu().clone() if idx_t.numel() > 0 else torch.empty((0, self.engram_dim), dtype=tbl.dtype)
            bloom_cp = self._bloom_per_b[slot_b].detach().cpu().clone()
            return idx_t, vecs, bloom_cp

    def set_frozen_embed(self, emb: nn.Module):
        self._frozen_emb_ref = [emb]

    def detach_session(self):
        for i in range(len(self._win_slots_gpu)):
            self._win_slots_gpu[i] = None
            self._win_vecs_gpu[i] = None

    def reset_session(self):
        with self._lock:
            for b in range(len(self._tables)):
                self._clear_slot_table(b)
                self._bloom_per_b[b].zero_()
                self._history_slots_per_b[b].clear()
                self._win_slots_gpu[b] = None
                self._win_vecs_gpu[b] = None
            self._prev_toks_cpu.zero_()
            self._last_slots_cpu.zero_()
            self._last_bloom_cpu.zero_()
            self._has_last_slot_cpu.zero_()
            self._pending_writes.clear()

    def flush_pending_writes(self):
        if not self._pending_writes:
            return
        pending = self._pending_writes
        self._pending_writes = []
        by_b: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        for s_cpu, bl_cpu, w_gpu in pending:
            b_sz = int(s_cpu.shape[0])
            by_b.setdefault(b_sz, []).append((s_cpu, bl_cpu, w_gpu))
        with self._lock:
            for b_sz, items in by_b.items():
                self._ensure_batch_slots(b_sz)
                all_s = torch.cat([s for s, _, _ in items], dim=1)
                all_bl = torch.cat([bl for _, bl, _ in items], dim=1)
                all_w = torch.cat([w for _, _, w in items], dim=1).to(device="cpu", dtype=self.table.dtype)
                fast_cpp = _get_symbolic_cpu_fast()
                if fast_cpp is not None and self.table.dtype == torch.bfloat16:
                    fast_cpp.engram_t1_flush(
                        self._tables[:b_sz], self._bloom_per_b[:b_sz],
                        all_s.contiguous(), all_bl.contiguous(), all_w.contiguous(),
                    )
                    for b in range(b_sz):
                        self._mark_dirty(b, all_s[b].reshape(-1))
                else:
                    for b in range(b_sz):
                        ps = all_s[b].reshape(-1)
                        wv = all_w[b].unsqueeze(1).expand(-1, self.num_heads, -1).reshape(-1, self.engram_dim)
                        self._tables[b][ps] = 0.5 * self._tables[b][ps] + 0.5 * wv
                        self._mark_dirty(b, ps)
                        flat_b = all_bl[b].reshape(-1)
                        self._bloom_per_b[b][flat_b >> 3] |= (1 << (flat_b & 7)).to(torch.uint8)

    def reset_slots(self, reset_mask: List[bool]):
        self.flush_pending_writes()
        with self._lock:
            self._ensure_batch_slots(len(reset_mask))
            for b, do_reset in enumerate(reset_mask):
                if do_reset:
                    self._clear_slot_table(b)
                    self._bloom_per_b[b].zero_()
                    self._history_slots_per_b[b].clear()
                    self._prev_toks_cpu[b].zero_()
                    self._last_slots_cpu[b].zero_()
                    self._last_bloom_cpu[b].zero_()
                    self._has_last_slot_cpu[b] = False
                    self._win_slots_gpu[b] = None
                    self._win_vecs_gpu[b] = None

    def slice_batch(self, keep_indices: List[int]):
        if not keep_indices:
            return
        self.flush_pending_writes()
        with self._lock:
            self._ensure_batch_slots(max(keep_indices) + 1)
            new_tables = [self._tables[i].clone() for i in keep_indices]
            self.table.copy_(new_tables[0])
            self._tables = [self.table] + new_tables[1:]
            self._bloom_per_b = [self._bloom_per_b[i] for i in keep_indices]
            self._dirty_slots_per_b = [[] for _ in keep_indices]
            self._dirty_count_per_b = [0 for _ in keep_indices]
            self._dirty_full_per_b = [True for _ in keep_indices]
            self._history_slots_per_b = [self._history_slots_per_b[i] for i in keep_indices]
            self._history_slots = self._history_slots_per_b[0]
            self._prev_toks_cpu = self._prev_toks_cpu[keep_indices].clone()
            self._last_slots_cpu = self._last_slots_cpu[keep_indices].clone()
            self._last_bloom_cpu = self._last_bloom_cpu[keep_indices].clone()
            self._has_last_slot_cpu = self._has_last_slot_cpu[keep_indices].clone()
            self._win_slots_gpu = [self._win_slots_gpu[i] for i in keep_indices]
            self._win_vecs_gpu = [self._win_vecs_gpu[i] for i in keep_indices]

    def _compute_ngram_and_bloom(self, token_ids_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = token_ids_cpu.shape
        self._ensure_batch_slots(B)
        if T == 1:
            t_cur = token_ids_cpu[:, 0]
            t_prev1 = self._prev_toks_cpu[:B, 1].clone()
            t_prev2 = self._prev_toks_cpu[:B, 0].clone()
            self._prev_toks_cpu[:B, 0] = t_prev1
            self._prev_toks_cpu[:B, 1] = t_cur
            base_hash = ((t_prev2 * 1000003) ^ (t_prev1 * 65537) ^ t_cur).unsqueeze(1)
        else:
            combined = torch.cat([self._prev_toks_cpu[:B], token_ids_cpu], dim=1)
            self._prev_toks_cpu[:B] = combined[:, -2:]
            t_prev2 = combined[:, :-2]
            t_prev1 = combined[:, 1:-1]
            t_cur = combined[:, 2:]
            base_hash = (t_prev2 * 1000003) ^ (t_prev1 * 65537) ^ t_cur

        salts = self._hash_salts_cpu[: self.num_heads].view(1, 1, self.num_heads)
        slots = ((base_hash.unsqueeze(-1) * salts) >> 16).abs() % self.num_slots

        b_salts = self._bloom_salts_cpu.view(1, 1, 4)
        bloom_idx = ((base_hash.unsqueeze(-1) * b_salts) >> 11).abs() % self._bloom_bits
        return slots, bloom_idx

    def prefetch_and_update(
        self,
        token_ids: torch.Tensor,
        hidden: torch.Tensor,
        chunk_tag: int = 0,
        tok_cpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if tok_cpu is None:
            tok_cpu = token_ids.detach().to("cpu", dtype=torch.int64)
        slots_cur, bloom_cur = self._compute_ngram_and_bloom(tok_cpu)
        B, T = hidden.shape[0], hidden.shape[1]
        grad_active = self.training and torch.is_grad_enabled() and self.write_proj.weight.requires_grad

        # 1. ЧТЕНИЕ по текущему 3-грамму slots_cur (возвращает то, что ранее ШЛО ПОСЛЕ него!)
        any_hit = False
        if T == 1:
            retrieved_cpu = self._get_ret_t1_buf(B, use_cuda=hidden.is_cuda)
            s_all = slots_cur[:, 0, :]
            b_idx_all = bloom_cur[:, 0, :]
            byte_pos_all = b_idx_all >> 3
            bit_mask_all = (1 << (b_idx_all & 7)).to(torch.uint8)
            with self._lock:
                for b in range(B):
                    bl = self._bloom_per_b[b]
                    if bool(((bl[byte_pos_all[b]] & bit_mask_all[b]) != 0).all().item()):
                        retrieved_cpu[b, 0] = self._tables[b][s_all[b]].mean(dim=0)
                        any_hit = True
        else:
            retrieved_cpu = torch.zeros((B, T, self.engram_dim), dtype=self.table.dtype, device="cpu")
            with self._lock:
                for b in range(B):
                    s_b = slots_cur[b]
                    b_idx = bloom_cur[b]
                    bl = self._bloom_per_b[b]
                    byte_pos = b_idx >> 3
                    bit_mask = (1 << (b_idx & 7)).to(torch.uint8)
                    hit_mask = ((bl[byte_pos] & bit_mask) != 0).all(dim=1)
                    if hit_mask.any():
                        retrieved_cpu[b, hit_mask] = self._tables[b][s_b[hit_mask]].mean(dim=1)
                        any_hit = True

        proj_dtype = self.read_proj.weight.dtype
        if (not any_hit) and (not grad_active):
            out_hidden = hidden
        else:
            use_nb = T > 1
            retrieved = retrieved_cpu.to(device=hidden.device, dtype=proj_dtype, non_blocking=use_nb)
            slots_cur_gpu = slots_cur.to(device=hidden.device, non_blocking=use_nb) if grad_active else None
            if grad_active:
                retrieved_live = []
                for b in range(B):
                    r_b = retrieved[b]
                    prev_s = self._win_slots_gpu[b] if b < len(self._win_slots_gpu) else None
                    prev_v = self._win_vecs_gpu[b] if b < len(self._win_vecs_gpu) else None
                    if prev_s is not None and prev_v is not None:
                        n_prev = min(int(prev_s.shape[0]), int(prev_v.shape[0]))
                        if n_prev > 0:
                            prev_s_n = prev_s[:n_prev]
                            cur_s = slots_cur_gpu[b]
                            match = (cur_s[:, 0:1] == prev_s_n[:, 0].unsqueeze(0))
                            if self.num_heads > 1:
                                match = match & (cur_s[:, 1:2] == prev_s_n[:, 1].unsqueeze(0))
                            has_m = match.any(dim=1)
                            if has_m.any():
                                idx_arange = torch.arange(n_prev, device=hidden.device).unsqueeze(0)
                                last_idx = (match.to(torch.int64) * (idx_arange + 1)).argmax(dim=1).clamp(0, n_prev - 1)
                                matched_v = prev_v[last_idx].to(dtype=proj_dtype)
                                live_bridge = 0.5 * (matched_v - matched_v.detach()) * has_m.unsqueeze(-1).to(dtype=proj_dtype)
                                r_b = r_b + live_bridge
                    retrieved_live.append(r_b)
                retrieved = torch.stack(retrieved_live, dim=0)

            key = self.key_proj(retrieved)
            hidden_p = hidden.to(dtype=proj_dtype)
            norm_h = hidden_p * torch.rsqrt(hidden_p.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dtype=proj_dtype)
            norm_k = key * torch.rsqrt(key.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dtype=proj_dtype)
            ctx_raw = (norm_h * norm_k).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
            ctx_gate = torch.sigmoid(ctx_raw.abs().clamp_min(1e-6).sqrt() * ctx_raw.sign()).to(dtype=proj_dtype)

            delta = ctx_gate * self.read_proj(retrieved).clamp(-self.key_clamp, self.key_clamp)
            g = torch.tanh(self.gate.float()).to(dtype=proj_dtype)
            inj = (g * delta).float()
            h_rms = (hidden.detach().float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            inj_rms = (inj.pow(2).mean(dim=-1, keepdim=True) + 1e-8).sqrt()
            inj = inj * torch.clamp((0.15 * h_rms) / inj_rms, max=1.0)
            out_hidden = hidden + inj.to(dtype=hidden.dtype)

        # 2. ОТЛОЖЕННАЯ ЗАПИСЬ: v_t = write_proj(0.5*hidden_t + 0.5*emb(tok_t)) пишется в slots_prev!
        if self._frozen_emb_ref:
            with torch.no_grad():
                emb_t = self._frozen_emb_ref[0](token_ids.clamp(0, self._frozen_emb_ref[0].num_embeddings - 1))
            h_f = hidden.float()
            e_f = emb_t.float()
            h_rn = h_f * torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            e_rn = e_f * torch.rsqrt(e_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            w_src = (0.5 * h_rn + 0.5 * e_rn).to(dtype=hidden.dtype)
        else:
            w_src = hidden

        if grad_active:
            write_vec = self.write_proj(w_src.to(dtype=proj_dtype)).clamp(-self.key_clamp, self.key_clamp)
        else:
            with torch.no_grad():
                write_vec = self.write_proj(
                    w_src.detach().to(dtype=self.write_proj.weight.dtype)
                ).clamp(-self.key_clamp, self.key_clamp)

        # Строим сдвинутые адреса slots_prev и bloom_prev
        if T == 1:
            slots_prev = self._last_slots_cpu[:B].unsqueeze(1).clone()
            bloom_prev = self._last_bloom_cpu[:B].unsqueeze(1).clone()
            valid_t0 = self._has_last_slot_cpu[:B].clone()
            self._last_slots_cpu[:B] = slots_cur[:, 0]
            self._last_bloom_cpu[:B] = bloom_cur[:, 0]
            self._has_last_slot_cpu[:B] = True
        else:
            slots_prev = torch.cat([self._last_slots_cpu[:B].unsqueeze(1), slots_cur[:, :-1]], dim=1)
            bloom_prev = torch.cat([self._last_bloom_cpu[:B].unsqueeze(1), bloom_cur[:, :-1]], dim=1)
            valid_t0 = self._has_last_slot_cpu[:B].clone()
            self._last_slots_cpu[:B] = slots_cur[:, -1]
            self._last_bloom_cpu[:B] = bloom_cur[:, -1]
            self._has_last_slot_cpu[:B] = True

        if grad_active:
            slots_prev_gpu = slots_prev.to(device=hidden.device, non_blocking=True)
            for b in range(B):
                st_off = 0 if bool(valid_t0[b].item()) else 1
                if st_off < T:
                    s_add = slots_prev_gpu[b, st_off:].detach()
                    v_add = write_vec[b, st_off:]
                    if self._win_slots_gpu[b] is None:
                        self._win_slots_gpu[b] = s_add
                        self._win_vecs_gpu[b] = v_add
                    else:
                        self._win_slots_gpu[b] = torch.cat([self._win_slots_gpu[b], s_add], dim=0)[-384:]
                        self._win_vecs_gpu[b] = torch.cat([self._win_vecs_gpu[b], v_add], dim=0)[-384:]

        with torch.no_grad():
            if (not self.training) and T == 1:
                if bool(valid_t0.all().item()):
                    self._pending_writes.append((slots_prev, bloom_prev, write_vec.detach()))
                    if len(self._pending_writes) >= 64:
                        self.flush_pending_writes()
                else:
                    write_cpu = write_vec.detach().to(device="cpu", dtype=self.table.dtype)
                    with self._lock:
                        for b in range(B):
                            if not bool(valid_t0[b].item()):
                                continue
                            ps = slots_prev[b, 0]
                            self._tables[b][ps] = 0.5 * self._tables[b][ps] + 0.5 * write_cpu[b, 0].unsqueeze(0)
                            self._mark_dirty(b, ps)
                            fb = bloom_prev[b, 0]
                            self._bloom_per_b[b][fb >> 3] |= (1 << (fb & 7)).to(torch.uint8)
            else:
                write_cpu = write_vec.detach().to(device="cpu", dtype=self.table.dtype)
                with self._lock:
                    for b in range(B):
                        st_off = 0 if bool(valid_t0[b].item()) else 1
                        if st_off >= T:
                            continue
                        ps_all = slots_prev[b, st_off:].reshape(-1)
                        w_all = write_cpu[b, st_off:].unsqueeze(1).expand(-1, self.num_heads, -1).reshape(-1, self.engram_dim)
                        self._tables[b][ps_all] = 0.5 * self._tables[b][ps_all] + 0.5 * w_all
                        self._mark_dirty(b, ps_all)
                        flat_b = bloom_prev[b, st_off:].reshape(-1)
                        self._bloom_per_b[b][flat_b >> 3] |= (1 << (flat_b & 7)).to(torch.uint8)
                        if self.enable_undo_log:
                            hs_b = self._history_slots_per_b[b]
                            hs_b[chunk_tag] = ps_all.unique().tolist()
                            if len(hs_b) > 32:
                                del hs_b[next(iter(hs_b))]

        return out_hidden

    def _get_t1_cpu_scratch(self, B: int, use_cuda: bool):
        sc = getattr(self, "_t1_scratch", None)
        if sc is None or sc[0] != B:
            bufs = []
            for _ in range(2):
                ret = torch.zeros((B, 1, self.engram_dim), dtype=self.table.dtype)
                hit = torch.zeros((B, 1), dtype=torch.float32)
                if use_cuda:
                    ret, hit = ret.pin_memory(), hit.pin_memory()
                sp = torch.zeros((B, 1, self.num_heads), dtype=torch.int64)
                bp = torch.zeros((B, 1, 4), dtype=torch.int64)
                vt = torch.zeros((B,), dtype=torch.bool)
                bufs.append((ret, hit, sp, bp, vt))
            self._t1_scratch = [B, 0, bufs]
        self._t1_scratch[1] ^= 1
        return self._t1_scratch[2][self._t1_scratch[1]]

    def step_t1_cpu_read(self, tok_cpu: torch.Tensor, use_cuda: bool = True):
        """Быстрый CPU pre-step Engram (до Единого CUDA Graph): хэш + Bloom + чтение таблицы."""
        B = int(tok_cpu.shape[0])
        ret_cpu, hit_cpu, sp_cpu, bp_cpu, vt0_cpu = self._get_t1_cpu_scratch(B, use_cuda=use_cuda)
        fast_cpp = _get_symbolic_cpu_fast()
        with self._lock:
            self._ensure_batch_slots(B)
            if fast_cpp is not None and self.table.dtype == torch.bfloat16:
                fast_cpp.engram_t1_read(
                    tok_cpu.contiguous(), self._prev_toks_cpu, self._last_slots_cpu,
                    self._last_bloom_cpu, self._has_last_slot_cpu,
                    self._tables[:B], self._bloom_per_b[:B],
                    self._hash_salts_cpu, self._bloom_salts_cpu,
                    ret_cpu, hit_cpu, sp_cpu, bp_cpu, vt0_cpu,
                    int(self.num_slots), int(self._bloom_bits),
                )
                return ret_cpu, hit_cpu, sp_cpu.clone(), bp_cpu.clone(), vt0_cpu.clone()
        # Fallback на PyTorch
        slots_cur, bloom_cur = self._compute_ngram_and_bloom(tok_cpu)
        ret_cpu.zero_()
        hit_cpu.zero_()
        s_all = slots_cur[:, 0, :]
        b_all = bloom_cur[:, 0, :]
        with self._lock:
            for b in range(B):
                bl = self._bloom_per_b[b]
                if bool(((bl[b_all[b] >> 3] & (1 << (b_all[b] & 7)).to(torch.uint8)) != 0).all().item()):
                    ret_cpu[b, 0] = self._tables[b][s_all[b]].mean(dim=0)
                    hit_cpu[b, 0] = 1.0
            sp_out = self._last_slots_cpu[:B].unsqueeze(1).clone()
            bp_out = self._last_bloom_cpu[:B].unsqueeze(1).clone()
            vt0_out = self._has_last_slot_cpu[:B].clone()
            self._last_slots_cpu[:B] = s_all
            self._last_bloom_cpu[:B] = b_all
            self._has_last_slot_cpu[:B] = True
        return ret_cpu, hit_cpu, sp_out, bp_out, vt0_out

    def apply_gpu_from_bufs(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        retrieved_gpu: torch.Tensor,
        hit_mask_gpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Чистая GPU-часть Engram для захвата внутрь Единого CUDA Graph."""
        proj_dtype = self.read_proj.weight.dtype
        ret_p = retrieved_gpu.to(dtype=proj_dtype)
        key = self.key_proj(ret_p)
        hidden_p = hidden.to(dtype=proj_dtype)
        norm_h = hidden_p * torch.rsqrt(hidden_p.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dtype=proj_dtype)
        norm_k = key * torch.rsqrt(key.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dtype=proj_dtype)
        ctx_raw = (norm_h * norm_k).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        ctx_gate = torch.sigmoid(ctx_raw.abs().clamp_min(1e-6).sqrt() * ctx_raw.sign()).to(dtype=proj_dtype)
        delta = ctx_gate * self.read_proj(ret_p).clamp(-self.key_clamp, self.key_clamp)
        g = torch.tanh(self.gate.float()).to(dtype=proj_dtype)
        inj = (g * delta).float()
        h_rms = (hidden.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        inj_rms = (inj.pow(2).mean(dim=-1, keepdim=True) + 1e-8).sqrt()
        inj = inj * torch.clamp((0.15 * h_rms) / inj_rms, max=1.0) * hit_mask_gpu.unsqueeze(-1)
        out_hidden = hidden + inj.to(dtype=hidden.dtype)

        if self._frozen_emb_ref:
            emb_t = self._frozen_emb_ref[0](token_ids.clamp(0, self._frozen_emb_ref[0].num_embeddings - 1))
            h_f = hidden.float()
            e_f = emb_t.float()
            h_rn = h_f * torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            e_rn = e_f * torch.rsqrt(e_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            w_src = (0.5 * h_rn + 0.5 * e_rn).to(dtype=self.write_proj.weight.dtype)
        else:
            w_src = hidden.to(dtype=self.write_proj.weight.dtype)
        write_vec = self.write_proj(w_src).clamp(-self.key_clamp, self.key_clamp).to(dtype=self.table.dtype)
        return out_hidden, write_vec

    def step_t1_enqueue_write(
        self,
        slots_prev: torch.Tensor,
        bloom_prev: torch.Tensor,
        valid_t0: torch.Tensor,
        write_vec_gpu: torch.Tensor,
    ) -> None:
        if bool(valid_t0.all().item()):
            self._pending_writes.append((slots_prev, bloom_prev, write_vec_gpu.detach().clone()))
            if len(self._pending_writes) >= 64:
                self.flush_pending_writes()
        elif bool(valid_t0.any().item()):
            B = int(valid_t0.shape[0])
            write_cpu = write_vec_gpu.detach().to(device="cpu", dtype=self.table.dtype)
            with self._lock:
                for b in range(B):
                    if not bool(valid_t0[b].item()):
                        continue
                    ps = slots_prev[b, 0]
                    self._tables[b][ps] = 0.5 * self._tables[b][ps] + 0.5 * write_cpu[b, 0].unsqueeze(0)
                    self._mark_dirty(b, ps)
                    fb = bloom_prev[b, 0]
                    self._bloom_per_b[b][fb >> 3] |= (1 << (fb & 7)).to(torch.uint8)

    def step_spec_cpu_read(self, tok_cpu_1xT: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Безоткатное чтение Engram для спекулятивного шага [1, T]:
        таблицы и Bloom не изменяются до вызова commit_spec_writes(n_accepted).
        """
        T = int(tok_cpu_1xT.shape[1])
        ret_list, hit_list, sp_list, bp_list, vt_list, post_snaps = [], [], [], [], [], []
        for t in range(T):
            r_t, h_t, sp_t, bp_t, vt_t = self.step_t1_cpu_read(tok_cpu_1xT[:, t : t + 1], use_cuda=False)
            ret_list.append(r_t.clone())
            hit_list.append(h_t.clone())
            sp_list.append(sp_t)
            bp_list.append(bp_t)
            vt_list.append(vt_t)
            post_snaps.append((
                self._prev_toks_cpu[0].clone(),
                self._last_slots_cpu[0].clone(),
                self._last_bloom_cpu[0].clone(),
                bool(self._has_last_slot_cpu[0].item()),
            ))
        ret_all = torch.cat(ret_list, dim=1)
        hit_all = torch.cat(hit_list, dim=1)
        ctx = {
            "sp_list": sp_list,
            "bp_list": bp_list,
            "vt_list": vt_list,
            "post_snaps": post_snaps,
        }
        return ret_all, hit_all, ctx

    def commit_spec_writes(self, ctx: Dict[str, Any], n_accepted: int, write_vec_gpu_1xT: torch.Tensor) -> None:
        """Восстанавливает курсор Engram ровно в позицию n_accepted-1 и ставит в очередь только принятые записи."""
        pos = max(0, min(len(ctx["post_snaps"]) - 1, int(n_accepted) - 1))
        prev_t, last_s, last_b, has_l = ctx["post_snaps"][pos]
        with self._lock:
            self._prev_toks_cpu[0].copy_(prev_t)
            self._last_slots_cpu[0].copy_(last_s)
            self._last_bloom_cpu[0].copy_(last_b)
            self._has_last_slot_cpu[0] = has_l
        for j in range(pos + 1):
            self.step_t1_enqueue_write(
                ctx["sp_list"][j],
                ctx["bp_list"][j],
                ctx["vt_list"][j],
                write_vec_gpu_1xT[:, j : j + 1, :],
            )

    def rollback_chunk(self, chunk_tag: int):
        self._pending_writes.clear()
        with self._lock:
            for b, hs in enumerate(self._history_slots_per_b):
                tags_to_revert = [tg for tg in list(hs.keys()) if tg >= chunk_tag]
                for tg in tags_to_revert:
                    slots = hs.pop(tg, None)
                    if slots:
                        idx = torch.tensor(slots, dtype=torch.int64)
                        self._tables[b][idx] = 0


class SymbolicMemoryContour(nn.Module):
    """Объединённый символьный контур (слои 0-2 RWKV-7): Token ROSA + Dynamic Session Engram."""
    def __init__(
        self,
        vocab_size: int = 65536,
        hidden_size: int = 2048,
        engram_slots: int = 262144,
        engram_heads: int = 4,
        bloom_bits: int = 16_777_216,
    ):
        super().__init__()
        self.rosa = TokenRosaModule(vocab_size=vocab_size, hidden_size=hidden_size)
        self.engram = DynamicSessionEngram(
            num_slots=engram_slots,
            num_heads=engram_heads,
            hidden_size=hidden_size,
            bloom_bits=bloom_bits,
        )
        self.enable_rosa: bool = True
        self.enable_engram: bool = True
        self.enable_profile: bool = False
        self.prof_rosa_sec: float = 0.0
        self.prof_engram_sec: float = 0.0
        self.prof_calls: int = 0

    def set_frozen_embed(self, emb: nn.Module):
        self._frozen_emb_ref = [emb]
        self.rosa.set_frozen_embed(emb)
        self.engram.set_frozen_embed(emb)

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
        tok_cpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (not self.enable_rosa) and (not self.enable_engram):
            return hidden
        if tok_cpu is None:
            tok_cpu = token_ids.detach().to("cpu", dtype=torch.int64)
        if self.enable_profile:
            import time
            self.prof_calls += 1
            if self.enable_rosa:
                t0 = time.perf_counter()
                hidden = self.rosa(hidden, token_ids, chunk_tag=chunk_tag, tok_cpu=tok_cpu)
                self.prof_rosa_sec += time.perf_counter() - t0
            if self.enable_engram:
                t0 = time.perf_counter()
                hidden = self.engram.prefetch_and_update(token_ids, hidden, chunk_tag=chunk_tag, tok_cpu=tok_cpu)
                self.prof_engram_sec += time.perf_counter() - t0
            return hidden
        if self.enable_rosa:
            hidden = self.rosa(hidden, token_ids, chunk_tag=chunk_tag, tok_cpu=tok_cpu)
        if self.enable_engram:
            hidden = self.engram.prefetch_and_update(token_ids, hidden, chunk_tag=chunk_tag, tok_cpu=tok_cpu)
        return hidden