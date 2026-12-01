# =============================================================================
# ТРЁХБАРЬЕРНАЯ СТАБИЛИЗАЦИЯ ШИНЫ ПАМЯТИ (БАТЧЕВАЯ ИЗОЛЯЦИЯ B >= 1)
#   1. Larimar (IBM Research): одношаговая запись/стирание + Shadow Ledger + откат
#   2. Gated KalmaNet: онлайн-ортогонализация Вудбери в float32
#   3. Coverage Penalty: штраф за повторное чтение одних и тех же слотов
# =============================================================================
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ShadowLedgerEntry:
    chunk_tag: int
    key_cpu: torch.Tensor
    val_cpu: torch.Tensor
    prev_entropy: float


class LarimarEpisodicMemory(nn.Module):
    """
    Эпизодическая матрица Larimar (IBM Research) с изоляцией по слотам батча b = 0..B-1.
    """
    def __init__(self, key_dim: int = 512, val_dim: int = 512, reg_eps: float = 1e-2):
        super().__init__()
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.reg_eps = reg_eps

        # Базовые буферы для b=0 (обратная совместимость)
        self.register_buffer("M_ep", torch.zeros((val_dim, key_dim), dtype=torch.float32), persistent=False)
        self.register_buffer("C_ep", torch.eye(key_dim, dtype=torch.float32) * reg_eps, persistent=False)
        self._M_batch: Optional[torch.Tensor] = None
        self._C_batch: Optional[torch.Tensor] = None

        self.isd_head = nn.Sequential(
            nn.Linear(key_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.slot_proj = nn.Linear(val_dim, 4 * val_dim, bias=False)
        self.shadow_ledger: List[ShadowLedgerEntry] = []

    def _ensure_batch(self, batch_size: int):
        if batch_size <= 1:
            return
        dev = self.M_ep.device
        dt = self.M_ep.dtype
        if self._M_batch is None or self._M_batch.shape[0] < batch_size or self._M_batch.device != dev:
            m_buf = torch.zeros((batch_size, self.val_dim, self.key_dim), device=dev, dtype=dt)
            c_buf = torch.eye(self.key_dim, device=dev, dtype=dt).unsqueeze(0).expand(batch_size, -1, -1).clone() * self.reg_eps
            m_buf[0].copy_(self.M_ep)
            c_buf[0].copy_(self.C_ep)
            self._M_batch = m_buf
            self._C_batch = c_buf

    def reset_session(self):
        self.M_ep.zero_()
        self.C_ep.copy_(torch.eye(self.key_dim, device=self.C_ep.device, dtype=self.C_ep.dtype) * self.reg_eps)
        if self._M_batch is not None:
            self._M_batch.zero_()
            eye = torch.eye(self.key_dim, device=self._C_batch.device, dtype=self._C_batch.dtype) * self.reg_eps
            self._C_batch.copy_(eye.unsqueeze(0).expand_as(self._C_batch))
        self.shadow_ledger.clear()

    def reset_slots(self, reset_mask: List[bool]):
        B = len(reset_mask)
        self._ensure_batch(B)
        eye = torch.eye(self.key_dim, device=self.C_ep.device, dtype=self.C_ep.dtype) * self.reg_eps
        for b, do_reset in enumerate(reset_mask):
            if not do_reset:
                continue
            if b == 0:
                self.M_ep.zero_()
                self.C_ep.copy_(eye)
            if self._M_batch is not None:
                self._M_batch[b].zero_()
                self._C_batch[b].copy_(eye)
        if B == 1 and reset_mask[0]:
            self.shadow_ledger.clear()

    def slice_batch(self, keep_indices: List[int]):
        if not keep_indices or self._M_batch is None or self._C_batch is None:
            return
        self._ensure_batch(max(keep_indices) + 1)
        self._M_batch = self._M_batch[keep_indices].clone()
        self._C_batch = self._C_batch[keep_indices].clone()
        self.M_ep.copy_(self._M_batch[0])
        self.C_ep.copy_(self._C_batch[0])

    @torch.no_grad()
    def write_or_erase(self, key: torch.Tensor, val: torch.Tensor, g_write: float = 1.0):
        """
        Замкнутое обновление (g_write = +1) или стирание (g_write = -1) изолированно для каждого b.
        """
        B = key.shape[0]
        self._ensure_batch(B)
        if B == 1:
            k = key.detach().to(dtype=self.C_ep.dtype).squeeze(0)
            v = val.detach().to(dtype=self.M_ep.dtype).squeeze(0)
            self.C_ep.add_(torch.outer(k, k) * g_write)
            self.M_ep.add_(torch.outer(v, k) * g_write)
            if self._M_batch is not None:
                self._M_batch[0].copy_(self.M_ep)
                self._C_batch[0].copy_(self.C_ep)
        else:
            k = key.detach().to(dtype=self._C_batch.dtype)  # [B, D]
            v = val.detach().to(dtype=self._M_batch.dtype)  # [B, D]
            self._C_batch[:B].baddbmm_(k.unsqueeze(-1), k.unsqueeze(1), alpha=g_write)
            self._M_batch[:B].baddbmm_(v.unsqueeze(-1), k.unsqueeze(1), alpha=g_write)
            self.M_ep.copy_(self._M_batch[0])
            self.C_ep.copy_(self._C_batch[0])

    def record_step(self, chunk_tag: int, key: torch.Tensor, val: torch.Tensor, entropy: float):
        self.write_or_erase(key, val, g_write=1.0)
        self.shadow_ledger.append(
            ShadowLedgerEntry(
                chunk_tag=chunk_tag,
                key_cpu=key[0:1].detach().to("cpu", dtype=torch.float32),
                val_cpu=val[0:1].detach().to("cpu", dtype=torch.float32),
                prev_entropy=float(entropy),
            )
        )
        if len(self.shadow_ledger) > 128:
            self.shadow_ledger.pop(0)

    def detect_dead_end(self, query: torch.Tensor, current_entropy: float) -> Optional[int]:
        if query.shape[0] > 1:
            return None  # Атомарный откат активен для сессионного инференса B=1
        isd_dtype = self.isd_head[0].weight.dtype
        isd_prob = torch.sigmoid(self.isd_head(query.mean(dim=1).to(dtype=isd_dtype))).mean().item()
        if len(self.shadow_ledger) >= 3:
            last_ents = [e.prev_entropy for e in self.shadow_ledger[-3:]]
            stagnation = all(abs(e - current_entropy) < 1e-3 for e in last_ents) and current_entropy > 3.0
            if stagnation or isd_prob > 0.90:
                return self.shadow_ledger[-2].chunk_tag
        return None

    def rollback_from_ledger(self, target_chunk_tag: int):
        device = self.M_ep.device
        while self.shadow_ledger and self.shadow_ledger[-1].chunk_tag >= target_chunk_tag:
            entry = self.shadow_ledger.pop()
            self.write_or_erase(
                entry.key_cpu.to(device),
                entry.val_cpu.to(device),
                g_write=-1.0,
            )

    def read_slots(self, query: torch.Tensor) -> torch.Tensor:
        """Считывает эпизодическое состояние изолированно для каждого b -> [B, 4, 512]."""
        B = query.shape[0]
        self._ensure_batch(B)
        q_mean = query.mean(dim=1).float()  # [B, 512]
        if B == 1:
            diag_reg = torch.clamp(self.C_ep.diagonal().detach().float().clone(), min=self.reg_eps)
            q_norm = q_mean / diag_reg.unsqueeze(0)
            m_snapshot = self.M_ep.detach().float().clone()
            read_vec = torch.matmul(q_norm, m_snapshot.t()).to(dtype=self.slot_proj.weight.dtype)
        else:
            c_diag = torch.diagonal(self._C_batch[:B].detach().float().clone(), dim1=1, dim2=2)
            diag_reg = torch.clamp(c_diag, min=self.reg_eps)  # [B, 512]
            q_norm = (q_mean / diag_reg).unsqueeze(1)  # [B, 1, 512]
            m_snap = self._M_batch[:B].detach().float().clone().transpose(1, 2)  # [B, 512, 512]
            read_vec = torch.bmm(q_norm, m_snap).squeeze(1).to(dtype=self.slot_proj.weight.dtype)
        return self.slot_proj(read_vec).view(B, 4, self.val_dim)


class GatedKalmaNetOrthogonalizer(nn.Module):
    """
    Второй барьер: ортогонализация ключей второго порядка (онлайн-гребневая регрессия)
    изолированно по слотам батча b = 0..B-1 в float32.
    """
    def __init__(self, dim: int = 512, decay: float = 0.95, ridge_lambda: float = 0.1):
        super().__init__()
        self.dim = dim
        self.decay = decay
        self.ridge_lambda = ridge_lambda
        self.register_buffer("R_inv", torch.eye(dim, dtype=torch.float32) / ridge_lambda, persistent=False)
        self._R_inv_batch: Optional[torch.Tensor] = None

    def _ensure_batch(self, batch_size: int):
        if batch_size <= 1:
            return
        dev = self.R_inv.device
        dt = self.R_inv.dtype
        if self._R_inv_batch is None or self._R_inv_batch.shape[0] < batch_size or self._R_inv_batch.device != dev:
            eye = torch.eye(self.dim, device=dev, dtype=dt) / self.ridge_lambda
            buf = eye.unsqueeze(0).expand(batch_size, -1, -1).clone()
            buf[0].copy_(self.R_inv)
            self._R_inv_batch = buf

    def reset_session(self):
        eye = torch.eye(self.dim, device=self.R_inv.device, dtype=self.R_inv.dtype) / self.ridge_lambda
        self.R_inv.copy_(eye)
        if self._R_inv_batch is not None:
            self._R_inv_batch.copy_(eye.unsqueeze(0).expand_as(self._R_inv_batch))

    def reset_slots(self, reset_mask: List[bool]):
        self._ensure_batch(len(reset_mask))
        eye = torch.eye(self.dim, device=self.R_inv.device, dtype=self.R_inv.dtype) / self.ridge_lambda
        for b, do_reset in enumerate(reset_mask):
            if not do_reset:
                continue
            if b == 0:
                self.R_inv.copy_(eye)
            if self._R_inv_batch is not None:
                self._R_inv_batch[b].copy_(eye)

    def slice_batch(self, keep_indices: List[int]):
        if not keep_indices or self._R_inv_batch is None:
            return
        self._ensure_batch(max(keep_indices) + 1)
        self._R_inv_batch = self._R_inv_batch[keep_indices].clone()
        self.R_inv.copy_(self._R_inv_batch[0])

    def forward(self, keys: torch.Tensor) -> torch.Tensor:
        B = keys.shape[0]
        self._ensure_batch(B)
        orig_dtype = keys.dtype
        k_f32 = keys.float()

        with torch.no_grad():
            if B == 1:
                k_bar = k_f32.mean(dim=(0, 1))
                r_inv = self.R_inv.float() / self.decay
                rk = torch.matmul(r_inv, k_bar)
                denom = 1.0 + torch.dot(k_bar, rk).clamp(min=1e-4)
                new_r_inv = r_inv - torch.outer(rk, rk) / denom
                norm_val = new_r_inv.norm()
                if norm_val > 1e4 or torch.isnan(norm_val):
                    self.reset_slots([True])
                else:
                    self.R_inv.copy_(new_r_inv.to(dtype=self.R_inv.dtype))
                    if self._R_inv_batch is not None:
                        self._R_inv_batch[0].copy_(self.R_inv)
            else:
                k_bar = k_f32.mean(dim=1)  # [B, D]
                r_inv = self._R_inv_batch[:B].float() / self.decay  # [B, D, D]
                rk = torch.bmm(r_inv, k_bar.unsqueeze(-1)).squeeze(-1)  # [B, D]
                denom = 1.0 + (k_bar * rk).sum(dim=-1).clamp(min=1e-4)  # [B]
                upd = torch.bmm(rk.unsqueeze(-1), rk.unsqueeze(1)) / denom.view(B, 1, 1)
                new_r_inv = r_inv - upd
                norms = new_r_inv.flatten(1).norm(dim=1)
                bad = (norms > 1e4) | torch.isnan(norms)
                if bad.any():
                    self.reset_slots(bad.tolist())
                good = ~bad
                if good.any():
                    self._R_inv_batch[:B][good] = new_r_inv[good].to(dtype=self._R_inv_batch.dtype)
                self.R_inv.copy_(self._R_inv_batch[0])

        if B == 1:
            r_inv_snapshot = self.R_inv.detach().float().clone()
            ortho = torch.matmul(k_f32, r_inv_snapshot) * self.ridge_lambda
        else:
            r_inv_snap = self._R_inv_batch[:B].detach().float().clone()
            ortho = torch.bmm(k_f32, r_inv_snap) * self.ridge_lambda

        out = 0.5 * k_f32 + 0.5 * F.normalize(ortho, dim=-1) * k_f32.norm(dim=-1, keepdim=True)
        return out.to(orig_dtype)


class CoveragePenalty(nn.Module):
    """
    Третий барьер: штраф за повторное извлечение одних и тех же исторических слотов
    изолированно для каждого слота батча b = 0..B-1.
    """
    def __init__(self, penalty_scale: float = 0.25, decay: float = 0.9):
        super().__init__()
        self.penalty_scale = nn.Parameter(torch.tensor(penalty_scale, dtype=torch.float32))
        self.decay = decay
        self.coverage_counts: Optional[torch.Tensor] = None  # [B, N_hist]

    def reset_session(self):
        self.coverage_counts = None

    def reset_slots(self, reset_mask: List[bool]):
        if self.coverage_counts is None:
            return
        for b, do_reset in enumerate(reset_mask):
            if do_reset and b < self.coverage_counts.shape[0]:
                self.coverage_counts[b].zero_()

    def slice_batch(self, keep_indices: List[int]):
        if not keep_indices or self.coverage_counts is None:
            return
        idx = [i for i in keep_indices if i < self.coverage_counts.shape[0]]
        if idx:
            self.coverage_counts = self.coverage_counts[idx].clone()

    def compute_bias(self, num_hist_slots: int, device: torch.device, dtype: torch.dtype, batch_size: int = 1) -> torch.Tensor:
        if (
            self.coverage_counts is None
            or self.coverage_counts.shape[0] != batch_size
            or self.coverage_counts.shape[1] != num_hist_slots
            or self.coverage_counts.device != device
        ):
            self.coverage_counts = torch.zeros((batch_size, num_hist_slots), device=device, dtype=torch.float32)
        bias = -self.penalty_scale.abs() * self.coverage_counts.detach().clone()
        return bias.to(device=device, dtype=dtype)  # [B, N_hist]

    @torch.no_grad()
    def update(self, attn_weights_hist: torch.Tensor):
        """attn_weights_hist: [B, N_hist] — среднее внимание к историческим слотам."""
        if self.coverage_counts is not None and attn_weights_hist.shape == self.coverage_counts.shape:
            self.coverage_counts.mul_(self.decay)
            self.coverage_counts.add_(attn_weights_hist.float())
