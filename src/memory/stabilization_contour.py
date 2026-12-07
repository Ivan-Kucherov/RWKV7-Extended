# src\memory\stabilization_contour.py
# stabilization_contour.py
# =============================================================================
# ТРЁХБАРЬЕРНАЯ СТАБИЛИЗАЦИЯ v3.0 (ДО 100M ТОКЕНОВ)
#   1. Larimar: decay-компенсированный SPD-безопасный откат + 4-шаговый CG
#   2. Gated KalmaNet: прямая ковариация + пополнение гребня + 4-шаговый CG
#   3. Coverage Penalty: точная адресация по slot_spans + очистка словаря на 100M
# =============================================================================
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ShadowLedgerEntry:
    chunk_tag: int
    write_step: int
    key_cpu: torch.Tensor
    val_cpu: torch.Tensor
    prev_entropy: float
    write_weight: float = 1.0


class LarimarEpisodicMemory(nn.Module):
    """Эпизодическая матрица Larimar с decay-компенсированным откатом и защитой SPD."""
    def __init__(self, key_dim: int = 512, val_dim: int = 512, reg_eps: float = 1e-2, decay: float = 0.995):
        super().__init__()
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.reg_eps = float(reg_eps)
        self.decay = float(decay)

        self.register_buffer("M_ep", torch.zeros((val_dim, key_dim), dtype=torch.float32), persistent=False)
        self.register_buffer("C_ep", torch.eye(key_dim, dtype=torch.float32) * self.reg_eps, persistent=False)
        self._M_batch: Optional[torch.Tensor] = None
        self._C_batch: Optional[torch.Tensor] = None

        self.isd_head = nn.Sequential(
            nn.Linear(key_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.slot_proj = nn.Linear(val_dim, 4 * val_dim, bias=False)
        self.shadow_ledger: List[ShadowLedgerEntry] = []
        self._write_step: int = 0

    def _ensure_batch(self, batch_size: int):
        if self.M_ep.dtype != torch.float32:
            self.M_ep.data = self.M_ep.data.float()
        if self.C_ep.dtype != torch.float32:
            self.C_ep.data = self.C_ep.data.float()
        if batch_size <= 1:
            return
        dev = self.M_ep.device
        if (
            self._M_batch is None
            or self._M_batch.shape[0] < batch_size
            or self._M_batch.device != dev
            or self._M_batch.dtype != torch.float32
        ):
            m_buf = torch.zeros((batch_size, self.val_dim, self.key_dim), device=dev, dtype=torch.float32)
            c_buf = torch.eye(self.key_dim, device=dev, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1).clone() * self.reg_eps
            m_buf[0].copy_(self.M_ep)
            c_buf[0].copy_(self.C_ep)
            self._M_batch = m_buf
            self._C_batch = c_buf

    def reset_session(self):
        self.M_ep.zero_()
        self.C_ep.copy_(torch.eye(self.key_dim, device=self.C_ep.device, dtype=torch.float32) * self.reg_eps)
        if self._M_batch is not None:
            self._M_batch.zero_()
            eye = torch.eye(self.key_dim, device=self._C_batch.device, dtype=torch.float32) * self.reg_eps
            self._C_batch.copy_(eye.unsqueeze(0).expand_as(self._C_batch))
        self.shadow_ledger.clear()
        self._write_step = 0

    def reset_slots(self, reset_mask: List[bool]):
        B = len(reset_mask)
        self._ensure_batch(B)
        eye = torch.eye(self.key_dim, device=self.C_ep.device, dtype=torch.float32) * self.reg_eps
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
            self._write_step = 0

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
        B = key.shape[0]
        self._ensure_batch(B)
        eye = torch.eye(self.key_dim, device=self.C_ep.device, dtype=torch.float32) * self.reg_eps
        do_decay = (g_write > 0.0) and (self.decay < 1.0)
        if B == 1:
            k_raw = key.detach().float().squeeze(0)
            v_raw = val.detach().float().squeeze(0)
            if (not torch.isfinite(k_raw).all()) or (not torch.isfinite(v_raw).all()):
                return
            k = F.normalize(k_raw, dim=-1, eps=1e-6)
            v_norm = v_raw.norm().clamp_min(1e-6)
            v = v_raw * torch.clamp(20.0 / v_norm, max=1.0)
            if do_decay:
                self.C_ep.mul_(self.decay).add_(eye * (1.0 - self.decay))
                self.M_ep.mul_(self.decay)
            self.C_ep.add_(torch.outer(k, k) * g_write)
            self.M_ep.add_(torch.outer(v, k) * g_write)
            m_norm = self.M_ep.norm()
            if not torch.isfinite(m_norm):
                self.M_ep.zero_()
                self.C_ep.copy_(eye)
            elif float(m_norm.item()) > 100.0:
                self.M_ep.mul_(100.0 / m_norm)
            if g_write < 0.0:
                # Гарантируем симметрию и минимальный диагональный гребень после вычитания
                self.C_ep.copy_(0.5 * (self.C_ep + self.C_ep.T))
                diag = self.C_ep.diagonal()
                diag.clamp_(min=self.reg_eps)
            if self._M_batch is not None:
                self._M_batch[0].copy_(self.M_ep)
                self._C_batch[0].copy_(self.C_ep)
        else:
            k_raw = key.detach().float()
            v_raw = val.detach().float()
            ok_b = torch.isfinite(k_raw).all(dim=-1) & torch.isfinite(v_raw).all(dim=-1)
            k_clean = torch.where(ok_b.unsqueeze(-1), torch.nan_to_num(k_raw, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(k_raw))
            v_clean = torch.where(ok_b.unsqueeze(-1), torch.nan_to_num(v_raw, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(v_raw))
            k = F.normalize(k_clean, dim=-1, eps=1e-6) * ok_b.float().unsqueeze(-1)
            v_norms = v_clean.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            v = v_clean * torch.clamp(20.0 / v_norms, max=1.0)
            if do_decay:
                self._C_batch[:B].mul_(self.decay).add_(eye.unsqueeze(0) * (1.0 - self.decay))
                self._M_batch[:B].mul_(self.decay)
            self._C_batch[:B].baddbmm_(k.unsqueeze(-1), k.unsqueeze(1), alpha=g_write)
            self._M_batch[:B].baddbmm_(v.unsqueeze(-1), k.unsqueeze(1), alpha=g_write)
            m_norms = self._M_batch[:B].flatten(1).norm(dim=1)
            for b_i in range(B):
                mn = m_norms[b_i]
                if not torch.isfinite(mn):
                    self._M_batch[b_i].zero_()
                    self._C_batch[b_i].copy_(eye)
                elif float(mn.item()) > 100.0:
                    self._M_batch[b_i].mul_(100.0 / mn)
            self.M_ep.copy_(self._M_batch[0])
            self.C_ep.copy_(self._C_batch[0])

    def record_step(self, chunk_tag: int, key: torch.Tensor, val: torch.Tensor, entropy: float, write_weight: float = 1.0):
        if write_weight < 0.15:
            return
        self._write_step += 1
        self.write_or_erase(key, val, g_write=float(write_weight))
        self.shadow_ledger.append(
            ShadowLedgerEntry(
                chunk_tag=chunk_tag,
                write_step=self._write_step,
                key_cpu=key[0:1].detach().to("cpu", dtype=torch.float32),
                val_cpu=val[0:1].detach().to("cpu", dtype=torch.float32),
                prev_entropy=float(entropy),
                write_weight=float(write_weight),
            )
        )
        if len(self.shadow_ledger) > 128:
            self.shadow_ledger.pop(0)

    def detect_dead_end(self, query: torch.Tensor, current_entropy: float) -> Optional[int]:
        if query.shape[0] > 1:
            return None
        isd_dtype = self.isd_head[0].weight.dtype
        isd_prob = torch.sigmoid(self.isd_head(query.mean(dim=1).to(dtype=isd_dtype))).mean().item()
        if len(self.shadow_ledger) >= 3:
            last_ents = [e.prev_entropy for e in self.shadow_ledger[-3:]]
            stagnation = all(abs(e - current_entropy) < 1e-3 for e in last_ents) and current_entropy > 3.0
            if stagnation or isd_prob > 0.90:
                return self.shadow_ledger[-2].chunk_tag
        return None

    def rollback_from_ledger(self, target_chunk_tag: int):
        """Decay-компенсированное вычитание: вычитает ровно decay^age от исходной записи."""
        device = self.M_ep.device
        while self.shadow_ledger and self.shadow_ledger[-1].chunk_tag >= target_chunk_tag:
            entry = self.shadow_ledger.pop()
            age = max(0, self._write_step - entry.write_step)
            w_rem = float(getattr(entry, "write_weight", 1.0)) * float(self.decay ** age)
            self.write_or_erase(
                entry.key_cpu.to(device),
                entry.val_cpu.to(device),
                g_write=-w_rem,
            )

    def read_slots(self, query: torch.Tensor) -> torch.Tensor:
        B = query.shape[0]
        self._ensure_batch(B)
        q_mean = F.normalize(query.mean(dim=1).float(), dim=-1, eps=1e-6)
        if B == 1:
            c_mat = self.C_ep.detach().float().clone().unsqueeze(0)
            m_snap = self.M_ep.detach().float().clone().unsqueeze(0)
        else:
            c_mat = self._C_batch[:B].detach().float().clone()
            m_snap = self._M_batch[:B].detach().float().clone()
        x = torch.zeros_like(q_mean)
        r = q_mean.clone()
        p = r.clone()
        rs_old = (r * r).sum(dim=-1, keepdim=True)
        for _ in range(4):
            ap = torch.bmm(c_mat, p.unsqueeze(-1)).squeeze(-1) + self.reg_eps * p
            alpha = rs_old / ((p * ap).sum(dim=-1, keepdim=True) + 1e-8)
            x = x + alpha * p
            r = r - alpha * ap
            rs_new = (r * r).sum(dim=-1, keepdim=True)
            p = r + (rs_new / (rs_old + 1e-8)) * p
            rs_old = rs_new
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x_norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x = x * torch.clamp(10.0 / x_norm, max=1.0)
        m_snap = torch.nan_to_num(m_snap, nan=0.0, posinf=0.0, neginf=0.0)
        read_f32 = torch.nan_to_num(torch.bmm(m_snap, x.unsqueeze(-1)).squeeze(-1), nan=0.0, posinf=0.0, neginf=0.0)
        r_norm = read_f32.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        read_f32 = read_f32 * torch.clamp(30.0 / r_norm, max=1.0)
        read_vec = read_f32.to(dtype=self.slot_proj.weight.dtype)
        return self.slot_proj(read_vec).view(B, 4, self.val_dim)


class GatedKalmaNetOrthogonalizer(nn.Module):
    """Прямая ковариация R_t с пополнением гребня (1 - decay)*lambda*I и 4-шаговым CG."""
    def __init__(self, dim: int = 512, decay: float = 0.95, ridge_lambda: float = 0.1):
        super().__init__()
        self.dim = dim
        self.decay = decay
        self.ridge_lambda = ridge_lambda
        self.register_buffer("R_cov", torch.eye(dim, dtype=torch.float32) * ridge_lambda, persistent=False)
        self._R_cov_batch: Optional[torch.Tensor] = None

    def _ensure_batch(self, batch_size: int):
        if self.R_cov.dtype != torch.float32:
            self.R_cov.data = self.R_cov.data.float()
        if batch_size <= 1:
            return
        dev = self.R_cov.device
        if (
            self._R_cov_batch is None
            or self._R_cov_batch.shape[0] < batch_size
            or self._R_cov_batch.device != dev
            or self._R_cov_batch.dtype != torch.float32
        ):
            eye = torch.eye(self.dim, device=dev, dtype=torch.float32) * self.ridge_lambda
            buf = eye.unsqueeze(0).expand(batch_size, -1, -1).clone()
            buf[0].copy_(self.R_cov)
            self._R_cov_batch = buf

    def reset_session(self):
        eye = torch.eye(self.dim, device=self.R_cov.device, dtype=torch.float32) * self.ridge_lambda
        self.R_cov.copy_(eye)
        if self._R_cov_batch is not None:
            self._R_cov_batch.copy_(eye.unsqueeze(0).expand_as(self._R_cov_batch))

    def reset_slots(self, reset_mask: List[bool]):
        self._ensure_batch(len(reset_mask))
        eye = torch.eye(self.dim, device=self.R_cov.device, dtype=torch.float32) * self.ridge_lambda
        for b, do_reset in enumerate(reset_mask):
            if not do_reset:
                continue
            if b == 0:
                self.R_cov.copy_(eye)
            if self._R_cov_batch is not None:
                self._R_cov_batch[b].copy_(eye)

    def slice_batch(self, keep_indices: List[int]):
        if not keep_indices or self._R_cov_batch is None:
            return
        self._ensure_batch(max(keep_indices) + 1)
        self._R_cov_batch = self._R_cov_batch[keep_indices].clone()
        self.R_cov.copy_(self._R_cov_batch[0])

    def forward(self, keys: torch.Tensor) -> torch.Tensor:
        B, M, D = keys.shape
        self._ensure_batch(B)
        orig_dtype = keys.dtype
        k_f32 = keys.float()
        eye = torch.eye(D, device=keys.device, dtype=torch.float32) * self.ridge_lambda

        with torch.no_grad():
            k_norm = F.normalize(k_f32.mean(dim=1), dim=-1, eps=1e-6)
            if B == 1:
                self.R_cov.mul_(self.decay).add_(eye * (1.0 - self.decay))
                self.R_cov.add_(torch.outer(k_norm[0], k_norm[0]) * (1.0 - self.decay))
                if self._R_cov_batch is not None:
                    self._R_cov_batch[0].copy_(self.R_cov)
            else:
                self._R_cov_batch[:B].mul_(self.decay).add_(eye.unsqueeze(0) * (1.0 - self.decay))
                self._R_cov_batch[:B].baddbmm_(k_norm.unsqueeze(-1), k_norm.unsqueeze(1), alpha=(1.0 - self.decay))
                self.R_cov.copy_(self._R_cov_batch[0])

        r_mat = self.R_cov.detach().float().clone().unsqueeze(0) if B == 1 else self._R_cov_batch[:B].detach().float().clone()
        rhs = k_f32.transpose(1, 2).contiguous()
        x = torch.zeros_like(rhs)
        r = rhs.clone()
        p = r.clone()
        rs_old = (r * r).sum(dim=1, keepdim=True)
        for _ in range(4):
            ap = torch.bmm(r_mat, p)
            alpha = rs_old / ((p * ap).sum(dim=1, keepdim=True) + 1e-8)
            x = x + alpha * p
            r = r - alpha * ap
            rs_new = (r * r).sum(dim=1, keepdim=True)
            p = r + (rs_new / (rs_old + 1e-8)) * p
            rs_old = rs_new
        ortho = x.transpose(1, 2) * self.ridge_lambda

        out = 0.5 * k_f32 + 0.5 * F.normalize(ortho, dim=-1) * k_f32.norm(dim=-1, keepdim=True)
        return out.to(orig_dtype)


class CoveragePenalty(nn.Module):
    """
    Write-Redundancy CoveragePenalty v3.1:
    Пенальти растёт при повторной ЗАПИСИ близкого чанка (write_redundancy_contig в M+),
    а НЕ при чтении — чтение редкой формулы не ухудшает её вес, а переписывание
    прочитанного обратно в память подавляется отрицательным bias в bus_cross_attn.
    """
    def __init__(self, penalty_scale: float = 0.35, decay: float = 0.9):
        super().__init__()
        self.penalty_scale = nn.Parameter(torch.tensor(penalty_scale, dtype=torch.float32))
        self.decay = decay
        self.coverage_counts: Optional[torch.Tensor] = None

    def reset_session(self):
        self.coverage_counts = None

    def reset_slots(self, reset_mask: List[bool]):
        pass

    def slice_batch(self, keep_indices: List[int]):
        pass

    def compute_bias(
        self,
        num_hist_slots: int,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int = 1,
        archive: Optional[object] = None,
        slot_spans: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        bias = torch.zeros((batch_size, num_hist_slots), device=device, dtype=torch.float32)
        archives = getattr(archive, "_archives", None) if archive is not None else None
        slots_per_frag = int(getattr(archive, "slots_per_layer", 8)) if archive is not None else 8
        if not archives:
            return bias.to(device=device, dtype=dtype)

        m_span_pair = slot_spans.get("m_plus") if slot_spans else None
        scale = float(self.penalty_scale.abs().detach().item())
        for b in range(min(batch_size, len(archives))):
            arch_b = archives[b]
            idxs = getattr(arch_b, "last_retrieved_indices", [])
            w_red = getattr(arch_b, "write_redundancy_contig", None)
            if not idxs or w_red is None:
                continue
            start_col = m_span_pair[0] if m_span_pair is not None else max(0, num_hist_slots - len(idxs) * slots_per_frag)
            for j, real_i in enumerate(idxs):
                if real_i >= arch_b.n_items:
                    continue
                red_val = float(w_red[real_i].item())
                if red_val > 0.0:
                    c0 = start_col + j * slots_per_frag
                    c1 = min(num_hist_slots, c0 + slots_per_frag)
                    bias[b, c0:c1] = -scale * red_val
        return bias.to(device=device, dtype=dtype)

    @torch.no_grad()
    def update(
        self,
        attn_weights_hist: torch.Tensor,
        archive: Optional[object] = None,
        slot_spans: Optional[Dict[str, Tuple[int, int]]] = None,
    ):
        # Чтение больше не увеличивает пенальти — штраф формируется при повторной записи в archive_chunk
        return
