# =============================================================================
# DS-MSH + CALM-ROUTER (DUAL-SPEED MIMETIC SPLIT HEADS + LAYER-1 CUE ROUTER)
#   1) DS-MSH: разделяет 32 головы каждого слоя RWKV-7 на:
#        - n_slow_heads=8  Mimetic Slow Heads (ослабленное затухание w - shift,
#          удлиняющее эффективный радиус памяти S_l)
#        - 24              SANE Fast Heads (исходное быстрое затухание)
#   2) CALM-Router:
#        - Слой 1 формирует компактный маркер важности cue [B, T, 64]
#        - Слои 2..4 модулируют силу записи v (и ключа) медленных голов по cue,
#          учась избирательно запоминать редкие факты и игнорировать дистракторы.
#   Бюджет: ~0.20M параметров, < 0.05 мс оверхеда на T=1, совместимо с CUDA Graph.
# =============================================================================
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DSMSHCalmModule(nn.Module):
    """
    Объединённый контроллер DS-MSH + CALM-Router для 24-слойного RWKV-7 (H=32, N=64).
    """

    def __init__(
        self,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        hidden_size: int = 2048,
        n_slow_heads: int = 8,
        d_cue: int = 64,
        calm_layers: Tuple[int, ...] = (2, 3, 4),
        init_slow_shift: float = -2.5,
    ):
        super().__init__()
        self.n_layer = int(n_layer)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.hidden_size = int(hidden_size)
        self.n_slow_heads = int(n_slow_heads)
        self.slow_dim = self.n_slow_heads * self.head_dim  # 8 * 64 = 512 каналов
        self.d_cue = int(d_cue)
        self.calm_layers = tuple(int(l) for l in calm_layers)

        # 1. DS-MSH: обучаемый неотрицательный сдвиг w для 8 медленных голов каждого слоя
        #    В RWKV-7 decay = exp(-0.6065 * sigmoid(w)); вычитание shift > 0 снижает распад -> decay -> 1
        self.w_slow_shift_raw = nn.Parameter(
            torch.full((n_layer, self.slow_dim), float(init_slow_shift), dtype=torch.float32)
        )

        # 2. CALM-Router: Слой 1 извлекает cue [B, T, 64]
        self.cue_norm = nn.RMSNorm(hidden_size)
        self.cue_proj = nn.Linear(hidden_size, d_cue, bias=False)

        # Слои 2..4 формируют поголовный гейт записи для 8 медленных голов (старт = 1.0, без срыва базы)
        self.calm_gates = nn.ModuleDict()
        for l_idx in self.calm_layers:
            lin = nn.Linear(hidden_size + d_cue, self.n_slow_heads, bias=True)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.calm_gates[str(l_idx)] = lin
        self._w_folded: bool = False
        self._orig_w0_slow: list = []

    def get_w_shift(self, layer_idx: int, dtype: torch.dtype) -> torch.Tensor:
        """Возвращает неотрицательный сдвиг [1, 1, slow_dim] для первых n_slow_heads голов слоя."""
        shift = F.softplus(self.w_slow_shift_raw[layer_idx].float()).clamp(0.0, 4.0)
        return shift.view(1, 1, self.slow_dim).to(dtype=dtype)

    @torch.no_grad()
    def fold_into_rwkv(self, rwkv_blocks) -> None:
        """Сворачивает w_slow_shift прямо в blocks[l].att.w0[:slow_dim] (0 мс на T=1)."""
        n_b = min(self.n_layer, len(rwkv_blocks))
        if not self._w_folded or len(self._orig_w0_slow) != n_b:
            self._orig_w0_slow = [
                rwkv_blocks[l].att.w0.detach()[: self.slow_dim].cpu().clone()
                for l in range(n_b)
            ]
        for l in range(n_b):
            w0 = rwkv_blocks[l].att.w0
            orig = self._orig_w0_slow[l].to(device=w0.device, dtype=torch.float32)
            shift = F.softplus(self.w_slow_shift_raw[l].detach().float()).clamp(0.0, 4.0).to(device=w0.device)
            w0.data[: self.slow_dim].copy_((orig - shift).to(dtype=w0.dtype))
        self._w_folded = True

    @torch.no_grad()
    def unfold_from_rwkv(self, rwkv_blocks) -> None:
        """Восстанавливает исходные w0[:slow_dim] перед training/backward."""
        if not self._w_folded:
            return
        n_b = min(len(self._orig_w0_slow), len(rwkv_blocks))
        for l in range(n_b):
            w0 = rwkv_blocks[l].att.w0
            w0.data[: self.slow_dim].copy_(self._orig_w0_slow[l].to(device=w0.device, dtype=w0.dtype))
        self._w_folded = False

    def apply_ds_msh_to_w(self, layer_idx: int, w: torch.Tensor) -> torch.Tensor:
        """Ослабляет затухание первых n_slow_heads голов: w[..., :512] -= shift."""
        if self._w_folded:
            return w
        shift = self.get_w_shift(layer_idx, dtype=w.dtype)
        w_slow = w[..., : self.slow_dim] - shift
        return torch.cat([w_slow, w[..., self.slow_dim :]], dim=-1)

    def extract_layer1_cue(self, h_layer1: torch.Tensor) -> torch.Tensor:
        """Вызывается после слоя 1: возвращает cue [B, T, d_cue=64]."""
        dt = self.cue_proj.weight.dtype
        return torch.tanh(self.cue_proj(self.cue_norm(h_layer1.to(dtype=dt))))

    def apply_calm_to_v(
        self,
        layer_idx: int,
        x_in: torch.Tensor,
        cue: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """
        На слоях {2, 3, 4} модулирует амплитуду записи v медленных голов:
          scale = 1.0 + 0.6 * tanh(gate([x_in, cue])) in [0.4, 1.6]
        При нулевой инициализации scale == 1.0 (100% сохранение стартового поведения RWKV-7).
        """
        key = str(layer_idx)
        if key not in self.calm_gates or cue is None:
            return v

        gate_mod = self.calm_gates[key]
        dt = gate_mod.weight.dtype
        g_in = torch.cat([x_in.to(dtype=dt), cue.to(dtype=dt)], dim=-1)  # [B, T, 2048 + 64]
        raw_g = gate_mod(g_in)  # [B, T, n_slow_heads]
        scale = (1.0 + 0.6 * torch.tanh(raw_g.float())).to(dtype=v.dtype)  # [B, T, 8]

        B, T, _ = v.shape
        v_slow = v[..., : self.slow_dim].view(B, T, self.n_slow_heads, self.head_dim)
        v_slow = (v_slow * scale.unsqueeze(-1)).reshape(B, T, self.slow_dim)
        return torch.cat([v_slow, v[..., self.slow_dim :]], dim=-1)