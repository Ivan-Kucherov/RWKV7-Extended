# =============================================================================
# ОБЛЕГЧЕННЫЙ АРИФМЕТИЧЕСКИЙ КОНТУР (GROUPED STATE READER + FLOAT64 ALU)
# =============================================================================
from __future__ import annotations

import math
import re
import random
from typing import Optional, Dict, Tuple, List, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# Константы операций
OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_POW = 0, 1, 2, 3, 4
OP_SQRT, OP_LOG, OP_SIGN, OP_ABS, OP_MOD, OP_NOP = 5, 6, 7, 8, 9, 10
NUM_OPS = 11
UNARY_OP_IDS = (OP_SQRT, OP_LOG, OP_SIGN, OP_ABS)


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 15, eps: float = 1e-6) -> torch.Tensor:
    """Проекция на многогранник Биркгофа (дважды стохастическая матрица, mHC)."""
    x = logits.float()
    x = x - x.amax(dim=-1, keepdim=True)
    m = torch.exp(x.clamp(-20.0, 20.0))
    for _ in range(n_iters):
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
    return m


class GroupedStateReader(nn.Module):
    """
    Сжимает считанные зондами представления r_all_layers [B, L, n_probes, hidden_size]
    путем группировки соседних слоев по n (group_size) в латентный вектор [B, d_latent].
    """
    def __init__(
        self,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        n_probes: int = 8,
        group_size: int = 4,
        d_latent: int = 128,
    ):
        super().__init__()
        assert n_layer % group_size == 0, f"n_layer ({n_layer}) должен делиться на group_size ({group_size})"
        self.n_layer = n_layer
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_probes = n_probes
        self.group_size = group_size
        self.num_groups = n_layer // group_size
        self.d_latent = d_latent

        hidden_size = n_heads * head_dim
        self.head_proj = nn.Linear(n_probes * head_dim, head_dim)
        self.in_group_weights = nn.Parameter(torch.zeros(self.num_groups, group_size))
        self.group_projs = nn.ModuleList([
            nn.Linear(hidden_size, d_latent) for _ in range(self.num_groups)
        ])
        # 3 раздельных вектора пулинга групп слоёв для (op, a, b) + slack-строки для Sinkhorn-Knopp
        self.group_pool_weights = nn.Parameter(torch.zeros(3, self.num_groups))
        self.group_pool_slack = nn.Parameter(torch.zeros(max(0, self.num_groups - 3), self.num_groups))
        self.out_norm = nn.LayerNorm(d_latent)

    def forward(self, r_all_layers: torch.Tensor) -> torch.Tensor:
        """
        Args:
            r_all_layers: [B, 24, n_probes, 2048]
        Returns:
            latent: [B, 3, d_latent]
        """
        B, L, P, _ = r_all_layers.shape
        r_heads = r_all_layers.view(B, L, P, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        r_heads = r_heads.reshape(B, L, self.n_heads, P * self.head_dim)
        h_layers = self.head_proj(r_heads).reshape(B, L, self.n_heads * self.head_dim)

        h_grouped = h_layers.view(B, self.num_groups, self.group_size, -1)
        in_w = F.softmax(self.in_group_weights.float(), dim=-1).to(dtype=h_grouped.dtype)
        h_group_pooled = (h_grouped * in_w.unsqueeze(0).unsqueeze(-1)).sum(dim=2)

        w_stack = torch.stack([p.weight for p in self.group_projs], dim=0)
        b_stack = torch.stack([p.bias for p in self.group_projs], dim=0)
        g_latents = torch.einsum("bgd,god->bgo", h_group_pooled, w_stack) + b_stack.unsqueeze(0)

        if self.num_groups > 3:
            full_logits = torch.cat([self.group_pool_weights, self.group_pool_slack], dim=0)
            g_w = sinkhorn_knopp(full_logits, n_iters=15)[:3].to(dtype=g_latents.dtype)
        elif self.num_groups == 3:
            g_w = sinkhorn_knopp(self.group_pool_weights, n_iters=15).to(dtype=g_latents.dtype)
        else:
            g_w = F.softmax(self.group_pool_weights.float(), dim=-1).to(dtype=g_latents.dtype)
        latent = torch.einsum("bgo,kg->bko", g_latents, g_w)  # [B, 3, d_latent]
        return self.out_norm(latent)


class OperandHead(nn.Module):
    def __init__(self, in_dim: int, num_digits: int = 10, min_exp: int = -12, max_exp: int = 15):
        super().__init__()
        self.num_digits = num_digits
        self.min_exp = min_exp
        self.max_exp = max_exp
        self.num_exps = max_exp - min_exp + 1

        self.sign_head = nn.Linear(in_dim, 2)
        self.exp_head = nn.Linear(in_dim, self.num_exps)
        # Каскад (sign + exp -> digits): +3K параметров, убирает рассинхрон порядка и разрядов
        self.digit_head = nn.Linear(in_dim + 2 + self.num_exps, num_digits * 10)
        self.log_mod_head = nn.Linear(in_dim, 1)

        # Нормализованная мантисса d_0.d_1...d_{D-1}: степени [0, -1, ..., -(D-1)]
        self.register_buffer(
            "digit_exps",
            torch.arange(0, -num_digits, -1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "scale_exps",
            torch.arange(min_exp, max_exp + 1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "digit_vals",
            torch.arange(10, dtype=torch.long),
            persistent=False,
        )

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = h.shape[0]
        sign_logits = self.sign_head(h)
        exp_logits = self.exp_head(h)
        log_mod_pred = self.log_mod_head(h).squeeze(-1)

        sign_probs = F.softmax(sign_logits.float(), dim=-1)
        exp_probs = F.softmax(exp_logits.float(), dim=-1)

        h_dig = torch.cat([h, sign_probs.to(dtype=h.dtype), exp_probs.to(dtype=h.dtype)], dim=-1)
        digit_logits = self.digit_head(h_dig).view(B, self.num_digits, 10)

        sign_st = F.one_hot(sign_probs.argmax(dim=-1), 2).float() - sign_probs.detach() + sign_probs
        sign_val = (sign_st[:, 0] - sign_st[:, 1]).double()

        digit_probs = F.softmax(digit_logits.float(), dim=-1)
        digit_st = F.one_hot(digit_probs.argmax(dim=-1), 10).float() - digit_probs.detach() + digit_probs
        digit_num = (digit_st.double() * self.digit_vals.double().view(1, 1, 10)).sum(dim=-1)
        powers_10 = torch.pow(10.0, self.digit_exps.double())
        mantissa = (digit_num * powers_10.view(1, self.num_digits)).sum(dim=-1)

        exp_st = F.one_hot(exp_probs.argmax(dim=-1), self.num_exps).float() - exp_probs.detach() + exp_probs
        powers_exp = torch.pow(10.0, self.scale_exps.double())
        scale = (exp_st.double() * powers_exp.view(1, self.num_exps)).sum(dim=-1)

        return {
            "sign_logits": sign_logits,
            "digit_logits": digit_logits,
            "exp_logits": exp_logits,
            "log_mod_pred": log_mod_pred,
            "value_f64": sign_val * mantissa * scale,
        }


class ArithmeticStateModule(nn.Module):
    """
    Облегченный арифметический контур:
      - state_gate оценивает момент срабатывания на токене-триггере ('=', ')', ' ')
      - GroupedStateReader сжимает состояния по группам из n слоев
      - OperandHead x2 + op_head декодируют (a, b, op)
      - Точный float64 ALU вычисляет результат и возвращает его в состояния RWKV-7
    """
    def __init__(
        self,
        reinjection: nn.Module,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        hidden_size: int = 2048,
        n_probes: int = 8,
        group_size: int = 4,
        d_latent: int = 128,
        d_attn: int = 256,
        num_digits: int = 10,
        min_exp: int = -12,
        max_exp: int = 15,
        out_digits: int = 12,
        gate_layer_idx: int = 18,
        win_len: int = 32,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.num_digits = num_digits
        self.min_exp = min_exp
        self.max_exp = max_exp
        self.num_exps = max_exp - min_exp + 1
        self.out_digits = out_digits
        self.gate_layer_idx = min(gate_layer_idx, n_layer - 1)
        self.win_len = win_len
        self.win_dropout = 0.15
        self.last_metrics: Dict[str, float] = {}

        self.state_gate = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

        self.state_reader = GroupedStateReader(
            n_layer=n_layer,
            n_heads=n_heads,
            head_dim=head_dim,
            n_probes=n_probes,
            group_size=group_size,
            d_latent=d_latent,
        )

        # Раздельный пулинг layer_hiddens для (op, a, b) через один общий hiddens_proj (+48 параметров)
        self.hidden_layer_weights = nn.Parameter(
            torch.linspace(1.0, -0.5, n_layer).unsqueeze(0).repeat(3, 1)
        )
        self.hiddens_proj = nn.Sequential(
            nn.Linear(hidden_size, d_latent * 2),
            nn.SiLU(),
            nn.LayerNorm(d_latent * 2),
        )

        # 3x3 mHC-миксер потоков (op, a, b): старт близок к I_3
        self.stream_mhc_logits = nn.Parameter(torch.eye(3) * 4.0)

        # Локальное окно последних W=32 эмбеддингов с контекстуализацией (Conv1d + Self-Attn)
        self.win_proj = nn.Linear(hidden_size, d_latent)
        self.win_pos_emb = nn.Parameter(torch.randn(win_len, d_latent) * 0.02)
        self.win_conv = nn.Conv1d(d_latent, d_latent, kernel_size=3, padding=1)
        self.win_self_attn = nn.MultiheadAttention(d_latent, num_heads=4, batch_first=True)
        self.win_self_norm = nn.LayerNorm(d_latent)
        self.win_ctx_gate = nn.Parameter(torch.tensor(0.0))
        self.win_queries = nn.Parameter(torch.randn(3, d_latent) * 0.02)
        self.win_attn = nn.MultiheadAttention(d_latent, num_heads=4, batch_first=True)
        self.win_norm = nn.LayerNorm(d_latent)

        in_ext = d_latent * 4  # latent(128) + h_ctx(256) + win_ctx(128)
        self.mlp_op = nn.Sequential(
            nn.Linear(in_ext, d_latent * 2),
            nn.SiLU(),
            nn.LayerNorm(d_latent * 2),
        )
        self.op_head = nn.Linear(d_latent * 2, NUM_OPS)

        self.mlp_a = nn.Sequential(
            nn.Linear(in_ext + NUM_OPS, d_latent * 2),
            nn.SiLU(),
            nn.LayerNorm(d_latent * 2),
        )
        self.mlp_b = nn.Sequential(
            nn.Linear(in_ext + NUM_OPS, d_latent * 2),
            nn.SiLU(),
            nn.LayerNorm(d_latent * 2),
        )
        # Residual-каскад (op, b) -> a с нулевой инициализацией выхода
        b_cond_dim = d_latent * 2 + 2 + self.num_exps
        self.b_to_a_proj = nn.Sequential(
            nn.Linear(b_cond_dim, d_latent),
            nn.SiLU(),
            nn.Linear(d_latent, d_latent * 2),
        )
        nn.init.zeros_(self.b_to_a_proj[-1].weight)
        nn.init.zeros_(self.b_to_a_proj[-1].bias)

        self.head_a = OperandHead(d_latent * 2, num_digits=num_digits, min_exp=min_exp, max_exp=max_exp)
        self.head_b = OperandHead(d_latent * 2, num_digits=num_digits, min_exp=min_exp, max_exp=max_exp)
        self.tf_prob: float = 0.85

        num_fourier = 8
        self.register_buffer(
            "fourier_freqs",
            torch.exp(torch.linspace(0.0, math.log(64.0), num_fourier, dtype=torch.float32)),
            persistent=False,
        )
        # Нормализованная научная нотация выхода ALU:
        # sign_oh(2) + is_zero(1) + is_int(1) + exp_oh(28) + digits_oh(out_digits*10)
        # + y_log_mod(1) + fourier(16) + op_st(11) + a_log(1) + b_log(1) + is_invalid(1)
        alu_feat_dim = 2 + 1 + 1 + self.num_exps + out_digits * 10 + 1 + 2 * num_fourier + NUM_OPS + 2 + 1
        self.result_encoder = nn.Sequential(
            nn.Linear(alu_feat_dim + d_latent, d_attn),
            nn.SiLU(),
            nn.LayerNorm(d_attn),
        )
        self.reinjection = reinjection

    def predict_gate(self, layer_hiddens: List[torch.Tensor]) -> torch.Tensor:
        h = layer_hiddens[self.gate_layer_idx]
        if h.ndim == 3:
            h = h[:, -1, :]
        h = h.to(dtype=self.state_gate[1].weight.dtype)
        return self.state_gate(h).squeeze(-1)

    def _run_alu(self, a: torch.Tensor, b: torch.Tensor, op_st: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        op_id = op_st.argmax(dim=-1)

        b_is_zero = b.abs() < 1e-12
        safe_b = torch.where(b_is_zero, torch.where(b >= 0, 1e-12, -1e-12), b)

        exp_clamped = b.clamp(-12.0, 12.0)
        pow_non_int_neg = (a < 0.0) & ((b - torch.round(b)).abs() > 1e-6)
        raw_pow_mag = torch.exp(exp_clamped * torch.log(a.abs().clamp(1e-12, 1e12)))
        pow_overflow = (b.abs() > 12.0) | (raw_pow_mag >= 1e15) | (a.abs() > 1e12) | pow_non_int_neg
        abs_pow = raw_pow_mag.clamp_max(1e15)
        int_sign = torch.where(torch.round(exp_clamped) % 2 == 0, 1.0, -1.0)
        y_pow = torch.where(a >= 0, abs_pow, int_sign * abs_pow)

        y_add = a + b
        y_sub = a - b
        y_mul = a * b
        y_div_unclamped = a / safe_b
        div_invalid = b_is_zero | (y_div_unclamped.abs() >= 1e15)
        y_div = y_div_unclamped.clamp(-1e15, 1e15)

        sqrt_invalid = a < 0.0
        y_sqrt = torch.where(sqrt_invalid, torch.zeros_like(a), torch.sqrt(a.clamp_min(0.0)))

        log_invalid = a <= 0.0
        y_log = torch.where(log_invalid, torch.zeros_like(a), torch.log(a.clamp_min(1e-12)))

        y_sign = torch.where(a > 1e-12, 1.0, torch.where(a < -1e-12, -1.0, 0.0))
        y_abs = a.abs()
        y_mod = torch.where(b_is_zero, torch.zeros_like(a), torch.remainder(a, safe_b))
        y_nop = torch.zeros_like(a)

        candidates = torch.stack(
            [y_add, y_sub, y_mul, y_div, y_pow, y_sqrt, y_log, y_sign, y_abs, y_mod, y_nop],
            dim=-1,
        )
        candidates = torch.nan_to_num(candidates, nan=0.0, posinf=1e15, neginf=-1e15)
        y_raw = (candidates * op_st).sum(dim=-1)

        op_invalid = (
            ((op_id == OP_DIV) & div_invalid)
            | ((op_id == OP_POW) & pow_overflow)
            | ((op_id == OP_SQRT) & sqrt_invalid)
            | ((op_id == OP_LOG) & log_invalid)
            | ((op_id == OP_MOD) & b_is_zero)
            | (y_raw.abs() >= 1e15)
        )
        y = torch.where(op_invalid, torch.zeros_like(y_raw), y_raw.clamp(-1e15, 1e15))
        return y, op_invalid.float()

    def _encode_sci_features(self, y_f64: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Кодирует float64 результат ALU в нормализованную научную нотацию (one-hot)."""
        sign_idx = (y_f64 < 0).long()
        sign_oh = F.one_hot(sign_idx, 2).float()
        abs_y = y_f64.abs()
        is_zero = abs_y < (10.0 ** self.min_exp)
        is_int = ((y_f64 - torch.round(y_f64)).abs() < 1e-6).float().unsqueeze(-1)

        safe_y = abs_y.clamp_min(10.0 ** self.min_exp)
        order = torch.floor(torch.log10(safe_y)).long().clamp(self.min_exp, self.max_exp)
        norm_m = abs_y / (10.0 ** order.double())
        scaled_int = torch.round(norm_m * (10.0 ** (self.out_digits - 1))).long()
        ovf = scaled_int >= (10 ** self.out_digits)
        if ovf.any():
            order = torch.where(ovf, (order + 1).clamp_max(self.max_exp), order)
            scaled_int = torch.where(ovf, scaled_int // 10, scaled_int)

        order = torch.where(is_zero, torch.full_like(order, self.min_exp), order)
        scaled_int = torch.where(is_zero, torch.zeros_like(scaled_int), scaled_int.clamp(0, 10 ** self.out_digits - 1))

        exp_oh = F.one_hot((order - self.min_exp).clamp(0, self.num_exps - 1), self.num_exps).float()
        exp_oh = torch.where(is_zero.unsqueeze(-1), torch.zeros_like(exp_oh), exp_oh)

        digits = []
        rem = scaled_int
        for _ in range(self.out_digits):
            digits.append(rem % 10)
            rem = rem // 10
        digits_t = torch.stack(digits[::-1], dim=-1)  # [B, out_digits]
        digits_oh = F.one_hot(digits_t, 10).float().reshape(y_f64.shape[0], -1)
        return sign_oh, is_zero.float().unsqueeze(-1), is_int, exp_oh, digits_oh

    def forward(
        self,
        r_all_layers: torch.Tensor,
        states_stack: torch.Tensor,
        trigger_mask: Optional[torch.Tensor] = None,
        teacher_targets: Optional[Dict[str, torch.Tensor]] = None,
        layer_hiddens_stack: Optional[torch.Tensor] = None,
        recent_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        target_dtype = self.state_reader.head_proj.weight.dtype
        B_sz = states_stack.shape[0]
        r_in = r_all_layers.to(dtype=target_dtype)
        latent_3 = self.state_reader(r_in)  # [B, 3, d_latent] для (op, a, b)
        mhc_w = sinkhorn_knopp(self.stream_mhc_logits, n_iters=15).to(dtype=target_dtype)
        latent_3 = torch.einsum("ij,bjd->bid", mhc_w, latent_3)

        if layer_hiddens_stack is not None:
            hw = F.softmax(self.hidden_layer_weights.float(), dim=-1).to(dtype=target_dtype)  # [3, L]
            h_pooled_3 = torch.einsum("bld,kl->bkd", layer_hiddens_stack.to(dtype=target_dtype), hw)
            h_ctx_3 = self.hiddens_proj(h_pooled_3)  # [B, 3, d_latent*2]
        else:
            h_ctx_3 = torch.zeros((B_sz, 3, latent_3.shape[-1] * 2), device=latent_3.device, dtype=target_dtype)

        if recent_embeds is not None and recent_embeds.shape[1] > 0:
            w_len = min(recent_embeds.shape[1], self.win_len)
            kv = self.win_proj(recent_embeds[:, -w_len:, :].to(dtype=target_dtype))
            kv = kv + self.win_pos_emb[-w_len:].unsqueeze(0).to(dtype=target_dtype)
            kv_c = kv + F.silu(self.win_conv(kv.transpose(1, 2)).transpose(1, 2))
            kv_sa, _ = self.win_self_attn(kv_c, kv_c, kv_c, need_weights=False)
            ctx_g = torch.tanh(self.win_ctx_gate.float()).to(dtype=target_dtype)
            kv = kv + ctx_g * (self.win_self_norm(kv_c + kv_sa) - kv)

            q_win = self.win_queries.unsqueeze(0).expand(B_sz, -1, -1).to(dtype=target_dtype)
            win_ctx_3, _ = self.win_attn(q_win, kv, kv, need_weights=False)
            win_ctx_3 = self.win_norm(win_ctx_3)  # [B, 3, d_latent]
            if self.training and self.win_dropout > 0.0:
                keep_mask = (torch.rand(B_sz, 1, 1, device=win_ctx_3.device) >= self.win_dropout).to(dtype=target_dtype)
                win_ctx_3 = win_ctx_3 * keep_mask
        else:
            win_ctx_3 = torch.zeros((B_sz, 3, latent_3.shape[-1]), device=latent_3.device, dtype=target_dtype)

        joint_3 = torch.cat([latent_3, h_ctx_3, win_ctx_3], dim=-1)  # [B, 3, d_latent*4]
        op_logits = self.op_head(self.mlp_op(joint_3[:, 0]))
        op_probs = F.softmax(op_logits.float(), dim=-1)
        op_st = (F.one_hot(op_probs.argmax(dim=-1), NUM_OPS).float() - op_probs.detach() + op_probs).double()

        op_cond = op_probs.to(dtype=target_dtype)
        feat_b = self.mlp_b(torch.cat([joint_3[:, 2], op_cond], dim=-1))
        out_b = self.head_b(feat_b)

        b_sign_p = F.softmax(out_b["sign_logits"].float(), dim=-1).to(dtype=target_dtype)
        b_exp_p = F.softmax(out_b["exp_logits"].float(), dim=-1).to(dtype=target_dtype)
        bin_prob = (op_probs[:, :OP_SQRT].sum(dim=-1) + op_probs[:, OP_MOD]).unsqueeze(-1).to(dtype=target_dtype)
        feat_a = self.mlp_a(torch.cat([joint_3[:, 1], op_cond], dim=-1))
        feat_a = feat_a + bin_prob * self.b_to_a_proj(torch.cat([feat_b, b_sign_p, b_exp_p], dim=-1))
        out_a = self.head_a(feat_a)

        use_tf = self.training and (teacher_targets is not None) and (self.tf_prob > 0.0)
        with torch.no_grad():
            a_pred = out_a["value_f64"].detach()
            b_pred = out_b["value_f64"].detach()
            op_pred = op_st.detach()

            if use_tf:
                dev = states_stack.device
                t_op_raw = teacher_targets["op"].to(device=dev, dtype=torch.long)
                valid_tf = (t_op_raw >= 0) & (t_op_raw < OP_NOP)
                tf_mask = valid_tf & (torch.rand(B_sz, device=dev) < self.tf_prob)

                safe_op_ids = torch.where(valid_tf, t_op_raw, torch.full_like(t_op_raw, OP_NOP))
                op_gt = F.one_hot(safe_op_ids, NUM_OPS).double()
                a_gt = torch.where(valid_tf, teacher_targets["a"].to(device=dev, dtype=torch.float64), 0.0)
                b_gt = torch.where(valid_tf, teacher_targets["b"].to(device=dev, dtype=torch.float64), 0.0)

                a_f64 = torch.where(tf_mask, a_gt, a_pred)
                b_f64 = torch.where(tf_mask, b_gt, b_pred)
                op_st_alu = torch.where(tf_mask.unsqueeze(-1), op_gt, op_pred)
            else:
                a_f64 = a_pred
                b_f64 = b_pred
                op_st_alu = op_pred

            y_f64, is_invalid = self._run_alu(a_f64, b_f64, op_st_alu)
            y_sign_oh, y_is_zero, y_is_int, y_exp_oh, y_digits_oh = self._encode_sci_features(y_f64)

        y_log_mod = (torch.sign(y_f64) * torch.log1p(y_f64.abs())).float().unsqueeze(-1)
        angles = y_log_mod * self.fourier_freqs.unsqueeze(0)
        fourier_feats = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

        a_log = (torch.sign(a_f64) * torch.log1p(a_f64.abs())).float().unsqueeze(-1)
        b_log = (torch.sign(b_f64) * torch.log1p(b_f64.abs())).float().unsqueeze(-1)
        inv_feat = is_invalid.float().unsqueeze(-1)

        enc_dtype = self.result_encoder[0].weight.dtype
        alu_vec = torch.cat(
            [
                y_sign_oh, y_is_zero, y_is_int, y_exp_oh, y_digits_oh,
                y_log_mod, fourier_feats, op_st_alu.float(), a_log, b_log, inv_feat,
            ],
            dim=-1,
        ).to(dtype=enc_dtype)

        z_arith = self.result_encoder(torch.cat([alu_vec, latent_3.mean(dim=1).to(dtype=enc_dtype)], dim=-1))
        z_arith_layers = z_arith.unsqueeze(1).expand(-1, self.n_layer, -1)

        reinj_dtype = self.reinjection.layer_embed.dtype
        h_for_reinj = layer_hiddens_stack.to(dtype=reinj_dtype) if layer_hiddens_stack is not None else None
        _, gated_deltas = self.reinjection.forward_all_layers(
            z_arith_layers.to(dtype=reinj_dtype),
            states_stack.to(dtype=reinj_dtype),
            h_layers=h_for_reinj,
        )

        if self.training and (teacher_targets is not None):
            t_gate = teacher_targets["gate"].to(device=gated_deltas.device, dtype=gated_deltas.dtype)
            active_mask = (t_gate > 0.5).to(dtype=gated_deltas.dtype) * (1.0 - op_st_alu[:, OP_NOP]).to(dtype=gated_deltas.dtype)
        else:
            active_mask = (1.0 - op_st[:, OP_NOP]).to(dtype=gated_deltas.dtype)
            if trigger_mask is not None:
                active_mask = active_mask * trigger_mask.to(dtype=gated_deltas.dtype, device=active_mask.device)

        gated_deltas = (gated_deltas * active_mask.view(-1, 1, 1, 1, 1)).to(dtype=states_stack.dtype)
        updated_stack = states_stack + gated_deltas

        extracted = {"a": out_a, "b": out_b, "op_logits": op_logits, "y_f64": y_f64, "is_invalid": is_invalid}
        return updated_stack, gated_deltas, extracted

    def encode_number_targets(
        self, values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v = values.double()
        sign_tgt = (v < 0).long()
        abs_v = v.abs()
        is_zero = abs_v < (10.0 ** self.min_exp)

        safe_v = abs_v.clamp_min(10.0 ** self.min_exp)
        order = torch.floor(torch.log10(safe_v)).long().clamp(self.min_exp, self.max_exp)
        norm_mantissa = abs_v / (10.0 ** order.double())
        scaled_int = torch.round(norm_mantissa * (10.0 ** (self.num_digits - 1))).long()

        overflow_10 = scaled_int >= (10 ** self.num_digits)
        if overflow_10.any():
            order = torch.where(overflow_10, (order + 1).clamp_max(self.max_exp), order)
            scaled_int = torch.where(overflow_10, scaled_int // 10, scaled_int)

        order = torch.where(is_zero, torch.full_like(order, self.min_exp), order)
        exp_tgt = (order - self.min_exp).clamp(0, self.num_exps - 1)
        scaled_int = torch.where(is_zero, torch.zeros_like(scaled_int), scaled_int.clamp(0, 10 ** self.num_digits - 1))

        digits = []
        rem = scaled_int
        for _ in range(self.num_digits):
            digits.append(rem % 10)
            rem = rem // 10
        digits_tgt = torch.stack(digits[::-1], dim=-1)
        log_mod_tgt = (torch.sign(v) * torch.log1p(abs_v)).float()
        return sign_tgt, digits_tgt, exp_tgt, log_mod_tgt, is_zero

    def _operand_loss(self, pred: Dict[str, torch.Tensor], tgt_vals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        sign_tgt, digits_tgt, exp_tgt, log_mod_tgt, is_zero = self.encode_number_targets(tgt_vals)
        nz = ~is_zero
        if nz.any():
            l_sign = F.cross_entropy(pred["sign_logits"][mask][nz], sign_tgt[nz])
            l_exp = F.cross_entropy(pred["exp_logits"][mask][nz], exp_tgt[nz])
        else:
            l_sign = pred["sign_logits"][mask].sum() * 0.0
            l_exp = pred["exp_logits"][mask].sum() * 0.0

        pos_w = torch.linspace(2.5, 0.8, self.num_digits, device=digits_tgt.device).unsqueeze(0)
        nonzero_w = torch.where(digits_tgt != 0, 2.0, 0.6)
        w = (pos_w * nonzero_w).reshape(-1)

        ce_per_digit = F.cross_entropy(
            pred["digit_logits"][mask].reshape(-1, 10),
            digits_tgt.reshape(-1),
            reduction="none",
        )
        l_digits = (ce_per_digit * w).sum() / w.sum()
        l_log = F.smooth_l1_loss(pred["log_mod_pred"][mask].float(), log_mod_tgt)
        return 1.5 * l_sign + 1.5 * l_exp + 2.5 * l_digits + 0.3 * l_log

    def compute_loss(
        self,
        extracted: Dict[str, Any],
        target_a: torch.Tensor,
        target_b: torch.Tensor,
        target_op: torch.Tensor,
        gate_logits: Optional[torch.Tensor] = None,
        target_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = extracted["op_logits"].device
        total = extracted["op_logits"].sum() * 0.0

        valid_op = target_op != -100
        if valid_op.any():
            t_op = target_op[valid_op].to(device)
            op_w = torch.ones(NUM_OPS, device=device, dtype=torch.float32)
            op_w[OP_NOP] = 0.25
            total = total + F.cross_entropy(extracted["op_logits"][valid_op].float(), t_op, weight=op_w)

            active = valid_op & (target_op != OP_NOP)
            if active.any():
                total = total + 0.65 * self._operand_loss(extracted["a"], target_a[active].to(device), active)

            is_binary = active & ((target_op < OP_SQRT) | (target_op == OP_MOD))
            if is_binary.any():
                total = total + 0.45 * self._operand_loss(extracted["b"], target_b[is_binary].to(device), is_binary)

        if gate_logits is not None and target_gate is not None:
            valid_g = target_gate != -100
            if valid_g.any():
                l_gate = F.binary_cross_entropy_with_logits(
                    gate_logits[valid_g].float(), target_gate[valid_g].float().to(device)
                )
                l_sparse = torch.sigmoid(gate_logits.float()).mean() * 0.02
                total = total + l_gate + l_sparse

        with torch.no_grad():
            metrics: Dict[str, float] = {}
            if valid_op.any():
                t_op_v = target_op[valid_op].to(device)
                op_pred = extracted["op_logits"][valid_op].argmax(dim=-1)
                metrics["op_acc"] = float((op_pred == t_op_v).float().mean().item())

                active = valid_op & (target_op != OP_NOP)
                if active.any():
                    ta = target_a[active].to(device)
                    s_tgt_a, d_tgt_a, e_tgt_a, _, z_a = self.encode_number_targets(ta)
                    s_ok_a = (extracted["a"]["sign_logits"][active].argmax(-1) == s_tgt_a) | z_a
                    e_ok_a = (extracted["a"]["exp_logits"][active].argmax(-1) == e_tgt_a) | z_a
                    d_ok_a = extracted["a"]["digit_logits"][active].argmax(-1) == d_tgt_a
                    metrics["sign_acc_a"] = float(s_ok_a.float().mean().item())
                    metrics["exp_acc_a"] = float(e_ok_a.float().mean().item())
                    metrics["digit_acc_a"] = float(d_ok_a.float().mean().item())
                    metrics["exact_acc_a"] = float((s_ok_a & e_ok_a & d_ok_a.all(dim=-1)).float().mean().item())
                    metrics["loss_a"] = float(self._operand_loss(extracted["a"], ta, active).item())

                is_binary = active & ((target_op < OP_SQRT) | (target_op == OP_MOD))
                if is_binary.any():
                    tb = target_b[is_binary].to(device)
                    s_tgt_b, d_tgt_b, e_tgt_b, _, z_b = self.encode_number_targets(tb)
                    s_ok_b = (extracted["b"]["sign_logits"][is_binary].argmax(-1) == s_tgt_b) | z_b
                    e_ok_b = (extracted["b"]["exp_logits"][is_binary].argmax(-1) == e_tgt_b) | z_b
                    d_ok_b = extracted["b"]["digit_logits"][is_binary].argmax(-1) == d_tgt_b
                    metrics["sign_acc_b"] = float(s_ok_b.float().mean().item())
                    metrics["exp_acc_b"] = float(e_ok_b.float().mean().item())
                    metrics["digit_acc_b"] = float(d_ok_b.float().mean().item())
                    metrics["exact_acc_b"] = float((s_ok_b & e_ok_b & d_ok_b.all(dim=-1)).float().mean().item())
                    metrics["loss_b"] = float(self._operand_loss(extracted["b"], tb, is_binary).item())

            if gate_logits is not None and target_gate is not None:
                valid_g = target_gate != -100
                if valid_g.any():
                    gp = gate_logits[valid_g] > 0.0
                    gt = target_gate[valid_g].to(device) > 0.5
                    tp = float((gp & gt).sum().item())
                    fp = float((gp & ~gt).sum().item())
                    fn = float((~gp & gt).sum().item())
                    denom = 2.0 * tp + fp + fn
                    metrics["gate_f1"] = (2.0 * tp / denom) if denom > 0 else 1.0
            self.last_metrics.update(metrics)

        return total


class ArithmeticDatasetAugmenter:
    """
    Генерирует и вставляет в текст три типа триггерных конструкций:
      1. Выражения с '=' (бинарные +, -, *, /, ^, ** и унарные sqrt, log, sign, abs) -> триггер на '='
      2. Унарные вызовы без '=' (' sqrt(144)', ' abs(-12)', ' sign(5)', ' log(10)') -> триггер на ')'
      3. Степени без '=' (' 2^10 ', ' 3**4 ', ' 5 ^ 3 ', ' 2 ** 8 ') -> триггер на замыкающем ' '
    """
    NON_NUMERIC_EQ = [
        " a + b = c ",
        "\na+b=c ",
        " x * y = z ",
        "\nx-y=z ",
        " a ^ b = c ",
        " a ** b = c ",
        "\nresult = prev + offset ",
        " y = sqrt(x) ",
    ]

    NON_NUMERIC_PAREN = [
        " sqrt(a) ",
        " abs(a) ",
        " sign(a) ",
        " log(a) ",
        "\nsqrt(x) ",
        " abs(delta) ",
        " sign(val) ",
    ]

    NON_NUMERIC_POW_SPACE = [
        " a^b ",
        " a**b ",
        " a ^ b ",
        " a ** b ",
        "\nx^n ",
        " x**y ",
    ]

    def __init__(self, tokenizer: Any, numeric_prob: float = 0.65, insert_every_words: Tuple[int, int] = (24, 64)):
        self.tokenizer = tokenizer
        self.numeric_prob = numeric_prob
        self.insert_every_words = insert_every_words

    def _encode(self, text: str) -> List[int]:
        try:
            out = self.tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            out = self.tokenizer.encode(text)
        return out.ids if hasattr(out, "ids") else list(out)

    @staticmethod
    def _fmt_num(x: float) -> str:
        if abs(x - round(x)) < 1e-6:
            return str(int(round(x)))
        return f"{x:.4f}".rstrip("0").rstrip(".")

    def _sample_unary_args(self, op: int) -> Tuple[float, float, str]:
        if op == OP_SQRT:
            root = float(random.randint(1, 50))
            a, ans = root * root, root
            func = "sqrt"
        elif op == OP_LOG:
            a = float(random.randint(1, 500))
            ans = math.log(a)
            func = "log"
        elif op == OP_SIGN:
            a = float(random.choice([random.randint(-500, -1), 0, random.randint(1, 500)]))
            ans = 1.0 if a > 0 else (-1.0 if a < 0 else 0.0)
            func = "sign"
        else:
            a = float(random.randint(-500, 500))
            if random.random() < 0.3:
                a = round(a + random.choice([-0.5, 0.25, 0.5]), 2)
            ans = abs(a)
            func = "abs"
        return a, ans, f"{func}({self._fmt_num(a)})"

    def _sample_pow_args(self) -> Tuple[float, float, float, str]:
        a = float(random.randint(-12, 15))
        if a == 0:
            a = 2.0
        b = float(random.randint(2, 5))
        ans = a ** b
        op_str = random.choice(["^", "**", " ^ ", " ** "])
        expr = f"{self._fmt_num(a)}{op_str}{self._fmt_num(b)}"
        return a, b, ans, expr

    @staticmethod
    def _sample_varied_number(max_digits: int = 5, allow_float: bool = True) -> float:
        n_dig = random.randint(1, max_digits)
        low = 0 if n_dig == 1 else 10 ** (n_dig - 1)
        high = (10 ** n_dig) - 1
        val = float(random.randint(low, high))
        if allow_float and random.random() < 0.25:
            dec = random.choice([10.0, 100.0])
            val = round(val / dec, 2)
        if random.random() < 0.4:
            val = -val
        return val

    def sample_fragment(self) -> Dict[str, Any]:
        mode = random.choices(["bin", "paren", "pow_space"], weights=[0.55, 0.25, 0.20], k=1)[0]
        is_numeric = random.random() < self.numeric_prob
        if is_numeric and random.random() < 0.20:
            return self._sample_edge_case_fragment()

        if mode == "paren":
            if not is_numeric:
                tmpl = random.choice(self.NON_NUMERIC_PAREN)
                idx_r = tmpl.index(")")
                return {
                    "prefix_with_trigger": tmpl[: idx_r + 1],
                    "tail": tmpl[idx_r + 1 :],
                    "merge_tail_bpe": False,
                    "gate": 0,
                    "op": OP_NOP,
                    "a": 0.0,
                    "b": 0.0,
                }
            op = random.choice([OP_SQRT, OP_ABS, OP_SIGN, OP_LOG])
            a, ans, call_str = self._sample_unary_args(op)
            lead = random.choice([" ", "\n"])
            tail = random.choice([f" = {self._fmt_num(ans)} ", f" ({self._fmt_num(ans)}) ", f" is {self._fmt_num(ans)} "])
            return {
                "prefix_with_trigger": f"{lead}{call_str}",
                "tail": tail,
                "merge_tail_bpe": False,
                "gate": 1,
                "op": op,
                "a": float(a),
                "b": 0.0,
            }

        if mode == "pow_space":
            if not is_numeric:
                tmpl = random.choice(self.NON_NUMERIC_POW_SPACE).rstrip()
                return {
                    "prefix_with_trigger": tmpl,
                    "tail": " ",
                    "merge_tail_bpe": False,
                    "gate": 0,
                    "op": OP_NOP,
                    "a": 0.0,
                    "b": 0.0,
                }
            a, b, ans, expr = self._sample_pow_args()
            lead = random.choice([" ", "\n"])
            tail = random.choice([f" = {self._fmt_num(ans)} ", f" ({self._fmt_num(ans)}) ", f" gives {self._fmt_num(ans)} "])
            return {
                "prefix_with_trigger": f"{lead}{expr}",
                "tail": tail,
                "merge_tail_bpe": False,
                "gate": 1,
                "op": OP_POW,
                "a": float(a),
                "b": float(b),
            }

        if not is_numeric:
            tmpl = random.choice(self.NON_NUMERIC_EQ)
            left, right = tmpl.split("=", 1)
            # Триггер на последнем токене перед '='
            return {
                "prefix_with_trigger": left.rstrip(),
                "tail": (" =" if left.endswith(" ") else "=") + right,
                "merge_tail_bpe": False,
                "gate": 0,
                "op": OP_NOP,
                "a": 0.0,
                "b": 0.0,
            }

        op = random.choice([OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_POW, OP_MOD, OP_SQRT, OP_LOG, OP_SIGN, OP_ABS])
        if op in UNARY_OP_IDS:
            a, ans, expr = self._sample_unary_args(op)
            b = 0.0
        elif op == OP_POW:
            a, b, ans, expr = self._sample_pow_args()
        elif op == OP_ADD:
            a, b = self._sample_varied_number(5, True), self._sample_varied_number(5, True)
            expr, ans = f"{self._fmt_num(a)} + {self._fmt_num(b)}", a + b
        elif op == OP_SUB:
            a, b = self._sample_varied_number(5, True), self._sample_varied_number(5, True)
            expr, ans = f"{self._fmt_num(a)} - {self._fmt_num(b)}", a - b
        elif op == OP_MUL:
            a, b = self._sample_varied_number(4, True), self._sample_varied_number(3, True)
            expr, ans = f"{self._fmt_num(a)} * {self._fmt_num(b)}", a * b
        elif op == OP_MOD:
            b = float(random.randint(2, 97))
            a = float(random.randint(10, 9999))
            op_s = random.choice([" % ", " mod "])
            expr, ans = f"{self._fmt_num(a)}{op_s}{self._fmt_num(b)}", a % b
        else:
            b = float(random.choice([i for i in range(-25, 26) if i != 0]))
            q = float(random.randint(-50, 50))
            a = b * q
            expr, ans = f"{self._fmt_num(a)} / {self._fmt_num(b)}", q

        ans_str = self._fmt_num(ans)
        # Триггер на последнем токене b (для унарных — на ')'), '=' и ответ идут в tail
        style = random.random()
        if style < 0.45:
            prefix_trig, tail = f" {expr}", f" = {ans_str} "
        elif style < 0.75:
            prefix_trig, tail = f"\n{expr.replace(' ', '')}", f"={ans_str} "
        else:
            prefix_trig, tail = f" {expr}", f" is {ans_str} "

        return {
            "prefix_with_trigger": prefix_trig,
            "tail": tail,
            "merge_tail_bpe": False,
            "gate": 1,
            "op": op,
            "a": float(a),
            "b": float(b),
        }

    def _sample_edge_case_fragment(self) -> Dict[str, Any]:
        case = random.choice(["neg_sqrt", "pow_overflow", "mul_overflow"])
        lead = random.choice([" ", "\n"])

        if case == "neg_sqrt":
            root = random.randint(1, 30)
            a = -float(root * root)
            return {
                "prefix_with_trigger": f"{lead}sqrt({int(a)})",
                "tail": f" = {root}i ",
                "merge_tail_bpe": False,
                "gate": 1,
                "op": OP_SQRT,
                "a": a,
                "b": 0.0,
            }

        if case == "pow_overflow":
            base = random.choice([10, 12, 15, 20, 50, 100])
            exp = random.randint(13, 20) if base >= 10 else random.randint(50, 60)
            op_str = random.choice(["^", "**"])
            ans_sci = f"{base}^{{{exp}}}" if op_str == "^" else f"{base}**{exp}"
            return {
                "prefix_with_trigger": f"{lead}{base}{op_str}{exp}",
                "tail": f" = {ans_sci} ",
                "merge_tail_bpe": False,
                "gate": 1,
                "op": OP_POW,
                "a": float(base),
                "b": float(exp),
            }

        k1 = random.randint(2, 9)
        k2 = random.randint(2, 9)
        a = float(k1 * 10**8)
        b = float(k2 * 10**8)
        return {
            "prefix_with_trigger": f"{lead}{int(a)} * {int(b)}",
            "tail": f" = {k1 * k2}e16 ",
            "merge_tail_bpe": False,
            "gate": 1,
            "op": OP_MUL,
            "a": a,
            "b": b,
        }

class NaturalArithmeticParser:
    """
    Находит в тексте датасета естественные числовые выражения:
      1. Унарные операции со знаком '=':  sqrt(144) = 12, log(10)=2.302
      2. Бинарные операции со знаком '=': 12 + 5 = 17, 2**10 = 1024, 3.5 * 2 =
      3. Унарные операции без '=':        sqrt(144), abs(-12), sign(5), log(10)
      4. Степени с замыкающим пробелом:   2^10 , 3**4 , 5 ^ 3
    """
    UNARY_MAP = {"sqrt": OP_SQRT, "log": OP_LOG, "sign": OP_SIGN, "abs": OP_ABS}
    BINARY_MAP = {
        "+": OP_ADD, "-": OP_SUB, "*": OP_MUL, "/": OP_DIV,
        "^": OP_POW, "**": OP_POW, "%": OP_MOD, "mod": OP_MOD,
    }

    _NUM = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
    _RE_UNARY_PAREN = re.compile(
        rf"(?<![A-Za-z0-9_])(sqrt|log|sign|abs)\s*\(\s*({_NUM})\s*\)",
        flags=re.IGNORECASE,
    )
    _RE_BINARY_EQ = re.compile(
        rf"(?<![A-Za-z0-9_.])({_NUM})\s*(\*\*|\^|\+|\-|\*|/|%|mod)\s*({_NUM})(?!-\d)\s*=(?!=)",
        flags=re.IGNORECASE,
    )
    _RE_BINARY_NO_EQ = re.compile(
        rf"(?<![A-Za-z0-9_.])({_NUM})\s*(\*\*|\^|\+|\-|\*|/|%|mod)\s*({_NUM})(?!-\d)(?=[ \t\r\n,.;:!?\)])(?!\s*(?:=|\*\*|\^|\*|/|%|mod))",
        flags=re.IGNORECASE,
    )

    @classmethod
    def _is_valid_operands(cls, op: int, a: float, b: float) -> bool:
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        if abs(a) > 1e15 or abs(b) > 1e15:
            return False
        if op in (OP_DIV, OP_MOD) and abs(b) < 1e-12:
            return False
        if op == OP_LOG and a <= 0.0:
            return False
        if op == OP_POW and (abs(b) > 64.0 or (a < 0.0 and abs(b - round(b)) > 1e-9)):
            return False
        return True

    @classmethod
    def find_spans(cls, text: str) -> List[Dict[str, Any]]:
        raw_matches: List[Tuple[int, int, Dict[str, Any]]] = []

        for m in cls._RE_UNARY_PAREN.finditer(text):
            op = cls.UNARY_MAP[m.group(1).lower()]
            a = float(m.group(2))
            if cls._is_valid_operands(op, a, 0.0):
                raw_matches.append((
                    m.start(), m.end(),
                    {"start": m.start(), "trigger_end": m.end(), "op": op, "a": a, "b": 0.0, "gate": 1},
                ))

        for rx in (cls._RE_BINARY_EQ, cls._RE_BINARY_NO_EQ):
            for m in rx.finditer(text):
                a = float(m.group(1))
                op = cls.BINARY_MAP[m.group(2).lower()]
                b = float(m.group(3))
                if cls._is_valid_operands(op, a, b):
                    # Триггер строго на конце операнда b (токен перед '=' или разделителем)
                    trig_end = m.end(3)
                    raw_matches.append((
                        m.start(), trig_end,
                        {"start": m.start(), "trigger_end": trig_end, "op": op, "a": a, "b": b, "gate": 1},
                    ))

        raw_matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        filtered: List[Dict[str, Any]] = []
        last_end = -1
        for start, end, info in raw_matches:
            if start >= last_end:
                filtered.append(info)
                last_end = end
        return filtered


class UnifiedArithmeticDatasetProcessor(ArithmeticDatasetAugmenter):
    """
    1. Ищет в сыром тексте датасета естественные унарные/бинарные операции (NaturalArithmeticParser)
       и размечает их токенные позиции триггеров.
    2. В промежутки обычного текста (где нет естественных выражений) опционально добавляет
       синтетические числовые и нечисловые вставки.
    """
    def __init__(
        self,
        tokenizer: Any,
        inject_synthetic: bool = True,
        numeric_prob: float = 0.65,
        insert_every_words: Tuple[int, int] = (24, 64),
    ):
        super().__init__(tokenizer, numeric_prob=numeric_prob, insert_every_words=insert_every_words)
        self.inject_synthetic = inject_synthetic

    def _process_plain_text_chunk(
        self,
        plain_text: str,
        token_ids: List[int],
        events: List[Dict[str, Any]],
        max_seq_len: int,
        initial_offset: int = 0,
    ) -> None:
        if not plain_text:
            return

        if not self.inject_synthetic:
            ids = self._encode(plain_text)
            room = max_seq_len - len(token_ids)
            if room > 0:
                token_ids.extend(ids[:room])
            return

        words = plain_text.split(" ")
        idx = 0
        while idx < len(words) and len(token_ids) < max_seq_len:
            step = random.randint(*self.insert_every_words)
            segment = " ".join(words[idx : idx + step])
            idx += step

            if idx >= len(words) or len(token_ids) >= max_seq_len - 32:
                if segment:
                    seg_ids = self._encode(segment)
                    room = max_seq_len - len(token_ids)
                    if room > 0:
                        token_ids.extend(seg_ids[:room])
                break

            frag = self.sample_fragment()
            pref_ids = self._encode(frag["prefix_with_trigger"])
            if not pref_ids:
                if segment:
                    seg_ids = self._encode(segment)
                    room = max_seq_len - len(token_ids)
                    if room > 0:
                        token_ids.extend(seg_ids[:room])
                continue

            # Вариант Б: выравниваем сегмент так, чтобы trig_pos % 16 == 15 (работает быстрое Ampere CUDA-ядро)
            seg_ids = self._encode(segment) if segment else []
            need_rem = (16 - ((initial_offset + len(token_ids) + len(pref_ids)) % 16)) % 16
            if len(seg_ids) >= need_rem:
                k_take = ((len(seg_ids) - need_rem) // 16) * 16 + need_rem
                seg_ids = seg_ids[:k_take]
            elif len(seg_ids) > 0:
                room = max_seq_len - len(token_ids)
                token_ids.extend(seg_ids[:room])
                continue

            room = max_seq_len - len(token_ids)
            if len(seg_ids) > room:
                token_ids.extend(seg_ids[:room])
                break
            token_ids.extend(seg_ids)

            if frag["merge_tail_bpe"] and frag["tail"]:
                combined_ids = self._encode(frag["prefix_with_trigger"] + frag["tail"])
                if len(token_ids) + len(combined_ids) > max_seq_len:
                    break
                trig_pos = len(token_ids) + len(pref_ids) - 1
                token_ids.extend(combined_ids)
            else:
                tail_ids = self._encode(frag["tail"]) if frag["tail"] else []
                if len(token_ids) + len(pref_ids) + len(tail_ids) > max_seq_len:
                    break
                trig_pos = len(token_ids) + len(pref_ids) - 1
                token_ids.extend(pref_ids)
                token_ids.extend(tail_ids)

            events.append({
                "pos": trig_pos,
                "gate": frag["gate"],
                "op": frag["op"],
                "a": frag["a"],
                "b": frag["b"],
            })

    def process_sample(self, text: str, max_seq_len: int = 512, initial_offset: int = 0) -> Dict[str, Any]:
        spans = NaturalArithmeticParser.find_spans(text)
        token_ids: List[int] = []
        events: List[Dict[str, Any]] = []
        lead_pad = 0

        cursor = 0
        for sp_i, sp in enumerate(spans):
            if len(token_ids) >= max_seq_len:
                break

            before_text = text[cursor : sp["start"]]
            expr_with_trig = text[sp["start"] : sp["trigger_end"]]
            expr_ids = self._encode(expr_with_trig)

            if sp_i == 0 and expr_ids:
                # Выравниваем первый естественный спан на % 16 == 15 через lead_pad в начале эпизода
                b0_ids = self._encode(before_text) if before_text else []
                room = max_seq_len - len(token_ids)
                if len(b0_ids) + len(expr_ids) <= room:
                    raw_end = initial_offset + len(token_ids) + len(b0_ids) + len(expr_ids)
                    lead_pad = (16 - (raw_end % 16)) % 16
                    initial_offset += lead_pad
                    token_ids.extend(b0_ids)
                else:
                    self._process_plain_text_chunk(
                        before_text, token_ids, events, max_seq_len, initial_offset=initial_offset
                    )
            else:
                self._process_plain_text_chunk(
                    before_text, token_ids, events, max_seq_len, initial_offset=initial_offset
                )

            if not expr_ids or len(token_ids) + len(expr_ids) > max_seq_len:
                cursor = sp["trigger_end"]
                break

            token_ids.extend(expr_ids)
            trig_pos = len(token_ids) - 1
            events.append({
                "pos": trig_pos,
                "gate": sp["gate"],
                "op": sp["op"],
                "a": sp["a"],
                "b": sp["b"],
            })
            cursor = sp["trigger_end"]

        if cursor < len(text) and len(token_ids) < max_seq_len:
            self._process_plain_text_chunk(
                text[cursor:], token_ids, events, max_seq_len, initial_offset=initial_offset
            )

        return {
            "token_ids": token_ids[:max_seq_len],
            "events": [ev for ev in events if ev["pos"] < max_seq_len],
            "lead_pad": lead_pad,
        }


def build_chunk_eq_events(
    batch_events: List[List[Dict[str, Any]]],
    chunk_start: int,
    chunk_len: int,
    device: torch.device,
    add_neg_sample: bool = True,
    align_16: bool = True,
    max_triggers_per_chunk: int = 2,
) -> Dict[int, Dict[str, torch.Tensor]]:
    B = len(batch_events)
    positions = set()
    pos_with_gate1 = set()
    per_b_map: List[Dict[int, Dict[str, Any]]] = []

    max_p = (chunk_len - 16) if (align_16 and chunk_len > 16) else (chunk_len - 2)
    for b_events in batch_events:
        m: Dict[int, Dict[str, Any]] = {}
        for ev in b_events:
            p = int(ev["pos"]) - chunk_start
            if 0 <= p < max_p:
                if align_16 and ((p + 1) % 16 != 0):
                    continue
                m[p] = ev
                positions.add(p)
                if float(ev.get("gate", 0.0)) > 0.5:
                    pos_with_gate1.add(p)
        per_b_map.append(m)

    if len(positions) > max_triggers_per_chunk:
        pos_list = list(pos_with_gate1)
        other_list = list(positions - pos_with_gate1)
        random.shuffle(pos_list)
        random.shuffle(other_list)
        positions = set((pos_list + other_list)[:max_triggers_per_chunk])

    if add_neg_sample and chunk_len >= 16 and len(positions) < max_triggers_per_chunk:
        if align_16:
            aligned_cands = [p for p in range(15, max_p, 16) if p not in positions]
            if aligned_cands:
                positions.add(random.choice(aligned_cands))
        else:
            neg_p = random.randint(2, max_p - 1 if max_p > 2 else 2)
            if neg_p not in positions:
                positions.add(neg_p)

    chunk_eq_events: Dict[int, Dict[str, torch.Tensor]] = {}
    for p in sorted(positions):
        a_t = torch.zeros(B, dtype=torch.float64, device=device)
        b_t = torch.zeros(B, dtype=torch.float64, device=device)
        op_t = torch.full((B,), OP_NOP, dtype=torch.long, device=device)
        gate_t = torch.zeros(B, dtype=torch.float32, device=device)

        has_real_event = False
        for b_idx in range(B):
            if p in per_b_map[b_idx]:
                has_real_event = True
                ev = per_b_map[b_idx][p]
                a_t[b_idx] = float(ev["a"])
                b_t[b_idx] = float(ev["b"])
                op_t[b_idx] = int(ev["op"])
                gate_t[b_idx] = float(ev["gate"])

        if not has_real_event:
            op_t.fill_(-100)

        chunk_eq_events[p] = {"a": a_t, "b": b_t, "op": op_t, "gate": gate_t}

    return chunk_eq_events


@torch.inference_mode()
def generate_step_with_arith(
    model: Any,
    token_id: torch.Tensor,
    states: List[Dict[str, Any]],
    symbolic_contour: Optional[Any] = None,
) -> Tuple[torch.Tensor, List[Dict[str, Any]], bool]:
    """
    Пошаговый инференс (T=1) с проверкой state_gate и инъекцией арифметического результата.
    Возвращает: (logits, states, arith_triggered)
    """
    logits, states, _, _, layer_hiddens = model.rwkv(
        idx=token_id, states=states, return_layer_hiddens=True, symbolic_contour=symbolic_contour
    )
    triggered = False
    if getattr(model, "enable_arith_module", False) and getattr(model, "arith_module", None) is not None:
        gate_probs = torch.sigmoid(model.arith_module.predict_gate(layer_hiddens))
        if (gate_probs > model.arith_gate_threshold).any():
            triggered = True
            states, _, _ = model.apply_arithmetic_step(states, layer_hiddens)
            for cg_attr in ("_cg_cache", "_cg_split_cache"):
                cg_dict = getattr(model.rwkv, cg_attr, None)
                if isinstance(cg_dict, dict):
                    for cache in cg_dict.values():
                        c_states = cache.get("states")
                        if c_states and c_states[0]["att"]["att"].shape[0] == states[0]["att"]["att"].shape[0]:
                            for l in range(model.n_layer):
                                c_states[l]["att"]["att"].copy_(states[l]["att"]["att"])
    return logits, states, triggered
