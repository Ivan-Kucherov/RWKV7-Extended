# =============================================================================
# MAC RESIDUAL READOUT v4.5.2 (NULL/SINK SLOT + PER-TOKEN GATE) + QUESTION HEAD
#   1) MACResidualReadout:
#      - Learnable Null/Sink Key (V_null = 0): нерелевантные токены (math anchor,
#        шаблон) уводят softmax в нулевой слот, не разрушая глобальный gate.
#      - Потокенный вентиль g_tok(x_t) = sigmoid(W_g RMSNorm(x_t)): открывает
#        канал памяти избирательно на токенах извлечения факта.
#      - 100% статические формы -> совместимо с CUDA Graph на T=1.
#   2) QuestionQueryHead: max_q_tokens=64 (не обрезает длинные русские вопросы).
# =============================================================================
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MACResidualReadout(nn.Module):
    """
    Прямой Cross-Attention в остаточный поток RWKV-7 (Titans MAC) с Null/Sink-слотом
    и потокенным вентилем:
        x_l <- x_l + tanh(gate) * sigmoid(W_g x_norm) * W_o( SDPA(Q, [K_null; K], [0; V]) )
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        d_bus: int = 768,
        num_heads: int = 12,
        init_gate: float = 0.35,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_bus = int(d_bus)
        self.num_heads = int(num_heads) if (d_bus % int(num_heads) == 0) else 8
        self.head_dim = self.d_bus // self.num_heads

        self.ln_x = nn.RMSNorm(self.hidden_size)
        self.kv_norm = nn.LayerNorm(self.d_bus)

        self.q_proj = nn.Linear(self.hidden_size, self.d_bus, bias=False)
        self.k_proj = nn.Linear(self.d_bus, self.d_bus, bias=False)
        self.v_proj = nn.Linear(self.d_bus, self.d_bus, bias=False)
        self.out_proj = nn.Linear(self.d_bus, self.hidden_size, bias=False)

        # Обучаемый Null/Sink ключ (значение строго 0 -> безопасный no-op на обычных токенах)
        self.k_null = nn.Parameter(torch.randn(1, self.num_heads, 1, self.head_dim) * 0.02)

        # Потокенный вентиль (старт bias=0.0 -> sigmoid=0.5)
        self.token_gate_proj = nn.Linear(self.hidden_size, 1, bias=True)
        nn.init.zeros_(self.token_gate_proj.weight)
        nn.init.constant_(self.token_gate_proj.bias, 0.0)

        nn.init.normal_(self.out_proj.weight, std=0.025)
        self.gate = nn.Parameter(torch.tensor(float(init_gate), dtype=torch.float32))

    def precompute_kv(
        self,
        z_mem: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dt = self.k_proj.weight.dtype
        z = self.kv_norm(z_mem.to(dtype=dt))
        B, S, _ = z.shape
        k = self.k_proj(z).view(B, S, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.v_proj(z).view(B, S, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        z_mem: Optional[torch.Tensor] = None,
        precomputed_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mem_mask: Optional[torch.Tensor] = None,
        kv_has_null: bool = False,
    ) -> torch.Tensor:
        if precomputed_kv is None and z_mem is None:
            return x

        orig_dtype = x.dtype
        dt = self.q_proj.weight.dtype
        B, T, _ = x.shape

        if precomputed_kv is not None:
            k, v = precomputed_kv
            if k.shape[0] != B:
                k = k[:B]
                v = v[:B]
            k = k.to(device=x.device, dtype=dt)
            v = v.to(device=x.device, dtype=dt)
        else:
            k, v = self.precompute_kv(z_mem)

        x_norm = self.ln_x(x.to(dtype=dt))
        q = self.q_proj(x_norm).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if kv_has_null:
            k_ext = k
            v_ext = v
            attn_mask = mem_mask.to(device=x.device, dtype=torch.bool).view(B, 1, 1, -1) if mem_mask is not None else None
        else:
            # Препендим Null/Sink слот (V_null = 0): всегда доступен в softmax, исключает NaN и шум
            k_null = self.k_null.to(device=x.device, dtype=dt).expand(B, -1, -1, -1)
            v_null = torch.zeros((B, self.num_heads, 1, self.head_dim), device=x.device, dtype=dt)
            k_ext = torch.cat([k_null, k], dim=2)
            v_ext = torch.cat([v_null, v], dim=2)
            attn_mask = None
            if mem_mask is not None:
                null_ok = torch.ones((B, 1), device=x.device, dtype=torch.bool)
                safe_mm = torch.cat([null_ok, mem_mask.to(device=x.device, dtype=torch.bool)], dim=1)
                attn_mask = safe_mm.view(B, 1, 1, -1)

        ctx = F.scaled_dot_product_attention(q, k_ext, v_ext, attn_mask=attn_mask, is_causal=False)
        ctx = ctx.transpose(1, 2).reshape(B, T, self.d_bus)
        delta = self.out_proj(ctx)

        tok_g = torch.sigmoid(self.token_gate_proj(x_norm).float()).to(dtype=delta.dtype)
        g = torch.tanh(self.gate.float()).to(dtype=delta.dtype)
        return (x.to(dtype=delta.dtype) + (g * tok_g) * delta).to(dtype=orig_dtype)


class QuestionQueryHead(nn.Module):
    """
    Выделенный энкодер запроса для ColBERT M+:
    Принимает до max_q_tokens=64 реальных токенов вопроса (без _NEUTRAL_PREAMBLE)
    и формирует [B, n_queries=8, key_dim=256].
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        d_bus: int = 768,
        key_dim: int = 256,
        n_queries: int = 8,
        max_q_tokens: int = 64,
        num_heads: int = 12,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_bus = int(d_bus)
        self.key_dim = int(key_dim)
        self.n_queries = int(n_queries)
        self.max_q_tokens = int(max_q_tokens)
        n_h = int(num_heads) if (d_bus % int(num_heads) == 0) else 8

        self.in_norm = nn.RMSNorm(hidden_size)
        self.in_proj = nn.Linear(hidden_size, d_bus, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(1, max_q_tokens, d_bus) * 0.02)

        self.q_latents = nn.Parameter(torch.randn(1, n_queries, d_bus) * 0.02)
        self.ln_q = nn.LayerNorm(d_bus)
        self.ln_kv = nn.LayerNorm(d_bus)
        self.cross_attn = nn.MultiheadAttention(d_bus, num_heads=n_h, batch_first=True)
        self.ln_ffn = nn.LayerNorm(d_bus)
        self.ffn = nn.Sequential(
            nn.Linear(d_bus, d_bus * 2, bias=False),
            nn.SiLU(),
            nn.Linear(d_bus * 2, d_bus, bias=False),
        )
        self.out_norm = nn.LayerNorm(d_bus)
        self.out_proj = nn.Linear(d_bus, key_dim, bias=False)

    def forward(
        self,
        q_hiddens: torch.Tensor,
        q_valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dt = self.in_proj.weight.dtype
        B, T, _ = q_hiddens.shape

        if T > self.max_q_tokens:
            q_h = q_hiddens[:, -self.max_q_tokens :, :]
            q_m = q_valid_mask[:, -self.max_q_tokens :] if q_valid_mask is not None else None
        else:
            q_h = q_hiddens
            q_m = q_valid_mask

        T_use = q_h.shape[1]
        kv = self.in_proj(self.in_norm(q_h.to(dtype=dt)))
        kv = kv + self.pos_emb[:, -T_use:, :].to(dtype=dt)

        key_padding_mask = None
        if q_m is not None:
            safe_m = q_m.to(device=q_h.device, dtype=torch.bool).clone()
            empty_rows = ~safe_m.any(dim=1)
            if empty_rows.any():
                safe_m[empty_rows, -1] = True
            key_padding_mask = ~safe_m

        q = self.q_latents.expand(B, -1, -1).to(dtype=dt)
        ca_out, _ = self.cross_attn(
            self.ln_q(q),
            self.ln_kv(kv),
            self.ln_kv(kv),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        q = q + ca_out
        q = q + self.ffn(self.ln_ffn(q))
        q_bus = self.out_norm(q)
        q_colbert = self.out_proj(q_bus)
        return q_colbert, q_bus
