# src\memory\virtual_wkv_writer.py
# =============================================================================
# MEMORY v4.0 (СПОСОБ 4А):
#   1) TokenAwareChunkCompressor — сжатие 128 токенов (слои 2, 8, 15, 22) с позициями в 16 слотов [768]
#   2) ColBERTRetrieverHeads — 16 ключей [256] x 8 запросов [256] (чистый локальный MaxSim)
#   3) UKBMemoryDecoderV4 — 3-слойный декодер шины (d_bus=768, 16 упорядоченных виртуальных токенов)
#   4) VirtualWKVStateWriter — запись K=16 виртуальных токенов в S_l через родные проекции RWKV7aTimeMix
#      (1 CUDA-тайл CHUNK_LEN=16, защита от затухания w_preserve, сохранение shift, поэлементный SANE)
# =============================================================================
from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp


DEFAULT_TOKEN_ANCHOR_LAYERS: Tuple[int, ...] = (2, 8, 15, 22)


class _SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_hidden, bias=False)
        self.w_up = nn.Linear(d_model, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TokenAwareChunkCompressor(nn.Module):
    """
    DirectWindowCompressor (v4.5.1, ~1.57M параметров вместо 23.3M Perceiver):
    - Читает ту же пару слоёв 0.5 * (h_8 + h_15), что и QuestionQueryHead (единый базис с шага 0).
    - Делит 128 токенов чанка на 16 неперекрывающихся окон по 8 токенов -> mean -> [B, 16, 2048].
    - Сохраняет косинусную геометрию RWKV-7 под no_grad на префилле (не ломает InfoNCE).
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        d_bus: int = 768,
        n_anchor_layers: int = 4,
        n_content_slots: int = 16,
        max_chunk_len: int = 128,
        num_heads: int = 12,
        n_blocks: int = 2,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_bus = int(d_bus)
        self.n_content_slots = int(n_content_slots)
        self.max_chunk_len = int(max_chunk_len)

        self.in_norm = nn.RMSNorm(self.hidden_size)
        self.in_proj = nn.Linear(self.hidden_size, self.d_bus, bias=False)
        self.slot_pos_emb = nn.Parameter(torch.randn(1, self.n_content_slots, self.d_bus) * 0.02)
        self.out_norm = nn.LayerNorm(self.d_bus)

    def forward(self, token_hiddens: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            token_hiddens: список тензоров [B, T, 2048] (слои 2, 8, 15, 22)
        Returns:
            content_slots: [B, 16, d_bus=768]
        """
        dt = self.in_proj.weight.dtype
        if len(token_hiddens) >= 3:
            h = 0.5 * (token_hiddens[1].to(dtype=dt) + token_hiddens[2].to(dtype=dt))
        else:
            h = token_hiddens[-1].to(dtype=dt)
        if h.ndim == 2:
            h = h.unsqueeze(1)

        B, T, D = h.shape
        S = self.n_content_slots
        if T == S:
            pooled = h
        elif T > S and (T % S == 0):
            pooled = h.view(B, S, T // S, D).mean(dim=2)
        else:
            pooled = F.adaptive_avg_pool1d(h.transpose(1, 2).float(), S).transpose(1, 2).to(dtype=dt)

        self.last_pooled_in = pooled.detach()
        return self.forward_from_pooled(pooled)

    def forward_from_pooled(self, pooled: torch.Tensor) -> torch.Tensor:
        dt = self.in_proj.weight.dtype
        out = self.in_proj(self.in_norm(pooled.to(dtype=dt))) + self.slot_pos_emb.to(dtype=dt)
        return self.out_norm(out)


class ColBERTKeyEncoder(nn.Module):
    """Преобразует 16 контент-слотов чанка [B, 16, 768] -> 16 ключей [B, 16, 256]."""

    def __init__(self, d_bus: int = 768, key_dim: int = 256, n_keys: int = 16, num_heads: int = 12):
        super().__init__()
        self.key_pos_emb = nn.Parameter(torch.randn(1, n_keys, d_bus) * 0.02)
        self.ln_sa = nn.LayerNorm(d_bus)
        self.self_attn = nn.MultiheadAttention(d_bus, num_heads=num_heads, batch_first=True)
        self.ln_ffn = nn.LayerNorm(d_bus)
        self.ffn = _SwiGLUFFN(d_bus, 1536)
        self.out_norm = nn.LayerNorm(d_bus)
        self.out_proj = nn.Linear(d_bus, key_dim, bias=False)

    def forward(self, content_slots: torch.Tensor) -> torch.Tensor:
        dt = self.out_proj.weight.dtype
        x = content_slots.to(dtype=dt)
        n_k = x.shape[-2]
        if n_k <= self.key_pos_emb.shape[1]:
            x = x + self.key_pos_emb[:, :n_k, :].to(dtype=dt)
        orig_lead = x.shape[:-2]
        x_3d = x.reshape(-1, n_k, x.shape[-1])
        sa_in = self.ln_sa(x_3d)
        sa_out, _ = self.self_attn(sa_in, sa_in, sa_in, need_weights=False)
        x_3d = x_3d + sa_out
        x_3d = x_3d + self.ffn(self.ln_ffn(x_3d))
        out = self.out_proj(self.out_norm(x_3d))
        return out.reshape(*orig_lead, n_k, -1)


class ColBERTQueryEncoder(nn.Module):
    """
    Преобразует локальные контент-слоты вопроса [B, 16, 768] (+ опц. state-подсказку)
    в 8 независимых векторов запроса [B, 8, 256] для MaxSim(8 x 16).
    """

    def __init__(self, d_bus: int = 768, key_dim: int = 256, n_queries: int = 8, num_heads: int = 12):
        super().__init__()
        self.q_latents = nn.Parameter(torch.randn(1, n_queries, d_bus) * 0.02)
        self.ln_q = nn.LayerNorm(d_bus)
        self.ln_kv = nn.LayerNorm(d_bus)
        self.cross_attn = nn.MultiheadAttention(d_bus, num_heads=num_heads, batch_first=True)
        self.ln_ffn = nn.LayerNorm(d_bus)
        self.ffn = _SwiGLUFFN(d_bus, 1536)
        self.out_norm = nn.LayerNorm(d_bus)
        self.out_proj = nn.Linear(d_bus, key_dim, bias=False)

    def forward(self, query_context: torch.Tensor) -> torch.Tensor:
        dt = self.out_proj.weight.dtype
        kv = query_context.to(dtype=dt)
        B = kv.shape[0]
        q = self.q_latents.expand(B, -1, -1).to(dtype=dt)
        ca_out, _ = self.cross_attn(self.ln_q(q), self.ln_kv(kv), self.ln_kv(kv), need_weights=False)
        q = q + ca_out
        q = q + self.ffn(self.ln_ffn(q))
        return self.out_proj(self.out_norm(q))


class UKBMemoryDecoderV4(nn.Module):
    """
    3-слойный декодер шины памяти (d_bus=768):
    16 обучаемых виртуальных write-запросов (с кондиционированием на текущий вопрос)
    читают session_kv (Larimar + FIFO + M+ Top-K) и согласуют порядок через Self-Attention.
    Бюджет: ~27.1M параметров.
    """

    def __init__(
        self,
        d_bus: int = 768,
        k_virt: int = 16,
        num_heads: int = 12,
        n_layers: int = 3,
    ):
        super().__init__()
        self.d_bus = int(d_bus)
        self.k_virt = int(k_virt)
        self.num_heads = int(num_heads)

        self.virt_queries = nn.Parameter(torch.randn(1, k_virt, d_bus) * 0.02)
        self.cond_proj = nn.Linear(d_bus, d_bus, bias=False)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln_q": nn.LayerNorm(d_bus),
                "ln_kv": nn.LayerNorm(d_bus),
                "cross_attn": nn.MultiheadAttention(d_bus, num_heads=num_heads, batch_first=True),
                "ln_sa": nn.LayerNorm(d_bus),
                "self_attn": nn.MultiheadAttention(d_bus, num_heads=num_heads, batch_first=True),
                "ln_ffn": nn.LayerNorm(d_bus),
                "ffn": _SwiGLUFFN(d_bus, 1792),
            })
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_bus)

    def forward(
        self,
        query_cond: torch.Tensor,
        kv_bus: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            query_cond: [B, 16, d_bus] или [B, M, d_bus] — контекст текущего вопроса
            kv_bus:     [B, S, d_bus] — слоты памяти (Larimar + FIFO + M+)
            attn_mask:  [B * num_heads, k_virt, S] или None
        Returns:
            z_virt:     [B, k_virt=16, d_bus]
            last_attn_w: [B, k_virt, S] (если attn_mask не None)
        """
        dt = self.cond_proj.weight.dtype
        B = kv_bus.shape[0]
        kv = kv_bus.to(dtype=dt)
        q_c = query_cond.to(dtype=dt)
        if q_c.shape[1] == self.k_virt:
            cond = self.cond_proj(q_c)
        else:
            cond = self.cond_proj(q_c.mean(dim=1, keepdim=True))

        q = self.virt_queries.expand(B, -1, -1).to(dtype=dt) + cond
        last_attn_w: Optional[torch.Tensor] = None

        for idx, blk in enumerate(self.blocks):
            want_w = (idx == len(self.blocks) - 1) and (attn_mask is not None)
            ca_out, attn_w = blk["cross_attn"](
                blk["ln_q"](q),
                blk["ln_kv"](kv),
                blk["ln_kv"](kv),
                attn_mask=attn_mask,
                need_weights=want_w,
                average_attn_weights=True,
            )
            if want_w:
                last_attn_w = attn_w
            q = q + ca_out

            sa_in = blk["ln_sa"](q)
            sa_out, _ = blk["self_attn"](sa_in, sa_in, sa_in, need_weights=False)
            q = q + sa_out
            q = q + blk["ffn"](blk["ln_ffn"](q))

        return self.out_norm(q), last_attn_w


class VirtualWKVStateWriter(nn.Module):
    """
    Способ 4А — Нативный Virtual-WKV State Writer (~19.0M параметров):
    Преобразует Z_virt [B, K=16, 768] в послойные латентные последовательности U_l [B, 16, 2048]
    и записывает их в S_l каждого из 24 слоёв через замороженные нативные веса RWKV7aTimeMix
    (W_k, W_v, W_w, W_a + 1 тайл Ampere CUDA rwkv7_op при K=16 == CHUNK_LEN).
    - Реальные att.shift и ffn.shift не изменяются.
    - w_preserve_raw (старт +6.0) удерживает decay ~0.9985/шаг -> сохраняет текущий вопрос в S_l.
    - Поэлементный SANE гарантирует устойчивость нормы S_l до 100M токенов.
    """

    def __init__(
        self,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        hidden_size: int = 2048,
        d_bus: int = 768,
        k_virt: int = 16,
        n_layer_groups: int = 4,
        layer_lora_rank: int = 64,
        sane_a: float = 4.5,
    ):
        super().__init__()
        self.n_layer = int(n_layer)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.hidden_size = int(hidden_size)
        self.d_bus = int(d_bus)
        self.k_virt = int(k_virt)
        self.n_layer_groups = int(n_layer_groups)
        self.layer_lora_rank = int(layer_lora_rank)
        self.sane_a = float(sane_a)

        self.virt_pos_emb = nn.Parameter(torch.randn(1, k_virt, d_bus) * 0.02)
        self.shared_norm = nn.RMSNorm(d_bus)
        self.shared_up = nn.Linear(d_bus, hidden_size, bias=False)

        self.group_adapters = nn.ModuleList([
            nn.Sequential(
                nn.RMSNorm(d_bus),
                nn.Linear(d_bus, 1024, bias=False),
                nn.SiLU(),
                nn.Linear(1024, hidden_size, bias=False),
            )
            for _ in range(self.n_layer_groups)
        ])
        self.layer_lora_A = nn.Parameter(torch.randn(n_layer, layer_lora_rank, d_bus) * 0.02)
        self.layer_lora_B = nn.Parameter(torch.zeros(n_layer, hidden_size, layer_lora_rank))

        # Защита текущего вопроса в S_l от затухания на 16 виртуальных шагах (softplus(6.0) ~ 6.0 -> decay ~ 0.9985)
        self.w_preserve_raw = nn.Parameter(torch.full((n_layer,), 6.0, dtype=torch.float32))
        # Мягкий старт записи (sigmoid(-0.6) ~ 0.35) и аккуратное дельта-стирание (0.5 * sigmoid(-1.7) ~ 0.08)
        self.v_write_logit = nn.Parameter(torch.full((n_layer,), -0.6, dtype=torch.float32))
        self.a_erase_logit = nn.Parameter(torch.full((n_layer,), -1.7, dtype=torch.float32))

        self.sane_tau_proj = nn.Parameter(torch.zeros(n_layer, hidden_size, n_heads, dtype=torch.float32))
        self.last_sane_clip_frac: float = 0.0
        self.last_sane_tau_mean: float = float(self.sane_a * math.log(2.0) + 1.0)
        self.last_beta_mean: float = 0.35
        self.last_w_preserve_mean: float = 6.0

    def _apply_elementwise_sane(
        self,
        states_f32: torch.Tensor,
        h_last_stack: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L = states_f32.shape[0], states_f32.shape[1]
        if h_last_stack is not None:
            tau_logits = torch.einsum("bld,ldh->blh", h_last_stack.float(), self.sane_tau_proj.float())
            tau = (self.sane_a * F.softplus(tau_logits) + 1.0).unsqueeze(-1).unsqueeze(-1)
        else:
            init_tau = self.sane_a * math.log(2.0) + 1.0
            tau = torch.full((B, L, self.n_heads, 1, 1), init_tau, device=states_f32.device, dtype=torch.float32)

        projected = tau * torch.tanh(states_f32 / tau)
        with torch.no_grad():
            self.last_sane_clip_frac = float((states_f32.abs() > tau).float().mean().item())
            self.last_sane_tau_mean = float(tau.mean().item())
        return projected

    def project_states_sane(
        self,
        states_stack: torch.Tensor,
        h_last_stack: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_dt = states_stack.dtype
        return self._apply_elementwise_sane(states_stack.float(), h_last_stack=h_last_stack).to(dtype=orig_dt)

    def forward_all_layers(
        self,
        z_virt: torch.Tensor,
        states_stack: torch.Tensor,
        rwkv_blocks: nn.ModuleList,
        bus_gate: Optional[torch.Tensor] = None,
        h_last_stack: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = states_stack.dtype
        w_dt = self.shared_up.weight.dtype
        B, L = states_stack.shape[0], states_stack.shape[1]

        z_in = z_virt.to(dtype=w_dt)
        if z_in.shape[1] <= self.virt_pos_emb.shape[1]:
            z_in = z_in + self.virt_pos_emb[:, : z_in.shape[1], :].to(dtype=w_dt)

        base_u = self.shared_up(self.shared_norm(z_in))  # [B, 16, 2048]
        grp_u = [ga(z_in) for ga in self.group_adapters]

        w_shifts = F.softplus(self.w_preserve_raw.float()).clamp(1.0, 14.0)
        v_scales = torch.sigmoid(self.v_write_logit.float())
        a_scales = 0.5 * torch.sigmoid(self.a_erase_logit.float())

        with torch.no_grad():
            self.last_beta_mean = float(v_scales.mean().item())
            self.last_w_preserve_mean = float(w_shifts.mean().item())

        use_ckpt = self.training and torch.is_grad_enabled()
        v_first: Optional[torch.Tensor] = None
        updated_list: List[torch.Tensor] = []

        for l in range(L):
            g_id = min(self.n_layer_groups - 1, (l * self.n_layer_groups) // L)
            low = torch.einsum("bkd,rd->bkr", z_in, self.layer_lora_A[l].to(dtype=w_dt))
            delta_u = torch.einsum("bkr,or->bko", low, self.layer_lora_B[l].to(dtype=w_dt))
            u_l = base_u + grp_u[g_id] + delta_u  # [B, 16, 2048]

            v_sc = v_scales[l]
            a_sc = a_scales[l]
            if bus_gate is not None:
                bg = bus_gate.float().view(B, 1, 1)
                v_sc = v_sc * bg
                a_sc = a_sc * bg

            blk = rwkv_blocks[l]
            st_l = states_stack[:, l]

            if use_ckpt:
                def _run_layer(u_arg, vf_arg, st_arg, ws_arg, vs_arg, as_arg, block=blk):
                    x_n = block.ln1(u_arg.to(dtype=block.ln1.weight.dtype))
                    s_out, vf_out = block.att.write_virtual_tokens(
                        x_n, vf_arg, st_arg,
                        w_preserve_shift=ws_arg, v_scale=vs_arg, a_scale=as_arg,
                    )
                    return s_out, vf_out

                s_upd_l, v_first = cp.checkpoint(
                    _run_layer, u_l, v_first, st_l, w_shifts[l], v_sc, a_sc, use_reentrant=False
                )
            else:
                x_n = blk.ln1(u_l.to(dtype=blk.ln1.weight.dtype))
                s_upd_l, v_first = blk.att.write_virtual_tokens(
                    x_n, v_first, st_l,
                    w_preserve_shift=w_shifts[l], v_scale=v_sc, a_scale=a_sc,
                )

            updated_list.append(s_upd_l.float())

        updated_f32 = torch.stack(updated_list, dim=1)  # [B, L, H, 64, 64]
        projected = self._apply_elementwise_sane(updated_f32, h_last_stack=h_last_stack)
        eff_delta = projected - states_stack.float()
        return projected.to(dtype=orig_dtype), eff_delta.to(dtype=orig_dtype)