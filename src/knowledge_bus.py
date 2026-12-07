# src\knowledge_bus.py
# knowledge_bus.py
# =============================================================================
# УНИВЕРСАЛЬНАЯ ШИНА МОДУЛЕЙ ЗНАНИЙ (UKB v2.0)
#   - Фиксированная шина запросов M_q = 8 (mHC Sinkhorn-Knopp 8x8)
#   - RWKV Call Necessity Gate (глобальный гейт вызова шины)
#   - Плагин-контракт BaseKnowledgePlugin + K2HorizonPlugin (16 софт-токенов)
#   - Динамическая шина ответов [B, 8 + 8*|A|, 512] (без бутылочного горлышка)
#   - SANEDeltaStateReinjection (Gated Rank-4 Delta-Rule + проекция нормы a=3.0)
# =============================================================================
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.memory.virtual_wkv_writer import UKBMemoryDecoderV4, VirtualWKVStateWriter
from src.memory.mac_readout import QuestionQueryHead


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 15, eps: float = 1e-6) -> torch.Tensor:
    """Проекция на многогранник Биркгофа (дважды стохастическая матрица, mHC)."""
    x = logits.float()
    x = x - x.amax(dim=-1, keepdim=True)
    m = torch.exp(x.clamp(-20.0, 20.0))
    for _ in range(n_iters):
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
    return m


# =============================================================================
# 1. UNIVERSAL QUERY HUB (M_q = 8 СЛОТОВ ЗАПРОСА + mHC + CALL NECESSITY GATE)
# =============================================================================

class UniversalQueryHub(nn.Module):
    """
    Формирует универсальный пакет запроса U^(c) in R^[B, M_q=8, d_bus=512]
    из зондов матрицы состояния S_l, среднего пулинга чанка h_mean и h_last.
    Размер U^(c) не зависит от числа подключённых модулей N.
    """
    def __init__(
        self,
        n_layer: int = 24,
        n_probes: int = 8,
        hidden_size: int = 2048,
        d_bus: int = 512,
        m_slots: int = 8,
        num_heads: int = 8,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.n_probes = n_probes
        self.hidden_size = hidden_size
        self.d_bus = d_bus
        self.m_slots = m_slots

        # Проекции входов в пространство шины d_bus=512
        self.probe_in_proj = nn.Linear(hidden_size, d_bus)
        self.h_last_proj = nn.Linear(hidden_size, d_bus)
        self.h_mean_proj = nn.Linear(hidden_size, d_bus)

        self.layer_embed = nn.Parameter(torch.randn(n_layer, 1, d_bus) * 0.02)
        self.probe_embed = nn.Parameter(torch.randn(1, n_probes, d_bus) * 0.02)
        self.src_kind_embed = nn.Parameter(torch.randn(3, 1, d_bus) * 0.02)  # 0=probes, 1=h_last, 2=h_mean

        # M_q=8 обучаемых слотов запроса + 2 блока Perceiver
        self.req_latents = nn.Parameter(torch.randn(m_slots, d_bus) * 0.02)
        ffn_dim = d_bus * 3
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "cross_attn": nn.MultiheadAttention(d_bus, num_heads=num_heads, batch_first=True),
                "cross_ln_q": nn.LayerNorm(d_bus),
                "cross_ln_kv": nn.LayerNorm(d_bus),
                "self_attn": nn.MultiheadAttention(d_bus, num_heads=num_heads, batch_first=True),
                "self_ln": nn.LayerNorm(d_bus),
                "ffn": nn.Sequential(
                    nn.Linear(d_bus, ffn_dim),
                    nn.SiLU(),
                    nn.Linear(ffn_dim, d_bus),
                ),
                "ffn_ln": nn.LayerNorm(d_bus),
            })
            for _ in range(2)
        ])

        # mHC-миксер 8x8 (старт близок к единичной матрице I_8)
        self.mhc_req_logits = nn.Parameter(torch.eye(m_slots) * 4.0)
        self.out_norm = nn.LayerNorm(d_bus)

        # Глобальный гейт необходимости вызова внешней шины (RWKV Call Necessity Gate)
        # Вход: [u_mean(512), h_last_deep(512), entropy(1)] -> logit
        self.bus_gate = nn.Sequential(
            nn.LayerNorm(d_bus * 2 + 1),
            nn.Linear(d_bus * 2 + 1, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        nn.init.constant_(self.bus_gate[-1].bias, 0.5)
        self.mem_gate = nn.Sequential(
            nn.LayerNorm(d_bus * 2 + 1),
            nn.Linear(d_bus * 2 + 1, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        nn.init.constant_(self.mem_gate[-1].bias, 0.5)

    def forward(
        self,
        r_all_layers: torch.Tensor,
        h_last_stack: torch.Tensor,
        h_mean_stack: Optional[torch.Tensor] = None,
        last_entropy: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            r_all_layers: [B, 24, 8, 2048]
            h_last_stack: [B, 24, 2048]
            h_mean_stack: [B, 24, 2048] (если None — берётся h_last_stack)
        Returns:
            u_bus: [B, M_q=8, 512]
            bus_gate_logit: [B]
        """
        B = r_all_layers.shape[0]
        dt = self.probe_in_proj.weight.dtype
        dev = r_all_layers.device

        if h_mean_stack is None:
            h_mean_stack = h_last_stack

        # 1. Собираем 192 (probes) + 24 (h_last) + 24 (h_mean) = 240 токенов контекста
        r_p = self.probe_in_proj(r_all_layers.to(dtype=dt))
        r_p = r_p + self.layer_embed.unsqueeze(0) + self.probe_embed.unsqueeze(0) + self.src_kind_embed[0].view(1, 1, 1, -1)
        r_seq = r_p.reshape(B, -1, self.d_bus)

        hl_p = self.h_last_proj(h_last_stack.to(dtype=dt)) + self.layer_embed.squeeze(1).unsqueeze(0) + self.src_kind_embed[1].unsqueeze(0)
        hm_p = self.h_mean_proj(h_mean_stack.to(dtype=dt)) + self.layer_embed.squeeze(1).unsqueeze(0) + self.src_kind_embed[2].unsqueeze(0)

        kv_src = torch.cat([r_seq, hl_p, hm_p], dim=1)  # [B, 240, 512]

        # 2. Сжатие в M_q=8 слотов шины
        latents = self.req_latents.unsqueeze(0).expand(B, -1, -1).to(dtype=dt)
        for blk in self.blocks:
            q = blk["cross_ln_q"](latents)
            kv = blk["cross_ln_kv"](kv_src)
            attn_out, _ = blk["cross_attn"](q, kv, kv, need_weights=False)
            latents = latents + attn_out

            q_s = blk["self_ln"](latents)
            self_out, _ = blk["self_attn"](q_s, q_s, q_s, need_weights=False)
            latents = latents + self_out

            latents = latents + blk["ffn"](blk["ffn_ln"](latents))

        # 3. Дважды стохастическое смешивание mHC (8x8)
        h_req = sinkhorn_knopp(self.mhc_req_logits, n_iters=15).to(dtype=dt)
        u_bus = self.out_norm(torch.einsum("ij,bjd->bid", h_req, latents))

        # 4. Глобальный гейт необходимости вызова шины
        ent_t = torch.full((B, 1), float(last_entropy), device=dev, dtype=dt)
        gate_in = torch.cat([u_bus.mean(dim=1), hl_p[:, -1, :], ent_t], dim=-1)
        bus_gate_logit = self.bus_gate(gate_in).squeeze(-1)
        self._last_mem_gate_logit = self.mem_gate(gate_in).squeeze(-1)
        return u_bus, bus_gate_logit


# =============================================================================
# 2. КОНТРАКТ ВНЕШНЕГО МОДУЛЯ ЗНАНИЙ И ПЛАГИН K2-HORIZON (16 СОФТ-ТОКЕНОВ)
# =============================================================================

class BaseKnowledgePlugin(nn.Module):
    """
    Базовый интерфейс для любого модуля знаний на шине UKB (трансформер, SSM, RAG, солвер).
    Обеспечивает:
      - router(u_bus): решение модуля, стоит ли запускаться (до тяжёлого forward)
      - forward_plugin(u_bus): возвращает (y_resp [B, K_resp, d_bus], conf_logit [B], router_logit [B])
        или y_resp=None при отказе (ABSTAIN).
    """
    def __init__(self, name: str, d_bus: int = 512, m_slots: int = 8, k_resp: int = 8):
        super().__init__()
        self.plugin_name = name
        self.d_bus = d_bus
        self.m_slots = m_slots
        self.k_resp = k_resp

        # Индивидуальный роутер модуля (знает входное распределение модуля)
        self.router = nn.Sequential(
            nn.LayerNorm(d_bus),
            nn.Linear(d_bus, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        nn.init.constant_(self.router[-1].bias, 0.5)

        # Проекция H_post: вклад этого модуля в глобальный mHC-модератор шины [m_slots, k_resp]
        self.h_post_logits = nn.Parameter(torch.zeros(m_slots, k_resp))

    def predict_router(self, u_bus: torch.Tensor) -> torch.Tensor:
        dt = self.router[1].weight.dtype
        return self.router(u_bus.mean(dim=1).to(dtype=dt)).squeeze(-1)

    def get_h_post(self, dtype: torch.dtype) -> torch.Tensor:
        return F.softmax(self.h_post_logits.float(), dim=-1).to(dtype=dtype)


class K2HorizonPlugin(BaseKnowledgePlugin):
    """
    Плагин K2-Horizon (0.9B) на шине UKB v2.0:
      - Чисто латентный вход: 16 софт-токенов [B, 16, 1536] с RMSNorm под embed_tokens K2 (~0.0237)
      - 4 слоя выхода K2 {9, 14, 20, 27} -> [B, 64, 1536] -> декомпрессия в 8 слотов шины [B, 8, 512]
      - Оценка уверенности ответа conf_head -> ABSTAIN при низкой уверенности
      - Готов к работе K2 как на GPU (обучение), так и на CPU (инференс)
    """
    def __init__(
        self,
        knowledge_bank: nn.Module,
        d_bus: int = 512,
        m_slots: int = 8,
        k_soft: int = 16,
        k_resp: int = 8,
        d_llm: int = 1536,
        num_heads: int = 8,
        init_scale: Optional[float] = None,
    ):
        super().__init__(name="k2_horizon", d_bus=d_bus, m_slots=m_slots, k_resp=k_resp)
        self.k_soft = k_soft
        self.d_llm = d_llm
        # Храним ссылку в списке, чтобы не дублировать веса K2 при сохранении адаптера
        self._bank_ref: List[nn.Module] = [knowledge_bank]

        if init_scale is None:
            init_scale = knowledge_bank.get_embed_tokens_norm() if hasattr(knowledge_bank, "get_embed_tokens_norm") else 0.023738
        self.register_buffer("target_embed_rms", torch.tensor(float(init_scale), dtype=torch.float32), persistent=True)

        # --- Входной адаптер enc_K2: U [B, 8, 512] -> [12 Query | 4 Transcoder Readout] [B, 16, 1536] ---
        self.k_readout = min(4, max(1, k_soft // 4))
        self.k_query = k_soft - self.k_readout

        # Структурированная инициализация H_pre: каждый слот с шага 0 читает свой аспект шины mHC
        h_init = torch.randn(k_soft, m_slots) * 0.15
        for i in range(k_soft):
            h_init[i, i % m_slots] += 2.5
        self.h_pre_logits = nn.Parameter(h_init)
        self.soft_pos_emb = nn.Parameter(torch.randn(1, k_soft, d_bus) * 0.15)

        self.enc_self_ln = nn.LayerNorm(d_bus)
        self.enc_self_attn = nn.MultiheadAttention(d_bus, num_heads=num_heads, batch_first=True)
        self.enc_ffn_ln = nn.LayerNorm(d_bus)
        self.enc_ffn = nn.Sequential(
            nn.Linear(d_bus, d_bus * 3),
            nn.SiLU(),
            nn.Linear(d_bus * 3, d_bus),
        )
        # bias=False предотвращает схлопывание всех 16 слотов в один общий сдвиг
        self.enc_out_proj = nn.Linear(d_bus, d_llm, bias=False)
        self.enc_rms_norm = nn.RMSNorm(d_llm)
        self.enc_scale = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))

        # Якорные эмбеддинги 4 Readout-слотов в родном масштабе K2 (инициализируются от реальных токенов K2)
        self.readout_k2_base = nn.Parameter(torch.randn(1, self.k_readout, d_llm) * float(init_scale))
        self.readout_mix = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))  # sigmoid(0)=0.5

        # --- Выходной адаптер dec_K2: O_bank [B, 64, 1536] -> Y_k2 [B, 8, 512] + conf ---
        self.dec_in_proj = nn.Linear(d_llm, d_bus)
        self.dec_bank_pos_emb = nn.Parameter(torch.randn(1, 4 * k_soft, d_bus) * 0.02)
        self.dec_queries = nn.Parameter(torch.randn(k_resp, d_bus) * 0.02)
        self.dec_ln_q = nn.LayerNorm(d_bus)
        self.dec_ln_kv = nn.LayerNorm(d_bus)
        self.dec_cross_attn = nn.MultiheadAttention(d_bus, num_heads=num_heads, batch_first=True)
        self.dec_ffn_ln = nn.LayerNorm(d_bus)
        self.dec_ffn = nn.Sequential(
            nn.Linear(d_bus, d_bus * 2),
            nn.SiLU(),
            nn.Linear(d_bus * 2, d_bus),
        )
        self.dec_out_norm = nn.RMSNorm(d_bus)

        # Гейт уверенности ответа модуля (ABSTAIN при conf < thresh)
        self.conf_head = nn.Sequential(
            nn.LayerNorm(d_bus),
            nn.Linear(d_bus, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        nn.init.constant_(self.conf_head[-1].bias, 0.5)

    @property
    def knowledge_bank(self) -> nn.Module:
        return self._bank_ref[0]

    @torch.no_grad()
    def init_readout_from_k2(self, k2_tok: Any, embed_tokens: nn.Module, anchor_text: str = " Solution:\nAnswer:") -> None:
        """Инициализирует 4 Transcoder Readout-слота реальными эмбеддингами K2."""
        ids = k2_tok.encode(anchor_text, add_special_tokens=False)
        if not ids:
            return
        while len(ids) < self.k_readout:
            ids = ids + ids
        pick = torch.tensor(ids[-self.k_readout :], dtype=torch.long, device=embed_tokens.weight.device)
        emb = embed_tokens(pick).detach().to(device=self.readout_k2_base.device, dtype=self.readout_k2_base.dtype)
        self.readout_k2_base.data.copy_(emb.unsqueeze(0))

    def encode_soft_prompt(self, u_bus: torch.Tensor) -> torch.Tensor:
        """Кодирует запрос U [B, 8, 512] в [12 Query | 4 Transcoder Readout] софт-токенов [B, 16, 1536]."""
        dt = self.enc_out_proj.weight.dtype
        u = u_bus.to(dtype=dt)
        h_pre = F.softmax(self.h_pre_logits.float(), dim=-1).to(dtype=dt)  # [16, 8]
        q_k2 = torch.einsum("km,bmd->bkd", h_pre, u) + self.soft_pos_emb.to(dtype=dt)

        # Каузальная маска: Query-токены (0..11) сохраняют специализацию, Readout (12..15) читают весь запрос
        K = q_k2.shape[1]
        causal_mask = torch.triu(torch.full((K, K), float("-inf"), device=u.device, dtype=dt), diagonal=1)
        q_s = self.enc_self_ln(q_k2)
        sa_out, _ = self.enc_self_attn(q_s, q_s, q_s, attn_mask=causal_mask, need_weights=False)
        q_k2 = q_k2 + sa_out
        q_k2 = q_k2 + self.enc_ffn(self.enc_ffn_ln(q_k2))

        e_raw = self.enc_out_proj(q_k2)
        scale = self.enc_scale.float().clamp(0.015, 0.055).to(dtype=e_raw.dtype)
        e_out = self.enc_rms_norm(e_raw) * scale

        if self.k_readout > 0:
            ro_anchor = self.readout_k2_base.to(dtype=e_out.dtype)
            ro_w = torch.sigmoid(self.readout_mix.float()).clamp(0.1, 0.7).to(dtype=e_out.dtype)
            e_q = e_out[:, :-self.k_readout, :]
            e_ro = (1.0 - ro_w) * e_out[:, -self.k_readout:, :] + ro_w * ro_anchor
            e_out = torch.cat([e_q, e_ro], dim=1)
        return e_out

    def decode_bank_output(self, o_bank: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Сжимает 4*16=64 скрытых векторов K2 [B, 64, 1536] в Y_k2 [B, 8, 512] и уверенность conf_logit [B]."""
        B = o_bank.shape[0]
        dt = self.dec_in_proj.weight.dtype
        kv = self.dec_in_proj(o_bank.to(dtype=dt))
        if kv.shape[1] <= self.dec_bank_pos_emb.shape[1]:
            kv = kv + self.dec_bank_pos_emb[:, : kv.shape[1], :].to(dtype=dt)
        q = self.dec_queries.unsqueeze(0).expand(B, -1, -1).to(dtype=dt)

        attn_out, _ = self.dec_cross_attn(self.dec_ln_q(q), self.dec_ln_kv(kv), self.dec_ln_kv(kv), need_weights=False)
        y = q + attn_out
        y = y + self.dec_ffn(self.dec_ffn_ln(y))
        y = self.dec_out_norm(y)

        conf_logit = self.conf_head(y.mean(dim=1)).squeeze(-1)
        return y, conf_logit

    def forward_plugin(
        self,
        u_bus: torch.Tensor,
        router_threshold: float = 0.35,
        conf_threshold: float = 0.25,
        force_call: bool = False,
        shuffle_bank: bool = False,
        bypass_gates: bool = False,
        o_bank_override: Optional[torch.Tensor] = None,
        scale_output: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        router_logit = self.predict_router(u_bus)
        router_prob = torch.sigmoid(router_logit.float())

        if (not self.training) and (not force_call) and (not bypass_gates) and (router_prob < router_threshold).all():
            zero_conf = torch.full_like(router_logit, -5.0)
            return None, zero_conf, router_logit

        if o_bank_override is not None:
            o_bank = o_bank_override
        else:
            e_soft = self.encode_soft_prompt(u_bus)
            o_bank, _ = self.knowledge_bank(inputs_embeds=e_soft)

        if shuffle_bank and o_bank.shape[0] > 1:
            # Циклический сдвиг исключает неподвижные точки perm[i] == i при B=2
            o_bank = torch.roll(o_bank, shifts=1, dims=0)

        y_resp, conf_logit = self.decode_bank_output(o_bank)
        conf_prob = torch.sigmoid(conf_logit.float())

        if (not self.training) and (not force_call) and (not bypass_gates) and (conf_prob < conf_threshold).all():
            return None, conf_logit, router_logit

        if bypass_gates:
            self.last_eff_w = torch.ones_like(router_prob)
            return y_resp, conf_logit, router_logit

        if self.training or force_call:
            eff_w_1d = (router_prob * conf_prob).float()
        else:
            active = ((router_prob >= router_threshold) & (conf_prob >= conf_threshold)).float()
            eff_w_1d = (active * conf_prob).float()
        self.last_eff_w = eff_w_1d
        if not scale_output:
            return y_resp, conf_logit, router_logit
        return y_resp * eff_w_1d.to(dtype=y_resp.dtype).view(-1, 1, 1), conf_logit, router_logit


# =============================================================================
# 3. SANE-DELTA STATE REINJECTION (GATED RANK-4 DELTA-RULE + SANE a=3.0)
# =============================================================================

class SANEDeltaStateReinjection(nn.Module):
    """
    Ширококанальная контрактивная Delta-Rule реинжекция v3.1 (rank=12, z_groups=8):
    - 8 погрупповых векторов z_l [B, 24, 8, 512] -> по 1 вектору 512 на каждые 4 головы
    - Ортогонализация ключей K (4 шага Newton-Schulz -> K K^T ≈ I_R) гарантирует
      контрактивность без деления силы записи beta на rank
    - Поранговый beta_{l,h,r} in (0, 0.90), старт ~0.34 (bias=-0.5)
    - Поэлементный адаптивный SANE: tau * tanh(S / tau)
    """
    def __init__(
        self,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        hidden_size: int = 2048,
        d_attn: int = 512,
        rank: int = 12,
        sane_a: float = 4.0,
        z_groups: int = 8,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.rank = int(rank)
        self.sane_a = float(sane_a)
        self.z_groups = int(z_groups) if (n_heads % int(z_groups) == 0) else 1
        self.heads_per_z_group = n_heads // self.z_groups

        self.layer_embed = nn.Parameter(torch.randn(n_layer, d_attn) * 0.02)
        self.head_embed = nn.Parameter(torch.randn(n_heads, head_dim) * 0.02)

        in_dim = d_attn + head_dim
        self.in_norm = nn.RMSNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.SiLU(),
        )
        self.kv_head = nn.Linear(512, 2 * self.rank * head_dim)
        self.beta_head = nn.Linear(512, self.rank)
        nn.init.constant_(self.beta_head.bias, -0.5)

        self.v_scale_raw = nn.Parameter(torch.full((n_layer,), 0.85, dtype=torch.float32))
        self.huber_delta_scale: float = 3.0

        self.sane_tau_proj = nn.Parameter(torch.zeros(n_layer, hidden_size, n_heads, dtype=torch.float32))
        self.last_sane_clip_frac: float = 0.0
        self.last_sane_tau_mean: float = float(self.sane_a * math.log(2.0) + 1.0)
        self.last_beta_mean: float = 0.34

    @staticmethod
    def _orthogonalize_keys_ns(k_raw: torch.Tensor, n_iters: int = 4) -> torch.Tensor:
        """Быстрая дифференцируемая ортонормировка строк K [..., R, D] (K K^T ≈ I_R)."""
        k = F.normalize(k_raw, dim=-1, eps=1e-6)
        if k.shape[-2] <= 1:
            return k
        gram = torch.matmul(k, k.transpose(-1, -2))
        # Граница Гершгорина гарантирует lambda_max(X0 X0^T) <= 1.0 для любой матрицы K
        gersh = gram.abs().sum(dim=-1, keepdim=True).amax(dim=-2, keepdim=True).clamp(min=1.0)
        x = k / torch.sqrt(gersh)
        for _ in range(n_iters):
            a = torch.matmul(x, x.transpose(-1, -2))
            x = 1.5 * x - 0.5 * torch.matmul(a, x)
        return x

    def _apply_elementwise_sane(
        self,
        states_f32: torch.Tensor,
        h_last_stack: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L = states_f32.shape[0], states_f32.shape[1]
        if h_last_stack is not None:
            tau_logits = torch.einsum(
                "bld,ldh->blh",
                h_last_stack.float(),
                self.sane_tau_proj.float(),
            )
            tau = (self.sane_a * F.softplus(tau_logits) + 1.0).unsqueeze(-1).unsqueeze(-1)
        else:
            init_tau = self.sane_a * math.log(2.0) + 1.0
            tau = torch.full(
                (B, L, self.n_heads, 1, 1),
                init_tau,
                device=states_f32.device,
                dtype=torch.float32,
            )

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
        z_all: torch.Tensor,
        states_stack: torch.Tensor,
        bus_gate: Optional[torch.Tensor] = None,
        h_last_stack: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = states_stack.dtype
        w_dtype = self.layer_embed.dtype
        B, L = z_all.shape[0], z_all.shape[1]

        if z_all.ndim == 4:
            # z_all: [B, L, z_groups=8, 512] -> [B, L, H=32, 512]
            z_w = z_all.to(dtype=w_dtype) + self.layer_embed.view(1, L, 1, -1)
            z_cond = z_w.unsqueeze(3).expand(-1, -1, -1, self.heads_per_z_group, -1).reshape(B, L, self.n_heads, -1)
        else:
            z_cond = (z_all.to(dtype=w_dtype) + self.layer_embed.unsqueeze(0)).unsqueeze(2).expand(-1, -1, self.n_heads, -1)

        h_cond = self.head_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)
        feat = self.mlp(self.in_norm(torch.cat([z_cond, h_cond], dim=-1)))

        factors = self.kv_head(feat).view(B, L, self.n_heads, 2, self.rank, self.head_dim).float()
        k = self._orthogonalize_keys_ns(factors[:, :, :, 0], n_iters=4)
        v = F.normalize(factors[:, :, :, 1], dim=-1, eps=1e-6)

        # Поранговый beta in (0, 0.90) без деления на rank
        beta = 0.90 * torch.sigmoid(self.beta_head(feat).float()).unsqueeze(-1)  # [B, L, H, R, 1]
        if bus_gate is not None:
            beta = beta * bus_gate.float().view(B, 1, 1, 1, 1)

        with torch.no_grad():
            self.last_beta_mean = float(beta.mean().item())

        s_f32 = states_stack.float()
        s_pre_frob = s_f32.flatten(-2).norm(dim=-1).unsqueeze(-1).unsqueeze(-1)

        head_rms_scale = (s_pre_frob.detach() / math.sqrt(float(self.head_dim))).clamp(min=1.0, max=20.0)
        v_scale = F.softplus(self.v_scale_raw.float()).clamp(0.1, max(3.5, self.sane_a)).view(1, L, 1, 1, 1)
        v_scaled = v * (v_scale * head_rms_scale)

        s_k = torch.einsum("blhdk,blhrk->blhrd", s_f32, k)
        raw_diff = v_scaled - s_k
        diff_norm = (raw_diff.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
        huber_lim = (self.huber_delta_scale * head_rms_scale).clamp(min=2.0)
        rob_diff = raw_diff * torch.clamp(huber_lim / diff_norm, max=1.0)
        raw_delta = torch.einsum("blhrd,blhrk->blhdk", beta * rob_diff, k)
        updated = s_f32 + raw_delta

        projected = self._apply_elementwise_sane(updated, h_last_stack=h_last_stack)
        eff_delta = projected - s_f32
        return projected.to(dtype=orig_dtype), eff_delta.to(dtype=orig_dtype)


# =============================================================================
# 4. ОРКЕСТРАТОР УНИВЕРСАЛЬНОЙ ШИНЫ ЗНАНИЙ (UKB v2.0)
# =============================================================================

class UniversalKnowledgeBus(nn.Module):
    """
    Асимметричная шина модулей знаний:
      - Request Bus: фиксированная M_q=8 слотов (UniversalQueryHub + mHC)
      - Plugins: произвольный ModuleDict из BaseKnowledgePlugin (поддержка 1..N модулей)
      - Response Bus: [B, 8 (mHC-модератор) + 8 * |A| (слоты ответивших модулей), 512]
      - Bus Cross-Attention (24 слоя RWKV-7 опрашивают Response Bus + опц. Session Memory)
      - SANEDeltaStateReinjection (a = 3.0)
    """
    def __init__(
        self,
        memory_probes: nn.Module,
        query_proj: nn.Module,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        hidden_size: int = 2048,
        d_bus: int = 512,
        m_slots: int = 8,
        k_resp: int = 8,
        max_plugins: int = 16,
        rank: int = 12,
        sane_a: float = 4.0,
        z_groups: int = 8,
        enable_query_hub: bool = False,
        enable_virtual_wkv: bool = False,
        enable_mac_readout: bool = True,
        k_virt: int = 16,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.d_bus = d_bus
        self.m_slots = m_slots
        self.k_resp = k_resp
        self.z_groups = int(z_groups)
        self.enable_query_hub = bool(enable_query_hub)
        self.enable_virtual_wkv = bool(enable_virtual_wkv)
        self.enable_mac_readout = bool(enable_mac_readout)
        self.k_virt = int(k_virt)
        self.vcro_dropout_prob: float = 0.35
        self.mac_src_embed = nn.Embedding(2, d_bus)
        nn.init.normal_(self.mac_src_embed.weight, std=0.02)
        self.last_mac_context: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None
        self.last_ptr_raw: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._probes_ref = [memory_probes]
        self._qproj_ref = [query_proj]

        self.query_hub = UniversalQueryHub(
            n_layer=n_layer,
            n_probes=getattr(memory_probes, "n_probes", 8),
            hidden_size=hidden_size,
            d_bus=d_bus,
            m_slots=m_slots,
        )

        # Зарегистрированные плагины знаний (можно добавлять/отключать по имени)
        self.plugins = nn.ModuleDict()
        self.plugin_ids: Dict[str, int] = {}
        self.module_id_embed = nn.Embedding(max_plugins, d_bus)
        nn.init.normal_(self.module_id_embed.weight, std=0.02)

        # mHC-модератор ответов (8x8 дважды стохастический миксер глобального контекста шины)
        self.mhc_resp_logits = nn.Parameter(torch.eye(m_slots) * 4.0)
        self.mod_ctx_norm = nn.LayerNorm(d_bus)

        # Cross-Attention шины (работает сразу в стандартизованной размерности d_bus=512)
        self.bus_cross_attn = nn.MultiheadAttention(d_bus, num_heads=8, batch_first=True)
        self.ln_q = nn.LayerNorm(d_bus)
        self.ln_kv = nn.LayerNorm(d_bus)
        self.ffn = nn.Sequential(
            nn.Linear(d_bus, 768),
            nn.SiLU(),
            nn.Linear(768, d_bus),
        )
        self.ln_ffn = nn.LayerNorm(d_bus)

        n_dec_heads = 12 if (d_bus % 12 == 0) else 8
        self.question_query_head = QuestionQueryHead(
            hidden_size=hidden_size, d_bus=d_bus, key_dim=256, n_queries=8, max_q_tokens=64, num_heads=n_dec_heads
        )
        if self.enable_virtual_wkv or self.enable_mac_readout:
            dec_layers = 2 if self.enable_mac_readout else 3
            self.v4_decoder = UKBMemoryDecoderV4(
                d_bus=d_bus, k_virt=self.k_virt, num_heads=n_dec_heads, n_layers=dec_layers
            )
        else:
            self.v4_decoder = None
        if self.enable_virtual_wkv:
            self.reinjection = VirtualWKVStateWriter(
                n_layer=n_layer,
                n_heads=n_heads,
                head_dim=head_dim,
                hidden_size=hidden_size,
                d_bus=d_bus,
                k_virt=self.k_virt,
                n_layer_groups=4,
                layer_lora_rank=64,
                sane_a=sane_a,
            )
        else:
            self.reinjection = SANEDeltaStateReinjection(
                n_layer=n_layer,
                n_heads=n_heads,
                head_dim=head_dim,
                hidden_size=hidden_size,
                d_attn=d_bus,
                rank=rank,
                sane_a=sane_a,
                z_groups=z_groups,
            )

        # Диагностика последнего шага
        self.last_diag: Dict[str, float] = {}
        self.last_gate_tensors: Dict[str, Any] = {}
        self.last_resp_slots: List[torch.Tensor] = []
        self.force_bypass_gates: bool = False
        self.force_disable_memory_bus: bool = False

    def register_plugin(self, plugin: BaseKnowledgePlugin) -> int:
        name = plugin.plugin_name
        if name not in self.plugin_ids:
            self.plugin_ids[name] = len(self.plugin_ids)
        self.plugins[name] = plugin
        return self.plugin_ids[name]

    def build_request_from_states(
        self,
        current_states: List[Dict[str, Any]],
        layer_hiddens: List[torch.Tensor],
        chunk_means: Optional[List[torch.Tensor]] = None,
        last_entropy: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Унифицированный расчёт (r_all_layers, u_bus, bus_gate_logit) из состояний RWKV-7.
        Используется и в Фазе 1, и в Фазе 2/3, и на инференсе.
        """
        probes = self._probes_ref[0]
        p_dtype = probes.p_base.dtype
        states_stack = torch.stack([s["att"]["att"] for s in current_states], dim=1).to(dtype=p_dtype)
        h_last_stack = torch.stack(layer_hiddens, dim=1).to(dtype=p_dtype)
        h_mean_stack = torch.stack(chunk_means, dim=1).to(dtype=p_dtype) if chunk_means else h_last_stack

        r_all = probes.forward_all_layers(states_stack, h_last_stack)
        u_bus, bus_gate_logit = self.query_hub(r_all, h_last_stack, h_mean_stack, last_entropy=last_entropy)
        return r_all, u_bus, bus_gate_logit

    def encode_for_plugin(
        self,
        plugin_name: str,
        current_states: List[Dict[str, Any]],
        layer_hiddens: List[torch.Tensor],
        chunk_means: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Хелпер для Фазы 1: возвращает (e_soft [B, 16, 1536], u_bus [B, 8, 512], r_all [B, 24, 8, 2048])."""
        r_all, u_bus, _ = self.build_request_from_states(current_states, layer_hiddens, chunk_means)
        plugin = self.plugins[plugin_name]
        e_soft = plugin.encode_soft_prompt(u_bus)
        return e_soft, u_bus, r_all

    def forward_chunk(
        self,
        current_states: List[Dict[str, Any]],
        layer_hiddens: List[torch.Tensor],
        chunk_means: Optional[List[torch.Tensor]] = None,
        active_plugins: Optional[List[str]] = None,
        disable_plugins: bool = False,
        shuffle_bank: bool = False,
        modality_dropout: float = 0.0,
        last_entropy: float = 0.0,
        memory_bus: Optional[Any] = None,
        disable_memory_bus: bool = False,
        bus_gate_threshold: float = 0.30,
        bypass_gates: bool = False,
        plugin_o_bank_overrides: Optional[Dict[str, torch.Tensor]] = None,
        precomputed_request: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        token_hiddens: Optional[List[torch.Tensor]] = None,
        rwkv_blocks: Optional[nn.ModuleList] = None,
        q_valid_mask: Optional[torch.Tensor] = None,
        query_tok_cpu: Optional[torch.Tensor] = None,
        chunk_tok_cpu: Optional[torch.Tensor] = None,
        skip_vcro_append: bool = False,
        write_only: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[torch.Tensor]]:
        B = layer_hiddens[0].shape[0]
        bypass_gates = bool(bypass_gates or getattr(self, 'force_bypass_gates', False))
        disable_memory_bus = bool(disable_memory_bus or getattr(self, 'force_disable_memory_bus', False))
        use_mem = (memory_bus is not None) and (not disable_memory_bus)

        if disable_plugins and not use_mem:
            return current_states, [torch.zeros_like(s["att"]["att"]) for s in current_states]

        orig_state_dtype = current_states[0]["att"]["att"].dtype
        states_stack_orig = torch.stack([s["att"]["att"] for s in current_states], dim=1)
        h_last_stack_orig = torch.stack(layer_hiddens, dim=1)

        # 1. Выключаем UniversalQueryHub, когда плагины знаний (K2) не используются
        use_hub = (not disable_plugins) or bool(getattr(self, "enable_query_hub", False))
        if precomputed_request is not None:
            r_all, u_bus, bus_gate_logit = precomputed_request
            bus_gate_prob = torch.sigmoid(bus_gate_logit.float())
            mem_gate_logit = getattr(self.query_hub, "_last_mem_gate_logit", bus_gate_logit)
            mem_gate_prob = torch.sigmoid(mem_gate_logit.float())
        elif use_hub:
            r_all, u_bus, bus_gate_logit = self.build_request_from_states(
                current_states, layer_hiddens, chunk_means, last_entropy=last_entropy
            )
            bus_gate_prob = torch.sigmoid(bus_gate_logit.float())
            mem_gate_logit = getattr(self.query_hub, "_last_mem_gate_logit", bus_gate_logit)
            mem_gate_prob = torch.sigmoid(mem_gate_logit.float())
        else:
            probes = self._probes_ref[0]
            p_dtype = probes.p_base.dtype
            r_all = probes.forward_all_layers(
                states_stack_orig.to(dtype=p_dtype),
                h_last_stack_orig.to(dtype=p_dtype),
            )
            u_bus = None
            bus_gate_logit = torch.full((B,), 4.0, device=states_stack_orig.device, dtype=torch.float32)
            mem_gate_logit = bus_gate_logit
            bus_gate_prob = torch.ones((B,), device=states_stack_orig.device, dtype=torch.float32)
            mem_gate_prob = bus_gate_prob

        # 2. Погрупповые запросы RWKV-7 Q: [B, 24, 8, 512] (или [B, 24, 512])
        q_rwkv_raw = self._qproj_ref[0](r_all)
        has_z_groups = (q_rwkv_raw.ndim == 4)
        q_for_mem = q_rwkv_raw.mean(dim=2) if has_z_groups else q_rwkv_raw
        q_rwkv = q_rwkv_raw.reshape(B, -1, self.d_bus)
        dt = q_rwkv.dtype

        # 3. Опрос подключённых модулей знаний (управляется k2_call_gate = bus_gate_prob независимо от памяти)
        plugin_names = list(self.plugins.keys()) if active_plugins is None else [p for p in active_plugins if p in self.plugins]
        resp_slots_list: List[torch.Tensor] = []
        plugin_eff_weights: List[Tuple[int, int, torch.Tensor]] = []
        mod_contribs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []  # (y_m, eff_p, h_post)
        router_probs_log: List[float] = []
        conf_probs_log: List[float] = []
        router_logits_map: Dict[str, torch.Tensor] = {}
        conf_logits_map: Dict[str, torch.Tensor] = {}

        skip_plugins_by_gate = (not self.training) and (not bypass_gates) and (bus_gate_prob < bus_gate_threshold).all()
        cur_slot_offset = self.m_slots
        if (not disable_plugins) and (not skip_plugins_by_gate):
            for pname in plugin_names:
                plugin: BaseKnowledgePlugin = self.plugins[pname]
                o_ovr = plugin_o_bank_overrides.get(pname) if plugin_o_bank_overrides else None
                try:
                    y_m, conf_logit, router_logit = plugin.forward_plugin(
                        u_bus,
                        force_call=(self.training or bypass_gates),
                        shuffle_bank=shuffle_bank,
                        bypass_gates=bypass_gates,
                        o_bank_override=o_ovr,
                        scale_output=False,
                    )
                except TypeError:
                    y_m, conf_logit, router_logit = plugin.forward_plugin(
                        u_bus,
                        force_call=(self.training or bypass_gates),
                        shuffle_bank=shuffle_bank,
                        bypass_gates=bypass_gates,
                        o_bank_override=o_ovr,
                    )
                router_logits_map[pname] = router_logit
                conf_logits_map[pname] = conf_logit
                router_probs_log.append(float(torch.sigmoid(router_logit.detach().float()).mean().item()))
                conf_probs_log.append(float(torch.sigmoid(conf_logit.detach().float()).mean().item()))
                if y_m is not None:
                    pid = self.plugin_ids[pname]
                    mod_emb = self.module_id_embed.weight[pid].view(1, 1, -1).to(dtype=dt)
                    y_m_dt = y_m.to(dtype=dt)
                    resp_slots_list.append(y_m_dt + mod_emb)
                    eff_w = getattr(plugin, "last_eff_w", None)
                    if eff_w is None:
                        eff_w = torch.ones_like(conf_logit.float()) if bypass_gates else torch.sigmoid(conf_logit.float())
                    n_p_slots = int(y_m_dt.shape[1])
                    plugin_eff_weights.append((cur_slot_offset, cur_slot_offset + n_p_slots, eff_w.float().clamp(0.0, 1.0)))
                    cur_slot_offset += n_p_slots
                    mod_contribs.append((y_m_dt, eff_w.float(), plugin.get_h_post(dt)))

        q_colbert_clean = None
        q_bus_cond = None
        if (not write_only) and token_hiddens is not None and len(token_hiddens) > 0 and getattr(self, "question_query_head", None) is not None:
            q_h_src = 0.5 * (token_hiddens[1] + token_hiddens[2]) if len(token_hiddens) >= 3 else token_hiddens[-1]
            q_colbert_clean, q_bus_cond = self.question_query_head(q_h_src, q_valid_mask=q_valid_mask)

        session_kv = None
        if use_mem:
            session_kv = memory_bus.build_session_kv_and_update(
                r_all, q_for_mem, last_entropy=last_entropy,
                token_hiddens=token_hiddens,
                q_colbert_override=q_colbert_clean,
                query_tok_cpu=query_tok_cpu,
                chunk_tok_cpu=chunk_tok_cpu,
                skip_vcro_append=skip_vcro_append,
                write_only=write_only,
            )

        # Строгий ранний выход с нулевой дельтой при ABSTAIN всех плагинов и пустой памяти (без фантомной дельты)
        if (not resp_slots_list) and (session_kv is None):
            self.last_mac_context = None
            self.last_ptr_raw = None
            self.last_resp_slots = []
            self.last_diag = {
                "bus_gate": float(bus_gate_prob.mean().item()),
                "mem_gate": float(mem_gate_prob.mean().item()),
                "active_plugins": 0.0,
                "router_mean": float(sum(router_probs_log) / len(router_probs_log)) if router_probs_log else 0.0,
                "conf_mean": float(sum(conf_probs_log) / len(conf_probs_log)) if conf_probs_log else 0.0,
                "sane_clip_frac": 0.0,
            }
            self.last_gate_tensors = {
                "bus_gate_logit": bus_gate_logit,
                "mem_gate_logit": mem_gate_logit,
                "router_logits": router_logits_map,
                "conf_logits": conf_logits_map,
            }
            proj_st = self.reinjection.project_states_sane(states_stack_orig, h_last_stack=h_last_stack_orig)
            self.last_diag["sane_clip_frac"] = float(self.reinjection.last_sane_clip_frac)
            self.last_diag["sane_tau_mean"] = float(self.reinjection.last_sane_tau_mean)
            out_st = [
                {"att": {"shift": current_states[l]["att"]["shift"], "att": proj_st[:, l]}, "ffn": current_states[l]["ffn"]}
                for l in range(self.n_layer)
            ]
            return out_st, [torch.zeros_like(s["att"]["att"]) for s in current_states]

        # 4-5. Сборка Response KV Bus без 8 фантомных слотов u_mod, если плагины не отвечали
        self.last_resp_slots = resp_slots_list
        if resp_slots_list:
            h_resp = sinkhorn_knopp(self.mhc_resp_logits, n_iters=15).to(dtype=dt)
            u_mod = torch.zeros((B, self.m_slots, self.d_bus), device=q_rwkv.device, dtype=dt)
            c_sum = sum(c for _, c, _ in mod_contribs) + 1e-4
            for y_m, c_p, h_post in mod_contribs:
                w_m = (c_p / c_sum).to(dtype=dt).view(B, 1, 1)
                u_mod = u_mod + w_m * torch.einsum("mk,bkd->bmd", h_post, y_m)
            u_mod = self.mod_ctx_norm(torch.einsum("ij,bjd->bid", h_resp, u_mod))
            kv_bus = torch.cat([u_mod] + resp_slots_list, dim=1)
            num_bank_slots = kv_bus.shape[1]
            if session_kv is not None:
                session_kv = session_kv.to(dtype=dt, device=kv_bus.device)
                bank_src = memory_bus.source_type_embed.weight[0].view(1, 1, -1).to(dtype=dt)
                kv_bus = torch.cat([kv_bus + bank_src, session_kv], dim=1)
        else:
            kv_bus = session_kv.to(dtype=dt, device=q_rwkv.device)
            num_bank_slots = 0

        import random
        has_cov = (session_kv is not None) and hasattr(memory_bus, "coverage")

        self.last_mac_context = None
        self.last_ptr_raw = None
        if (self.enable_mac_readout or self.enable_virtual_wkv) and (self.v4_decoder is not None):
            # 6 (v4.5): UKBMemoryDecoderV4 (16 упорядоченных слотов [B, 16, d_bus])
            attn_mask = None
            arch_ref = getattr(getattr(memory_bus, "semantic", None), "archive", None) if use_mem else None
            ret_bias = getattr(arch_ref, "last_retrieval_log_bias", None) if arch_ref is not None else None
            if arch_ref is not None:
                arch_ref.last_retrieval_log_bias = None
            if has_cov or (ret_bias is not None and session_kv is not None):
                n_h = self.v4_decoder.num_heads
                if has_cov:
                    bias = memory_bus.coverage.compute_bias(
                        session_kv.shape[1], device=kv_bus.device, dtype=dt, batch_size=B,
                        archive=arch_ref,
                        slot_spans=getattr(memory_bus, "last_slot_spans", None),
                    )
                else:
                    bias = torch.zeros((B, session_kv.shape[1]), device=kv_bus.device, dtype=dt)
                m_span = getattr(memory_bus, "last_slot_spans", {}).get("m_plus") if use_mem else None
                if m_span is not None and ret_bias is not None and ret_bias.shape[0] == B and (m_span[1] - m_span[0]) == ret_bias.shape[1]:
                    ret_full = F.pad(
                        ret_bias.to(device=kv_bus.device, dtype=dt),
                        (m_span[0], session_kv.shape[1] - m_span[1]),
                        value=0.0,
                    )
                    bias = bias + ret_full
                full_bias = F.pad(bias, (num_bank_slots, 0), value=0.0) if num_bank_slots > 0 else bias
                attn_mask = full_bias.unsqueeze(1).expand(B, self.k_virt, kv_bus.shape[1]).repeat_interleave(n_h, dim=0)

            if q_bus_cond is not None and q_bus_cond.shape[0] == B:
                q_cond = q_bus_cond
            else:
                q_cond = getattr(getattr(getattr(memory_bus, "semantic", None), "fifo", None), "last_content_slots", None)
                if q_cond is None or q_cond.shape[0] != B:
                    q_cond = q_for_mem

            z_virt, attn_w = self.v4_decoder(q_cond, kv_bus, attn_mask=attn_mask)
            if has_cov and attn_w is not None:
                sess_w = attn_w[:, :, num_bank_slots:].mean(dim=1).detach()
                if hasattr(memory_bus, "apply_attention_feedback"):
                    memory_bus.apply_attention_feedback(sess_w)

            # 7 (v4.5): Сборка MAC-контекста (16 семантических слотов UKB + точные потокенные слоты VCRO)
            apply_drop = self.training and (modality_dropout > 0.0) and (random.random() < modality_dropout)
            if self.enable_mac_readout and (not apply_drop):
                src0 = self.mac_src_embed.weight[0].view(1, 1, -1).to(dtype=z_virt.dtype)
                mac_z = z_virt + src0
                mac_mask = torch.ones((B, z_virt.shape[1]), device=z_virt.device, dtype=torch.bool)
                drop_vcro = self.training and (self.vcro_dropout_prob > 0.0) and (random.random() < self.vcro_dropout_prob)
                v_slots = None if drop_vcro else (getattr(memory_bus, "last_vcro_slots", None) if use_mem else None)
                v_mask = None if drop_vcro else (getattr(memory_bus, "last_vcro_mask", None) if use_mem else None)
                if v_slots is not None and v_slots.shape[0] == B:
                    src1 = self.mac_src_embed.weight[1].view(1, 1, -1).to(dtype=mac_z.dtype)
                    mac_z = torch.cat([mac_z, v_slots.to(dtype=mac_z.dtype) + src1], dim=1)
                    if v_mask is None:
                        v_mask = torch.ones((B, v_slots.shape[1]), device=z_virt.device, dtype=torch.bool)
                    mac_mask = torch.cat([mac_mask, v_mask.to(device=z_virt.device, dtype=torch.bool)], dim=1)
                    v_toks = getattr(memory_bus, "last_vcro_tok_ids", None)
                    v_cmask = getattr(memory_bus, "last_vcro_chunk_mask", None)
                    if v_toks is not None and v_toks.shape[0] == B:
                        self.last_ptr_raw = (v_slots, v_toks, v_cmask)
                self.last_mac_context = (mac_z, mac_mask)

            if apply_drop or (not self.enable_virtual_wkv) or (rwkv_blocks is None):
                updated_stack = self.reinjection.project_states_sane(states_stack_orig, h_last_stack=h_last_stack_orig)
                deltas_stack = torch.zeros_like(states_stack_orig)
            else:
                eff_gate = torch.ones_like(bus_gate_prob) if bypass_gates else mem_gate_prob
                updated_stack, deltas_stack = self.reinjection.forward_all_layers(
                    z_virt, states_stack_orig, rwkv_blocks=rwkv_blocks, bus_gate=eff_gate, h_last_stack=h_last_stack_orig
                )
        else:
            attn_mask = None
            if has_cov:
                n_h = self.bus_cross_attn.num_heads
                attn_mask = torch.zeros((B, q_rwkv.shape[1], kv_bus.shape[1]), device=kv_bus.device, dtype=dt)
                bias = memory_bus.coverage.compute_bias(
                    session_kv.shape[1], device=kv_bus.device, dtype=dt, batch_size=B,
                    archive=getattr(getattr(memory_bus, "semantic", None), "archive", None),
                    slot_spans=getattr(memory_bus, "last_slot_spans", None),
                )
                attn_mask[:, :, num_bank_slots:] = bias.unsqueeze(1)
                attn_mask = attn_mask.repeat_interleave(n_h, dim=0)

            q_n = self.ln_q(q_rwkv)
            kv_n = self.ln_kv(kv_bus)
            v_n = kv_n
            if plugin_eff_weights:
                u_mod_w = torch.stack([ew for _, _, ew in plugin_eff_weights], dim=0).amax(dim=0).to(dtype=dt).view(B, 1, 1)
                scale_chunks = [u_mod_w.expand(B, self.m_slots, 1)]
                for s_beg, s_end, ew in plugin_eff_weights:
                    scale_chunks.append(ew.to(dtype=dt).view(B, 1, 1).expand(B, s_end - s_beg, 1))
                rem_slots = kv_bus.shape[1] - cur_slot_offset
                if rem_slots > 0:
                    scale_chunks.append(torch.ones((B, rem_slots, 1), device=kv_n.device, dtype=dt))
                v_n = kv_n * torch.cat(scale_chunks, dim=1)
            if attn_mask is not None:
                attn_out, attn_w = self.bus_cross_attn(
                    q_n, kv_n, v_n, attn_mask=attn_mask, need_weights=True, average_attn_weights=True
                )
                if has_cov and attn_w is not None:
                    sess_w = attn_w[:, :, num_bank_slots:].mean(dim=1).detach()
                    if hasattr(memory_bus, "apply_attention_feedback"):
                        memory_bus.apply_attention_feedback(sess_w)
            else:
                attn_out, _ = self.bus_cross_attn(q_n, kv_n, v_n, need_weights=False)

            z = attn_out
            z = z + self.ffn(self.ln_ffn(z))
            if has_z_groups:
                z = z.view(B, self.n_layer, q_rwkv_raw.shape[2], self.d_bus)

            apply_drop = self.training and (modality_dropout > 0.0) and (random.random() < modality_dropout)
            if apply_drop:
                updated_stack = self.reinjection.project_states_sane(states_stack_orig, h_last_stack=h_last_stack_orig)
                deltas_stack = torch.zeros_like(states_stack_orig)
            else:
                if bypass_gates:
                    eff_gate = torch.ones_like(bus_gate_prob)
                elif resp_slots_list and (session_kv is not None):
                    eff_gate = torch.maximum(bus_gate_prob, mem_gate_prob)
                elif session_kv is not None:
                    eff_gate = mem_gate_prob
                elif self.training:
                    eff_gate = bus_gate_prob
                else:
                    eff_gate = bus_gate_prob * (bus_gate_prob >= bus_gate_threshold).float()
                updated_stack, deltas_stack = self.reinjection.forward_all_layers(
                    z, states_stack_orig, bus_gate=eff_gate, h_last_stack=h_last_stack_orig
                )

        self.last_diag = {
            "bus_gate": float(bus_gate_prob.mean().item()),
            "active_plugins": float(len(resp_slots_list)),
            "router_mean": float(sum(router_probs_log) / len(router_probs_log)) if router_probs_log else 0.0,
            "conf_mean": float(sum(conf_probs_log) / len(conf_probs_log)) if conf_probs_log else 0.0,
            "sane_clip_frac": float(self.reinjection.last_sane_clip_frac),
            "sane_tau_mean": float(self.reinjection.last_sane_tau_mean),
        }
        self.last_gate_tensors = {
            "bus_gate_logit": bus_gate_logit,
            "router_logits": router_logits_map,
            "conf_logits": conf_logits_map,
        }

        updated_states = [
            {
                "att": {"shift": current_states[l]["att"]["shift"], "att": updated_stack[:, l]},
                "ffn": current_states[l]["ffn"],
            }
            for l in range(self.n_layer)
        ]
        delta_list = [deltas_stack[:, l] for l in range(self.n_layer)]
        return updated_states, delta_list