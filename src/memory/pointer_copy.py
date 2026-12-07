# =============================================================================
# POINTER-GENERATOR COPY HEAD v2 (MEMORY v4.6, ~4.74M ПАРАМЕТРОВ)
#   - Нулевое словарное горлышко: копирует любой из 65 536 токенов напрямую в P_final
#   - Двухканальный скоринг по 8 головам:
#       1) Точная 1/2/3-граммная суффиксная индукция по ID токенов (с шага 0)
#       2) Семантическое внимание по контекстным слотам VCRO (onset + перефразирование)
#   - Обучаемый Null/Sink-слот + confidence-aware Copy Gate
#   - 100% параллельно по T=128 на обучении и 100% совместимо с CUDA Graph на T=1
# =============================================================================
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointerCopyHead(nn.Module):
    """
    Выходная голова копирования поверх найденных VCRO-чанков (до 512 токенов).
    Интегрируется сразу после rwkv.ln_out / rwkv.head и возвращает точные log-вероятности
    той же формы [B, T, vocab_size], полностью совместимые с CE, greedy и GRPO.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        d_bus: int = 768,
        d_ptr: int = 512,
        n_heads: int = 8,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_bus = int(d_bus)
        self.d_ptr = int(d_ptr)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_ptr // self.n_heads

        # Запросы шага t: семантика x_out + текущий входной токен emb(idx_t)
        self.q_x_norm = nn.RMSNorm(hidden_size)
        self.q_x_proj = nn.Linear(hidden_size, d_ptr, bias=False)
        self.q_emb_norm = nn.RMSNorm(hidden_size)
        self.q_emb_proj = nn.Linear(hidden_size, d_ptr, bias=False)

        # Ключи позиции j (кандидат w_j): контекст j + сдвинутый контекст j-1 + emb(w_{j-1})
        self.k_slot_norm = nn.LayerNorm(d_bus)
        self.k_slot_proj = nn.Linear(d_bus, d_ptr, bias=False)
        self.k_prev_slot_proj = nn.Linear(d_bus, d_ptr, bias=False)
        self.k_prev_emb_norm = nn.RMSNorm(hidden_size)
        self.k_prev_emb_proj = nn.Linear(hidden_size, d_ptr, bias=False)

        # Специализация голов: 0-1 индукционные, 2-3 гибридные, 4-7 семантические (onset)
        self.ind1_gain = nn.Parameter(torch.tensor([2.5, 2.0, 0.8, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32))
        self.ind2_gain = nn.Parameter(torch.tensor([2.5, 2.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32))
        self.ind3_gain = nn.Parameter(torch.tensor([2.0, 1.5, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32))

        # Поголовный динамический Null/Sink логит (отказывает в копировании при отсутствии совпадения)
        self.null_logit_net = nn.Sequential(
            nn.Linear(hidden_size, 128, bias=False),
            nn.SiLU(),
            nn.Linear(128, n_heads, bias=True),
        )
        nn.init.constant_(self.null_logit_net[-1].bias, 1.0)

        # Потокенное смешивание 8 голов указателя
        self.head_mix_proj = nn.Linear(hidden_size, n_heads, bias=True)
        nn.init.zeros_(self.head_mix_proj.weight)
        nn.init.zeros_(self.head_mix_proj.bias)

        # Confidence-aware Copy Gate: видит x_out + 5 диагностических скаляров внимания/индукции
        self.copy_gate_net = nn.Sequential(
            nn.Linear(hidden_size + 5, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.copy_gate_net[-1].weight)
        nn.init.constant_(self.copy_gate_net[-1].bias, -3.0)

        self.allow_ind1: bool = False
        self._recording_traces: bool = False
        self._traces: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []

    def start_traces(self) -> None:
        self._recording_traces = True
        self._traces = []

    def is_recording_traces(self) -> bool:
        return self._recording_traces

    def record_empty_trace(self) -> None:
        if self._recording_traces:
            self._traces.append(None)

    def stop_and_pop_traces(self) -> List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        traces = self._traces
        self._traces = []
        self._recording_traces = False
        return traces

    def precompute_context(
        self,
        vcro_slots: torch.Tensor,
        vcro_tok_ids: torch.Tensor,
        frozen_emb: nn.Embedding,
        chunk_valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Предвычисляет ключи и сдвинутые ID-буферы один раз на границе вопроса.
        Args:
            vcro_slots:       [B, K_c * C, d_bus] (с градиентом к VCROTokenProjector!)
            vcro_tok_ids:     [B, K_c, C] int64 на GPU
            chunk_valid_mask: [B, K_c] bool на GPU
        """
        B, K_c, C = vcro_tok_ids.shape
        S = K_c * C
        dev = vcro_slots.device
        dt = self.k_slot_proj.weight.dtype

        # Сдвигаем строго внутри каждого чанка (без перетекания между чанками; -1 = граница)
        neg1_1 = torch.full((B, K_c, 1), -1, dtype=torch.long, device=dev)
        neg1_2 = torch.full((B, K_c, 2), -1, dtype=torch.long, device=dev)
        neg1_3 = torch.full((B, K_c, 3), -1, dtype=torch.long, device=dev)

        prev1 = torch.cat([neg1_1, vcro_tok_ids[:, :, :-1]], dim=2)
        prev2 = torch.cat([neg1_2, vcro_tok_ids[:, :, :-2]], dim=2)
        prev3 = torch.cat([neg1_3, vcro_tok_ids[:, :, :-3]], dim=2)

        # Зануляем сдвиг, если предыдущий токен был паддингом (0)
        prev1 = prev1.masked_fill(prev1 == 0, -1)
        prev2 = prev2.masked_fill(prev2 == 0, -1)
        prev3 = prev3.masked_fill(prev3 == 0, -1)

        toks_flat = vcro_tok_ids.reshape(B, S)
        prev1_flat = prev1.reshape(B, S)
        prev2_flat = prev2.reshape(B, S)
        prev3_flat = prev3.reshape(B, S)

        if chunk_valid_mask is not None:
            cm = chunk_valid_mask.to(device=dev, dtype=torch.bool).unsqueeze(-1)
            mask_flat = (cm & (vcro_tok_ids > 0)).reshape(B, S)
        else:
            mask_flat = toks_flat > 0

        # Контекстные ключи: vcro_slots[j] + сдвинутый vcro_slots[j-1] + emb(w_{j-1})
        slots_4d = self.k_slot_norm(vcro_slots.to(dtype=dt)).view(B, K_c, C, self.d_bus)
        zero_sl = torch.zeros((B, K_c, 1, self.d_bus), dtype=dt, device=dev)
        prev_slots_4d = torch.cat([zero_sl, slots_4d[:, :, :-1, :]], dim=2)

        with torch.no_grad():
            p1_safe = prev1_flat.clamp(0, frozen_emb.num_embeddings - 1)
            p1_emb = frozen_emb(p1_safe)
            p1_valid = (prev1_flat > 0).unsqueeze(-1).to(dtype=p1_emb.dtype)
            p1_emb = p1_emb * p1_valid

        k_sem = (
            self.k_slot_proj(slots_4d.reshape(B, S, self.d_bus))
            + self.k_prev_slot_proj(prev_slots_4d.reshape(B, S, self.d_bus))
            + self.k_prev_emb_proj(self.k_prev_emb_norm(p1_emb.to(dtype=dt)))
        )
        k_sem = k_sem.view(B, S, self.n_heads, self.head_dim).transpose(1, 2).contiguous()  # [B, H, S, d_h]

        return {
            "k_sem": k_sem,
            "toks": toks_flat,
            "prev1": prev1_flat,
            "prev2": prev2_flat,
            "prev3": prev3_flat,
            "mask": mask_flat,
        }

    def forward(
        self,
        x_out: torch.Tensor,
        lm_logits: torch.Tensor,
        cur_toks: torch.Tensor,
        prev1_toks: torch.Tensor,
        prev2_toks: torch.Tensor,
        frozen_emb: nn.Embedding,
        ptr_ctx: Dict[str, torch.Tensor],
        active_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_out:        [B, T, 2048] (выход ln_out)
            lm_logits:    [B, T, V]    (выход rwkv.head)
            cur_toks:     [B, T] int64 (текущий входной токен idx_t)
            prev1_toks:   [B, T] int64 (токен t-1, -1 если нет)
            prev2_toks:   [B, T] int64 (токен t-2, -1 если нет)
            ptr_ctx:      словарь из precompute_context (или статические буферы CUDA Graph)
            active_scale: опциональный скаляр [1] (0.0/1.0) для CUDA Graph
        Returns:
            out_logits:   [B, T, V] — log(P_final)
        """
        B, T, _ = x_out.shape
        dev = x_out.device
        dt = self.q_x_proj.weight.dtype
        orig_logit_dtype = lm_logits.dtype

        k_sem = ptr_ctx["k_sem"][:B].to(device=dev, dtype=dt)      # [B, H, S, d_h]
        toks = ptr_ctx["toks"][:B].to(device=dev)                  # [B, S]
        w_p1 = ptr_ctx["prev1"][:B].to(device=dev)                 # [B, S]
        w_p2 = ptr_ctx["prev2"][:B].to(device=dev)                 # [B, S]
        w_p3 = ptr_ctx["prev3"][:B].to(device=dev)                 # [B, S]
        mask = ptr_ctx["mask"][:B].to(device=dev, dtype=torch.bool)  # [B, S]
        S = int(toks.shape[1])

        # 1. Семантические запросы [B, H, T, d_h]
        x_n = torch.nan_to_num(self.q_x_norm(x_out.to(dtype=dt)), nan=0.0, posinf=20.0, neginf=-20.0)
        with torch.no_grad():
            cur_emb = frozen_emb(cur_toks.clamp(0, frozen_emb.num_embeddings - 1))
        q_sem = self.q_x_proj(x_n) + self.q_emb_proj(self.q_emb_norm(cur_emb.to(dtype=dt)))
        q_sem = q_sem.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, d_h]

        sem_scores = (torch.matmul(q_sem.float(), k_sem.float().transpose(-1, -2)) / math.sqrt(float(self.head_dim))).clamp(-50.0, 50.0)

        # 2. Точная 1/2/3-граммная суффиксная индукция по ID токенов (работает с шага 0!)
        c0 = cur_toks.unsqueeze(-1)     # [B, T, 1]
        c1 = prev1_toks.unsqueeze(-1)
        c2 = prev2_toks.unsqueeze(-1)

        m1_b = (c0 > 0) & (c0 == w_p1.unsqueeze(1)) & mask.unsqueeze(1)
        m2_b = m1_b & (c1 > 0) & (c1 == w_p2.unsqueeze(1))
        m3_b = m2_b & (c2 > 0) & (c2 == w_p3.unsqueeze(1))

        m1 = m1_b.float()  # [B, T, S]
        m2 = m2_b.float()
        m3 = m3_b.float()

        g1 = F.softplus(self.ind1_gain.float()).view(1, self.n_heads, 1, 1)
        g2 = F.softplus(self.ind2_gain.float()).view(1, self.n_heads, 1, 1)
        g3 = F.softplus(self.ind3_gain.float()).view(1, self.n_heads, 1, 1)

        scores = sem_scores + g2 * m2.unsqueeze(1) + g3 * m3.unsqueeze(1)
        if getattr(self, "allow_ind1", False):
            scores = scores + g1 * m1.unsqueeze(1)
        scores = scores.masked_fill(~mask.view(B, 1, 1, S), -1e4)

        # 3. Динамический Null/Sink слот внутри softmax (безопасный no-op на обычных токенах)
        null_logits = self.null_logit_net(x_n).float().transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
        full_scores = torch.cat([null_logits, scores], dim=-1)                        # [B, H, T, 1 + S]
        full_probs = F.softmax(full_scores, dim=-1)                                   # [B, H, T, 1 + S]

        # Смешивание 8 голов по текущему состоянию x_out
        head_w = F.softmax(self.head_mix_proj(x_n).float(), dim=-1)                   # [B, T, H]
        mixed_probs = torch.einsum("bth,bhts->bts", head_w, full_probs)               # [B, T, 1 + S]

        alpha_null = mixed_probs[:, :, 0]                                             # [B, T]
        alpha_copy = mixed_probs[:, :, 1:]                                            # [B, T, S]

        # 4. Confidence-aware Copy Gate
        max_a = alpha_copy.detach().amax(dim=-1, keepdim=True)
        ent_a = -(alpha_copy.detach() * torch.log(alpha_copy.detach().clamp_min(1e-7))).sum(dim=-1, keepdim=True) / math.log(float(S + 1))
        has_m1 = m1.amax(dim=-1, keepdim=True)
        has_m2 = m2.amax(dim=-1, keepdim=True)
        has_m3 = m3.amax(dim=-1, keepdim=True)

        m1_feat = has_m1 if getattr(self, "allow_ind1", False) else torch.zeros_like(has_m1)
        gate_in = torch.cat([x_n.float(), max_a, ent_a, m1_feat, has_m2, has_m3], dim=-1).to(dtype=dt)
        gate_scale = torch.sigmoid(self.copy_gate_net(gate_in).float()).squeeze(-1) * 0.98
        if active_scale is not None:
            gate_scale = gate_scale * active_scale.float()

        copy_probs = (alpha_copy * gate_scale.unsqueeze(-1)).clamp(0.0, 0.98)
        p_copy = ((1.0 - alpha_null) * gate_scale).clamp(0.0, 0.98)

        if self._recording_traces:
            self._traces.append((copy_probs, toks.detach(), p_copy))

        # 5. Быстрая разреженная log-space смесь для инференса (T<=8, no_grad): 0 full-vocab FP32 буферов
        if T <= 8 and (not self.training) and (not torch.is_grad_enabled()) and (not self._recording_traces):
            out_z = torch.nan_to_num(lm_logits, nan=-20.0, posinf=20.0, neginf=-20.0).clone()
            log_z = torch.logsumexp(out_z.float(), dim=-1, keepdim=True)
            idx_safe = toks.clamp(0, out_z.size(-1) - 1)
            idx_exp = idx_safe.unsqueeze(1).expand(B, T, S)
            eq_mat = (idx_safe.unsqueeze(2) == idx_safe.unsqueeze(1)).to(dtype=copy_probs.dtype)
            c_sum = torch.bmm(copy_probs, eq_mat)
            z_sel = out_z.gather(-1, idx_exp).float()
            one_m_p = (1.0 - p_copy.unsqueeze(-1)).clamp_min(1e-6)
            delta_log = torch.where(
                c_sum > 1e-12,
                F.softplus(torch.log(c_sum.clamp_min(1e-12)) - torch.log(one_m_p) + log_z - z_sel),
                torch.zeros_like(z_sel),
            )
            out_z.scatter_(-1, idx_exp, (z_sel + delta_log).to(dtype=out_z.dtype))
            return out_z.to(dtype=orig_logit_dtype)

        # 5. Точная симплекс-смесь с распределением словаря RWKV-7 (обучение / T > 1)
        lm_f32 = torch.nan_to_num(lm_logits.float(), nan=-20.0, posinf=20.0, neginf=-20.0)
        p_lm = F.softmax(lm_f32, dim=-1)
        p_mix = p_lm * (1.0 - p_copy.unsqueeze(-1))
        idx_exp = toks.clamp(0, p_lm.size(-1) - 1).unsqueeze(1).expand(B, T, S)
        p_mix = p_mix.scatter_add(-1, idx_exp, copy_probs)

        return torch.log(p_mix.clamp_min(1e-12)).to(dtype=orig_logit_dtype)

    def compute_aux_loss(
        self,
        traces: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
        target_chunks: List[torch.Tensor],
        val_mask_chunks: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[float], Optional[float], Optional[float]]:
        """
        Маргинализованная супервизия указателя строго на токенах val_mask_chunks (GUID/IP/формулы),
        присутствующих в найденных VCRO-чанках.
        Returns: (loss_aux, copy_rate_val, copy_rate_other, hit_mass_val)
        """
        dev = target_chunks[0].device
        zero = torch.zeros((), device=dev, dtype=torch.float32)
        if not traces:
            return zero, None, None, None

        loss_terms: List[torch.Tensor] = []
        val_pc_sum, val_pc_cnt = 0.0, 0.0
        oth_pc_sum, oth_pc_cnt = 0.0, 0.0
        mass_sum, mass_cnt = 0.0, 0.0

        n_c = min(len(traces), len(target_chunks))
        for i in range(n_c):
            tr = traces[i]
            if tr is None:
                continue
            copy_probs, ptr_toks, p_copy = tr
            tc = target_chunks[i]
            m_ans = tc != -100
            if not m_ans.any():
                continue

            vm = (val_mask_chunks[i] & m_ans) if (val_mask_chunks is not None and i < len(val_mask_chunks)) else m_ans
            m_oth = m_ans & (~vm)

            with torch.no_grad():
                if vm.any():
                    val_pc_sum += float(p_copy.detach()[vm].sum().item())
                    val_pc_cnt += float(vm.sum().item())
                if m_oth.any():
                    oth_pc_sum += float(p_copy.detach()[m_oth].sum().item())
                    oth_pc_cnt += float(m_oth.sum().item())

            if vm.any():
                match = (ptr_toks.unsqueeze(1) == tc.unsqueeze(-1))  # [B, T, S]
                can_copy = match.any(dim=-1) & vm
                if can_copy.any():
                    mass = (copy_probs * match.float()).sum(dim=-1)[can_copy]
                    loss_terms.append(-torch.log(mass.clamp_min(1e-5)).mean())
                    with torch.no_grad():
                        mass_sum += float(mass.detach().sum().item())
                        mass_cnt += float(mass.numel())

        loss_aux = torch.stack(loss_terms).mean() if loss_terms else zero
        cr_val = (val_pc_sum / val_pc_cnt) if val_pc_cnt > 0.0 else None
        cr_oth = (oth_pc_sum / oth_pc_cnt) if oth_pc_cnt > 0.0 else None
        hm_val = (mass_sum / mass_cnt) if mass_cnt > 0.0 else None
        return loss_aux, cr_val, cr_oth, hm_val