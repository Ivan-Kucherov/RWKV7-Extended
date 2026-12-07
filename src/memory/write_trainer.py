# =============================================================================
# МОДУЛЬ ОБУЧЕНИЯ ЗАПИСИ В ПАМЯТЬ v4.5:
#   - Write-Reconstruction на 127 дистракторах (из mem_snap) при top_k=4 + явный InfoNCE
#   - Отключение ROSA/Engram в 70% шагов реконструкции (защита от шортката)
#   - Чистые маски вопроса q_valid_masks / query_toks_cpu (без _NEUTRAL_PREAMBLE)
#   - Сквозное обучение TokenAwareCompressor + M+ + VCRO + UKB + MACResidualReadout + DS-MSH
# =============================================================================
import math
import random
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class WriteSalienceFilter(nn.Module):
    """Recall-First фильтр записи чанков (Fail-Open, нулевое затухание по времени)."""

    def __init__(
        self,
        hidden_size: int = 2048,
        d_hidden: int = 256,
        keep_routine_copies: int = 2,
        skip_threshold: float = 0.25,
        init_bias: float = 2.2,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.keep_routine_copies = int(keep_routine_copies)
        self.skip_threshold = float(skip_threshold)

        self.h_norm = nn.LayerNorm(hidden_size)
        self.h_proj = nn.Linear(hidden_size, d_hidden)
        self.feat_net = nn.Sequential(
            nn.Linear(d_hidden + 5, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.feat_net[-1].weight)
        nn.init.constant_(self.feat_net[-1].bias, float(init_bias))

    def forward(self, h_mean: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        h_f = self.h_proj(self.h_norm(h_mean.float()))
        x = torch.cat([h_f, scalars.float()], dim=-1)
        return self.feat_net(x).squeeze(-1)

    @torch.no_grad()
    def should_write(
        self,
        h_mean: torch.Tensor,
        surprise_nll: float,
        novelty: float,
        max_sim: float,
        dup_count: int,
        symbol_density: float,
    ) -> Tuple[bool, float]:
        dev = self.h_proj.weight.device
        sc = torch.tensor(
            [[(surprise_nll - 2.0) / 2.0, novelty, max_sim, math.log1p(max(0, dup_count)), symbol_density]],
            device=dev,
            dtype=torch.float32,
        )
        logit = self.forward(h_mean.to(device=dev, dtype=torch.float32).reshape(1, -1), sc)
        prob = float(torch.sigmoid(logit).item())
        if dup_count < self.keep_routine_copies or novelty >= 0.20 or surprise_nll >= 2.2:
            return True, prob
        return (prob >= self.skip_threshold), prob

    @staticmethod
    def compute_asymmetric_loss(
        logits: torch.Tensor,
        targets: torch.Tensor,
        fn_weight: float = 6.0,
        fp_weight: float = 1.0,
        pos_focal_gamma: float = 1.5,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        probs = torch.sigmoid(logits.float())
        bce = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")

        is_pos = targets > 0.5
        is_neg = ~is_pos
        weights = torch.where(
            is_pos,
            float(fn_weight) * (1.0 - probs.detach()).clamp(0.05, 1.0).pow(pos_focal_gamma),
            torch.full_like(probs, float(fp_weight)),
        )
        loss = (bce * weights).sum() / weights.sum().clamp_min(1.0)

        with torch.no_grad():
            rare_recall = float((probs[is_pos] >= 0.25).float().mean().item() * 100.0) if is_pos.any() else 100.0
            routine_skip = float((probs[is_neg] < 0.25).float().mean().item() * 100.0) if is_neg.any() else 0.0
            p_pos_mean = float(probs[is_pos].mean().item()) if is_pos.any() else 1.0
            p_neg_mean = float(probs[is_neg].mean().item()) if is_neg.any() else 0.0

        return loss, {
            "rare_recall_pct": rare_recall,
            "routine_skip_pct": routine_skip,
            "p_rare_mean": p_pos_mean,
            "p_routine_mean": p_neg_mean,
        }


class WriteTrainingEngine:
    """Статические утилиты обучения записи для Фазы 2.5 (Memory v4.5)."""

    @staticmethod
    def build_symbol_token_mask(tokenizer: Any, vocab_size: int = 65536) -> torch.Tensor:
        mask = torch.zeros(vocab_size, dtype=torch.bool)
        markers = set("0123456789=+-*/^:{}[]()_")
        limit = min(vocab_size, int(getattr(tokenizer, "vocab_size", vocab_size)))
        for tid in range(limit):
            try:
                s = tokenizer.decode([tid], skip_special_tokens=False)
            except Exception:
                continue
            if any(ch in markers for ch in s):
                mask[tid] = True
        return mask

    @staticmethod
    def finalize_prefill_write_features(
        h_means_cpu: List[torch.Tensor],
        nlls: List[float],
        sym_densities: List[float],
        dup_sim_thresh: float = 0.88,
    ) -> Dict[str, Any]:
        n = len(h_means_cpu)
        if n == 0:
            return {"h_means": torch.empty(0, 2048), "scalars": torch.empty(0, 5), "dup_counts": []}

        h_mat = torch.cat([h.float().reshape(1, -1) for h in h_means_cpu], dim=0)
        h_norm = F.normalize(h_mat, dim=-1, eps=1e-6)
        sim_mat = h_norm @ h_norm.T

        scalars = torch.zeros((n, 5), dtype=torch.float32)
        dup_counts: List[int] = []
        for c in range(n):
            if c == 0:
                max_s, dc = 0.0, 0
            else:
                prev_sims = sim_mat[c, :c]
                max_s = float(prev_sims.max().item())
                dc = int((prev_sims >= dup_sim_thresh).sum().item())
            nov = max(0.0, 1.0 - max_s)
            nll_c = float(nlls[c]) if c < len(nlls) else 2.0
            sd_c = float(sym_densities[c]) if c < len(sym_densities) else 0.0
            scalars[c, 0] = (nll_c - 2.0) / 2.0
            scalars[c, 1] = nov
            scalars[c, 2] = max_s
            scalars[c, 3] = math.log1p(dc)
            scalars[c, 4] = sd_c
            dup_counts.append(dc)

        return {"h_means": h_mat, "scalars": scalars, "dup_counts": dup_counts, "nlls": nlls}

    @staticmethod
    def compute_salience_step(
        write_gate: WriteSalienceFilter,
        write_feats: Dict[str, Any],
        target_chunk_indices: Set[int],
        fn_weight: float = 6.0,
        keep_routine_copies: int = 2,
        rng: Optional[random.Random] = None,
        device: str = "cuda",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        h_mat: torch.Tensor = write_feats.get("h_means")
        sc_mat: torch.Tensor = write_feats.get("scalars")
        dup_counts: List[int] = write_feats.get("dup_counts", [])
        n = int(h_mat.shape[0]) if isinstance(h_mat, torch.Tensor) else 0
        zero = torch.zeros((), device=device, dtype=torch.float32)
        if n < 4 or not target_chunk_indices:
            return zero, {"rare_recall_pct": 100.0, "routine_skip_pct": 0.0}

        if rng is None:
            rng = random.Random()

        pos_h, pos_sc, neg_h, neg_sc = [], [], [], []
        non_target_idxs = [c for c in range(n) if c not in target_chunk_indices]

        for c in sorted(target_chunk_indices):
            if 0 <= c < n:
                pos_h.append(h_mat[c : c + 1])
                pos_sc.append(sc_mat[c : c + 1])

        for c in non_target_idxs:
            if dup_counts[c] >= keep_routine_copies:
                neg_h.append(h_mat[c : c + 1])
                neg_sc.append(sc_mat[c : c + 1])

        if non_target_idxs and len(neg_h) < max(4, len(pos_h) // 2):
            src_idxs = rng.sample(non_target_idxs, min(4, len(non_target_idxs)))
            for s_idx in src_idxs:
                base_h = h_mat[s_idx : s_idx + 1]
                base_nll = float(sc_mat[s_idx, 0].item())
                base_sd = float(sc_mat[s_idx, 4].item())
                if keep_routine_copies >= 2:
                    j_h = base_h + torch.randn_like(base_h) * (0.03 * base_h.std().clamp_min(1e-3))
                    cos_v = float(F.cosine_similarity(base_h, j_h).item())
                    pos_h.append(j_h)
                    pos_sc.append(torch.tensor(
                        [[base_nll * 0.9, max(0.0, 1.0 - cos_v), cos_v, math.log1p(1), base_sd]],
                        dtype=torch.float32,
                    ))
                for _ in range(3):
                    dup_k = rng.randint(keep_routine_copies, 25)
                    j_h = base_h + torch.randn_like(base_h) * (0.04 * base_h.std().clamp_min(1e-3))
                    cos_v = min(0.99, max(0.89, float(F.cosine_similarity(base_h, j_h).item())))
                    low_nll_norm = min(base_nll, rng.uniform(-0.8, 0.0))
                    neg_h.append(j_h)
                    neg_sc.append(torch.tensor(
                        [[low_nll_norm, 1.0 - cos_v, cos_v, math.log1p(dup_k), base_sd * 0.8]],
                        dtype=torch.float32,
                    ))

        if not pos_h or not neg_h:
            return zero, {"rare_recall_pct": 100.0, "routine_skip_pct": 0.0}

        batch_h = torch.cat(pos_h + neg_h, dim=0).to(device=device, dtype=torch.float32)
        batch_sc = torch.cat(pos_sc + neg_sc, dim=0).to(device=device, dtype=torch.float32)
        targets = torch.cat([
            torch.ones(len(pos_h), dtype=torch.float32),
            torch.zeros(len(neg_h), dtype=torch.float32),
        ], dim=0).to(device=device)

        logits = write_gate(batch_h, batch_sc)
        return WriteSalienceFilter.compute_asymmetric_loss(logits, targets, fn_weight=fn_weight)

    @staticmethod
    def _weighted_answer_ce(
        logits_list: List[torch.Tensor],
        target_chunks: List[torch.Tensor],
        val_mask_chunks: Optional[List[torch.Tensor]] = None,
        val_boost: float = 4.0,
    ) -> Tuple[torch.Tensor, float, float]:
        dev = target_chunks[0].device
        loss_num = torch.zeros((), device=dev, dtype=torch.float32)
        loss_den = torch.zeros((), device=dev, dtype=torch.float32)
        corr_t, tot_t = 0.0, 0.0
        val_loss_sum, val_cnt = 0.0, 0.0

        for i, (lc, tc) in enumerate(zip(logits_list, target_chunks)):
            tl = F.cross_entropy(
                lc.float().reshape(-1, lc.size(-1)),
                tc.reshape(-1),
                reduction="none",
                ignore_index=-100,
            ).view_as(tc)
            m = tc != -100
            if not m.any():
                continue
            w = m.float()
            if val_mask_chunks is not None:
                vm = m & val_mask_chunks[i]
                if vm.any():
                    w = w + vm.float() * float(max(0.0, val_boost - 1.0))
                    with torch.no_grad():
                        val_loss_sum += float((tl.detach() * vm.float()).sum().item())
                        val_cnt += float(vm.sum().item())
            loss_num = loss_num + (tl * w).sum()
            loss_den = loss_den + w.sum()
            with torch.no_grad():
                corr_t += float((lc.argmax(dim=-1)[m] == tc[m]).sum().item())
                tot_t += float(m.sum().item())

        ce = loss_num / loss_den.clamp_min(1.0)
        top1 = (100.0 * corr_t / tot_t) if tot_t > 0.0 else 0.0
        val_ce = (val_loss_sum / val_cnt) if val_cnt > 0.0 else float(ce.detach().item())
        return ce, top1, val_ce

    @staticmethod
    def compute_write_reconstruction_loss(
        hybrid: Any,
        q_builder: Any,
        ep: Dict[str, Any],
        chunk_size: int = 128,
        batch_size: int = 2,
        n_mplus_distractors: int = 127,
        prefill_mem_snap: Optional[Dict[str, Any]] = None,
        disable_rosa_prob: float = 0.70,
        recon_infonce_w: float = 0.50,
        rng: Optional[random.Random] = None,
        device: str = "cuda",
    ) -> Tuple[Optional[torch.Tensor], float, float, float]:
        """
        Сквозная реконструкция v4.5 через M+ (top_k=4) + VCRO + MACResidualReadout:
          1) До 127 реальных дистракторов мгновенно загружаются из prefill_mem_snap["archive_slot0"]
             (без утечки целевого чанка!) и в VCRORingBuffer (сырые токены).
          2) 1 целевой чанк факта кодируется С ГРАДИЕНТОМ и кладётся в M+ (keep_live_grad=True) и VCRO.
          3) В 70% шагов отключается ROSA/Engram, чтобы M+ + VCRO + MAC не шунтировались автоматом.
          4) S_l ПОЛНОСТЬЮ ОБНУЛЯЕТСЯ -> вопрос (с чистой маской q_valid_masks) ->
             явный InfoNCE по всем (1 + n_dist) ключам + CE ответа через MACResidualReadout.
        """
        if rng is None:
            rng = random.Random()
        prefill_tokens = ep["prefill_tokens"]
        n_chunks = len(prefill_tokens) // chunk_size
        mem_qs = [
            q for q in ep["queries"]
            if q.get("family") != "clean_math_anchor" and 0 <= int(q.get("target_chunk_idx", -1)) < n_chunks
        ]
        if not mem_qs:
            return None, 0.0, 0.0, 0.0, 0.0

        picked = rng.sample(mem_qs, min(batch_size, len(mem_qs)))
        B_w = len(picked)
        target_set = {int(q["target_chunk_idx"]) for q in picked}
        target_tags_exclude = {tc + 1 for tc in target_set}
        dist_pool = [c for c in range(n_chunks) if c not in target_set]

        fact_rows = [
            prefill_tokens[int(q["target_chunk_idx"]) * chunk_size : (int(q["target_chunk_idx"]) + 1) * chunk_size]
            for q in picked
        ]
        fact_cpu = torch.tensor(fact_rows, dtype=torch.int64)
        fact_gpu = fact_cpu.to(device=device, dtype=torch.long)

        mb = q_builder.build_minibatch(picked, device=device)

        hybrid.memory_bus.reset_session()
        hybrid.rwkv.clear_mac_context()
        hybrid.rwkv._collect_chunk_means = True
        hybrid.rwkv._capture_token_hiddens = True

        arch = hybrid.memory_bus.semantic.archive
        fifo = hybrid.memory_bus.semantic.fifo
        vcro = getattr(hybrid.memory_bus, "vcro", None)
        p_dtype = hybrid.memory_probes.p_base.dtype
        arch._ensure_batch(B_w)

        # Фаза 1: Заполняем M+ и VCRO реальными дистракторами (до 127 шт. за ~1 мс из mem_snap!)
        neg_keys_cpu: Optional[torch.Tensor] = None
        neg_chunks_cpu: Optional[torch.Tensor] = None
        snap_arch = (prefill_mem_snap or {}).get("archive_slot0")
        n_loaded_dist = 0

        if isinstance(snap_arch, dict) and int(snap_arch.get("n_items", 0)) > 0:
            n_sn = int(snap_arch["n_items"])
            al_sn = snap_arch["alive"][:n_sn].bool()
            tg_sn = snap_arch["tags"][:n_sn]
            cand_i = [
                i for i in range(n_sn)
                if bool(al_sn[i].item()) and int(tg_sn[i].item()) not in target_tags_exclude
            ]
            if cand_i:
                pick_i = rng.sample(cand_i, min(int(n_mplus_distractors), len(cand_i)))
                idx_t = torch.tensor(pick_i, dtype=torch.long)
                n_loaded_dist = len(pick_i)
                neg_keys_cpu = snap_arch["keys"][idx_t].float().clone()  # [N_neg, 16, 256]

                ch_sel = snap_arch["chunks"][idx_t]
                neg_chunks_cpu = ch_sel[:, : arch.n_content_slots, :].clone()
                tg_sel = snap_arch["tags"][idx_t]
                im_sel = snap_arch["imp"][idx_t]
                ae_sel = snap_arch["attn_ema"][idx_t]
                wr_sel = snap_arch.get("write_redundancy")
                wr_sel = wr_sel[idx_t] if wr_sel is not None else torch.zeros(n_loaded_dist, dtype=torch.float32)

                for b_slot in range(B_w):
                    a_b = arch._archives[b_slot]
                    a_b.ensure_capacity(n_loaded_dist + 4)
                    a_b.chunks_contig[:n_loaded_dist].copy_(ch_sel)
                    a_b.keys_contig[:n_loaded_dist].copy_(neg_keys_cpu)
                    a_b.alive_mask[:n_loaded_dist] = True
                    a_b.tags_contig[:n_loaded_dist].copy_(tg_sel)
                    a_b.imp_contig[:n_loaded_dist].copy_(im_sel)
                    a_b.attn_ema_contig[:n_loaded_dist].copy_(ae_sel)
                    a_b.write_redundancy_contig[:n_loaded_dist].copy_(wr_sel)
                    a_b.n_items = n_loaded_dist
                    a_b.rebuild_macro_index()

                # Загружаем те же дистракторные сырые токены в VCRO Ring Buffer
                if vcro is not None:
                    vcro._ensure_batch(B_w)
                    for d_idx, raw_tag in enumerate(tg_sel.tolist()):
                        c_pos = max(0, min(n_chunks - 1, int(raw_tag) - 1))
                        if c_pos in target_set:
                            continue
                        d_row = prefill_tokens[c_pos * chunk_size : (c_pos + 1) * chunk_size]
                        for b_slot in range(B_w):
                            vcro._slots[b_slot].append_chunk(d_row, chunk_tag=int(raw_tag))
        elif dist_pool:
            # Fallback без mem_snap: кодируем до 31 дистрактора под no_grad
            n_dist = min(31, int(n_mplus_distractors), len(dist_pool))
            dist_picks = rng.sample(dist_pool, n_dist)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for d_i, dc in enumerate(dist_picks):
                    d_cpu = torch.tensor(
                        [prefill_tokens[dc * chunk_size : (dc + 1) * chunk_size]], dtype=torch.int64
                    )
                    st_d = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
                    for st in st_d:
                        st["att"]["att"] = st["att"]["att"].float()
                    hybrid.rwkv._last_token_hiddens = None
                    _, st_d, _, _, hid_d = hybrid.rwkv(
                        idx=d_cpu.to(device=device, dtype=torch.long),
                        states=st_d,
                        return_layer_hiddens=True,
                        symbolic_contour=None,
                        compute_logits=False,
                        tok_cpu=d_cpu,
                    )
                    tok_h_d = getattr(hybrid.rwkv, "_last_token_hiddens", None)
                    hybrid.rwkv._last_token_hiddens = None
                    st_stack_d = torch.stack([s["att"]["att"] for s in st_d], dim=1).to(dtype=p_dtype)
                    h_stack_d = torch.stack(hid_d, dim=1).to(dtype=p_dtype)
                    r_d = hybrid.memory_probes.forward_all_layers(st_stack_d, h_stack_d)
                    enc_d, _ = fifo.encode_slice(r_d, token_hiddens=tok_h_d)
                    for b_slot in range(B_w):
                        arch.archive_chunk(enc_d[0], chunk_tag=d_i + 1, trace_score=1.0, slot_idx=b_slot, keep_live_grad=False)
                        if vcro is not None:
                            vcro._slots[b_slot].append_chunk(d_cpu[0].tolist(), chunk_tag=d_i + 1)
            n_loaded_dist = n_dist
            if n_loaded_dist > 0:
                neg_keys_cpu = arch._archives[0].keys_contig[:n_loaded_dist].float().clone()
                neg_chunks_cpu = arch._archives[0].chunks_contig[:n_loaded_dist, : arch.n_content_slots, :].clone()

        # В 70% шагов отключаем ROSA/Engram, чтобы M+ + VCRO + MAC учились без суффиксного шортката
        use_sym_here = (rng.random() >= float(disable_rosa_prob))
        sym_mod = hybrid.memory_bus.symbolic
        prev_rosa, prev_eng = sym_mod.enable_rosa, sym_mod.enable_engram
        sym_mod.enable_rosa = bool(prev_rosa and use_sym_here)
        sym_mod.enable_engram = bool(prev_eng and use_sym_here)
        sym_hook = hybrid.memory_bus.apply_symbolic_step if use_sym_here else None

        # Хук на QuestionQueryHead для явного InfoNCE по (1 + n_loaded_dist) ключам
        captured_q_recon: List[torch.Tensor] = []
        qh_mod = getattr(getattr(hybrid, "ukb", None), "question_query_head", None)
        q_handle = None
        if qh_mod is not None:
            def _rec_q_hook(_m, _a, out):
                qt = out[0] if isinstance(out, tuple) else out
                if isinstance(qt, torch.Tensor):
                    captured_q_recon.append(qt)
            q_handle = qh_mod.register_forward_hook(_rec_q_hook)

        try:
            # Фаза 2: Запись целевого факта С ГРАДИЕНТОМ в M+ (keep_live_grad=True) и VCRO
            st_w = hybrid.rwkv.get_initial_states(B_w, device, dtype=torch.bfloat16)
            for st in st_w:
                st["att"]["att"] = st["att"]["att"].float()

            target_tag = max(n_chunks + 10, n_loaded_dist + 10)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hybrid.rwkv._last_chunk_means = None
                hybrid.rwkv._last_token_hiddens = None
                _, st_w, _, _, hid_w = hybrid.rwkv(
                    idx=fact_gpu,
                    states=st_w,
                    return_layer_hiddens=True,
                    symbolic_contour=sym_hook,
                    compute_logits=False,
                    tok_cpu=fact_cpu,
                )
                tok_h_w = getattr(hybrid.rwkv, "_last_token_hiddens", None)
                hybrid.rwkv._last_token_hiddens = None
                st_stack_w = torch.stack([s["att"]["att"] for s in st_w], dim=1).to(dtype=p_dtype)
                h_stack_w = torch.stack(hid_w, dim=1).to(dtype=p_dtype)
                r_w = hybrid.memory_probes.forward_all_layers(st_stack_w, h_stack_w)
                enc_w, content_w = fifo.encode_slice(r_w, token_hiddens=tok_h_w)  # С ГРАДИЕНТОМ!

                for b_slot in range(B_w):
                    arch.archive_chunk(
                        enc_w[b_slot],
                        chunk_tag=target_tag,
                        trace_score=2.0,
                        slot_idx=b_slot,
                        keep_live_grad=True,
                    )
                    if vcro is not None:
                        vcro._slots[b_slot].append_chunk(fact_cpu[b_slot].tolist(), chunk_tag=target_tag)

                hybrid.memory_bus.chunk_counter = target_tag + 4
                hybrid.rwkv._last_chunk_means = None

                # Фаза 3: ПОЛНОЕ ОБНУЛЕНИЕ S_l -> факт идёт строго через M+ + VCRO -> UKB -> MACResidualReadout
                zero_st = hybrid.rwkv.get_initial_states(B_w, device, dtype=torch.bfloat16)
                for st in zero_st:
                    st["att"]["att"] = st["att"]["att"].float()
                hybrid.rwkv.clear_mac_context()
                ph_mod = getattr(hybrid.rwkv, "pointer_head", None)
                if ph_mod is not None:
                    ph_mod.start_traces()

                logits_list, _, _, _ = hybrid.forward_tbptt(
                    token_chunks=mb["token_chunks"],
                    initial_states=zero_st,
                    modality_dropout=0.0,
                    disable_knowledge_bank=True,
                    shuffle_bank=False,
                    reset_memory_bus=False,
                    disable_memory_bus=False,
                    q_valid_masks=mb.get("q_valid_masks"),
                    query_toks_cpu=mb.get("query_toks_cpu"),
                    force_read_boundary=mb["n_body_chunks"] - 1,
                    skip_vcro_append_from=mb["n_body_chunks"] - 1,
                )

            ce_loss, top1, val_ce = WriteTrainingEngine._weighted_answer_ce(
                logits_list, mb["target_chunks"], mb.get("val_mask_chunks"), val_boost=4.0
            )
            ptr_aux_loss = torch.zeros((), device=device, dtype=torch.float32)
            if ph_mod is not None:
                ptr_traces = ph_mod.stop_and_pop_traces()
                ptr_aux_loss, _, _, _ = ph_mod.compute_aux_loss(
                    ptr_traces, mb["target_chunks"], mb.get("val_mask_chunks")
                )

            # Явный Hard-Negative InfoNCE по (1 позитивный с градиентом + до 127 негативных ключей)
            recon_nce_val = 0.0
            loss_rec = ce_loss + 0.50 * ptr_aux_loss
            if (
                recon_infonce_w > 0.0
                and neg_keys_cpu is not None
                and neg_keys_cpu.shape[0] >= 4
                and len(captured_q_recon) > 0
            ):
                b_idx = min(mb["n_body_chunks"] - 1, len(captured_q_recon) - 1)
                q_c = F.normalize(captured_q_recon[b_idx].float(), dim=-1, eps=1e-6)  # [B_w, 8, 256]
                k_enc_dt = arch.key_encoder.out_proj.weight.dtype
                k_pos = F.normalize(arch.key_encoder(content_w.to(dtype=k_enc_dt)).float(), dim=-1, eps=1e-6)
                if neg_chunks_cpu is not None:
                    with torch.no_grad():
                        k_neg = F.normalize(
                            arch.key_encoder(neg_chunks_cpu.to(device=device, dtype=k_enc_dt)).float(), dim=-1, eps=1e-6
                        )
                else:
                    k_neg = neg_keys_cpu.to(device=device, dtype=torch.float32)
                scale = arch.logit_scale.float().exp().clamp(2.0, 40.0)

                nce_terms = []
                for b_slot in range(B_w):
                    k_all = torch.cat([k_pos[b_slot : b_slot + 1], k_neg], dim=0)
                    sim_m = torch.einsum("qd,nkd->nqk", q_c[b_slot], k_all).max(dim=-1).values.mean(dim=-1) * scale
                    nce_terms.append(F.cross_entropy(sim_m.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device)))
                loss_r_nce = torch.stack(nce_terms).mean()
                recon_nce_val = float(loss_r_nce.detach().item())
                loss_rec = loss_rec + float(recon_infonce_w) * loss_r_nce

            return loss_rec, float(ce_loss.detach().item()), top1, val_ce, recon_nce_val
        finally:
            if q_handle is not None:
                q_handle.remove()
            if getattr(hybrid.rwkv, "pointer_head", None) is not None:
                hybrid.rwkv.pointer_head.stop_and_pop_traces()
            sym_mod.enable_rosa = prev_rosa
            sym_mod.enable_engram = prev_eng
            hybrid.rwkv.clear_mac_context()

    @staticmethod
    def compute_short_e2e_write_loss(
        hybrid: Any,
        q_builder: Any,
        ep: Dict[str, Any],
        chunk_size: int = 128,
        n_distractors: int = 5,
        batch_size: int = 2,
        attenuate_state_prob: float = 0.75,
        rng: Optional[random.Random] = None,
        device: str = "cuda",
    ) -> Tuple[Optional[torch.Tensor], float, float]:
        """
        Короткий сквозной эпизод с гарантированным вытеснением факта из 4-чанкового FIFO в M+:
          [Чанк факта (128)] -> [5 дистракторов (640)] -> [Запрос + Ответ].
        """
        if rng is None:
            rng = random.Random()
        prefill_tokens = ep["prefill_tokens"]
        n_chunks = len(prefill_tokens) // chunk_size
        mem_qs = [
            q for q in ep["queries"]
            if q.get("family") != "clean_math_anchor" and 0 <= int(q.get("target_chunk_idx", -1)) < n_chunks
        ]
        if not mem_qs or n_chunks < (n_distractors + 2):
            return None, 0.0, 0.0

        picked = rng.sample(mem_qs, min(batch_size, len(mem_qs)))
        B_e = len(picked)
        target_set = {int(q["target_chunk_idx"]) for q in picked}
        dist_pool = [c for c in range(n_chunks) if c not in target_set]
        if len(dist_pool) < n_distractors:
            dist_pool = list(range(n_chunks))

        prefix_chunks_per_pos: List[List[List[int]]] = [[] for _ in range(1 + n_distractors)]
        for q in picked:
            ci = int(q["target_chunk_idx"])
            prefix_chunks_per_pos[0].append(prefill_tokens[ci * chunk_size : (ci + 1) * chunk_size])
            d_picks = rng.sample(dist_pool, n_distractors)
            for d_i, dc in enumerate(d_picks):
                prefix_chunks_per_pos[1 + d_i].append(prefill_tokens[dc * chunk_size : (dc + 1) * chunk_size])

        pre_gpu_chunks = [
            torch.tensor(rows, dtype=torch.long, device=device) for rows in prefix_chunks_per_pos
        ]
        mb = q_builder.build_minibatch(picked, device=device)

        hybrid.memory_bus.reset_session()
        hybrid.rwkv.clear_mac_context()
        st = hybrid.rwkv.get_initial_states(B_e, device, dtype=torch.bfloat16)
        for s in st:
            s["att"]["att"] = s["att"]["att"].float()

        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, mid_states, _, _ = hybrid.forward_tbptt(
                    token_chunks=pre_gpu_chunks,
                    initial_states=st,
                    modality_dropout=0.0,
                    disable_knowledge_bank=True,
                    shuffle_bank=False,
                    reset_memory_bus=False,
                    disable_memory_bus=False,
                )

                if rng.random() < attenuate_state_prob:
                    # Реальное обнуление S_l (умножение на 0.10 раньше полностью компенсировалось GroupNorm!)
                    mid_states = [
                        {
                            "att": {"shift": s["att"]["shift"], "att": torch.zeros_like(s["att"]["att"])},
                            "ffn": {"shift": s["ffn"]["shift"]},
                        }
                        for s in mid_states
                    ]
                hybrid.rwkv.clear_mac_context()

                logits_list, _, _, _ = hybrid.forward_tbptt(
                    token_chunks=mb["token_chunks"],
                    initial_states=mid_states,
                    modality_dropout=0.0,
                    disable_knowledge_bank=True,
                    shuffle_bank=False,
                    reset_memory_bus=False,
                    disable_memory_bus=False,
                    q_valid_masks=mb.get("q_valid_masks"),
                    query_toks_cpu=mb.get("query_toks_cpu"),
                    force_read_boundary=mb["n_body_chunks"] - 1,
                    skip_vcro_append_from=mb["n_body_chunks"] - 1,
                )

            loss_e2e, top1, val_ce = WriteTrainingEngine._weighted_answer_ce(
                logits_list, mb["target_chunks"], mb.get("val_mask_chunks"), val_boost=4.0
            )
            return loss_e2e, top1, val_ce
        finally:
            hybrid.rwkv.clear_mac_context()