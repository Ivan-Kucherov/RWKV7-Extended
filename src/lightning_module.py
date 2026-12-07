# src\lightning_module.py
# lightning_module.py
# =============================================================================
# LIGHTNING MODULE ДЛЯ ФАЗЫ 1 v2.1 (UKB + TRANSCODER READOUT + ANTI-COLLAPSE)
# =============================================================================
import os
import gc
import math
from typing import Dict, Any, Optional

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from safetensors.torch import load_file
from transformers import AutoTokenizer

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM


class Phase1LightningModule(pl.LightningModule):
    """
    LightningModule для Фазы 1 v2.1:
      - 16 входов K2 = [12 Query Soft-Tokens | 4 Transcoder Readout Tokens]
      - Лоссы:
          1. Autoregressive CE на целевом продолжении (качество памяти в 16 слотах)
          2. Transcoder Readout Loss прямо на logits[:, 12:16] (без авторегрессии и без continue_ids!):
             - Exact Start: pos 15 -> target_ids[:, 0]
             - Future Horizon Union Lookahead: 4 readout-слота делят следующие 24 токена эталона
          3. Shuffle-Contrastive Margin Loss (на обоих уровнях: CE + Transcoder Readout),
             синхронизирован ровно с is_accum_end (1 раз на шаг оптимизатора)
          4. Slot Diversity + Batch Decorrelation (лечит effective_rank=1.05 и batch_cos=0.985)
          5. Relative RMS Alignment (держит софт-токены в родном масштабе K2)
      - Расписание LR: Warmup (200 шагов) + Cosine Decay до 0.1 * lr
    """
    def __init__(
        self,
        k2_path: str = r"G:\models\K2-Horizon-0.9B",
        rwkv_path: str = r"G:\models\RWKV7-G1k-1.5B-20260930",
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        warm_start_path: Optional[str] = None,
        use_ukb_v2: bool = True,
        k_soft: int = 16,
        sane_a: float = 3.0,
        shuffle_weight: float = 0.8,
        shuffle_margin: float = 0.60,
        shuffle_every: int = 4,
        rwkv_lora_ckpt: Optional[str] = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.weight_decay = weight_decay
        self.use_ukb_v2 = bool(use_ukb_v2)
        self.k_soft = int(k_soft)
        self.shuffle_weight = float(shuffle_weight)
        self.shuffle_margin = float(shuffle_margin)
        self.shuffle_every = max(1, int(shuffle_every))
        self._last_shuffle_gap = 0.0
        self._last_transcoder_gap = 0.0

        # 1. Загрузка K2-Horizon (заморожена)
        print("[Lightning] Загрузка K2-Horizon (0.9B)...")
        cfg = K2HorizonConfig()
        self.k2_model = K2HorizonForCausalLM(cfg)
        sf_file = os.path.join(k2_path, "model-00000-of-00001.safetensors")
        if os.path.exists(sf_file):
            weights = load_file(sf_file, device="cpu")
            self.k2_model.load_state_dict(weights, strict=False)
            del weights
        self.k2_model.to(dtype=torch.bfloat16)
        self.k2_model.eval()
        self.k2_tok = AutoTokenizer.from_pretrained(k2_path, trust_remote_code=True)

        # 2. Загрузка RWKV-7 (заморожена)
        print("[Lightning] Загрузка RWKV-7 (1.5B)...")
        self.rwkv_model = RWKV7aLM(
            vocab_size=65536,
            n_embd=2048,
            n_layer=24,
            head_size=64,
            dim_ffn=8192,
            d_decay=96,
            d_aaa=96,
            d_mv=64,
            d_gate=256,
        )
        load_rwkv7_from_safetensors(self.rwkv_model, rwkv_path, device="cpu")
        if rwkv_lora_ckpt and os.path.exists(rwkv_lora_ckpt):
            from src.rwkv_lora import load_rwkv_and_lora_from_ckpt
            print(f"[Lightning] Вливание весов RWKV/LoRA из: {rwkv_lora_ckpt}")
            l_ckpt = torch.load(rwkv_lora_ckpt, map_location="cpu", weights_only=True)
            load_rwkv_and_lora_from_ckpt(self.rwkv_model, l_ckpt)
            del l_ckpt
        self.rwkv_model.to(dtype=torch.bfloat16)
        self.rwkv_model.eval()
        self.rwkv_model.use_cuda_graph = False

        # 3. Адаптеры UKB v2.0
        print(f"[Lightning] Инициализация адаптеров ({'UKB v2.1 Transcoder, k_soft=' + str(k_soft) if self.use_ukb_v2 else 'Legacy v1.0'})...")
        bank = K2HorizonKnowledgeBank()
        bank.hf_model = self.k2_model
        self.hybrid = HybridRWKV7KnowledgeBank(
            rwkv_model=self.rwkv_model,
            knowledge_bank=bank,
            n_layer=24,
            n_heads=32,
            head_dim=64,
            hidden_size=2048,
            d_llm=1536,
            d_attn=512,
            k_tokens=8,
            n_probes=8,
            rank=4,
            enable_ukb_v2=self.use_ukb_v2,
            ukb_m_slots=8,
            ukb_k_soft=self.k_soft,
            ukb_k_resp=8,
            ukb_sane_a=sane_a,
        )
        self.hybrid.to(dtype=torch.bfloat16)

        # Заморозка всех базовых моделей и неиспользуемых веток
        for p in self.parameters():
            p.requires_grad = False

        for p in self.hybrid.memory_probes.parameters():
            p.requires_grad = True

        if self.use_ukb_v2:
            for p in self.hybrid.ukb.query_hub.parameters():
                p.requires_grad = True
            for p in self.hybrid.ukb.query_hub.bus_gate.parameters():
                p.requires_grad = False

            k2_plug = self.hybrid.ukb.plugins["k2_horizon"]
            k2_plug.init_readout_from_k2(self.k2_tok, self.k2_model.model.embed_tokens, anchor_text=" Solution:\nAnswer:")

            for attr in ("h_pre_logits", "soft_pos_emb", "enc_scale", "readout_k2_base", "readout_mix"):
                if hasattr(k2_plug, attr):
                    getattr(k2_plug, attr).requires_grad = True
            for sub in ("enc_self_ln", "enc_self_attn", "enc_ffn_ln", "enc_ffn", "enc_out_proj", "enc_rms_norm"):
                for p in getattr(k2_plug, sub).parameters():
                    p.requires_grad = True

            # Защита скалярных и маршрутизационных параметров в float32 от BF16 ULP-залипания
            self.hybrid.ukb.query_hub.mhc_req_logits.data = self.hybrid.ukb.query_hub.mhc_req_logits.data.float()
            k2_plug.enc_scale.data = k2_plug.enc_scale.data.float()
            k2_plug.h_pre_logits.data = k2_plug.h_pre_logits.data.float()
            if hasattr(k2_plug, "readout_mix"):
                k2_plug.readout_mix.data = k2_plug.readout_mix.data.float()
        else:
            for p in self.hybrid.perceiver.parameters():
                p.requires_grad = True

        if warm_start_path and os.path.exists(warm_start_path):
            print(f"[Lightning] Загрузка чекпоинта Фазы 1: {warm_start_path}")
            ckpt = torch.load(warm_start_path, map_location="cpu", weights_only=True)
            if "memory_probes" in ckpt:
                self.hybrid.memory_probes.load_state_dict(ckpt["memory_probes"], strict=False)
            if self.use_ukb_v2 and "ukb" in ckpt:
                miss, unexp = self.hybrid.ukb.load_state_dict(ckpt["ukb"], strict=False)
                print(f"  ✓ ukb загружен (missing={len(miss)}, unexpected={len(unexp)})")
            elif (not self.use_ukb_v2) and "perceiver" in ckpt:
                self.hybrid.perceiver.load_state_dict(ckpt["perceiver"], strict=False)

        p_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[Lightning] Обучаемых параметров Фазы 1: {p_trainable / 1e6:.2f} млн")
        gc.collect()

    def train(self, mode: bool = True):
        super().train(mode)
        self.k2_model.eval()
        self.rwkv_model.eval()
        return self

    def encode_soft_prompt_from_rwkv(self, rwkv_prefix: torch.Tensor):
        B = rwkv_prefix.shape[0]
        with torch.no_grad():
            self.rwkv_model.eval()
            init_states = self.rwkv_model.get_initial_states(B, self.device, dtype=torch.bfloat16)
            for st in init_states:
                st["att"]["att"] = st["att"]["att"].float()
            _, next_states, _, _, layer_hiddens = self.rwkv_model(
                idx=rwkv_prefix,
                states=init_states,
                return_layer_hiddens=True,
                compute_logits=False,
            )
            chunk_means = getattr(self.rwkv_model, "_last_chunk_means", None)

        if self.use_ukb_v2:
            e_soft, u_bus, r_all = self.hybrid.ukb.encode_for_plugin(
                "k2_horizon", next_states, layer_hiddens, chunk_means
            )
            return e_soft, r_all
        else:
            p_dt = self.hybrid.memory_probes.p_base.dtype
            st_stack = torch.stack([s["att"]["att"] for s in next_states], dim=1).to(dtype=p_dt)
            h_stack = torch.stack(layer_hiddens, dim=1).to(dtype=p_dt)
            r_all = self.hybrid.memory_probes.forward_all_layers(st_stack, h_stack)
            e_soft = self.hybrid.perceiver(r_all)
            return e_soft, r_all

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        rwkv_prefix = batch["rwkv_prefix_ids"]
        continue_ids = batch["k2_continue_ids"]
        target_ids = batch["k2_target_suffix_ids"]
        B = rwkv_prefix.shape[0]

        accum = max(1, int(getattr(self.trainer, "accumulate_grad_batches", 1)))
        is_accum_end = ((batch_idx + 1) % accum == 0)

        # 1. Софт-промпт E^(c) = [12 Query | 4 Readout] [B, 16, 1536]
        e_soft, r_all = self.encode_soft_prompt_from_rwkv(rwkv_prefix)

        # 2. Прямой проход K2-Horizon
        embed_layer = self.k2_model.model.embed_tokens
        with torch.no_grad():
            cont_embeds = embed_layer(continue_ids)
            target_embeds = embed_layer(target_ids)

        inputs_embeds = torch.cat([e_soft, cont_embeds, target_embeds], dim=1)
        total_seq_len = inputs_embeds.shape[1]
        pos_ids = torch.arange(total_seq_len, device=self.device).unsqueeze(0).expand(B, -1)

        outputs = self.k2_model(
            inputs_embeds=inputs_embeds,
            position_ids=pos_ids,
            output_hidden_states=False,
        )
        logits = outputs.logits
        L_tgt = target_ids.shape[1]

        # --- Лосс 1: Autoregressive CE на целевом продолжении ---
        pred_logits = logits[:, -L_tgt - 1 : -1, :].contiguous()
        ce_per_sample = F.cross_entropy(
            pred_logits.float().reshape(-1, pred_logits.size(-1)),
            target_ids.reshape(-1),
            reduction="none",
        ).view(B, L_tgt).mean(dim=1)  # [B]
        loss_ce = ce_per_sample.mean()

        # --- Лосс 2: Transcoder Readout Loss на позициях 12..15 (НЕ видят cont_embeds и target_embeds!) ---
        k_soft_len = e_soft.shape[1]
        k_ro = min(4, max(1, k_soft_len // 4))
        ro_start = k_soft_len - k_ro
        ro_logits = logits[:, ro_start:k_soft_len, :].float()  # [B, k_ro, V]

        # 2a) Точный старт ответа из последнего слота (pos 15 -> target[0])
        ro_start_ps = F.cross_entropy(ro_logits[:, -1, :], target_ids[:, 0], reduction="none")  # [B]
        # 2b) Future Horizon Union Lookahead: 4 readout-слота делят следующие 24 токена эталона
        h_len = min(24, L_tgt)
        tgt_h = target_ids[:, :h_len]
        log_p_ro = F.log_softmax(ro_logits, dim=-1)  # [B, k_ro, V]
        lp_at_tgt = log_p_ro.gather(dim=-1, index=tgt_h.unsqueeze(1).expand(-1, k_ro, -1))  # [B, k_ro, h_len]
        union_lp = torch.logsumexp(lp_at_tgt, dim=1) - math.log(float(k_ro))  # [B, h_len]
        ro_horizon_ps = -union_lp.mean(dim=1)  # [B]

        ro_real_ps = 0.35 * ro_start_ps + 0.65 * ro_horizon_ps
        loss_transcoder = 0.40 * ro_real_ps.mean()

        # --- Лосс 3: Shuffle-Contrastive Margin Loss (строго на is_accum_end — без рассинхрона и быстрее!) ---
        loss_shuf_margin = loss_ce * 0.0
        loss_ro_margin = loss_ce * 0.0
        do_shuf = (self.shuffle_weight > 0.0) and (B > 1) and is_accum_end
        if do_shuf:
            with torch.no_grad():
                e_shuf = torch.roll(e_soft.detach(), shifts=1, dims=0)
                shuf_inputs = torch.cat([e_shuf, cont_embeds, target_embeds], dim=1)
                shuf_out = self.k2_model(
                    inputs_embeds=shuf_inputs,
                    position_ids=pos_ids,
                    output_hidden_states=False,
                )
                shuf_pred = shuf_out.logits[:, -L_tgt - 1 : -1, :].contiguous()
                shuf_ce_ps = F.cross_entropy(
                    shuf_pred.float().reshape(-1, shuf_pred.size(-1)),
                    target_ids.reshape(-1),
                    reduction="none",
                ).view(B, L_tgt).mean(dim=1)
                self._last_shuffle_gap = float((shuf_ce_ps - ce_per_sample.detach()).mean().item())

                shuf_ro_l = shuf_out.logits[:, ro_start:k_soft_len, :].float()
                shuf_ro_start = F.cross_entropy(shuf_ro_l[:, -1, :], target_ids[:, 0], reduction="none")
                shuf_lp_ro = F.log_softmax(shuf_ro_l, dim=-1)
                shuf_lp_tgt = shuf_lp_ro.gather(dim=-1, index=tgt_h.unsqueeze(1).expand(-1, k_ro, -1))
                shuf_ro_hor = -(torch.logsumexp(shuf_lp_tgt, dim=1) - math.log(float(k_ro))).mean(dim=1)
                ro_shuf_ps = 0.35 * shuf_ro_start + 0.65 * shuf_ro_hor
                self._last_transcoder_gap = float((ro_shuf_ps - ro_real_ps.detach()).mean().item())

            loss_shuf_margin = F.relu(ce_per_sample - shuf_ce_ps + self.shuffle_margin).mean()
            loss_ro_margin = F.relu(ro_real_ps - ro_shuf_ps + self.shuffle_margin).mean()

        # --- Лосс 4: Относительный RMS Alignment + Anti-Collapse (Slot Diversity & Batch Decorrelation) ---
        if self.use_ukb_v2:
            target_rms = self.hybrid.ukb.plugins["k2_horizon"].target_embed_rms.float()
        else:
            target_rms = torch.tensor(0.023738, device=self.device, dtype=torch.float32)

        e_f32 = e_soft.float()
        sp_rms = torch.sqrt(e_f32.pow(2).mean(dim=-1) + 1e-8)
        loss_align = ((sp_rms / target_rms.clamp_min(1e-4)) - 1.0).pow(2).mean()

        # Разнообразие 16 слотов внутри примера (разворачивает effective_rank с 1.05 до 8..13)
        e_norm_slots = F.normalize(e_f32, dim=-1)
        sim_slots = torch.bmm(e_norm_slots, e_norm_slots.transpose(1, 2))
        off_slot_mask = ~torch.eye(k_soft_len, dtype=torch.bool, device=self.device).unsqueeze(0)
        loss_slot_div = F.relu(sim_slots.masked_select(off_slot_mask).abs() - 0.15).pow(2).mean()

        # Декорреляция примеров внутри батча (бьёт по batch_cosine_sim = 0.985)
        if B > 1:
            e_flat_n = F.normalize(e_f32.reshape(B, -1), dim=-1)
            b_sim = e_flat_n @ e_flat_n.T
            b_off = b_sim.masked_select(~torch.eye(B, dtype=torch.bool, device=self.device))
            loss_batch_div = F.relu(b_off - 0.45).pow(2).mean()
        else:
            loss_batch_div = loss_ce * 0.0

        # Поскольку shuffle-лосс вычисляется 1 раз на accum микробатчей, умножаем вес на 2.0 для стабильного вклада
        shuf_eff = self.shuffle_weight * 2.0
        total_loss = (
            loss_ce
            + loss_transcoder
            + shuf_eff * (loss_shuf_margin + 0.5 * loss_ro_margin)
            + 0.5 * loss_align
            + 0.6 * loss_slot_div
            + 0.6 * loss_batch_div
        )

        if is_accum_end:
            with torch.no_grad():
                loss_val = float(loss_ce.detach().item())
                ppl = math.exp(min(loss_val, 20.0))
                pred_tokens = pred_logits.argmax(dim=-1)
                acc_top1 = float((pred_tokens == target_ids).float().mean().item() * 100.0)
                top5_tokens = torch.topk(pred_logits, k=5, dim=-1).indices
                acc_top5 = float((top5_tokens == target_ids.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0)

                early_norm = float(r_all[:, :8].float().norm(dim=-1).mean().item())
                mid_norm = float(r_all[:, 8:16].float().norm(dim=-1).mean().item())
                deep_norm = float(r_all[:, 16:].float().norm(dim=-1).mean().item())

                slot_cos = float(sim_slots.detach().masked_select(off_slot_mask).mean().item())
                batch_cos = float(b_off.detach().mean().item()) if B > 1 else 0.0
                svals = torch.linalg.svdvals(e_f32.detach()[0])
                p_sv = svals / (svals.sum() + 1e-8)
                eff_rank = float(torch.exp(-(p_sv * torch.log(p_sv.clamp_min(1e-9))).sum()).item())

                vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                vram_res = torch.cuda.memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)

            self.log("loss/total", float(total_loss.detach().item()), on_step=True, on_epoch=False)
            self.log("loss/cross_entropy", loss_val, on_step=True, on_epoch=False)
            self.log("loss/transcoder_readout", float(loss_transcoder.detach().item()), on_step=True, on_epoch=False)
            self.log("loss/shuffle_margin", float(loss_shuf_margin.detach().item()), on_step=True, on_epoch=False)
            self.log("loss/readout_shuffle_margin", float(loss_ro_margin.detach().item()), on_step=True, on_epoch=False)
            self.log("loss/rms_align", float(loss_align.detach().item()), on_step=True, on_epoch=False)
            self.log("loss/slot_diversity", float(loss_slot_div.detach().item()), on_step=True, on_epoch=False)
            self.log("loss/batch_decorr", float(loss_batch_div.detach().item()), on_step=True, on_epoch=False)

            self.log("metrics/ppl", ppl, on_step=True, on_epoch=False)
            self.log("metrics/token_accuracy_top1_pct", acc_top1, on_step=True, on_epoch=False)
            self.log("metrics/token_accuracy_top5_pct", acc_top5, on_step=True, on_epoch=False)
            self.log("metrics/shuffle_ce_gap", self._last_shuffle_gap, on_step=True, on_epoch=False)
            self.log("metrics/transcoder_readout_gap", self._last_transcoder_gap, on_step=True, on_epoch=False)

            self.log("soft_prompt/rms", float(sp_rms.detach().mean().item()), on_step=True, on_epoch=False)
            self.log("soft_prompt/std", float(e_f32.detach().std().item()), on_step=True, on_epoch=False)
            self.log("soft_prompt/max_abs", float(e_f32.detach().abs().max().item()), on_step=True, on_epoch=False)
            self.log("soft_prompt/batch_cosine_sim", batch_cos, on_step=True, on_epoch=False)
            self.log("soft_prompt/slot_cosine_sim", slot_cos, on_step=True, on_epoch=False)
            self.log("soft_prompt/effective_rank", eff_rank, on_step=True, on_epoch=False)

            if self.use_ukb_v2 and getattr(self.hybrid, "ukb", None) is not None:
                hub = self.hybrid.ukb.query_hub
                h_req = torch.softmax(hub.mhc_req_logits.detach().float(), dim=-1)
                mhc_ent = float(-(h_req * torch.log(h_req.clamp_min(1e-9))).sum(dim=-1).mean().item())
                self.log("hub/mhc_entropy", mhc_ent, on_step=True, on_epoch=False)
                self.log("hub/probe_proj_norm", float(hub.probe_in_proj.weight.detach().float().norm().item()), on_step=True, on_epoch=False)
                self.log("hub/h_last_proj_norm", float(hub.h_last_proj.weight.detach().float().norm().item()), on_step=True, on_epoch=False)
                self.log("hub/h_mean_proj_norm", float(hub.h_mean_proj.weight.detach().float().norm().item()), on_step=True, on_epoch=False)

            self.log("probes_by_depth/early_layers_0_7", early_norm, on_step=True, on_epoch=False)
            self.log("probes_by_depth/mid_layers_8_15", mid_norm, on_step=True, on_epoch=False)
            self.log("probes_by_depth/deep_layers_16_23", deep_norm, on_step=True, on_epoch=False)

            self.log("system/vram_allocated_gb", vram_alloc, on_step=True, on_epoch=False)
            self.log("system/vram_reserved_gb", vram_res, on_step=True, on_epoch=False)
            self.log("system/ram_process_mb", ram_mb, on_step=True, on_epoch=False)

            if self.trainer.optimizers:
                self.log("train/learning_rate", self.trainer.optimizers[0].param_groups[0]["lr"], on_step=True, on_epoch=False)

            self.log("loss", loss_val, on_step=True, on_epoch=False, prog_bar=True)
            self.log("ppl", ppl, on_step=True, on_epoch=False, prog_bar=True)
            self.log("acc", acc_top1, on_step=True, on_epoch=False, prog_bar=True)
            self.log("gap", self._last_shuffle_gap, on_step=True, on_epoch=False, prog_bar=True)
            self.log("ro_gap", self._last_transcoder_gap, on_step=True, on_epoch=False, prog_bar=True)

        return total_loss

    def on_before_optimizer_step(self, optimizer):
        total_sq = 0.0
        for p in self.parameters():
            if p.requires_grad and p.grad is not None:
                total_sq += float(p.grad.detach().float().norm(2).item()) ** 2
        self.log("gradients/total_norm", math.sqrt(total_sq), on_step=True, on_epoch=False)

    def configure_optimizers(self):
        decay_params = []
        no_decay_params = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or name.endswith(("mhc_req_logits", "h_pre_logits", "enc_scale", "soft_pos_emb", "readout_k2_base", "readout_mix")):
                no_decay_params.append(p)
            else:
                decay_params.append(p)

        opt = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": self.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=self.lr,
            betas=(0.9, 0.98),
            eps=1e-8,
        )

        max_steps = getattr(self.trainer, "max_steps", 10500)
        if max_steps is None or max_steps <= 0:
            max_steps = 10500
        warmup_steps = min(200, max(20, max_steps // 20))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
            progress = min(1.0, max(0.0, progress))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "step", "frequency": 1},
        }
