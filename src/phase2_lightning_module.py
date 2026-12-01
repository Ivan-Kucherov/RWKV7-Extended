# =============================================================================
# LIGHTNING МОДУЛЬ ДЛЯ ФАЗЫ 2: ВЫРАВНИВАНИЕ АДАПТЕРОВ (39.06M ПАРАМЕТРОВ)
# =============================================================================
import os
import gc
import math
from typing import Dict, Any, Optional, List

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from safetensors.torch import load_file

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, compute_hybrid_loss, load_rwkv7_from_safetensors
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM


def wasserstein_uld_loss(pred_logits: torch.Tensor, top_teacher_probs: torch.Tensor) -> torch.Tensor:
    """
    Universal Logit Distillation (ULD) через расстояние Вассерштейна W_1
    на отсортированных распределениях вероятностей (студент 65 536 vs учитель 64 256).
    """
    pred_probs = F.softmax(pred_logits, dim=-1)
    k = top_teacher_probs.shape[-1]
    top_student_probs, _ = torch.topk(pred_probs, k=k, dim=-1)

    # Нормируем сумму топов студента до 1.0 для строгого соответствия вероятностной мере
    top_student_probs = top_student_probs / (top_student_probs.sum(dim=-1, keepdim=True) + 1e-8)

    # Кумулятивные функции распределения (CDF)
    cdf_student = torch.cumsum(top_student_probs, dim=-1)
    cdf_teacher = torch.cumsum(top_teacher_probs.to(pred_logits.device, dtype=pred_logits.dtype), dim=-1)

    # W_1 = L1 норма разности кумулятивных функций распределения
    return torch.mean(torch.abs(cdf_student - cdf_teacher))


class Phase2LightningModule(pl.LightningModule):
    """
    LightningModule для Фазы 2:
      - Замороженный RWKV-7 1.5B в BFloat16
      - Замороженный K2-Horizon 0.9B в BFloat16
      - Инициализация адаптеров весами Фазы 1: checkpoints/phase1/phase1_adapter_best_v1.pt
      - Обучаются ВСЕ 39.06 млн параметров адаптеров:
          1. memory_probes (1.11M)
          2. perceiver (9.55M)
          3. query_proj (25.20M)
          4. cross_attn (2.62M)
          5. state_reinjection (0.58M, ранг r=4)
          6. скалярные вентили alpha_l = 0 (zero-init)
    """
    def __init__(
        self,
        k2_path: str = r"G:\models\K2-Horizon-0.9B",
        rwkv_path: str = r"G:\models\RWKV7-G1k-1.5B-20260930",
        phase1_ckpt_path: str = "checkpoints/phase1/phase1_adapter_best_v1.pt",
        lr: float = 2e-4,
        beta_norm: float = 0.01,
        lambda_uld: float = 0.5,
        weight_decay: float = 0.01
    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.beta_norm = beta_norm
        self.lambda_uld = lambda_uld
        self.weight_decay = weight_decay

        # 1. Загрузка K2-Horizon (0.9B)
        print("[Phase2] Загрузка K2-Horizon (0.9B)...")
        cfg = K2HorizonConfig()
        self.k2_model = K2HorizonForCausalLM(cfg)
        sf_file = os.path.join(k2_path, "model-00000-of-00001.safetensors")
        if os.path.exists(sf_file):
            weights = load_file(sf_file, device="cpu")
            self.k2_model.load_state_dict(weights, strict=False)
            del weights
        self.k2_model.to(dtype=torch.bfloat16)
        if hasattr(self.k2_model, "model"):
            self.k2_model.model.gradient_checkpointing = True

        # 2. Загрузка RWKV-7 (1.5B)
        print("[Phase2] Загрузка RWKV-7 (1.5B)...")
        self.rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
        load_rwkv7_from_safetensors(self.rwkv_model, rwkv_path, device="cpu")
        self.rwkv_model.to(dtype=torch.bfloat16)

        # 3. Сборка гибридного банка знаний
        print("[Phase2] Сборка интерфейса адаптеров (39.06M параметров)...")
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
            rank=4
        )
        self.hybrid.to(dtype=torch.bfloat16)

        # 4. Загрузка весов Фазы 1
        if phase1_ckpt_path and os.path.exists(phase1_ckpt_path):
            print(f"[Phase2] Загрузка прогретых адаптеров Фазы 1: {phase1_ckpt_path}")
            ckpt = torch.load(phase1_ckpt_path, map_location="cpu")
            if "memory_probes" in ckpt:
                self.hybrid.memory_probes.load_state_dict(ckpt["memory_probes"])
            if "perceiver" in ckpt:
                self.hybrid.perceiver.load_state_dict(ckpt["perceiver"])
            print(f"  ✓ Адаптеры Фазы 1 успешно перенесены (Шаг: {ckpt.get('step')}, Loss: {ckpt.get('loss')})")

        # 5. Начальная инициализация скалярных вентилей сохраняется из LowRankStateReinjection (0.05)
        with torch.no_grad():
            init_g = torch.tanh(self.hybrid.state_reinjection.alpha).mean().item()
        print(f"  ✓ Начальное значение вентилей tanh(alpha_l) = {init_g:.4f}.")

        # Заморозка базовых моделей
        for p in self.k2_model.parameters():
            p.requires_grad = False
        for p in self.rwkv_model.parameters():
            p.requires_grad = False
        for p in self.hybrid.parameters():
            p.requires_grad = False

        # Обучаются ВСЕ адаптеры
        for p in self.hybrid.memory_probes.parameters():
            p.requires_grad = True
        for p in self.hybrid.query_proj.parameters():
            p.requires_grad = True
        for p in self.hybrid.perceiver.parameters():
            p.requires_grad = True
        for p in self.hybrid.cross_attn.parameters():
            p.requires_grad = True
        for p in self.hybrid.state_reinjection.parameters():
            p.requires_grad = True

        counts = self.hybrid.count_adapter_parameters()
        print(f"[Phase2] Обучаемых параметров адаптеров: {counts['total_adapters'] / 1e6:.2f} млн (цель 39.06M)")
        gc.collect()

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        token_chunks = [c.to(self.device) for c in batch["token_chunks"]]
        # Каузальные цели со сдвигом +1 токен (предсказание следующего токена)
        target_chunks = [c.to(self.device) for c in batch["target_chunks"]]

        # Прямой проход Truncated BPTT по окну
        logits_list, _, delta_states, curr_states = self.hybrid.forward_tbptt(
            token_chunks=token_chunks,
            disable_knowledge_bank=False,
            shuffle_bank=False
        )

        # 1. Почанковая кросс-энтропия и штраф Фробениуса
        loss_total, ce_loss, norm_loss = compute_hybrid_loss(
            logits_list, target_chunks, delta_states, curr_states, beta_norm=self.beta_norm
        )

        # 2. ULD-дистилляция Вассерштейна (если передан кэш учителя)
        distill_loss = torch.tensor(0.0, device=self.device)
        if "teacher_probs" in batch:
            teacher_probs = batch["teacher_probs"].to(self.device)  # [B, 512, 64]
            # Объединяем логиты всех чанков в единое окно [B, 512, 65536]
            full_student_logits = torch.cat(logits_list, dim=1)
            distill_loss = wasserstein_uld_loss(full_student_logits, teacher_probs)
            loss_total = loss_total + self.lambda_uld * distill_loss

        # 3. Анализ скалярных вентилей, состояния, логитов и энтропии
        with torch.no_grad():
            gates = torch.tanh(self.hybrid.state_reinjection.alpha).abs()
            mean_gate = gates.mean().item()
            max_gate = gates.max().item()
            early_gate = gates[:8].mean().item()
            mid_gate = gates[8:16].mean().item()
            deep_gate = gates[16:].mean().item()

            vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
            ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)

            # Top-1 точность, логиты, энтропия и норма состояния на последнем чанке
            last_logits = logits_list[-1]
            last_targets = target_chunks[-1]
            valid_mask = last_targets != -100
            if valid_mask.any():
                preds = last_logits.argmax(dim=-1)
                top1_acc = (preds[valid_mask] == last_targets[valid_mask]).float().mean().item() * 100.0
            else:
                top1_acc = 0.0

            # Стабильность логитов и энтропия (на срезе для скорости)
            sample_logits = last_logits[0, ::4, :].float()
            logit_max = sample_logits.abs().max().item()
            logit_std = sample_logits.std().item()
            probs = F.softmax(sample_logits, dim=-1)
            output_entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean().item()

            # Средняя норма матрицы состояния S_l
            state_norm = torch.stack([s.float().norm() for s in curr_states[-1]]).mean().item()
            train_ppl = math.exp(min(ce_loss.item(), 20.0))

            # Метрики арифметической реинжекции (если включён arith_module)
            arith_metrics: Dict[str, float] = {}
            if getattr(self.hybrid, "enable_arith_module", False) and getattr(self.hybrid, "arith_module", None) is not None:
                reinj = self.hybrid.arith_module.reinjection
                a_tanh = torch.tanh(reinj.alpha.detach().float())
                a_abs = a_tanh.abs()
                arith_metrics["05_arith/reinj_alpha_abs"] = float(a_abs.mean().item())
                arith_metrics["05_arith/reinj_alpha_max"] = float(a_abs.max().item())
                arith_metrics["05_arith/reinj_alpha_signed"] = float(a_tanh.mean().item())
                if a_abs.numel() >= 24:
                    arith_metrics["05_arith/reinj_alpha_early_0_7"] = float(a_abs[:8].mean().item())
                    arith_metrics["05_arith/reinj_alpha_mid_8_15"] = float(a_abs[8:16].mean().item())
                    arith_metrics["05_arith/reinj_alpha_late_16_23"] = float(a_abs[16:24].mean().item())
                arith_metrics["05_arith/delta_s_norm"] = float(getattr(self.hybrid, "_last_arith_delta_norm", 0.0))
                arith_metrics["05_arith/reinj_rel_delta"] = float(getattr(self.hybrid, "_last_arith_rel_delta", 0.0))
                arith_metrics["05_arith/reinj_cos_sim_batch"] = float(getattr(self.hybrid, "_last_arith_cos_sim", 0.0))

            # Сохраняем компактные данные для редкой текстовой/графической диагностики
            diag_step = self.global_step + 1
            if diag_step % 4 == 0 or self.global_step == 0:
                per_tok_losses = [
                    F.cross_entropy(
                        lc[0].float(), tc[0], reduction="none", ignore_index=-100
                    ).detach().cpu()
                    for lc, tc in zip(logits_list, target_chunks)
                ]
                self._last_diag = {
                    "tokens": torch.cat([c[0].detach().cpu() for c in token_chunks], dim=0),
                    "targets": torch.cat([c[0].detach().cpu() for c in target_chunks], dim=0),
                    "losses": torch.cat(per_tok_losses, dim=0),
                    "last_logits_0": last_logits[0].detach().cpu(),
                    "chunk_lens": [c.shape[1] for c in token_chunks],
                }

        # Логирование в TensorBoard по чётким группам 01..04
        self.log("01_loss/train_total", loss_total.item(), on_step=True, on_epoch=False, prog_bar=True)
        self.log("01_loss/train_ce", ce_loss.item(), on_step=True, on_epoch=False)
        self.log("01_loss/train_ppl", train_ppl, on_step=True, on_epoch=False)
        self.log("01_loss/norm_penalty", norm_loss.item(), on_step=True, on_epoch=False)
        if "teacher_probs" in batch:
            self.log("01_loss/distill_uld", distill_loss.item(), on_step=True, on_epoch=False)

        self.log("02_stability/logit_max", logit_max, on_step=True, on_epoch=False)
        self.log("02_stability/logit_std", logit_std, on_step=True, on_epoch=False)

        self.log("03_hybrid_gates/mean_abs_tanh", mean_gate, on_step=True, on_epoch=False, prog_bar=True)
        self.log("03_hybrid_gates/max_abs_tanh", max_gate, on_step=True, on_epoch=False)
        self.log("03_hybrid_gates/early_layers_0_7", early_gate, on_step=True, on_epoch=False)
        self.log("03_hybrid_gates/mid_layers_8_15", mid_gate, on_step=True, on_epoch=False)
        self.log("03_hybrid_gates/deep_layers_16_23", deep_gate, on_step=True, on_epoch=False)
        self.log("03_hybrid_gates/state_norm", state_norm, on_step=True, on_epoch=False)
        self.log("03_hybrid_gates/output_entropy", output_entropy, on_step=True, on_epoch=False)

        self.log("04_perf/vram_allocated_gb", vram_alloc, on_step=True, on_epoch=False)
        self.log("04_perf/ram_mb", ram_mb, on_step=True, on_epoch=False)

        for ak, av in arith_metrics.items():
            self.log(ak, av, on_step=True, on_epoch=False)

        # Совместимость с DetailedProgressBar и старыми ключами
        self.log("loss/total", loss_total.item(), on_step=True, on_epoch=False)
        self.log("loss/cross_entropy", ce_loss.item(), on_step=True, on_epoch=False)
        self.log("loss/norm_penalty", norm_loss.item(), on_step=True, on_epoch=False)
        self.log("gates/mean_abs_tanh", mean_gate, on_step=True, on_epoch=False)
        self.log("gates/max_abs_tanh", max_gate, on_step=True, on_epoch=False)
        self.log("loss", loss_total.item(), on_step=True, on_epoch=False)
        self.log("ce", ce_loss.item(), on_step=True, on_epoch=False)
        self.log("gate", mean_gate, on_step=True, on_epoch=False, prog_bar=True)
        self.log("top1", top1_acc, on_step=True, on_epoch=False, prog_bar=True)

        return loss_total

    def on_before_optimizer_step(self, optimizer):
        # Логируем норму градиентов до клиппинга (глобальную и по каждому из 5 адаптеров)
        with torch.no_grad():
            total_sq = 0.0
            for block_name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection", "arith_module"]:
                mod = getattr(self.hybrid, block_name, None)
                if mod is None:
                    continue
                bsq = 0.0
                for p in mod.parameters():
                    if p.grad is not None:
                        bsq += p.grad.detach().float().pow(2).sum().item()
                total_sq += bsq
                self.log(f"02_stability/grad_norm_{block_name}", math.sqrt(bsq), on_step=True, on_epoch=False)
            self.log("02_stability/grad_norm_global", math.sqrt(total_sq), on_step=True, on_epoch=False)

            if len(optimizer.param_groups) >= 2:
                self.log("04_perf/lr_matrix", optimizer.param_groups[0]["lr"], on_step=True, on_epoch=False)
                self.log("04_perf/lr_scalar", optimizer.param_groups[1]["lr"], on_step=True, on_epoch=False)

    def on_fit_start(self):
        # Защита скалярных параметров от квантования bfloat16 (BFloat16 ULP Stall)
        self.hybrid.state_reinjection.alpha.data = self.hybrid.state_reinjection.alpha.data.float()
        self.hybrid.perceiver.scale_factor.data = self.hybrid.perceiver.scale_factor.data.float()

    def configure_optimizers(self):
        scalar_params = []
        matrix_params = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith("state_reinjection.alpha") or name.endswith("perceiver.scale_factor"):
                scalar_params.append(p)
            else:
                matrix_params.append(p)

        return torch.optim.AdamW(
            [
                {"params": matrix_params, "lr": self.lr, "weight_decay": self.weight_decay},
                {"params": scalar_params, "lr": self.lr * 10.0, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.98),
            eps=1e-8
        )

