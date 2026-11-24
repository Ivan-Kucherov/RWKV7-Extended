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

        # 5. Скалярные вентили: строгий Zero-Init (alpha_l = 0)
        with torch.no_grad():
            self.hybrid.state_reinjection.alpha.zero_()
        print("  ✓ Скалярные вентили alpha_l инициализированы строгим нулем (Zero-Init).")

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
        target_chunks = token_chunks  # авторегрессионные цели внутри чанка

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

        # 3. Анализ скалярных вентилей tanh(alpha_l)
        with torch.no_grad():
            gates = torch.tanh(self.hybrid.state_reinjection.alpha).abs()
            mean_gate = gates.mean().item()
            max_gate = gates.max().item()
            early_gate = gates[:8].mean().item()
            mid_gate = gates[8:16].mean().item()
            deep_gate = gates[16:].mean().item()

            vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
            ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)

        # Логирование в TensorBoard
        self.log("loss/total", loss_total.item(), on_step=True, on_epoch=False, prog_bar=True)
        self.log("loss/cross_entropy", ce_loss.item(), on_step=True, on_epoch=False)
        self.log("loss/norm_penalty", norm_loss.item(), on_step=True, on_epoch=False)
        if "teacher_probs" in batch:
            self.log("loss/distill_uld", distill_loss.item(), on_step=True, on_epoch=False)

        self.log("gates/mean_abs_tanh", mean_gate, on_step=True, on_epoch=False, prog_bar=True)
        self.log("gates/max_abs_tanh", max_gate, on_step=True, on_epoch=False)
        self.log("gates/early_layers_0_7", early_gate, on_step=True, on_epoch=False)
        self.log("gates/mid_layers_8_15", mid_gate, on_step=True, on_epoch=False)
        self.log("gates/deep_layers_16_23", deep_gate, on_step=True, on_epoch=False)

        self.log("system/vram_allocated_gb", vram_alloc, on_step=True, on_epoch=False)
        self.log("system/ram_mb", ram_mb, on_step=True, on_epoch=False)

        # Совместимость с DetailedProgressBar
        self.log("loss", loss_total.item(), on_step=True, on_epoch=False)
        self.log("ce", ce_loss.item(), on_step=True, on_epoch=False)
        self.log("gate", mean_gate, on_step=True, on_epoch=False, prog_bar=True)

        return loss_total

    def configure_optimizers(self):
        return torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=self.lr,
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=self.weight_decay
        )

