# =============================================================================
# LIGHTNING MODULE ДЛЯ ФАЗЫ 1 (ПРОГРЕВ СОФТ-ПРОМПТА)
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
    LightningModule для Фазы 1:
      - Замороженное ядро RWKV-7 (1.5B) в BFloat16
      - Замороженный банк знаний K2-Horizon (0.9B) в BFloat16
      - Обучаемые адаптеры: Зонды памяти P_l (1.11M) + Perceiver Resampler (9.22M) = 10.33M
      - Логирование в TensorBoard: train/loss, train/ppl, train/vram_gib, train/ram_mb, train/lr
    """
    def __init__(
        self,
        k2_path: str = r"G:\models\K2-Horizon-0.9B",
        rwkv_path: str = r"G:\models\RWKV7-G1k-1.5B-20260930",
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        warm_start_path: Optional[str] = None
    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.weight_decay = weight_decay

        # 1. Загрузка K2-Horizon
        print("[Lightning] Загрузка K2-Horizon (0.9B)...")
        cfg = K2HorizonConfig()
        self.k2_model = K2HorizonForCausalLM(cfg)
        sf_file = os.path.join(k2_path, "model-00000-of-00001.safetensors")
        if os.path.exists(sf_file):
            weights = load_file(sf_file, device="cpu")
            self.k2_model.load_state_dict(weights, strict=False)
            del weights
        self.k2_model.to(dtype=torch.bfloat16)
        self.k2_tok = AutoTokenizer.from_pretrained(k2_path, trust_remote_code=True)

        # 2. Загрузка RWKV-7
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
            d_gate=256
        )
        load_rwkv7_from_safetensors(self.rwkv_model, rwkv_path, device="cpu")
        self.rwkv_model.to(dtype=torch.bfloat16)

        # 3. Адаптеры интерфейса
        print("[Lightning] Инициализация адаптеров памяти и Perceiver...")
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

        # Заморозка обеих базовых моделей
        for p in self.k2_model.parameters():
            p.requires_grad = False
        for p in self.rwkv_model.parameters():
            p.requires_grad = False
        for p in self.hybrid.parameters():
            p.requires_grad = False

        # Обучаются ТОЛЬКО зонды памяти и Perceiver Resampler
        for p in self.hybrid.memory_probes.parameters():
            p.requires_grad = True
        for p in self.hybrid.perceiver.parameters():
            p.requires_grad = True

        # Возобновление весов адаптеров при наличии чекпоинта
        if warm_start_path and os.path.exists(warm_start_path):
            print(f"[Lightning] Загрузка предварительно обученных весов адаптера из: {warm_start_path}")
            ckpt = torch.load(warm_start_path, map_location="cpu")
            if "memory_probes" in ckpt:
                self.hybrid.memory_probes.load_state_dict(ckpt["memory_probes"])
            if "perceiver" in ckpt:
                self.hybrid.perceiver.load_state_dict(ckpt["perceiver"])
            print(f"  ✓ Адаптеры успешно загружены (Шаг из чекпоинта: {ckpt.get('step', 'N/A')}, Loss: {ckpt.get('loss', 'N/A')})")

        p_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[Lightning] Обучаемых параметров интерфейса: {p_trainable / 1e6:.2f} млн (10.33M)")

        gc.collect()

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        rwkv_prefix = batch["rwkv_prefix_ids"]
        continue_ids = batch["k2_continue_ids"]
        target_ids = batch["k2_target_suffix_ids"]
        B = rwkv_prefix.shape[0]

        # 1. Извлечение состояний через замороженный RWKV-7 в BFloat16
        with torch.no_grad():
            init_states = self.rwkv_model.get_initial_states(B, self.device, dtype=torch.bfloat16)
            _, next_states, _, _, layer_hiddens = self.rwkv_model(
                idx=rwkv_prefix, states=init_states, return_layer_hiddens=True
            )

        # 2. Обучаемые зонды памяти P_l
        r_all_layers = []
        for l in range(24):
            s_l = next_states[l]["att"]["att"]
            h_l = layer_hiddens[l]
            r_l = self.hybrid.memory_probes(l, s_l, h_l)
            r_all_layers.append(r_l)

        # 3. Perceiver Resampler -> софт-промпт E^(c)
        e_soft = self.hybrid.perceiver(r_all_layers)

        # 4. Вход для K2-Horizon
        embed_layer = self.k2_model.model.embed_tokens
        with torch.no_grad():
            cont_embeds = embed_layer(continue_ids)
            target_embeds = embed_layer(target_ids)

        inputs_embeds = torch.cat([e_soft, cont_embeds, target_embeds], dim=1)
        total_seq_len = inputs_embeds.shape[1]
        pos_ids = torch.arange(total_seq_len, device=self.device).unsqueeze(0).expand(B, -1)

        # 5. Прямой проход K2-Horizon
        outputs = self.k2_model(
            inputs_embeds=inputs_embeds,
            position_ids=pos_ids,
            output_hidden_states=False
        )
        logits = outputs.logits

        # Вычисление функции потерь Cross-Entropy только на целевом продолжении X_{c+1}
        L_tgt = target_ids.shape[1]
        pred_logits = logits[:, -L_tgt-1 : -1, :].contiguous()
        loss = F.cross_entropy(pred_logits.view(-1, pred_logits.size(-1)), target_ids.view(-1))

        # Штраф за L2 норму софт-промпта
        norm_penalty = 1e-4 * torch.norm(e_soft, p=2) / (e_soft.numel())
        total_loss = loss + norm_penalty

        # Метрики точности предсказания токенов K2-Horizon
        with torch.no_grad():
            pred_tokens = pred_logits.argmax(dim=-1)
            acc_top1 = (pred_tokens == target_ids).float().mean().item() * 100.0
            top5_tokens = torch.topk(pred_logits, k=5, dim=-1).indices
            acc_top5 = (top5_tokens == target_ids.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0

            # Нормы зондов по глубине RWKV-7 (early / mid / deep)
            early_norm = torch.stack([torch.norm(r, p=2) for r in r_all_layers[:8]]).mean().item()
            mid_norm = torch.stack([torch.norm(r, p=2) for r in r_all_layers[8:16]]).mean().item()
            deep_norm = torch.stack([torch.norm(r, p=2) for r in r_all_layers[16:]]).mean().item()

            # Статистика софт-промпта
            sp_mean = e_soft.mean().item()
            sp_std = e_soft.std().item()
            sp_max = e_soft.abs().max().item()
            sp_norm = torch.norm(e_soft, p=2).item() / e_soft.numel()

            # Аппаратные метрики
            vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
            vram_res = torch.cuda.memory_reserved() / (1024 ** 3)
            vram_pct = (vram_alloc / 12.0) * 100.0
            ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
            sys_ram_pct = psutil.virtual_memory().percent

        ppl = math.exp(min(loss.item(), 20.0))

        # 1. Losses
        self.log("loss/total", total_loss.item(), on_step=True, on_epoch=False)
        self.log("loss/cross_entropy", loss.item(), on_step=True, on_epoch=False)
        self.log("loss/norm_penalty", norm_penalty.item(), on_step=True, on_epoch=False)

        # 2. Метрики качества предсказания
        self.log("metrics/ppl", ppl, on_step=True, on_epoch=False)
        self.log("metrics/token_accuracy_top1_pct", acc_top1, on_step=True, on_epoch=False)
        self.log("metrics/token_accuracy_top5_pct", acc_top5, on_step=True, on_epoch=False)

        # 3. Динамика и стабильность софт-промпта
        self.log("soft_prompt/l2_norm", sp_norm, on_step=True, on_epoch=False)
        self.log("soft_prompt/mean", sp_mean, on_step=True, on_epoch=False)
        self.log("soft_prompt/std", sp_std, on_step=True, on_epoch=False)
        self.log("soft_prompt/max_abs", sp_max, on_step=True, on_epoch=False)

        # 4. Вклад слоев памяти RWKV-7 по глубине
        self.log("probes_by_depth/early_layers_0_7", early_norm, on_step=True, on_epoch=False)
        self.log("probes_by_depth/mid_layers_8_15", mid_norm, on_step=True, on_epoch=False)
        self.log("probes_by_depth/deep_layers_16_23", deep_norm, on_step=True, on_epoch=False)

        # 5. Мониторинг ресурсов оборудования
        self.log("system/vram_allocated_gb", vram_alloc, on_step=True, on_epoch=False)
        self.log("system/vram_reserved_gb", vram_res, on_step=True, on_epoch=False)
        self.log("system/vram_utilization_pct", vram_pct, on_step=True, on_epoch=False)
        self.log("system/ram_process_mb", ram_mb, on_step=True, on_epoch=False)
        self.log("system/system_ram_pct", sys_ram_pct, on_step=True, on_epoch=False)

        # 6. Learning Rate
        if self.trainer.optimizers:
            lr_curr = self.trainer.optimizers[0].param_groups[0]["lr"]
            self.log("train/learning_rate", lr_curr, on_step=True, on_epoch=False)

        # Метрики для живого Progress Bar
        self.log("loss", loss.item(), on_step=True, on_epoch=False, prog_bar=True)
        self.log("ppl", ppl, on_step=True, on_epoch=False, prog_bar=True)
        self.log("acc", acc_top1, on_step=True, on_epoch=False, prog_bar=True)

        return total_loss

    def on_before_optimizer_step(self, optimizer):
        # Вычисление L2 норм градиентов для обучаемых адаптеров
        total_sq = 0.0
        probes_sq = 0.0
        perceiver_sq = 0.0

        for p in self.hybrid.memory_probes.parameters():
            if p.grad is not None:
                val = p.grad.detach().norm(2).item() ** 2
                probes_sq += val
                total_sq += val

        for p in self.hybrid.perceiver.parameters():
            if p.grad is not None:
                val = p.grad.detach().norm(2).item() ** 2
                perceiver_sq += val
                total_sq += val

        self.log("gradients/total_norm", math.sqrt(total_sq), on_step=True, on_epoch=False)
        self.log("gradients/probes_norm", math.sqrt(probes_sq), on_step=True, on_epoch=False)
        self.log("gradients/perceiver_norm", math.sqrt(perceiver_sq), on_step=True, on_epoch=False)

        # Периодическая запись гистограмм весов в TensorBoard
        step = self.global_step
        if step > 0 and step % 100 == 0:
            if self.logger and hasattr(self.logger.experiment, "add_histogram"):
                for name, param in self.hybrid.memory_probes.named_parameters():
                    if param.requires_grad:
                        self.logger.experiment.add_histogram(f"weights/probes_{name}", param.data, step)
                for name, param in self.hybrid.perceiver.named_parameters():
                    if param.requires_grad:
                        self.logger.experiment.add_histogram(f"weights/perceiver_{name}", param.data, step)

    def configure_optimizers(self):
        return torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=self.lr,
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=self.weight_decay
        )
