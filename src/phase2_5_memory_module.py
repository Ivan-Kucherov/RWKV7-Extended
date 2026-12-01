# =============================================================================
# LIGHTNING МОДУЛЬ И КОЛЛБЭКИ ДЛЯ ФАЗЫ 2.5:
# ПОСЛЕДОВАТЕЛЬНЫЙ TBPTT ПО ДЛИННЫМ ЭПИЗОДАМ (2048-16384+) С ПЕРЕНОСОМ ПАМЯТИ
# =============================================================================
import os
import gc
import math
import random
from datetime import datetime
from typing import Dict, Any, Optional, List

import psutil
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from safetensors.torch import load_file

from model import (
    RWKV7aLM,
    K2HorizonKnowledgeBank,
    HybridRWKV7KnowledgeBank,
    compute_hybrid_loss,
    load_rwkv7_from_safetensors,
)
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM


class Phase25MemoryLightningModule(pl.LightningModule):
    """
    LightningModule для Фазы 2.5 (длинные эпизоды с переносом состояния RWKV-7 и memory_bus):
      - RWKV-7 1.5B, K2-Horizon 0.9B и 5 адаптеров Фазы 2 ПОЛНОСТЬЮ ЗАМОРОЖЕНЫ.
      - Обучается ТОЛЬКО MultiContourMemoryBus (12,224,549 параметров).
      - Внутри эпизода: initial_states переносятся с .detach(), reset_memory_bus=False.
      - На границе нового эпизода (is_episode_start=True): жёсткий сброс states и memory_bus.reset_session().
    """
    def __init__(
        self,
        k2_path: str = r"G:\models\K2-Horizon-0.9B",
        rwkv_path: str = r"G:\models\RWKV7-G1k-1.5B-20260930",
        phase2_ckpt_path: str = r"E:\FirstProj\RWKV_Extended\checkpoints\phase2\phase2_adapter_step_04303 v0.1.pt",
        memory_ckpt_path: Optional[str] = None,
        lr: float = 1e-4,
        beta_norm: float = 0.005,
        weight_decay: float = 0.01,
        k2_dropout: float = 0.10,
        batch_size: int = 4,
        seed: int = 42,
        step_offset: int = 0,
        rosa_only: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.beta_norm = beta_norm
        self.weight_decay = weight_decay
        self.k2_dropout = k2_dropout
        self.batch_size = batch_size
        self.seed = seed
        self.step_offset = int(step_offset)

        # Состояние переноса между 512-токенными окнами одного длинного эпизода
        self._carry_states: Optional[List[Dict[str, Any]]] = None
        self.consumed_episodes: int = 0
        self.total_m_plus_evictions: int = 0
        self.total_m_plus_retrievals: int = 0

        # 1. Загрузка K2-Horizon (0.9B)
        print("[Phase2.5] Загрузка K2-Horizon (0.9B)...")
        cfg = K2HorizonConfig()
        self.k2_model = K2HorizonForCausalLM(cfg)
        sf_file = os.path.join(k2_path, "model-00000-of-00001.safetensors")
        if os.path.exists(sf_file):
            weights = load_file(sf_file, device="cpu")
            self.k2_model.load_state_dict(weights, strict=False)
            del weights
        self.k2_model.to(dtype=torch.bfloat16)
        if hasattr(self.k2_model, "model"):
            # При B=1 и 8 софт-токенах отключение checkpointing ускоряет K2 без заметного расхода VRAM
            self.k2_model.model.gradient_checkpointing = False

        # 2. Загрузка RWKV-7 (1.5B)
        print("[Phase2.5] Загрузка RWKV-7 (1.5B)...")
        self.rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
        load_rwkv7_from_safetensors(self.rwkv_model, rwkv_path, device="cpu")
        self.rwkv_model.to(dtype=torch.bfloat16)
        # При batch_size > 1 оставляем checkpointing на RWKV-7 (экономия VRAM на RTX 3060 12 ГБ), при B=1 выключаем для скорости
        self.rwkv_model.gradient_checkpointing = (batch_size > 1)

        # 3. Сборка гибрида с включённой многоконтурной шиной памяти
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
            enable_memory_bus=True,
        )
        self.hybrid.to(dtype=torch.bfloat16)

        # 4. Загрузка замороженных адаптеров Фазы 2
        if not phase2_ckpt_path or not os.path.exists(phase2_ckpt_path):
            raise FileNotFoundError(f"Не найден чекпоинт Фазы 2: {phase2_ckpt_path}")

        print(f"[Phase2.5] Загрузка адаптеров Фазы 2: {phase2_ckpt_path}")
        ckpt = torch.load(phase2_ckpt_path, map_location="cpu", weights_only=True)
        for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
            if name in ckpt and hasattr(self.hybrid, name):
                getattr(self.hybrid, name).load_state_dict(ckpt[name], strict=False)
        print(f"  ✓ Базовые адаптеры загружены (шаг: {ckpt.get('step', '?')}, loss: {ckpt.get('loss', '?')})")

        if memory_ckpt_path and os.path.exists(memory_ckpt_path):
            print(f"[Phase2.5] Восстановление из чекпоинта: {memory_ckpt_path}")
            mem_ckpt = torch.load(memory_ckpt_path, map_location="cpu", weights_only=True)
            if "rwkv" in mem_ckpt or "rwkv_lora" in mem_ckpt:
                from src.rwkv_lora import load_rwkv_and_lora_from_ckpt
                load_rwkv_and_lora_from_ckpt(self.rwkv_model, mem_ckpt)
            for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
                if name in mem_ckpt and hasattr(self.hybrid, name):
                    getattr(self.hybrid, name).load_state_dict(mem_ckpt[name], strict=False)
            if "memory_bus" in mem_ckpt and self.hybrid.memory_bus is not None:
                self.hybrid.memory_bus.load_state_dict(mem_ckpt["memory_bus"], strict=False)
                if rosa_only and not any("symbolic.rosa.in_proj" in k for k in mem_ckpt["memory_bus"]):
                    rosa_m = self.hybrid.memory_bus.symbolic.rosa
                    rosa_m.out_proj.weight.data.zero_()
                    rosa_m.len_gain.data.fill_(0.5)
                    rosa_m.len_bias.data.fill_(-1.0)
                    print("  ✓ ROSA переведена на замороженный rwkv.emb (Zero-Init out_proj)")
            self.consumed_episodes = int(mem_ckpt.get("consumed_episodes", 0))
            print(f"  ✓ Состояние восстановлено (шаг: {mem_ckpt.get('step', '?')}, episodes: {self.consumed_episodes})")

        # 5. Заморозка всех весов кроме memory_bus (или только ROSA при rosa_only=True)
        for p in self.k2_model.parameters():
            p.requires_grad = False
        for p in self.rwkv_model.parameters():
            p.requires_grad = False
        for p in self.hybrid.parameters():
            p.requires_grad = False
        if rosa_only:
            rosa_mod = self.hybrid.memory_bus.symbolic.rosa
            for n, p in rosa_mod.named_parameters():
                p.requires_grad = ("rosa_embed" not in n)
            mem_trainable = sum(p.numel() for p in rosa_mod.parameters() if p.requires_grad)
            print(f"[Phase2.5 ROSA-Only] Обучаемых параметров ROSA: {mem_trainable:,} (остальное заморожено)")
        else:
            for p in self.hybrid.memory_bus.parameters():
                p.requires_grad = True
            mem_trainable = sum(p.numel() for p in self.hybrid.memory_bus.parameters() if p.requires_grad)
            print(f"[Phase2.5] Обучаемых параметров memory_bus: {mem_trainable:,}")
        gc.collect()

    @staticmethod
    def _detach_states(states: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        detached = []
        for s in states:
            detached.append({
                "att": {
                    "shift": s["att"]["shift"].detach(),
                    "att": s["att"]["att"].detach(),
                },
                "ffn": {
                    "shift": s["ffn"]["shift"].detach(),
                },
            })
        return detached

    def on_fit_start(self):
        # Защита скалярных вентилей от ULP-залипания в bfloat16
        mb = self.hybrid.memory_bus
        mb.symbolic.rosa.len_gain.data = mb.symbolic.rosa.len_gain.data.float()
        mb.symbolic.rosa.len_bias.data = mb.symbolic.rosa.len_bias.data.float()
        mb.symbolic.engram.gate.data = mb.symbolic.engram.gate.data.float()
        mb.coverage.penalty_scale.data = mb.coverage.penalty_scale.data.float()
        # Жёсткий сброс перед началом обучения
        self._carry_states = None
        mb.reset_session()

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        token_chunks = [c.to(self.device, non_blocking=True) for c in batch["token_chunks"]]
        target_chunks = [c.to(self.device, non_blocking=True) for c in batch["target_chunks"]]
        B = token_chunks[0].shape[0]
        reset_mask = batch.get("reset_mask", [bool(batch.get("is_episode_start", True))] * B)
        if isinstance(reset_mask, torch.Tensor):
            reset_mask = [bool(x) for x in reset_mask.tolist()]
        ep_pos = int(batch["episode_pos"])

        # Обнуляем RWKV-7 состояния строго для тех линий батча, где начался новый текст
        if self._carry_states is not None:
            if all(reset_mask):
                self._carry_states = None
            elif any(reset_mask):
                for l in range(len(self._carry_states)):
                    for b, do_reset in enumerate(reset_mask):
                        if do_reset:
                            self._carry_states[l]["att"]["shift"][b].zero_()
                            self._carry_states[l]["att"]["att"][b].zero_()
                            self._carry_states[l]["ffn"]["shift"][b].zero_()

        mb = self.hybrid.memory_bus
        arch_before = sum(len(a.chunks_cpu) for a in mb.semantic.archive._archives)
        drop_k2 = self.training and (self.k2_dropout > 0.0) and (random.random() < self.k2_dropout)

        logits_list, final_states, delta_states, curr_states, arith_losses = self.hybrid.forward_tbptt(
            token_chunks=token_chunks,
            initial_states=self._carry_states,
            disable_knowledge_bank=False,
            shuffle_bank=False,
            reset_memory_bus=False,
            disable_memory_bus=False,
            reset_mask=reset_mask,
            symbolic_only=self.symbolic_only,
            chunk_trigger_events=chunk_trigger_events,
            return_arith_losses=True,
        )

        # Переносим состояние на следующее 512-токенное окно (линии независимы)
        self._carry_states = self._detach_states(final_states)
        mb.semantic.fifo.detach_session()
        mb.symbolic.engram.detach_session()
        self.consumed_episodes = max(self.consumed_episodes, ep_pos + 1)

        arch_after = sum(len(a.chunks_cpu) for a in mb.semantic.archive._archives)
        if arch_after > arch_before:
            self.total_m_plus_evictions += (arch_after - arch_before)
        if arch_after > 0:
            self.total_m_plus_retrievals += 1

        loss_total, ce_loss, norm_loss = compute_hybrid_loss(
            logits_list, target_chunks, delta_states, curr_states, beta_norm=self.beta_norm
        )

        # Редкая синхронизация метрик (только на шаге аккумуляции градиента, без торможения микрошагов)
        is_log_step = ((batch_idx + 1) % max(1, self.trainer.accumulate_grad_batches) == 0)
        if is_log_step:
            with torch.no_grad():
                vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)

                last_logits = logits_list[-1]
                last_targets = target_chunks[-1]
                valid_mask = last_targets != -100
                if valid_mask.any():
                    preds = last_logits.argmax(dim=-1)
                    top1_acc = (preds[valid_mask] == last_targets[valid_mask]).float().mean().item() * 100.0
                else:
                    top1_acc = 0.0

                engram_gate = torch.tanh(mb.symbolic.engram.gate).item()
                gates = torch.tanh(self.hybrid.state_reinjection.alpha).abs()
                mean_gate = gates.mean().item()
                max_gate = gates.max().item()
                early_gate = gates[:8].mean().item()
                mid_gate = gates[8:16].mean().item()
                deep_gate = gates[16:].mean().item()

                sample_logits = last_logits[0, ::4, :].float()
                logit_max = sample_logits.abs().max().item()
                logit_std = sample_logits.std().item()
                probs = F.softmax(sample_logits, dim=-1)
                output_entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean().item()
                state_norm = torch.stack([s.float().norm() for s in curr_states[-1]]).mean().item()

                ce_val = ce_loss.item()
                tot_val = loss_total.item()
                nrm_val = norm_loss.item()
                train_ppl = math.exp(min(ce_val, 20.0))

                accum = max(1, int(getattr(self.trainer, "accumulate_grad_batches", 1)))
                is_accum_end = ((batch_idx + 1) % accum == 0)
                diag_step = self.global_step + 1
                if is_accum_end and (diag_step % self.log_window_steps == 0 or self.global_step == 0):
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

            self.log("01_loss/train_total", tot_val, on_step=True, on_epoch=False, prog_bar=True)
            self.log("01_loss/train_ce", ce_val, on_step=True, on_epoch=False)
            self.log("01_loss/train_ppl", train_ppl, on_step=True, on_epoch=False)
            self.log("01_loss/norm_penalty", nrm_val, on_step=True, on_epoch=False)

            self.log("02_stability/logit_max", logit_max, on_step=True, on_epoch=False)
            self.log("02_stability/logit_std", logit_std, on_step=True, on_epoch=False)

            self.log("03_hybrid_gates/mean_abs_tanh", mean_gate, on_step=True, on_epoch=False)
            self.log("03_hybrid_gates/max_abs_tanh", max_gate, on_step=True, on_epoch=False)
            self.log("03_hybrid_gates/early_layers_0_7", early_gate, on_step=True, on_epoch=False)
            self.log("03_hybrid_gates/mid_layers_8_15", mid_gate, on_step=True, on_epoch=False)
            self.log("03_hybrid_gates/deep_layers_16_23", deep_gate, on_step=True, on_epoch=False)
            self.log("03_hybrid_gates/state_norm", state_norm, on_step=True, on_epoch=False)
            self.log("03_hybrid_gates/output_entropy", output_entropy, on_step=True, on_epoch=False)
            self.log("03_memory/rosa_len_gain", (0.05 + 0.25 * F.softplus(mb.symbolic.rosa.len_gain)).item(), on_step=True, on_epoch=False)
            self.log("03_memory/coverage_penalty_scale", mb.coverage.penalty_scale.abs().item(), on_step=True, on_epoch=False)
            self.log("03_memory/larimar_m_ep_norm", mb.larimar.M_ep.float().norm().item(), on_step=True, on_epoch=False)
            self.log("03_memory/archive_chunks_cur", float(arch_after), on_step=True, on_epoch=False)
            self.log("03_memory/total_m_plus_evictions", float(self.total_m_plus_evictions), on_step=True, on_epoch=False)
            self.log("03_memory/total_m_plus_retrievals", float(self.total_m_plus_retrievals), on_step=True, on_epoch=False)
            self.log("03_memory/consumed_episodes", float(self.consumed_episodes), on_step=True, on_epoch=False)
            self.log("03_memory/engram_gate_tanh", engram_gate, on_step=True, on_epoch=False)
            self.log("03_memory/k2_dropped", 1.0 if drop_k2 else 0.0, on_step=True, on_epoch=False)

            self.log("04_perf/vram_allocated_gb", vram_alloc, on_step=True, on_epoch=False)
            self.log("04_perf/ram_mb", ram_mb, on_step=True, on_epoch=False)

            self.log("loss/total", tot_val, on_step=True, on_epoch=False)
            self.log("loss/cross_entropy", ce_val, on_step=True, on_epoch=False)
            self.log("loss/norm_penalty", nrm_val, on_step=True, on_epoch=False)
            self.log("gates/mean_abs_tanh", mean_gate, on_step=True, on_epoch=False)
            self.log("gates/max_abs_tanh", max_gate, on_step=True, on_epoch=False)
            self.log("loss", tot_val, on_step=True, on_epoch=False)
            self.log("ce", ce_val, on_step=True, on_epoch=False)
            self.log("gate", engram_gate, on_step=True, on_epoch=False, prog_bar=True)
            self.log("top1", top1_acc, on_step=True, on_epoch=False, prog_bar=True)

        return loss_total

    def on_before_optimizer_step(self, optimizer):
        with torch.no_grad():
            total_sq = 0.0
            mb = self.hybrid.memory_bus
            for sub_name in ["symbolic", "semantic", "larimar", "kalmanet", "coverage", "source_type_embed"]:
                mod = getattr(mb, sub_name, None)
                if mod is None:
                    continue
                bsq = 0.0
                for p in mod.parameters():
                    if p.grad is not None:
                        bsq += p.grad.detach().float().pow(2).sum().item()
                total_sq += bsq
                self.log(f"02_stability/grad_norm_mem_{sub_name}", math.sqrt(bsq), on_step=True, on_epoch=False)
            self.log("02_stability/grad_norm_global", math.sqrt(total_sq), on_step=True, on_epoch=False)

    def configure_optimizers(self):
        rosa_scalar_params = []
        other_scalar_params = []
        rosa_proj_params = []
        semantic_params = []
        matrix_params = []
        rosa_scalars = ("rosa.len_gain", "rosa.len_bias")
        other_scalars = ("engram.gate", "coverage.penalty_scale")
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(rosa_scalars):
                rosa_scalar_params.append(p)
            elif name.endswith(other_scalars) or p.ndim == 0:
                other_scalar_params.append(p)
            elif "symbolic.rosa." in name:
                rosa_proj_params.append(p)
            elif ".semantic." in name:
                semantic_params.append(p)
            else:
                matrix_params.append(p)
        raw_groups = [
            {"params": matrix_params, "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": semantic_params, "lr": self.lr * 5.0, "weight_decay": self.weight_decay},
            {"params": rosa_proj_params, "lr": self.lr * 3.0, "weight_decay": self.weight_decay},
            {"params": rosa_scalar_params, "lr": self.lr * 2.0, "weight_decay": 0.0},
            {"params": other_scalar_params, "lr": self.lr * 5.0, "weight_decay": 0.0},
        ]
        opt_groups = [g for g in raw_groups if g["params"]]
        return torch.optim.AdamW(
            opt_groups,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=torch.cuda.is_available(),
        )


class Phase25CheckpointCallback(Callback):
    """Чекпоинтинг Фазы 2.5 с сохранением global_step, seed и consumed_episodes для точного resume."""

    def __init__(self, save_dir: str = "checkpoints/phase2_5", save_every: int = 250, avg_window: int = 50):
        super().__init__()
        self.save_dir = save_dir
        self.save_every = save_every
        self.avg_window = avg_window
        self.best_loss = float("inf")
        self.last_saved_step = -1
        self.last_best_step = -1
        self.loss_window: List[float] = []
        os.makedirs(save_dir, exist_ok=True)

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        val = trainer.callback_metrics.get("loss/total") if trainer.callback_metrics else None
        loss_val = val.item() if val is not None else None
        if loss_val is not None:
            self.loss_window.append(loss_val)
            if len(self.loss_window) > self.avg_window:
                self.loss_window.pop(0)

        step = trainer.global_step + getattr(pl_module, "step_offset", 0)
        if trainer.global_step <= 0:
            return
        avg_loss = sum(self.loss_window) / len(self.loss_window) if self.loss_window else loss_val

        if step % self.save_every == 0 and step != self.last_saved_step:
            self.last_saved_step = step
            self._save_ckpt(pl_module, step, avg_loss, os.path.join(self.save_dir, f"phase2_5_step_{step:05d}.pt"))

        if (
            step != self.last_best_step
            and avg_loss is not None
            and len(self.loss_window) >= self.avg_window
            and avg_loss < self.best_loss
        ):
            self.best_loss = avg_loss
            self.last_best_step = step
            self._save_ckpt(pl_module, step, avg_loss, os.path.join(self.save_dir, "phase2_5_best.pt"))

    def _save_ckpt(self, pl_module: Phase25MemoryLightningModule, step: int, loss: Optional[float], path: str):
        h = pl_module.hybrid
        payload = {
            "step": step,
            "loss": loss,
            "phase": "2.5",
            "seed": pl_module.seed,
            "consumed_episodes": pl_module.consumed_episodes,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "memory_probes": {k: v.cpu() for k, v in h.memory_probes.state_dict().items()},
            "query_proj": {k: v.cpu() for k, v in h.query_proj.state_dict().items()},
            "perceiver": {k: v.cpu() for k, v in h.perceiver.state_dict().items()},
            "cross_attn": {k: v.cpu() for k, v in h.cross_attn.state_dict().items()},
            "state_reinjection": {k: v.cpu() for k, v in h.state_reinjection.state_dict().items()},
            "memory_bus": {k: v.cpu() for k, v in h.memory_bus.state_dict().items()},
        }
        torch.save(payload, path)
        print(f"\n[Checkpoint Phase 2.5] Сохранено -> {path} (step={step}, episodes={pl_module.consumed_episodes})")
