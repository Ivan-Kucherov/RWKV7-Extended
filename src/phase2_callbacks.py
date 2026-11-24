# =============================================================================
# LIGHTNING CALLBACKS ДЛЯ ФАЗЫ 2: ПРОГРЕСС-БАР, СОХРАНЕНИЕ АДАПТЕРОВ И МОНИТОРИНГ
# =============================================================================
import os
import psutil
from datetime import datetime
from typing import List, Dict, Any, Optional

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, TQDMProgressBar

# Matplotlib без GUI
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class Phase2DetailedProgressBar(TQDMProgressBar):
    """
    Кастомный Progress Bar для Фазы 2:
      - Отображает: Step, Loss, CE, ULD (если активна), Gate (|tanh(alpha)|), Top-1 Acc, VRAM (ГБ), RAM (МБ)
    """
    def __init__(self, refresh_rate: int = 1):
        super().__init__(refresh_rate=refresh_rate)

    def get_metrics(self, trainer, pl_module):
        items = super().get_metrics(trainer, pl_module)
        items.pop("v_num", None)

        # Форматирование Top-1 точности
        if "top1" in items:
            val = items["top1"]
            if isinstance(val, (int, float)):
                items["top1"] = f"{val:.1f}%"

        # Форматирование скалярных вентилей
        if "gate" in items:
            val = items["gate"]
            if isinstance(val, (int, float)):
                items["gate"] = f"{val:.4f}"

        # Мониторинг RAM процесса (ОЗУ)
        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        items["RAM"] = f"{ram_mb:.0f}MB"

        # Мониторинг VRAM видеокарты
        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            items["VRAM"] = f"{vram_gb:.2f}GB"

        return items


class Phase2AdapterCheckpointCallback(Callback):
    """
    Легковесный чекпоинтинг для Фазы 2:
      - Сохраняет ТОЛЬКО 39.06M параметров адаптеров (~78 МБ в bf16)
      - Исключает дамп замороженных базовых моделей RWKV-7 (1.5B) и K2-Horizon (0.9B)
      - Устраняет любые утечки ОЗУ/диска
    """
    def __init__(self, save_dir: str = "checkpoints/phase2", save_every: int = 1000):
        super().__init__()
        self.save_dir = save_dir
        self.save_every = save_every
        self.best_loss = float("inf")
        self.last_saved_step = -1
        os.makedirs(save_dir, exist_ok=True)

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        step = trainer.global_step
        if step <= 0 or step == self.last_saved_step:
            return

        loss_val = None
        if isinstance(outputs, dict) and "loss" in outputs:
            loss_val = outputs["loss"].item()
        elif isinstance(outputs, torch.Tensor):
            loss_val = outputs.item()
        elif trainer.callback_metrics and "loss" in trainer.callback_metrics:
            val = trainer.callback_metrics["loss"]
            if val is not None:
                loss_val = val.item()

        # Периодическое сохранение
        if step % self.save_every == 0:
            self.last_saved_step = step
            save_path = os.path.join(self.save_dir, f"phase2_adapter_step_{step:05d}.pt")
            self._save_adapter(pl_module, step, loss_val, save_path)

        # Сохранение лучшего чекпоинта по loss
        if loss_val is not None and loss_val < self.best_loss:
            self.best_loss = loss_val
            best_path = os.path.join(self.save_dir, "phase2_adapter_best.pt")
            self._save_adapter(pl_module, step, loss_val, best_path)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        step = trainer.global_step
        loss_val = trainer.callback_metrics.get("loss", None)
        if loss_val is not None and hasattr(loss_val, "item"):
            loss_val = loss_val.item()
        final_path = os.path.join(self.save_dir, "phase2_adapter_final.pt")
        self._save_adapter(pl_module, step, loss_val, final_path)

    def _save_adapter(self, pl_module: pl.LightningModule, step: int, loss: Optional[float], path: str):
        h = pl_module.hybrid
        payload = {
            "step": step,
            "loss": loss,
            "phase": 2,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "memory_probes": {k: v.cpu() for k, v in h.memory_probes.state_dict().items()},
            "query_proj": {k: v.cpu() for k, v in h.query_proj.state_dict().items()},
            "perceiver": {k: v.cpu() for k, v in h.perceiver.state_dict().items()},
            "cross_attn": {k: v.cpu() for k, v in h.cross_attn.state_dict().items()},
            "state_reinjection": {k: v.cpu() for k, v in h.state_reinjection.state_dict().items()},
        }
        torch.save(payload, path)
        print(f"\n[Checkpoint Phase 2] Сохранены веса адаптеров (39.06M) -> {path} (Loss: {loss:.4f} на шаге {step})")


class Phase2GateMonitorCallback(Callback):
    """
    Мониторинг динамики раскрытия вентилей tanh(alpha_l) по слоям и ведение Markdown журнала
    """
    def __init__(self, log_dir: str = "logs/phase2", report_every: int = 50):
        super().__init__()
        self.log_dir = log_dir
        self.report_every = report_every
        self.progress_file = os.path.join(log_dir, "progress.md")
        self.plot_file = os.path.join(log_dir, "phase2_curves.png")
        os.makedirs(log_dir, exist_ok=True)

        self.steps_history = []
        self.loss_history = []
        self.ce_history = []
        self.gate_history = []
        self.last_report_step = -1

        if not os.path.exists(self.progress_file):
            with open(self.progress_file, "w", encoding="utf-8") as f:
                f.write("# Прогресс обучения Фазы 2 (Adapter Alignment: 39.06M параметров)\n\n")
                f.write(f"- **Старт**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("- **Окно Truncated BPTT**: 512 токенов (4 чанка с C0 ~ Uniform(32, 128))\n")
                f.write("- **Контроль вентилей**: Zero-Init (tanh(alpha) = 0.00 -> 0.05..0.35)\n\n")
                f.write("| Шаг | Loss | CE | Norm L | Mean Gate | Max Gate | Top-1 Acc | VRAM (GB) | RAM (MB) |\n")
                f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        step = trainer.global_step
        if step <= 0 or step % self.report_every != 0 or step == self.last_report_step:
            return

        self.last_report_step = step
        metrics = trainer.callback_metrics

        loss_v = metrics.get("loss/total", metrics.get("loss", None))
        ce_v = metrics.get("loss/cross_entropy", metrics.get("ce", None))
        norm_v = metrics.get("loss/norm_penalty", None)
        gate_v = metrics.get("gates/mean_abs_tanh", metrics.get("gate", None))
        max_gate_v = metrics.get("gates/max_abs_tanh", None)
        top1_v = metrics.get("accuracy/top1", None)

        def to_f(v):
            if v is None:
                return 0.0
            return v.item() if hasattr(v, "item") else float(v)

        l_val = to_f(loss_v)
        c_val = to_f(ce_v)
        n_val = to_f(norm_v)
        g_val = to_f(gate_v)
        mg_val = to_f(max_gate_v)
        t1_val = to_f(top1_v)

        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

        # Запись в Markdown
        with open(self.progress_file, "a", encoding="utf-8") as f:
            f.write(f"| {step} | {l_val:.4f} | {c_val:.4f} | {n_val:.4f} | {g_val:.4f} | {mg_val:.4f} | {t1_val:.1f}% | {vram_gb:.2f} | {ram_mb:.0f} |\n")

        # Обновление графика
        self.steps_history.append(step)
        self.loss_history.append(l_val)
        self.ce_history.append(c_val)
        self.gate_history.append(g_val)

        if len(self.steps_history) > 1:
            self._update_plot()

    def _update_plot(self):
        try:
            fig, ax1 = plt.subplots(figsize=(10, 5), dpi=100)
            ax1.set_xlabel("Обучающий шаг (Global Step)")
            ax1.set_ylabel("Cross-Entropy / Total Loss", color="tab:blue")
            ax1.plot(self.steps_history, self.loss_history, label="Total Loss", color="tab:blue", linewidth=1.5)
            ax1.plot(self.steps_history, self.ce_history, label="CE Loss", color="tab:cyan", linestyle="--")
            ax1.tick_params(axis="y", labelcolor="tab:blue")
            ax1.grid(True, linestyle=":", alpha=0.6)

            ax2 = ax1.twinx()
            ax2.set_ylabel("Вентиль |tanh(alpha)|", color="tab:red")
            ax2.plot(self.steps_history, self.gate_history, label="Mean Gate", color="tab:red", linewidth=1.8)
            ax2.tick_params(axis="y", labelcolor="tab:red")

            plt.title("Фаза 2: Сходимость Loss и Динамика Раскрытия Вентилей Реинжекции")
            fig.tight_layout()
            plt.savefig(self.plot_file)
            plt.close(fig)
        except Exception:
            pass
