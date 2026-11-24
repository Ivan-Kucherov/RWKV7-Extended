# =============================================================================
# LIGHTNING CALLBACKS: ДЕТАЛЬНЫЙ ПРОГРЕСС-БАР И КАЧЕСТВЕННАЯ ОЦЕНКА
# =============================================================================
import os
import psutil
from datetime import datetime
from typing import List, Dict, Any, Optional

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, TQDMProgressBar
from transformers import AutoTokenizer

# Matplotlib без GUI
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.eval_cache import ProbabilityEvaluatorAndCache, format_token_prob_table


class DetailedProgressBar(TQDMProgressBar):
    """
    Кастомный Progress Bar для PyTorch Lightning:
      - Отображает: Step, Loss, PPL, Acc (%), VRAM (ГБ), RAM (ОЗУ в МБ), Скорость и ETA
    """
    def __init__(self, refresh_rate: int = 1):
        super().__init__(refresh_rate=refresh_rate)

    def get_metrics(self, trainer, pl_module):
        items = super().get_metrics(trainer, pl_module)
        items.pop("v_num", None)

        # Форматирование точности в %
        if "acc" in items:
            val = items["acc"]
            if isinstance(val, (int, float)):
                items["acc"] = f"{val:.1f}%"

        # Мониторинг системной оперативной памяти процесса (RAM)
        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        items["RAM"] = f"{ram_mb:.0f}MB"

        # Мониторинг VRAM видеокарты
        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            items["VRAM"] = f"{vram_gb:.2f}GB"

        return items


class QualitativeGenerationCallback(Callback):
    """
    Lightning Callback:
      - Каждые eval_every шагов замеряет качество генерации
      - Сохраняет распределения Top-5 вероятностей токенов в кэш и Markdown
      - Обновляет графики и таблицы прогресса
    """
    def __init__(self, eval_every: int = 250, log_dir: str = "logs/phase1"):
        super().__init__()
        self.eval_every = eval_every
        self.log_dir = log_dir
        self.generations_file = os.path.join(log_dir, "generations.md")
        self.progress_file = os.path.join(log_dir, "progress.md")
        self.plot_file = os.path.join(log_dir, "loss_curve.png")
        os.makedirs(log_dir, exist_ok=True)

        self.eval_cache = ProbabilityEvaluatorAndCache(os.path.join(log_dir, "eval_cache.json"))
        self.test_prompts = [
            "Problem: Find all real numbers x such that x^2 - 7x + 12 = 0.",
            "Problem: Compute the sum of the first 10 terms of an arithmetic sequence where the first term is 3 and the common difference is 4."
        ]
        self.rwkv_tok = AutoTokenizer.from_pretrained(r"G:\models\RWKV7-G1k-1.5B-20260930", trust_remote_code=True)
        self.history_metrics = []
        self.last_eval_step = -1
        self.last_progress_step = -1
        self.last_plot_step = -1

        # Инициализация Markdown отчетов (если файлы еще не созданы)
        if not os.path.exists(self.generations_file):
            with open(self.generations_file, "w", encoding="utf-8") as f:
                f.write("# Качественные примеры генерации K2-Horizon с анализом вероятностей токенов\n\n")
                f.write("Сравнение генерации **Solo Baseline** (без софт-промпта) и **Гибрида** (с софт-промптом $E^{(c)}$ из RWKV-7).\n")
                f.write("Для каждого шага выводится сгенерированный текст и распределение вероятностей Top-5 токенов.\n\n")

        if not os.path.exists(self.progress_file):
            with open(self.progress_file, "w", encoding="utf-8") as f:
                f.write("# Прогресс обучения Фазы 1 (PyTorch Lightning)\n\n")
                f.write(f"- **Старт**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("- **Обучаемые модули**: Зонды памяти $P_l$ + Perceiver Resampler = **10.33M**\n\n")
                f.write("| Шаг | Loss | PPL | Acc (%) | LR | VRAM (GiB) | RAM (ОЗУ) |\n")
                f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        step = trainer.global_step

        if step > 0 and step % self.eval_every == 0 and step != self.last_eval_step:
            self.last_eval_step = step
            self._run_eval_and_log(trainer, pl_module, step=step)

        if step > 0 and step % 50 == 0 and step != self.last_plot_step:
            self.last_plot_step = step
            self._update_plot(trainer)

        if step > 0 and step % 25 == 0 and step != self.last_progress_step:
            self.last_progress_step = step
            self._update_progress_table(trainer, pl_module)

    def _run_eval_and_log(self, trainer: pl.Trainer, pl_module: pl.LightningModule, step: int):
        pl_module.eval()
        device = pl_module.device

        k2_model = pl_module.k2_model.to(device=device, dtype=torch.bfloat16)
        k2_tok = pl_module.k2_tok
        rwkv_model = pl_module.rwkv_model.to(device=device, dtype=torch.bfloat16)
        hybrid = pl_module.hybrid.to(device=device, dtype=torch.bfloat16)

        print(f"\n{'='*80}\n[ШАГ {step}] СРАВНИТЕЛЬНЫЙ АНАЛИЗ ГЕНЕРАЦИИ И ВЕРОЯТНОСТЕЙ ТОКЕНОВ (КЭШИРУЕМЫЙ)\n{'='*80}")

        results = []
        for prompt in self.test_prompts:
            base_ids = k2_tok.encode(prompt, return_tensors="pt").to(device)
            base_text, _ = self.eval_cache.generate_with_probabilities(
                k2_model, k2_tok, base_ids, soft_prompt=None, max_new_tokens=36, temperature=0.7,
                step=step, prompt_text=prompt, tag="solo"
            )

            rwkv_ids = self.rwkv_tok.encode(prompt, return_tensors="pt").to(device)
            B = rwkv_ids.shape[0]

            with torch.no_grad():
                init_states = rwkv_model.get_initial_states(B, device, dtype=torch.bfloat16)
                _, next_states, _, _, layer_hiddens = rwkv_model(
                    idx=rwkv_ids, states=init_states, return_layer_hiddens=True
                )
                r_all = [
                    hybrid.memory_probes(l, next_states[l]["att"]["att"], layer_hiddens[l])
                    for l in range(24)
                ]
                soft_prompt = hybrid.perceiver(r_all)

            cont_ids = k2_tok.encode("Continue solution:\n", return_tensors="pt").to(device)
            cond_text, cond_details = self.eval_cache.generate_with_probabilities(
                k2_model, k2_tok, cont_ids, soft_prompt=soft_prompt, max_new_tokens=36, temperature=0.7, top_k=5,
                step=step, prompt_text=prompt, tag="hybrid"
            )

            results.append({
                "prompt": prompt,
                "base_text": base_text,
                "cond_text": cond_text,
                "cond_details": cond_details
            })

        with open(self.generations_file, "a", encoding="utf-8") as f:
            f.write(f"\n## Шаг {step} ({datetime.now().strftime('%H:%M:%S')})\n\n")

            for idx, res in enumerate(results, 1):
                p = res["prompt"]
                b_text = res["base_text"].strip()
                c_text = res["cond_text"].strip()
                c_details = res["cond_details"]

                print(f"\n>>> Пример {idx}: {p}")
                print(f"  [Solo Baseline]: {b_text[:110]}...")
                print(f"  [Гибрид с софт-промптом E^(c)]: {c_text[:110]}...")
                top_p = ", ".join([f"`{d['chosen_token']}` ({d['chosen_prob']*100:.0f}%)" for d in c_details[:4]])
                print(f"  [Вероятности первых токенов]: {top_p}")

                f.write(f"### Пример {idx}\n\n")
                f.write(f"**Промпт**:\n```text\n{p}\n```\n\n")
                f.write(f"**Базовый K2-Horizon (Без софт-промпта)**:\n```text\n{b_text}\n```\n\n")
                f.write(f"**Гибрид K2-Horizon (С софт-промптом $E^{{(c)}}$)**:\n```text\n{c_text}\n```\n\n")
                f.write("#### Распределение вероятностей токенов на шагах генерации (Top-K):\n\n")
                f.write(format_token_prob_table(c_details, max_steps_to_show=6))
                f.write("\n\n---\n")

                if trainer.logger and hasattr(trainer.logger.experiment, "add_text"):
                    trainer.logger.experiment.add_text(f"Generation_Sample_{idx}/Hybrid", c_text, step)
                    trainer.logger.experiment.add_text(f"Generation_Sample_{idx}/Baseline", b_text, step)

        pl_module.train()

    def _update_progress_table(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        step = trainer.global_step
        metrics = trainer.callback_metrics
        loss = metrics.get("loss", metrics.get("train/loss", torch.tensor(0.0))).item()
        ppl = metrics.get("ppl", metrics.get("train/ppl", torch.tensor(0.0))).item()
        acc = metrics.get("acc", metrics.get("metrics/token_accuracy_top1_pct", torch.tensor(0.0))).item()
        vram = torch.cuda.memory_allocated() / (1024 ** 3)
        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        lr = pl_module.optimizers().param_groups[0]["lr"] if pl_module.optimizers() else 0.0

        with open(self.progress_file, "a", encoding="utf-8") as f:
            f.write(f"| {step} | {loss:.4f} | {ppl:.2f} | {acc:.1f}% | {lr:.2e} | {vram:.2f} GiB | {ram_mb:.0f} MB |\n")

    def _update_plot(self, trainer: pl.Trainer):
        metrics = trainer.callback_metrics
        step = trainer.global_step
        loss = metrics.get("loss", metrics.get("train/loss", torch.tensor(0.0))).item()
        ppl = min(metrics.get("ppl", metrics.get("train/ppl", torch.tensor(0.0))).item(), 50.0)
        acc = metrics.get("acc", metrics.get("metrics/token_accuracy_top1_pct", torch.tensor(0.0))).item()
        vram = torch.cuda.memory_allocated() / (1024 ** 3)
        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)

        if loss > 0:
            self.history_metrics.append({"step": step, "loss": loss, "ppl": ppl, "acc": acc, "vram": vram, "ram": ram_mb})

        if len(self.history_metrics) < 2:
            return

        steps = [d["step"] for d in self.history_metrics]
        losses = [d["loss"] for d in self.history_metrics]
        ppls = [d["ppl"] for d in self.history_metrics]
        accs = [d["acc"] for d in self.history_metrics]
        vrams = [d["vram"] for d in self.history_metrics]

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
        # 1. Loss
        ax1.plot(steps, losses, color="#1565c0", linewidth=2.0, label="Cross-Entropy Loss")
        ax1.set_ylabel("Loss", fontsize=10, fontweight="bold")
        ax1.set_title("Функция потерь (Loss)", fontsize=11, fontweight="bold")
        ax1.legend(loc="upper right")
        ax1.grid(True, linestyle="--", alpha=0.5)

        # 2. Token Accuracy
        ax2.plot(steps, accs, color="#00897b", linewidth=2.0, label="Top-1 Accuracy (%)")
        ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
        ax2.set_title("Точность продолжения K2-Horizon", fontsize=11, fontweight="bold")
        ax2.legend(loc="upper left")
        ax2.grid(True, linestyle="--", alpha=0.5)

        # 3. Perplexity
        ax3.plot(steps, ppls, color="#d32f2f", linewidth=2.0, label="Perplexity (PPL)")
        ax3.set_xlabel("Шаг обучения", fontsize=10, fontweight="bold")
        ax3.set_ylabel("PPL", fontsize=10, fontweight="bold")
        ax3.legend(loc="upper right")
        ax3.grid(True, linestyle="--", alpha=0.5)

        # 4. Hardware Resources
        ax4.plot(steps, vrams, color="#2e7d32", linewidth=2.0, label="VRAM (GiB)")
        ax4.axhline(y=10.5, color="red", linestyle=":", label="RTX 3060 Limit (10.5 GiB)")
        ax4.set_xlabel("Шаг обучения", fontsize=10, fontweight="bold")
        ax4.set_ylabel("VRAM (GiB)", fontsize=10, fontweight="bold")
        ax4.set_ylim(0, 12.0)
        ax4.legend(loc="upper right")
        ax4.grid(True, linestyle="--", alpha=0.5)

        plt.suptitle("Фаза 1: Мониторинг обучения софт-промпта (PyTorch Lightning)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(self.plot_file, dpi=120)
        plt.close(fig)


class Phase1AdapterCheckpointCallback(Callback):
    """
    Легковесный Callback для чекпоинтов:
      - Сохраняет ТОЛЬКО обучаемые адаптеры интерфейса (10.33M параметров, ~20 МБ)
      - Не сохраняет и не сериализует замороженные 3.7 млрд параметров базовых моделей,
        исключая скачки ОЗУ и задержки дискового ввода-вывода.
      - Сохраняет:
          1. checkpoints/phase1/phase1_adapter_best.pt (при улучшении loss)
          2. checkpoints/phase1/phase1_adapter_step_{step}.pt (периодически)
    """
    def __init__(self, save_dir: str = "checkpoints/phase1", save_every: int = 2500):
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
            save_path = os.path.join(self.save_dir, f"phase1_adapter_step_{step:05d}.pt")
            self._save_adapter(pl_module, step, loss_val, save_path)

        # Сохранение лучшего адаптера по loss
        if loss_val is not None and loss_val < self.best_loss:
            self.best_loss = loss_val
            best_path = os.path.join(self.save_dir, "phase1_adapter_best.pt")
            self._save_adapter(pl_module, step, loss_val, best_path)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        step = trainer.global_step
        metrics = trainer.callback_metrics
        loss_val = metrics.get("loss", None)
        if loss_val is not None and hasattr(loss_val, "item"):
            loss_val = loss_val.item()
        final_path = os.path.join(self.save_dir, "phase1_adapter_final.pt")
        self._save_adapter(pl_module, step, loss_val, final_path)

    def _save_adapter(self, pl_module: pl.LightningModule, step: int, loss: Optional[float], path: str):
        payload = {
            "step": step,
            "loss": loss,
            "memory_probes": {k: v.cpu() for k, v in pl_module.hybrid.memory_probes.state_dict().items()},
            "perceiver": {k: v.cpu() for k, v in pl_module.hybrid.perceiver.state_dict().items()},
        }
        torch.save(payload, path)

