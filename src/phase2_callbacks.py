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

        if "arith" in items:
            val = items["arith"]
            if isinstance(val, (int, float)):
                items["arith"] = f"{val:.3f}"

        # Мониторинг RAM процесса (ОЗУ)
        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        items["RAM"] = f"{ram_mb:.0f}MB"

        # Мониторинг VRAM видеокарты
        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_reserved() / (1024 ** 3)
            items["VRAM"] = f"{vram_gb:.2f}GB"

        return items


class Phase2AdapterCheckpointCallback(Callback):
    """
    Легковесный чекпоинтинг для Фазы 2:
      - Сохраняет ТОЛЬКО 39.06M параметров адаптеров (~78 МБ в bf16)
      - Исключает дамп замороженных базовых моделей RWKV-7 (1.5B) и K2-Horizon (0.9B)
      - Устраняет любые утечки ОЗУ/диска
    """
    def __init__(self, save_dir: str = "checkpoints/phase2", save_every: int = 500, avg_window: int = 50):
        super().__init__()
        self.save_dir = save_dir
        self.save_every = save_every
        self.avg_window = avg_window
        self.best_loss = float("inf")
        self.last_saved_step = -1
        self.last_best_step = -1
        self.loss_window: List[float] = []
        self.max_gate_window: List[float] = []
        os.makedirs(save_dir, exist_ok=True)

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        loss_val = None
        if trainer.callback_metrics and "loss/total" in trainer.callback_metrics:
            val = trainer.callback_metrics["loss/total"]
            if val is not None:
                loss_val = val.item()
        elif trainer.callback_metrics and "loss" in trainer.callback_metrics:
            val = trainer.callback_metrics["loss"]
            if val is not None:
                loss_val = val.item()
        elif isinstance(outputs, dict) and "loss" in outputs:
            loss_val = outputs["loss"].item() * trainer.accumulate_grad_batches

        if loss_val is not None:
            self.loss_window.append(loss_val)
            if len(self.loss_window) > self.avg_window:
                self.loss_window.pop(0)

        if trainer.callback_metrics and "gates/max_abs_tanh" in trainer.callback_metrics:
            mg = trainer.callback_metrics["gates/max_abs_tanh"]
            if mg is not None:
                self.max_gate_window.append(mg.item())
                if len(self.max_gate_window) > self.avg_window:
                    self.max_gate_window.pop(0)

        step = trainer.global_step
        if step <= 0:
            return

        avg_loss = sum(self.loss_window) / len(self.loss_window) if self.loss_window else loss_val
        avg_max_gate = sum(self.max_gate_window) / len(self.max_gate_window) if self.max_gate_window else 0.0

        # Периодическое сохранение раз в save_every шагов
        if step % self.save_every == 0 and step != self.last_saved_step:
            self.last_saved_step = step
            save_path = os.path.join(self.save_dir, f"phase2_adapter_step_{step:05d}.pt")
            self._save_adapter(pl_module, step, avg_loss, save_path, avg_max_gate=avg_max_gate)

        # Сохранение лучшего чекпоинта по скользящему среднему лосса (после накопления полного окна avg_window=50)
        if (
            step != self.last_best_step
            and avg_loss is not None
            and len(self.loss_window) >= self.avg_window
            and avg_loss < self.best_loss
        ):
            self.best_loss = avg_loss
            self.last_best_step = step
            best_path = os.path.join(self.save_dir, "phase2_adapter_best.pt")
            self._save_adapter(pl_module, step, avg_loss, best_path, avg_max_gate=avg_max_gate)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        step = trainer.global_step
        loss_val = trainer.callback_metrics.get("loss", None)
        if loss_val is not None and hasattr(loss_val, "item"):
            loss_val = loss_val.item()
        final_path = os.path.join(self.save_dir, "phase2_adapter_final.pt")
        self._save_adapter(pl_module, step, loss_val, final_path)

    def _save_adapter(self, pl_module: pl.LightningModule, step: int, loss: Optional[float], path: str, avg_max_gate: Optional[float] = None):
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
        gate_info = f", AvgMaxGate({self.avg_window}): {avg_max_gate:.4f}" if avg_max_gate is not None else ""
        print(f"\n[Checkpoint Phase 2] Сохранены веса адаптеров (39.06M) -> {path} (AvgLoss({self.avg_window}): {loss:.4f}{gate_info} на шаге {step})")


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
        step = trainer.global_step + getattr(pl_module, "step_offset", 0)
        if step <= 0 or step % self.report_every != 0 or step == self.last_report_step:
            return

        self.last_report_step = step
        metrics = trainer.callback_metrics

        loss_v = metrics.get("loss/total", metrics.get("01_loss/train_total", metrics.get("loss", None)))
        ce_v = metrics.get("loss/cross_entropy", metrics.get("ce", loss_v))
        norm_v = metrics.get("loss/norm_penalty", None)
        gate_v = metrics.get("gate", metrics.get("gates/mean_abs_tanh", None))
        max_gate_v = metrics.get("gates/max_abs_tanh", gate_v)
        top1_v = metrics.get("top1", metrics.get("accuracy/top1", None))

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
        vram_gb = torch.cuda.memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0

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


class Phase2RichLoggerCallback(Callback):
    """
    Быстрая диагностика TensorBoard (без тяжёлой авторегрессии):
      - Раз в diag_every (100) шагов: Топ-10 ошибок ('уверенные галлюцинации') и MD-теплокарта лосса
      - Раз в plot_every (250) шагов: профиль лосса по позициям 0..512 и 4 коротких снайпер-промпта (12 tok)
    """
    def __init__(self, tokenizer=None, diag_every: int = 100, plot_every: int = 250):
        super().__init__()
        self.tokenizer = tokenizer
        self.diag_every = diag_every
        self.plot_every = plot_every
        self.last_diag_step = -1
        self.last_plot_step = -1
        self.sniper_prompts = [
            ("User: What is 17 + 28?\n\nAssistant: <think></think>\n", "45"),
            ("User: Solve for x: 3x + 7 = 22.\n\nAssistant: <think></think>\n", "5"),
            ("User: How many positive divisors does 12 have?\n\nAssistant: <think></think>\n", "6"),
            ("User: What is 15 * 4?\n\nAssistant: <think></think>\n", "60"),
        ]

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        step = trainer.global_step + getattr(pl_module, "step_offset", 0)
        if step <= 0 or self.tokenizer is None or not hasattr(trainer, "logger") or trainer.logger is None:
            return
        writer = getattr(trainer.logger, "experiment", None)
        if writer is None:
            return

        diag = getattr(pl_module, "_last_diag", None)

        # 1. Быстрая текстовая диагностика по готовому forward (0 генерации)
        if step % self.diag_every == 0 and step != self.last_diag_step and diag is not None:
            self.last_diag_step = step
            self._log_hardest_and_heatmap(writer, step, diag)

        # 2. Кривая позиционного лосса + короткие снайперские промпты
        if step % self.plot_every == 0 and step != self.last_plot_step:
            self.last_plot_step = step
            if diag is not None:
                self._log_position_profile(writer, step, diag)
            self._log_sniper_prompts(writer, step, pl_module)

    def _safe_decode(self, tok_id: int) -> str:
        try:
            s = self.tokenizer.decode([int(tok_id)], skip_special_tokens=False)
            return s.replace("\n", "\\n").replace("|", "\\|").replace("`", "'")
        except Exception:
            return f"<{tok_id}>"

    def _log_hardest_and_heatmap(self, writer, step: int, diag: Dict[str, Any]):
        try:
            losses = diag["losses"]
            tokens = diag["tokens"]
            targets = diag["targets"]
            last_logits = diag["last_logits_0"]
            offset_last = len(losses) - last_logits.shape[0]

            # Топ-10 самых дорогих ошибок по последнему чанку (где есть логиты)
            last_losses = losses[offset_last:]
            last_targets = targets[offset_last:]
            valid = last_targets != -100
            if valid.any():
                masked_losses = last_losses.clone()
                masked_losses[~valid] = -1.0
                top_vals, top_pos = torch.topk(masked_losses, k=min(10, int(valid.sum().item())))

                rows = ["| # | Контекст | Ожидалось (P%) | Выбрано моделью (P%) | Loss |", "|:---:|:---|:---|:---|:---:|"]
                for rank_i, pos in enumerate(top_pos.tolist(), 1):
                    g_pos = offset_last + pos
                    ctx_ids = tokens[max(0, g_pos - 10) : g_pos + 1].tolist()
                    ctx_str = self.tokenizer.decode(ctx_ids, skip_special_tokens=False).replace("\n", "\\n").replace("|", "\\|")
                    exp_id = int(last_targets[pos].item())
                    probs = torch.softmax(last_logits[pos].float(), dim=-1)
                    exp_p = probs[exp_id].item() * 100.0
                    pred_id = int(probs.argmax().item())
                    pred_p = probs[pred_id].item() * 100.0
                    rows.append(
                        f"| {rank_i} | `...{ctx_str[-45:]}` | `{self._safe_decode(exp_id)}` ({exp_p:.2f}%) | "
                        f"`{self._safe_decode(pred_id)}` ({pred_p:.1f}%) | {top_vals[rank_i-1].item():.2f} |"
                    )
                writer.add_text("diag/hardest_tokens", "\n".join(rows), global_step=step)

                # Внутритекстовая тепловая карта по последнему чанку (первые 80 токенов)
                md_parts = []
                limit = min(80, last_logits.shape[0])
                for p in range(limit):
                    tid = int(last_targets[p].item())
                    if tid == -100:
                        continue
                    w = self._safe_decode(tid)
                    lv = float(last_losses[p].item())
                    if lv < 0.5:
                        md_parts.append(w)
                    elif lv < 2.0:
                        md_parts.append(f"*{w}*")
                    elif lv < 4.5:
                        md_parts.append(f"**{w}**")
                    else:
                        pred_w = self._safe_decode(int(last_logits[p].argmax().item()))
                        md_parts.append(f"`{w}[->{pred_w}]`")
                writer.add_text("diag/token_loss_heatmap", " ".join(md_parts), global_step=step)
        except Exception:
            pass

    def _log_position_profile(self, writer, step: int, diag: Dict[str, Any]):
        try:
            losses = diag["losses"].float().numpy()
            valid_mask = (diag["targets"].numpy() != -100)
            losses = losses * valid_mask
            # Сглаживание окном 8
            win = 8
            if len(losses) < win:
                return
            import numpy as np
            smoothed = np.convolve(losses, np.ones(win) / win, mode="valid")
            fig, ax = plt.subplots(figsize=(9, 3.5), dpi=100)
            ax.plot(smoothed, color="#38bdf8", linewidth=1.4, label="Smoothed CE Loss (w=8)")
            # Отмечаем границы чанков (где срабатывает K2-Horizon)
            pos = 0
            for idx_c, cl in enumerate(diag["chunk_lens"][:-1]):
                pos += cl
                ax.axvline(x=pos, color="#ec4899", linestyle="--", alpha=0.7, label="K2 Sync" if idx_c == 0 else None)
            ax.set_title(f"Профиль позиционного лосса по окну TBPTT (Шаг {step})")
            ax.set_xlabel("Позиция токена")
            ax.set_ylabel("CE Loss")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(loc="upper right")
            fig.tight_layout()
            writer.add_figure("diag/position_loss_profile", fig, global_step=step)
            plt.close(fig)
        except Exception:
            pass

    def _log_sniper_prompts(self, writer, step: int, pl_module: pl.LightningModule):
        op_names = ["+", "-", "*", "/", "^", "sqrt", "log", "sign", "abs", "NOP"]
        try:
            hybrid = pl_module.hybrid
            train_rel_d = float(getattr(hybrid, "_last_arith_rel_delta", 0.0))
            train_cos_s = float(getattr(hybrid, "_last_arith_cos_sim", 0.0))
            was_training = hybrid.training
            hybrid.eval()
            device = pl_module.device

            rows = ["| Промпт | Ожидание | Генерация (шаг " + str(step) + ") | Декодировано ALU |", "|:---|:---:|:---|:---|"]
            prompts_to_run = list(self.sniper_prompts)
            if getattr(hybrid, "enable_arith_module", False):
                prompts_to_run.extend([
                    ("User: Calculate sqrt(144) and add 5\n\nAssistant: ", "17"),
                    ("User: What is 2^10 in decimal?\n\nAssistant: ", "1024"),
                    ("User: Evaluate abs(-37) + 13 =\n\nAssistant: ", "50"),
                    ("User: Compute 125 * 8 =\n\nAssistant: ", "1000"),
                ])
            with torch.no_grad():
                for prompt_txt, expected in prompts_to_run:
                    ids = self.tokenizer.encode(prompt_txt, add_special_tokens=False)
                    inp = torch.tensor([ids], device=device, dtype=torch.long)
                    logits, states, _, _, hiddens = hybrid.rwkv(idx=inp, states=None, return_layer_hiddens=True)
                    states, _ = hybrid.forward_chunk_knowledge(
                        current_states=states,
                        layer_hiddens=hiddens,
                        disable_knowledge_bank=False,
                    )
                    gen_ids = []
                    alu_calls: List[str] = []
                    for _ in range(48):
                        tok = int(torch.argmax(logits[0, -1, :]).item())
                        if tok == 0:
                            break
                        gen_ids.append(tok)
                        nxt = torch.tensor([[tok]], device=device, dtype=torch.long)
                        if getattr(hybrid, "enable_arith_module", False):
                            from src.arith_module import generate_step_with_arith
                            logits, states, trig = generate_step_with_arith(hybrid, nxt, states)
                            if int(trig) > 0:
                                ext = getattr(hybrid, "_last_arith_extracted", None)
                                if ext is not None:
                                    op_id = int(ext["op_logits"][0].argmax().item())
                                    op_s = op_names[op_id] if 0 <= op_id < len(op_names) else "?"
                                    a_v = float(ext["a"]["value_f64"][0].item())
                                    b_v = float(ext["b"]["value_f64"][0].item())
                                    y_v = float(ext["y_f64"][0].item())
                                    tok_s = self.tokenizer.decode([tok], skip_special_tokens=False).replace("\n", "\\n")
                                    if op_s == "NOP":
                                        alu_calls.append(f"`[{tok_s}] NOP`")
                                    elif op_s in ("sqrt", "log", "sign", "abs"):
                                        alu_calls.append(f"`[{tok_s}] {op_s}({a_v:.4g})={y_v:.4g}`")
                                    else:
                                        alu_calls.append(f"`[{tok_s}] {a_v:.4g}{op_s}{b_v:.4g}={y_v:.4g}`")
                        else:
                            logits, states, _, _, _ = hybrid.rwkv(idx=nxt, states=states, return_layer_hiddens=False)
                    gen_str = self.tokenizer.decode(gen_ids, skip_special_tokens=False).replace("\n", "\\n").replace("|", "\\|")
                    alu_col = "; ".join(alu_calls) if alu_calls else "—"
                    p_short = prompt_txt.split("\n\n")[0].replace("User: ", "")
                    rows.append(f"| `{p_short}` | `{expected}` | `{gen_str}` | {alu_col} |")
            if getattr(hybrid, "enable_arith_module", False) and getattr(hybrid, "arith_module", None) is not None:
                a_tanh = torch.tanh(hybrid.arith_module.reinjection.alpha.detach().float())
                rows.append(
                    f"\n**Arith Reinjection @ step {step}:** "
                    f"`|tanh(alpha)| mean={a_tanh.abs().mean().item():.4f} (max={a_tanh.abs().max().item():.4f})` | "
                    f"`rel_delta={train_rel_d:.4f}` | `batch_cos_sim={train_cos_s:.3f}`"
                )
            writer.add_text("diag/sniper_prompts", "\n".join(rows), global_step=step)
            if was_training:
                hybrid.train()
        except Exception:
            pass
