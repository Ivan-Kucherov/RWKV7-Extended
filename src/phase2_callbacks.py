# src\phase2_callbacks.py
# phase2_callbacks.py
# =============================================================================
# LIGHTNING CALLBACKS ДЛЯ ФАЗЫ 2 (v2.1): ПРОГРЕСС-БАР, ЧЕКПОИНТЫ И АУДИТ ТЕКСТОВ
# =============================================================================
import glob
import inspect
import os
import shutil
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, TQDMProgressBar


def _atomic_save(payload: Dict[str, Any], path: str) -> bool:
    tmp = path + ".tmp"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return True
    except Exception as save_err:
        free_gb = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free / (1024 ** 3)
        print(f"\n[Warn Checkpoint Phase 2] Не удалось сохранить {path} (free={free_gb:.2f} GiB): {save_err}", flush=True)
        return False
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


class Phase2DetailedProgressBar(TQDMProgressBar):
    """Прогресс-бар Фазы 2 v2.1: Loss, CE, s_gap, Gate, SANE clip%, Top-1, RAM, VRAM."""

    def __init__(self, refresh_rate: int = 1):
        super().__init__(refresh_rate=refresh_rate)

    def get_metrics(self, trainer, pl_module):
        items = super().get_metrics(trainer, pl_module)
        items.pop("v_num", None)

        for k, fmt in (
            ("top1", "{:.1f}%"),
            ("gate", "{:.3f}"),
            ("s_gap", "{:+.4f}"),
            ("clip", "{:.1f}%"),
        ):
            if k in items and isinstance(items[k], (int, float)):
                items[k] = fmt.format(items[k])

        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        items["RAM"] = f"{ram_mb:.0f}MB"
        if torch.cuda.is_available():
            items["VRAM"] = f"{torch.cuda.memory_reserved() / (1024 ** 3):.2f}GB"
        return items


class Phase2AdapterCheckpointCallback(Callback):
    """
    Атомарный чекпоинтинг Фазы 2 v2.1:
      - Сохраняет ТОЛЬКО обучаемые адаптеры (ukb, memory_probes, query_proj, rwkv_lora, rosa/engram)
      - Не дампит замороженные RWKV-7 (1.5B) и K2-Horizon (0.9B)
      - Периодический чекпоинт (каждые save_every шагов + каждые 30 мин), best и final/last
    """

    def __init__(self, save_dir: str = "checkpoints/phase2_v2", save_every: int = 500, avg_window: int = 50):
        super().__init__()
        self.save_dir = save_dir
        self.save_every = save_every
        self.avg_window = avg_window
        self.best_loss = float("inf")
        self.last_saved_step = -1
        self.last_best_step = -1
        self.last_time_save = time.monotonic()
        self.loss_window: List[float] = []
        os.makedirs(save_dir, exist_ok=True)

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        metrics = trainer.callback_metrics
        loss_val = None
        for key in ("loss/cross_entropy", "loss/total", "loss"):
            if key in metrics and metrics[key] is not None:
                loss_val = float(metrics[key].item())
                break

        if loss_val is not None:
            self.loss_window.append(loss_val)
            if len(self.loss_window) > self.avg_window:
                self.loss_window.pop(0)

        step = trainer.global_step
        if step <= 0:
            return

        avg_loss = sum(self.loss_window) / len(self.loss_window) if self.loss_window else loss_val

        # По шагам (с копированием last и авто-ротацией последних 5 чекпоинтов)
        if step % self.save_every == 0 and step != self.last_saved_step:
            self.last_saved_step = step
            step_path = os.path.join(self.save_dir, f"phase2_adapter_step_{step:05d}.pt")
            if self._save_adapter(pl_module, step, avg_loss, step_path):
                last_path = os.path.join(self.save_dir, "phase2_adapter_last.pt")
                last_tmp = last_path + ".tmp"
                try:
                    shutil.copyfile(step_path, last_tmp)
                    os.replace(last_tmp, last_path)
                except Exception as cp_err:
                    print(f"\n[Warn Checkpoint Phase 2] Не удалось обновить {last_path}: {cp_err}", flush=True)
                finally:
                    if os.path.exists(last_tmp):
                        try:
                            os.remove(last_tmp)
                        except OSError:
                            pass
                try:
                    step_files = sorted(glob.glob(os.path.join(self.save_dir, "phase2_adapter_step_*.pt")))
                    if len(step_files) > 5:
                        for old_f in step_files[:-5]:
                            os.remove(old_f)
                except Exception:
                    pass

        # По времени (раз в 30 минут с перезаписью)
        now = time.monotonic()
        if (now - self.last_time_save) >= 1800.0:
            self.last_time_save = now
            self._save_adapter(pl_module, step, avg_loss, os.path.join(self.save_dir, "phase2_adapter_periodic.pt"))

        # Лучший по скользящему среднему CE (с порогом -0.002 и паузой >= 25 шагов)
        best_ready = (self.last_best_step < 0) or ((step - self.last_best_step) >= 25)
        if best_ready and avg_loss is not None and len(self.loss_window) >= self.avg_window and avg_loss < (self.best_loss - 0.002):
            if self._save_adapter(pl_module, step, avg_loss, os.path.join(self.save_dir, "phase2_adapter_best.pt")):
                self.best_loss = avg_loss
                self.last_best_step = step

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        step = trainer.global_step
        avg_loss = sum(self.loss_window) / len(self.loss_window) if self.loss_window else None
        self._save_adapter(pl_module, step, avg_loss, os.path.join(self.save_dir, "phase2_adapter_last.pt"))

    def _save_adapter(
        self,
        pl_module: pl.LightningModule,
        step: int,
        loss: Optional[float],
        path: str,
        quiet: bool = False,
    ) -> None:
        h = pl_module.hybrid
        payload: Dict[str, Any] = {
            "step": int(step),
            "loss": float(loss) if loss is not None else None,
            "phase": "2_v2.1",
            "ukb_v2": bool(getattr(pl_module, "use_ukb_v2", True)),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_names = ("memory_probes", "query_proj", "ukb", "memory_bus") if getattr(pl_module, "use_ukb_v2", True) else (
            "memory_probes", "query_proj", "ukb", "memory_bus", "perceiver", "cross_attn", "state_reinjection"
        )
        for name in save_names:
            mod = getattr(h, name, None)
            if mod is not None:
                payload[name] = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        if hasattr(pl_module, "get_lora_state_dict"):
            lora_sd = pl_module.get_lora_state_dict()
            if lora_sd:
                payload["rwkv_lora"] = lora_sd
        if hasattr(h.rwkv, "mac_readouts") and len(h.rwkv.mac_readouts) > 0:
            payload["rwkv_mac_readouts"] = {k: v.detach().cpu().clone() for k, v in h.rwkv.mac_readouts.state_dict().items()}
        if getattr(h.rwkv, "ds_msh", None) is not None:
            payload["rwkv_ds_msh"] = {k: v.detach().cpu().clone() for k, v in h.rwkv.ds_msh.state_dict().items()}
        if getattr(h.rwkv, "pointer_head", None) is not None:
            payload["rwkv_pointer_head"] = {k: v.detach().cpu().clone() for k, v in h.rwkv.pointer_head.state_dict().items()}
        wg_sd = getattr(pl_module, "_saved_write_gate_sd", None)
        if wg_sd is not None:
            payload["write_salience_gate"] = wg_sd

        ok = _atomic_save(payload, path)
        if ok and not quiet:
            l_str = f"{loss:.4f}" if loss is not None else "N/A"
            print(f"\n[Checkpoint Phase 2 v2.1] -> {path} (AvgCE={l_str}, step={step})", flush=True)
        return ok


class Phase2GateMonitorCallback(Callback):
    """Ведение Markdown-журнала и графика кривых Loss / Shuffle-Gap / UKB Gate."""

    def __init__(self, log_dir: str = "logs/phase2_v2", report_every: int = 50):
        super().__init__()
        self.log_dir = log_dir
        self.report_every = report_every
        self.progress_file = os.path.join(log_dir, "progress.md")
        self.plot_file = os.path.join(log_dir, "phase2_curves.png")
        os.makedirs(log_dir, exist_ok=True)

        self.steps_history: List[int] = []
        self.loss_history: List[float] = []
        self.ce_history: List[float] = []
        self.sgap_history: List[float] = []
        self.last_report_step = -1

        if not os.path.exists(self.progress_file):
            with open(self.progress_file, "w", encoding="utf-8") as f:
                f.write("# Прогресс обучения Фазы 2 (UKB v2.1 + Dual-LoRA)\n\n")
                f.write(f"- **Старт**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write("| Шаг | Loss | CE | ShufGap | BusGate | SANE Clip | Top-1 | VRAM | RAM |\n")
                f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        step = trainer.global_step
        if step <= 0 or (step != 1 and step % self.report_every != 0) or step == self.last_report_step:
            return
        self.last_report_step = step
        m = trainer.callback_metrics

        def _f(key: str, default: float = 0.0) -> float:
            v = m.get(key)
            if v is None:
                return default
            return float(v.item()) if hasattr(v, "item") else float(v)

        l_val = _f("loss/total", _f("loss"))
        c_val = _f("loss/cross_entropy", _f("ce", l_val))
        sg_val = _f("03_ukb/shuf_gap_nats", _f("s_gap"))
        g_val = _f("03_ukb/bus_gate", _f("gate"))
        clip_val = _f("03_ukb/sane_clip_frac") * 100.0
        t1_val = _f("top1")
        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        vram_gb = torch.cuda.memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0

        with open(self.progress_file, "a", encoding="utf-8") as f:
            f.write(
                f"| {step} | {l_val:.4f} | {c_val:.4f} | {sg_val:+.4f} | {g_val:.3f} | "
                f"{clip_val:.1f}% | {t1_val:.1f}% | {vram_gb:.2f}G | {ram_mb:.0f}M |\n"
            )
            f.flush()

        self.steps_history.append(step)
        self.loss_history.append(l_val)
        self.ce_history.append(c_val)
        self.sgap_history.append(sg_val)
        if len(self.steps_history) > 1:
            self._update_plot()

    def _update_plot(self):
        try:
            fig, ax1 = plt.subplots(figsize=(10, 4.8), dpi=110)
            ax1.set_xlabel("Global Step")
            ax1.set_ylabel("Loss / CE", color="tab:blue")
            ax1.plot(self.steps_history, self.loss_history, label="Total Loss", color="tab:blue", linewidth=1.5)
            ax1.plot(self.steps_history, self.ce_history, label="CE Loss", color="tab:cyan", linestyle="--")
            ax1.tick_params(axis="y", labelcolor="tab:blue")
            ax1.grid(True, linestyle=":", alpha=0.6)

            ax2 = ax1.twinx()
            ax2.set_ylabel("Shuffle CE Gap (nats)", color="tab:green")
            ax2.plot(self.steps_history, self.sgap_history, label="ShufGap", color="tab:green", linewidth=1.8)
            ax2.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
            ax2.tick_params(axis="y", labelcolor="tab:green")

            plt.title("Фаза 2 v2.1: Сходимость CE и реальный выигрыш от K2 (Shuffle Gap)")
            fig.tight_layout()
            plt.savefig(self.plot_file)
            plt.close(fig)
        except Exception:
            pass


class Phase2RichLoggerCallback(Callback):
    """
    Полная текстовая и визуальная диагностика Фазы 2 v2.1:
      - Каждые diag_every (100) шагов:
          * diag/hardest_tokens — топ-10 самых дорогих ошибок модели
          * diag/token_loss_heatmap — теплокарта ошибок по тексту
      - Каждые plot_every (250) шагов:
          * diag/position_loss_profile — профиль CE по 512 токенам с линиями синка UKB
          * diag/batch_text_audit — реальный пример из батча: Префикс -> Эталон vs UKB vs Solo
          * diag/sniper_math_compare — математика: Hybrid UKB vs Shuffled K2 vs Solo RWKV
          * diag/sniper_memory_compare — память (babilong-стиль): Hybrid UKB vs Solo RWKV
          * Запись всех текстов в logs/phase2_v2/<exp>/generations_audit.md
    """

    def __init__(self, tokenizer=None, diag_every: int = 100, plot_every: int = 250):
        super().__init__()
        self.tokenizer = tokenizer
        self.diag_every = diag_every
        self.plot_every = plot_every
        self.last_diag_step = -1
        self.last_plot_step = -1

        self.math_prompts: List[Tuple[str, str]] = [
            ("Problem: Find all real numbers x such that x^2 - 7x + 12 = 0.\nSolution:", "x = 3 or x = 4"),
            ("Problem: Compute the sum of the first 10 terms of an arithmetic sequence with first term 3 and common difference 4.\nSolution:", "210"),
            ("Problem: Solve for x: 3x + 7 = 22.\nSolution:", "x = 5"),
            ("Problem: How many positive divisors does 36 have?\nSolution:", "9"),
        ]
        self.memory_prompts: List[Tuple[str, str]] = [
            (
                "Daniel went to the kitchen. Sandra picked up the apple in the garden. "
                "Mary moved to the hallway. Daniel grabbed the key and walked to the office. "
                "John went to the bedroom. Sandra dropped the apple in the hallway.\n"
                "Question: Where is the apple?\nAnswer:",
                "hallway",
            ),
            (
                "The secret access code for Vault Alpha is 7492. "
                "Earlier today, the technician inspected the cooling fans and logged a normal temperature of 21 degrees. "
                "After lunch, the team reviewed the quarterly budget and updated the schedule for next Monday.\n"
                "Question: What is the secret access code for Vault Alpha?\nAnswer:",
                "7492",
            ),
        ]

    def _audit_file(self, trainer: pl.Trainer) -> Optional[str]:
        log_dir = getattr(trainer.logger, "log_dir", None) if trainer.logger else None
        if not log_dir:
            return None
        os.makedirs(log_dir, exist_ok=True)
        return os.path.join(log_dir, "generations_audit.md")

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        step = trainer.global_step
        if step <= 0 or self.tokenizer is None or trainer.logger is None:
            return
        writer = getattr(trainer.logger, "experiment", None)
        if writer is None:
            return

        diag = getattr(pl_module, "_last_diag", None)

        if (step == 1 or step % self.diag_every == 0) and step != self.last_diag_step and diag is not None:
            self.last_diag_step = step
            self._log_hardest_and_heatmap(writer, step, diag)

        if (step == 1 or step % self.plot_every == 0) and step != self.last_plot_step:
            self.last_plot_step = step
            md_sections: List[str] = [f"## Шаг {step} ({datetime.now().strftime('%H:%M:%S')})\n"]
            if diag is not None:
                self._log_position_profile(writer, step, diag)
                batch_md = self._log_batch_text_audit(writer, step, pl_module, diag)
                if batch_md:
                    md_sections.append(batch_md)

            use_shuf = not getattr(pl_module, "disable_k2", False)
            math_md = self._log_compare_prompts(
                writer, step, pl_module, self.math_prompts, "diag/sniper_math_compare", "Математика (Memory v3 / UKB)", with_shuffled=use_shuf
            )
            mem_md = self._log_compare_prompts(
                writer, step, pl_module, self.memory_prompts, "diag/sniper_memory_compare", "Память (ROSA / Engram / UKB)", with_shuffled=False
            )
            if math_md:
                md_sections.append(math_md)
            if mem_md:
                md_sections.append(mem_md)

            audit_path = self._audit_file(trainer)
            if audit_path and len(md_sections) > 1:
                with open(audit_path, "a", encoding="utf-8") as f:
                    f.write("\n".join(md_sections) + "\n---\n\n")

    def _safe_decode(self, tok_id: int) -> str:
        try:
            s = self.tokenizer.decode([int(tok_id)], skip_special_tokens=False)
            s = s.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t").replace("|", "\\|").replace("`", "'")
            return "".join(ch if ord(ch) >= 32 else f"\\x{ord(ch):02x}" for ch in s)
        except Exception:
            return f"<{tok_id}>"

    @staticmethod
    def _clean_md(s: str, limit: int = 240) -> str:
        s = " ".join(s.replace("\r", " ").replace("\n", " ↵ ").replace("|", "\\|").replace("`", "'").split())
        return (s[:limit] + "…") if len(s) > limit else s

    def _greedy_generate(
        self,
        pl_module: pl.LightningModule,
        prompt_ids: torch.Tensor,
        mode: str = "ukb",
        max_new_tokens: int = 44,
    ) -> str:
        """
        Генерация без изменения dtype параметров:
          - mode='ukb'   : префилл + синк UKB v2.1 (реальный K2) + greedy
          - mode='shuf'  : префилл + синк UKB с нулевым/чужим o_bank + greedy
          - mode='solo'  : чистая RWKV-7 без вызова K2/UKB + greedy
        """
        hybrid = pl_module.hybrid
        device = pl_module.device
        inp = prompt_ids.to(device=device, dtype=torch.long)

        if hasattr(hybrid.rwkv, "clear_mac_context"):
            hybrid.rwkv.clear_mac_context()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            init_st = hybrid.rwkv.get_initial_states(inp.shape[0], device, dtype=torch.bfloat16)
            for st in init_st:
                st["att"]["att"] = st["att"]["att"].float()
            logits, states, _, _, hiddens = hybrid.rwkv(
                idx=inp, states=init_st, return_layer_hiddens=True, compute_logits=True
            )
            chunk_means = getattr(hybrid.rwkv, "_last_chunk_means", None)

            if mode in ("ukb", "shuf") and getattr(pl_module, "use_ukb_v2", False) and getattr(hybrid, "ukb", None) is not None:
                if mode == "shuf":
                    # Шумовой чужой o_bank для честной проверки влияния K2 на одиночном промпте
                    k2p = hybrid.ukb.plugins["k2_horizon"]
                    r_all, u_bus, b_log = hybrid.ukb.build_request_from_states(states, hiddens, chunk_means)
                    e_soft = k2p.encode_soft_prompt(u_bus)
                    o_real, _ = k2p.knowledge_bank(inputs_embeds=e_soft)
                    o_fake = torch.randn_like(o_real) * o_real.float().std().clamp_min(1e-3).to(dtype=o_real.dtype)
                    states, _ = hybrid.ukb.forward_chunk(
                        current_states=states,
                        layer_hiddens=hiddens,
                        chunk_means=chunk_means,
                        disable_memory_bus=getattr(pl_module, "disable_legacy_memory", True),
                        plugin_o_bank_overrides={"k2_horizon": o_fake},
                        precomputed_request=(r_all, u_bus, b_log),
                    )
                else:
                    states, _ = hybrid.ukb.forward_chunk(
                        current_states=states,
                        layer_hiddens=hiddens,
                        chunk_means=chunk_means,
                        disable_plugins=getattr(pl_module, "disable_k2", False),
                        memory_bus=getattr(hybrid, "memory_bus", None),
                        disable_memory_bus=getattr(pl_module, "disable_legacy_memory", True),
                    )
            elif mode == "ukb" and hasattr(hybrid, "forward_chunk_knowledge"):
                sig = inspect.signature(hybrid.forward_chunk_knowledge).parameters
                kw: Dict[str, Any] = {"current_states": states, "layer_hiddens": hiddens, "disable_knowledge_bank": False}
                if "chunk_means" in sig:
                    kw["chunk_means"] = chunk_means
                states, _ = hybrid.forward_chunk_knowledge(**kw)

            gen_ids: List[int] = []
            for _ in range(max_new_tokens):
                tok = int(torch.argmax(logits[0, -1, :]).item())
                if tok == 0 or (self.tokenizer.eos_token_id is not None and tok == self.tokenizer.eos_token_id):
                    break
                gen_ids.append(tok)
                nxt = torch.tensor([[tok]], device=device, dtype=torch.long)
                logits, states, _, _, _ = hybrid.rwkv(
                    idx=nxt, states=states, return_layer_hiddens=False, compute_logits=True
                )

        if hasattr(hybrid.rwkv, "clear_mac_context"):
            hybrid.rwkv.clear_mac_context()
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

    def _log_batch_text_audit(self, writer, step: int, pl_module: pl.LightningModule, diag: Dict[str, Any]) -> str:
        try:
            chunks = diag.get("chunk_0_tokens")
            if not chunks or len(chunks) < 2:
                return ""
            was_train = pl_module.hybrid.training
            pl_module.hybrid.eval()
            if getattr(pl_module, "k2_model", None) is not None:
                pl_module.k2_model.eval()

            prefix_ids = torch.cat(chunks[:-1], dim=1)
            gt_ids = chunks[-1][0]
            pre_txt = self.tokenizer.decode(prefix_ids[0].tolist(), skip_special_tokens=True)
            gt_txt = self.tokenizer.decode(gt_ids.tolist(), skip_special_tokens=True)

            ukb_txt = self._greedy_generate(pl_module, prefix_ids, mode="ukb", max_new_tokens=48)
            solo_txt = self._greedy_generate(pl_module, prefix_ids, mode="solo", max_new_tokens=48)

            if was_train:
                pl_module.hybrid.train()
                if getattr(pl_module, "k2_model", None) is not None:
                    pl_module.k2_model.eval()

            ud = diag.get("ukb_diag", {})
            dom = diag.get("domain_0", "math")
            md = (
                f"### Аудит реального примера из батча (домен: `{dom}`)\n"
                f"- **UKB:** `bus_gate={ud.get('bus_gate', 0):.3f}` | `router={ud.get('router', 0):.3f}` | "
                f"`conf={ud.get('conf', 0):.3f}` | `sane_clip={ud.get('sane_clip', 0)*100:.1f}%` | `shuf_gap={ud.get('shuf_gap', 0):+.4f}`\n\n"
                f"**Контекст (хвост префикса):**\n> `{self._clean_md(pre_txt[-320:], 320)}`\n\n"
                f"| Источник | Продолжение |\n|:---|:---|\n"
                f"| **Эталон (Ground Truth)** | `{self._clean_md(gt_txt, 220)}` |\n"
                f"| **Hybrid (Memory v3 / UKB)** | `{self._clean_md(ukb_txt, 220)}` |\n"
                f"| **Solo RWKV (без шины)** | `{self._clean_md(solo_txt, 220)}` |\n"
            )
            writer.add_text("diag/batch_text_audit", md, global_step=step)
            return md
        except Exception:
            return ""

    def _log_compare_prompts(
        self,
        writer,
        step: int,
        pl_module: pl.LightningModule,
        prompts: List[Tuple[str, str]],
        tag: str,
        title: str,
        with_shuffled: bool = True,
    ) -> str:
        try:
            was_train = pl_module.hybrid.training
            pl_module.hybrid.eval()
            if getattr(pl_module, "k2_model", None) is not None:
                pl_module.k2_model.eval()

            if with_shuffled:
                rows = [
                    f"### {title} (шаг {step})",
                    "| Задача | Эталон | Hybrid (UKB + K2) | Shuffled / Noise K2 | Solo RWKV (без K2) |",
                    "|:---|:---:|:---|:---|:---|",
                ]
            else:
                rows = [
                    f"### {title} (шаг {step})",
                    "| Задача | Эталон | Hybrid (Memory v3 / UKB) | Solo RWKV |",
                    "|:---|:---:|:---|:---|",
                ]

            for prompt_txt, expected in prompts:
                ids = self.tokenizer.encode(prompt_txt, add_special_tokens=False)
                inp = torch.tensor([ids], dtype=torch.long)
                out_ukb = self._greedy_generate(pl_module, inp, mode="ukb", max_new_tokens=40)
                out_solo = self._greedy_generate(pl_module, inp, mode="solo", max_new_tokens=40)
                p_short = self._clean_md(prompt_txt.replace("Problem: ", "").replace("\nSolution:", ""), 95)

                if with_shuffled:
                    out_shuf = self._greedy_generate(pl_module, inp, mode="shuf", max_new_tokens=40)
                    rows.append(
                        f"| `{p_short}` | `{expected}` | `{self._clean_md(out_ukb, 120)}` | "
                        f"`{self._clean_md(out_shuf, 120)}` | `{self._clean_md(out_solo, 120)}` |"
                    )
                else:
                    rows.append(
                        f"| `{p_short}` | `{expected}` | `{self._clean_md(out_ukb, 120)}` | `{self._clean_md(out_solo, 120)}` |"
                    )

            if was_train:
                pl_module.hybrid.train()
                if getattr(pl_module, "k2_model", None) is not None:
                    pl_module.k2_model.eval()

            md = "\n".join(rows) + "\n"
            writer.add_text(tag, md, global_step=step)
            return md
        except Exception:
            return ""

    def _log_hardest_and_heatmap(self, writer, step: int, diag: Dict[str, Any]):
        try:
            losses = diag["losses"]
            tokens = diag["tokens"]
            targets = diag["targets"]
            last_logits = diag["last_logits_0"]
            offset_last = len(losses) - last_logits.shape[0]

            last_losses = losses[offset_last:]
            last_targets = targets[offset_last:]
            valid = last_targets != -100
            if not valid.any():
                return

            masked_losses = last_losses.clone()
            masked_losses[~valid] = -1.0
            top_vals, top_pos = torch.topk(masked_losses, k=min(10, int(valid.sum().item())))

            rows = [
                "| # | Контекст | Ожидалось (P%) | Выбрано моделью (P%) | Loss |",
                "|:---:|:---|:---|:---|:---:|",
            ]
            for rank_i, pos in enumerate(top_pos.tolist(), 1):
                g_pos = offset_last + pos
                ctx_ids = tokens[max(0, g_pos - 10) : g_pos + 1].tolist()
                raw_ctx = self.tokenizer.decode(ctx_ids, skip_special_tokens=False)
                raw_ctx = raw_ctx.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t").replace("|", "\\|").replace("`", "'")
                ctx_str = "".join(ch if ord(ch) >= 32 else f"\\x{ord(ch):02x}" for ch in raw_ctx)
                exp_id = int(last_targets[pos].item())
                probs = torch.softmax(last_logits[pos].float(), dim=-1)
                exp_p = probs[exp_id].item() * 100.0
                pred_id = int(probs.argmax().item())
                pred_p = probs[pred_id].item() * 100.0
                rows.append(
                    f"| {rank_i} | `...{ctx_str[-45:]}` | `{self._safe_decode(exp_id)}` ({exp_p:.2f}%) | "
                    f"`{self._safe_decode(pred_id)}` ({pred_p:.1f}%) | {top_vals[rank_i - 1].item():.2f} |"
                )
            writer.add_text("diag/hardest_tokens", "\n".join(rows), global_step=step)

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
            import numpy as np

            losses = diag["losses"].float().numpy()
            valid_mask = diag["targets"].numpy() != -100
            losses = losses * valid_mask
            win = 8
            if len(losses) < win:
                return
            smoothed = np.convolve(losses, np.ones(win) / win, mode="valid")
            fig, ax = plt.subplots(figsize=(9, 3.5), dpi=100)
            ax.plot(smoothed, color="#38bdf8", linewidth=1.4, label="Smoothed CE Loss (w=8)")
            pos = 0
            for idx_c, cl in enumerate(diag["chunk_lens"][:-1]):
                pos += cl
                ax.axvline(x=pos, color="#ec4899", linestyle="--", alpha=0.7, label="UKB v2.1 Sync" if idx_c == 0 else None)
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