# src\callbacks.py
# callbacks.py
# =============================================================================
# LIGHTNING CALLBACKS: ДЕТАЛЬНЫЙ ПРОГРЕСС-БАР И КАЧЕСТВЕННАЯ ОЦЕНКА
# =============================================================================
import os
import time
import copy
import textwrap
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

        if "gap" in items and isinstance(items["gap"], (int, float)):
            items["gap"] = f"{items['gap']:+.3f}"
        if "ro_gap" in items and isinstance(items["ro_gap"], (int, float)):
            items["ro_gap"] = f"{items['ro_gap']:+.3f}"

        # Мониторинг реальной VRAM видеокарты (reserved)
        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_reserved() / (1024 ** 3)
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
        self.test_expected = [
            "(x - 3)(x - 4) = 0 -> x = 3 or x = 4",
            "S_10 = 10/2 * (2*3 + 9*4) = 5 * 42 = 210"
        ]
        self.rwkv_tok = AutoTokenizer.from_pretrained(r"G:\models\RWKV7-G1k-1.5B-20260930", trust_remote_code=True)
        self.history_metrics = []
        self.last_eval_step = -1
        self.last_progress_step = -1
        self.last_plot_step = -1
        self.log_interval_sec = 45.0
        self.last_log_time = time.monotonic()
        self._cached_batch: Optional[Dict[str, torch.Tensor]] = None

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
                f.write("| Шаг | Loss | PPL | Acc (%) | Shuf Gap | LR | VRAM (GiB) | RAM (ОЗУ) |\n")
                f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        step = trainer.global_step
        if isinstance(batch, dict) and "rwkv_prefix_ids" in batch and batch["rwkv_prefix_ids"].shape[0] >= 2:
            self._cached_batch = {k: v.detach().cpu() for k, v in batch.items() if isinstance(v, torch.Tensor)}

        if step > 0 and step % self.eval_every == 0 and step != self.last_eval_step:
            self.last_eval_step = step
            self._run_eval_and_log(trainer, pl_module, step=step)

        now = time.monotonic()
        if step > 0 and step != self.last_progress_step and (now - self.last_log_time >= self.log_interval_sec):
            self.last_log_time = now
            self.last_progress_step = step
            self.last_plot_step = step
            self._update_progress_table(trainer, pl_module)
            self._update_plot(trainer)

    def _run_eval_and_log(self, trainer: pl.Trainer, pl_module: pl.LightningModule, step: int):
        pl_module.eval()
        device = pl_module.device

        k2_model = pl_module.k2_model
        k2_tok = pl_module.k2_tok
        rwkv_model = pl_module.rwkv_model
        hybrid = pl_module.hybrid

        print(f"\n{'='*80}\n[ШАГ {step}] СРАВНИТЕЛЬНЫЙ АНАЛИЗ ГЕНЕРАЦИИ И ВЕРОЯТНОСТЕЙ ТОКЕНОВ (КЭШИРУЕМЫЙ)\n{'='*80}")

        results = []
        for p_idx, prompt in enumerate(self.test_prompts):
            base_ids = k2_tok.encode(prompt + "\nContinue solution:\n", return_tensors="pt").to(device)
            base_text, _ = self.eval_cache.generate_with_probabilities(
                k2_model, k2_tok, base_ids, soft_prompt=None, max_new_tokens=40, temperature=0.0,
                step=step, prompt_text=prompt, tag="solo_greedy"
            )

            rwkv_ids = self.rwkv_tok.encode(prompt, return_tensors="pt").to(device)
            B = rwkv_ids.shape[0]

            with torch.no_grad():
                if hasattr(pl_module, "encode_soft_prompt_from_rwkv"):
                    soft_prompt, _ = pl_module.encode_soft_prompt_from_rwkv(rwkv_ids)
                else:
                    init_states = rwkv_model.get_initial_states(B, device, dtype=torch.bfloat16)
                    _, next_states, _, _, layer_hiddens = rwkv_model(
                        idx=rwkv_ids, states=init_states, return_layer_hiddens=True, compute_logits=False
                    )
                    r_all = [
                        hybrid.memory_probes(l, next_states[l]["att"]["att"], layer_hiddens[l])
                        for l in range(24)
                    ]
                    soft_prompt = hybrid.perceiver(r_all)

            cont_ids = k2_tok.encode("Continue solution:\n", return_tensors="pt").to(device)
            cond_text, cond_details = self.eval_cache.generate_with_probabilities(
                k2_model, k2_tok, cont_ids, soft_prompt=soft_prompt, max_new_tokens=40, temperature=0.0, top_k=5,
                step=step, prompt_text=prompt, tag="hybrid_greedy"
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
                    exp_ans = self.test_expected[idx - 1] if idx - 1 < len(self.test_expected) else "—"
                    card_md = (
                        f"### Контрольный пример #{idx} (Шаг {step})\n\n"
                        f"**Вопрос (видел ТОЛЬКО RWKV-7, закодирован в 16 софт-токенов):**\n> `{p}`\n\n"
                        f"**Ожидаемое решение от K2:** `{exp_ans}`\n\n"
                        f"| Режим K2 | Сгенерированное продолжение |\n|:---|:---|\n"
                        f"| **Hybrid (16 софт-токенов из RWKV)** | `{c_text.replace(chr(10), ' ')}` |\n"
                        f"| **Solo K2 (видела текст вопроса напрямую)** | `{b_text.replace(chr(10), ' ')}` |\n"
                    )
                    trainer.logger.experiment.add_text(f"Audit_Fixed_Prompt_{idx}/Summary", card_md, step)

        try:
            self._render_ukb_diagnostics(trainer, pl_module, step)
        except Exception as e:
            print(f"[Warn] Ошибка отрисовки UKB diagnostics: {e}")

        pl_module.train()

    def _render_ukb_diagnostics(self, trainer: pl.Trainer, pl_module: pl.LightningModule, step: int):
        if self._cached_batch is None or not hasattr(pl_module, "encode_soft_prompt_from_rwkv"):
            return
        device = pl_module.device
        b_data = {k: v.to(device) for k, v in self._cached_batch.items()}
        rwkv_prefix = b_data["rwkv_prefix_ids"]
        cont_ids = b_data["k2_continue_ids"]
        tgt_ids = b_data["k2_target_suffix_ids"]
        B = min(rwkv_prefix.shape[0], 6)
        rwkv_prefix, cont_ids, tgt_ids = rwkv_prefix[:B], cont_ids[:B], tgt_ids[:B]
        L_tgt = tgt_ids.shape[1]

        def _short_label(tok_row, idx_i: int) -> str:
            s = self.rwkv_tok.decode(tok_row.tolist(), skip_special_tokens=True).replace("\n", " ").strip()
            s = " ".join(s.split())
            return f"#{idx_i}: {s[:22]}..." if len(s) > 22 else f"#{idx_i}: {s}"

        row_labels = [_short_label(rwkv_prefix[i], i) for i in range(B)]
        col_labels = [
            f"#{j}: " + " ".join(pl_module.k2_tok.decode(tgt_ids[j].tolist(), skip_special_tokens=True).split())[:18] + "..."
            for j in range(B)
        ]

        with torch.no_grad():
            e_soft, r_all = pl_module.encode_soft_prompt_from_rwkv(rwkv_prefix)
            emb_layer = pl_module.k2_model.model.embed_tokens
            cont_emb = emb_layer(cont_ids)
            tgt_emb = emb_layer(tgt_ids)
            seq_len = e_soft.shape[1] + cont_emb.shape[1] + tgt_emb.shape[1]
            pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(B, -1)

            ce_mat = torch.zeros((B, B), dtype=torch.float32)
            real_tok_ce = torch.zeros(L_tgt, dtype=torch.float32)
            shuf_tok_ce = torch.zeros(L_tgt, dtype=torch.float32)
            for i in range(B):
                e_i = e_soft[i : i + 1].expand(B, -1, -1)
                inp = torch.cat([e_i, cont_emb, tgt_emb], dim=1)
                out = pl_module.k2_model(inputs_embeds=inp, position_ids=pos_ids, output_hidden_states=False)
                pred_l = out.logits[:, -L_tgt - 1 : -1, :].contiguous()
                tok_ce = torch.nn.functional.cross_entropy(
                    pred_l.float().reshape(-1, pred_l.size(-1)),
                    tgt_ids.reshape(-1),
                    reduction="none",
                ).view(B, L_tgt)
                ce_mat[i] = tok_ce.mean(dim=1).cpu()
                if i == 0:
                    real_tok_ce = tok_ce[0].cpu()
                    k_sp_l = e_soft.shape[1]
                    k_ro_l = min(4, max(1, k_sp_l // 4))
                    ro_logits_0 = out.logits[0, k_sp_l - k_ro_l : k_sp_l, :].float()
                    ro_top3 = torch.topk(ro_logits_0, k=3, dim=-1).indices.cpu().tolist()
                    ro_preview_parts = []
                    for r_idx, ids3 in enumerate(ro_top3):
                        toks_s = "/".join(repr(pl_module.k2_tok.decode([tid]))[1:-1] for tid in ids3)
                        ro_preview_parts.append(f"R{r_idx}:[{toks_s}]")
                    transcoder_1pass_str = "  ".join(ro_preview_parts)
                elif i == 1:
                    shuf_tok_ce = tok_ce[0].cpu()
            if B == 1:
                shuf_tok_ce = real_tok_ce

            pos_gain_curve = shuf_tok_ce - real_tok_ce
            advantage_mat = (ce_mat.mean(dim=0, keepdim=True) - ce_mat).numpy()
            diag_mean = float(advantage_mat.diagonal().mean())
            off_mean = float((advantage_mat.sum() - advantage_mat.diagonal().sum()) / max(1, B * (B - 1)))

            h_pre_np = None
            if getattr(pl_module.hybrid, "ukb", None) is not None:
                k2_plug = pl_module.hybrid.ukb.plugins["k2_horizon"]
                h_pre_np = torch.softmax(k2_plug.h_pre_logits.detach().float(), dim=-1).cpu().numpy()

        # --- ГРАФИК 1: Диагностика шины (с читаемыми сниппетами примеров) ---
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=120)

        im0 = axes[0].imshow(advantage_mat, cmap="RdYlGn", aspect="auto")
        axes[0].set_title(
            f"Матрица привязки (Запрос i → Текст j)\nDiag={diag_mean:+.3f} vs Off={off_mean:+.3f} (чем выше Diag, тем лучше)",
            fontsize=9.5, fontweight="bold",
        )
        axes[0].set_yticks(range(B))
        axes[0].set_yticklabels(row_labels, fontsize=7.5)
        axes[0].set_xticks(range(B))
        axes[0].set_xticklabels(col_labels, fontsize=7.0, rotation=20, ha="right")
        for r_i in range(B):
            for c_j in range(B):
                axes[0].text(c_j, r_i, f"{advantage_mat[r_i, c_j]:+.2f}", ha="center", va="center", fontsize=8, fontweight=("bold" if r_i == c_j else "normal"))
        plt.colorbar(im0, ax=axes[0], fraction=0.046)

        if h_pre_np is not None:
            im1 = axes[1].imshow(h_pre_np, cmap="Blues", aspect="auto")
            axes[1].set_title("Маршрутизация H_pre\n16 софт-токенов K2 × 8 слотов mHC", fontsize=9.5, fontweight="bold")
            axes[1].set_xlabel("Слот шины mHC (0..7)")
            axes[1].set_ylabel("Софт-токен K2 (0..15)")
            plt.colorbar(im1, ax=axes[1], fraction=0.046)
        else:
            e0_n = torch.nn.functional.normalize(e_soft[0].float(), dim=-1)
            im1 = axes[1].imshow((e0_n @ e0_n.T).cpu().numpy(), cmap="coolwarm", vmin=-0.5, vmax=1.0, aspect="auto")
            axes[1].set_title("Сходство софт-токенов", fontsize=9.5, fontweight="bold")
            plt.colorbar(im1, ax=axes[1], fraction=0.046)

        xs = list(range(1, L_tgt + 1))
        g_np = pos_gain_curve.numpy()
        axes[2].plot(xs, g_np, color="#2e7d32", alpha=0.45, linewidth=1.2, label="По токенам")
        # Скользящее среднее по 7 токенам
        if L_tgt >= 7:
            import numpy as np
            sm = np.convolve(g_np, np.ones(7) / 7.0, mode="same")
            axes[2].plot(xs, sm, color="#1b5e20", linewidth=2.2, label="Сглаженное (окно 7)")
        axes[2].axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
        axes[2].fill_between(xs, 0, g_np, where=(g_np > 0), color="#66bb6a", alpha=0.25)
        axes[2].fill_between(xs, 0, g_np, where=(g_np < 0), color="#ef5350", alpha=0.20)
        axes[2].set_title(f"Горизонт памяти на примере #0\nСредний выигрыш: {float(g_np.mean()):+.3f} nats", fontsize=9.5, fontweight="bold")
        axes[2].set_xlabel("Позиция токена продолжения")
        axes[2].set_ylabel("CE(чужой) - CE(свой)")
        axes[2].grid(True, linestyle=":", alpha=0.5)
        axes[2].legend(loc="upper right", fontsize=8)

        plt.suptitle(f"Фаза 1 UKB v2.0 — Диагностика шины знаний (Шаг {step})", fontsize=12, fontweight="bold")
        plt.tight_layout()
        fig.savefig(os.path.join(self.log_dir, "ukb_diagnostics.png"))
        if trainer.logger and hasattr(trainer.logger.experiment, "add_figure"):
            trainer.logger.experiment.add_figure("viz/ukb_diagnostics", fig, global_step=step)
        plt.close(fig)

        # --- ГРАФИК 2: Наглядная карточка примера #0 (Вход RWKV -> Ожидается -> 3 ответа + цветные токены) ---
        p_txt = self.rwkv_tok.decode(rwkv_prefix[0].tolist(), skip_special_tokens=True)
        c_txt = pl_module.k2_tok.decode(cont_ids[0].tolist(), skip_special_tokens=True)
        gt_txt = pl_module.k2_tok.decode(tgt_ids[0].tolist(), skip_special_tokens=True)
        solo_out, _ = self.eval_cache.generate_with_probabilities(
            pl_module.k2_model, pl_module.k2_tok, cont_ids[0:1], soft_prompt=None,
            max_new_tokens=36, temperature=0.0, step=step, prompt_text=p_txt[:120], tag="batch_solo",
        )
        real_out, _ = self.eval_cache.generate_with_probabilities(
            pl_module.k2_model, pl_module.k2_tok, cont_ids[0:1], soft_prompt=e_soft[0:1],
            max_new_tokens=36, temperature=0.0, step=step, prompt_text=p_txt[:120], tag="batch_real",
        )
        shuf_sp = e_soft[1:2] if B > 1 else torch.zeros_like(e_soft[0:1])
        shuf_out, _ = self.eval_cache.generate_with_probabilities(
            pl_module.k2_model, pl_module.k2_tok, cont_ids[0:1], soft_prompt=shuf_sp,
            max_new_tokens=36, temperature=0.0, step=step, prompt_text=p_txt[:120], tag="batch_shuf",
        )

        def _wrap_clean(s: str, width: int = 105, max_lines: int = 3) -> str:
            clean = " ".join(s.replace("$", "").split())
            wrapped = textwrap.wrap(clean, width=width)
            if len(wrapped) > max_lines:
                wrapped = wrapped[:max_lines]
                wrapped[-1] = wrapped[-1][: max(10, width - 3)] + "..."
            return "\n".join(wrapped) if wrapped else "(пусто)"

        fig_c = plt.figure(figsize=(14.5, 8.2), dpi=120)
        ax_top = fig_c.add_axes([0.02, 0.44, 0.96, 0.52])
        ax_top.axis("off")

        blocks = [
            ("1. ВХОД RWKV-7 (K2 этого текста НЕ видит, только 16 софт-токенов):", _wrap_clean(p_txt[-340:], 105, 3), "#e3f2fd", "#1565c0"),
            ("2. ОЖИДАЕТСЯ ОТ K2 (Эталонное продолжение после затравки):", _wrap_clean(c_txt + " " + gt_txt, 105, 2), "#e8f5e9", "#2e7d32"),
            ("3. ОТВЕТ K2 + REAL UKB (AR)  |  1-PASS TRANSCODER READOUT (слоты 12..15 без авторегрессии):",
             _wrap_clean(real_out, 105, 1) + "\n1-PASS: " + _wrap_clean(locals().get("transcoder_1pass_str", "—"), 98, 1), "#f1f8e9", "#33691e"),
            ("4. ОТВЕТ K2 + SHUFFLED (чужой софт-промпт)  |  SOLO K2 (без памяти):",
             "SHUF: " + _wrap_clean(shuf_out, 98, 1) + "\nSOLO: " + _wrap_clean(solo_out, 98, 1), "#fff3e0", "#e65100"),
        ]
        y_cur = 0.97
        for title, body, bg_col, edge_col in blocks:
            n_ln = body.count("\n") + 1
            h_box = 0.055 + 0.048 * n_ln
            ax_top.text(
                0.01, y_cur, f"{title}\n{body}",
                va="top", ha="left", fontsize=9.0, family="monospace",
                bbox=dict(boxstyle="round,pad=0.45", facecolor=bg_col, edgecolor=edge_col, linewidth=1.2),
            )
            y_cur -= (h_box + 0.05)

        # Нижняя часть: цветные плашки первых 48 токенов эталона (зелёный = софт-промпт помог, красный = помешал)
        ax_bot = fig_c.add_axes([0.02, 0.03, 0.96, 0.37])
        ax_bot.axis("off")
        ax_bot.set_title(
            "Влияние 16 софт-токенов на каждый токен эталона (зелёный = UKB помогла, красный = помешала, ΔCE = CE_shuf - CE_real)",
            fontsize=9.5, fontweight="bold", loc="left", pad=4,
        )
        n_show = min(48, L_tgt)
        x_pos, y_pos = 0.005, 0.88
        cmap = plt.get_cmap("RdYlGn")
        for t_i in range(n_show):
            t_str = pl_module.k2_tok.decode([int(tgt_ids[0, t_i].item())], skip_special_tokens=False)
            t_str = t_str.replace("\n", "↵").replace("$", "")
            if not t_str.strip():
                t_str = "·"
            if len(t_str) > 14:
                t_str = t_str[:13] + "…"
            val = float(pos_gain_curve[t_i].item())
            norm_v = max(0.0, min(1.0, 0.5 + val / 3.0))
            col = cmap(norm_v)
            w_est = max(0.032, 0.0072 * len(t_str) + 0.020)
            if x_pos + w_est > 0.99:
                x_pos = 0.005
                y_pos -= 0.165
                if y_pos < 0.05:
                    break
            ax_bot.text(
                x_pos, y_pos, f"{t_str}\n{val:+.1f}",
                va="top", ha="left", fontsize=7.8, family="monospace",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=col, edgecolor="#555555", linewidth=0.5, alpha=0.85),
            )
            x_pos += w_est + 0.006

        fig_c.suptitle(f"Карточка примера #0 — Что знает K2 из софт-промпта RWKV-7 (Шаг {step})", fontsize=12, fontweight="bold", y=0.99)
        fig_c.savefig(os.path.join(self.log_dir, "token_gain_card.png"))
        if trainer.logger and hasattr(trainer.logger.experiment, "add_figure"):
            trainer.logger.experiment.add_figure("viz/token_gain_card", fig_c, global_step=step)
        plt.close(fig_c)

        md_audit = (
            f"### Реальный пример из батча (Шаг {step})\n\n"
            f"**1. Префикс (видел ТОЛЬКО RWKV-7):**\n```text\n{p_txt[-450:]}\n```\n\n"
            f"**2. Затравка K2:** `{repr(c_txt)[1:-1]}`\n\n"
            f"| Источник | Продолжение |\n|:---|:---|\n"
            f"| **Ожидается (Ground Truth)** | `{gt_txt[:220].replace(chr(10), ' ')}` |\n"
            f"| **Real Soft-Prompt (UKB)** | `{real_out[:220].replace(chr(10), ' ')}` |\n"
            f"| **Shuffled Soft-Prompt** | `{shuf_out[:220].replace(chr(10), ' ')}` |\n"
            f"| **Solo K2 (без памяти)** | `{solo_out[:220].replace(chr(10), ' ')}` |\n"
        )
        with open(self.generations_file, "a", encoding="utf-8") as f:
            f.write("\n" + md_audit + "\n---\n")
        if trainer.logger and hasattr(trainer.logger.experiment, "add_text"):
            trainer.logger.experiment.add_text("Audit_Real_Batch/Comparison", md_audit, step)

    def _update_progress_table(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        step = trainer.global_step
        metrics = trainer.callback_metrics
        loss = metrics.get("loss", metrics.get("train/loss", torch.tensor(0.0))).item()
        ppl = metrics.get("ppl", metrics.get("train/ppl", torch.tensor(0.0))).item()
        acc = metrics.get("acc", metrics.get("metrics/token_accuracy_top1_pct", torch.tensor(0.0))).item()
        gap = metrics.get("gap", metrics.get("metrics/shuffle_ce_gap", torch.tensor(0.0))).item()
        vram = torch.cuda.memory_reserved() / (1024 ** 3)
        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        lr = pl_module.optimizers().param_groups[0]["lr"] if pl_module.optimizers() else 0.0

        with open(self.progress_file, "a", encoding="utf-8") as f:
            f.write(f"| {step} | {loss:.4f} | {ppl:.2f} | {acc:.1f}% | {gap:+.3f} | {lr:.2e} | {vram:.2f} GiB | {ram_mb:.0f} MB |\n")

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
    Менеджер чекпоинтов адаптера Фазы 1:
      - Каждые 30 минут (save_interval_sec=1800) перезаписывает phase1_adapter_periodic.pt и phase1_adapter_last.pt
      - Хранит строго 3 лучших чекпоинта (phase1_adapter_best_1.pt .. phase1_adapter_best_3.pt + phase1_adapter_best.pt)
      - Сохраняет phase1_adapter_last.pt при остановке / завершении обучения
    """
    def __init__(
        self,
        save_dir: str = "checkpoints/phase1_v2",
        save_every: int = 0,
        save_interval_sec: float = 1800.0,
        top_k: int = 3,
    ):
        super().__init__()
        self.save_dir = save_dir
        self.save_every = int(save_every)
        self.save_interval_sec = float(save_interval_sec)
        self.top_k = max(1, int(top_k))
        self.top_records: List[Dict[str, Any]] = []  # [{"loss": float, "step": int, "payload": dict}]
        self.last_checked_step = -1
        self.last_best_step = -1
        self.last_periodic_time = time.monotonic()
        os.makedirs(save_dir, exist_ok=True)

    def _build_payload(self, pl_module: pl.LightningModule, step: int, loss: Optional[float]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "step": int(step),
            "loss": float(loss) if loss is not None else None,
            "ukb_v2": bool(getattr(pl_module.hybrid, "enable_ukb_v2", False)),
            "k_soft": int(getattr(pl_module, "k_soft", 16)),
            "memory_probes": {k: v.detach().cpu().clone() for k, v in pl_module.hybrid.memory_probes.state_dict().items()},
        }
        if getattr(pl_module.hybrid, "ukb", None) is not None:
            payload["ukb"] = {k: v.detach().cpu().clone() for k, v in pl_module.hybrid.ukb.state_dict().items()}
        else:
            payload["perceiver"] = {k: v.detach().cpu().clone() for k, v in pl_module.hybrid.perceiver.state_dict().items()}
        return payload

    @staticmethod
    def _atomic_save(payload: Dict[str, Any], path: str) -> None:
        tmp_path = path + ".tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        step = trainer.global_step
        if step <= 0 or step == self.last_checked_step:
            return
        self.last_checked_step = step

        loss_val = None
        if trainer.callback_metrics and "loss" in trainer.callback_metrics:
            val = trainer.callback_metrics["loss"]
            if val is not None:
                loss_val = float(val.item())
        elif isinstance(outputs, dict) and "loss" in outputs:
            loss_val = float(outputs["loss"].item())
        elif isinstance(outputs, torch.Tensor):
            loss_val = float(outputs.item())

        now = time.monotonic()
        # 1. Периодическое сохранение раз в 30 минут с перезаписью + обновление last
        if (now - self.last_periodic_time) >= self.save_interval_sec:
            self.last_periodic_time = now
            payload = self._build_payload(pl_module, step, loss_val)
            self._atomic_save(payload, os.path.join(self.save_dir, "phase1_adapter_periodic.pt"))
            self._atomic_save(payload, os.path.join(self.save_dir, "phase1_adapter_last.pt"))
            print(f"\n[Checkpoint 30m] Перезаписан phase1_adapter_periodic.pt и last.pt (step={step}, loss={loss_val:.4f})", flush=True)

        # 2. Обновление ТОП-3 лучших чекпоинтов по loss (после 15 шагов прогрева)
        if loss_val is not None and step >= 15 and (step - self.last_best_step) >= 10:
            qualifies = (len(self.top_records) < self.top_k) or (loss_val < self.top_records[-1]["loss"] - 1e-4)
            if qualifies:
                self.last_best_step = step
                payload = self._build_payload(pl_module, step, loss_val)
                self.top_records.append({"loss": loss_val, "step": step, "payload": payload})
                self.top_records.sort(key=lambda r: r["loss"])
                self.top_records = self.top_records[: self.top_k]

                for rank_i, rec in enumerate(self.top_records, start=1):
                    self._atomic_save(rec["payload"], os.path.join(self.save_dir, f"phase1_adapter_best_{rank_i}.pt"))
                # Совместимый алиас #1 для теплого старта
                self._atomic_save(self.top_records[0]["payload"], os.path.join(self.save_dir, "phase1_adapter_best.pt"))

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        step = trainer.global_step
        loss_val = None
        if trainer.callback_metrics and "loss" in trainer.callback_metrics:
            val = trainer.callback_metrics["loss"]
            if val is not None:
                loss_val = float(val.item())
        payload = self._build_payload(pl_module, step, loss_val)
        self._atomic_save(payload, os.path.join(self.save_dir, "phase1_adapter_last.pt"))
        print(f"\n[Checkpoint End] Сохранен phase1_adapter_last.pt (step={step})", flush=True)
