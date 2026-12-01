# =============================================================================
# МОНИТОРИНГ И ВИЗУАЛИЗАЦИИ ФАЗЫ 3 (УСРЕДНЕНИЕ ЗА 50 ШАГОВ + 4 ГРАФИКА)
# =============================================================================
import os
import math
from typing import Any, Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _pearson_corr(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 4:
        return 0.0
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    sx, sy = x.std(), y.std()
    if sx < 1e-9 or sy < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


class Phase3MetricsTracker:
    """
    Накапливает метрики за окно log_every (по умолчанию 50 шагов) и логирует усреднённые
    показатели в TensorBoard, progress.md и 4 диагностические визуализации.
    """
    def __init__(self, log_dir: str, log_every: int = 50, plot_every: int = 100):
        self.log_dir = log_dir
        self.log_every = max(1, int(log_every))
        self.plot_every = max(1, int(plot_every))
        os.makedirs(log_dir, exist_ok=True)
        self.reset_window()

        # История для Pareto Frontier (Reward vs KL)
        self.pareto_steps: List[int] = []
        self.pareto_kls: List[float] = []
        self.pareto_rewards: List[float] = []

        # Накопитель для Think-Length vs Accuracy Heatmap (последние 1000 траекторий)
        self.hist_think_lens: List[int] = []
        self.hist_acc: List[float] = []

    def reset_window(self):
        self.win_reward_mean: List[float] = []
        self.win_reward_std: List[float] = []
        self.win_group_rewards_flat: List[float] = []
        self.win_math_exact: List[float] = []
        self.win_judge_score: List[float] = []
        self.win_format_ok: List[float] = []

        self.win_kl: List[float] = []
        self.win_kl_max: List[float] = []
        self.win_ratio_max: List[float] = []
        self.win_ratio_min: List[float] = []
        self.win_clip_frac: List[float] = []
        self.win_entropy: List[float] = []
        self.win_think_len: List[float] = []
        self.win_gen_len: List[float] = []
        self.win_max_len_hit: List[float] = []
        self.win_loss: List[float] = []

        self.win_zero_std: List[float] = []
        self.win_do_rl: List[float] = []
        self.win_do_sft: List[float] = []
        self.win_rep_rate: List[float] = []
        self.win_grad_norm: List[float] = []
        self.win_nan_grads: int = 0
        self.win_anomalies: int = 0

        self.win_judge_calls: int = 0
        self.win_judge_fails: int = 0
        self.win_judge_lens: List[float] = []
        self.win_judge_vals: List[float] = []

        self.win_delta_s_norm: List[float] = []
        self.win_arith_triggers: List[float] = []
        self.win_arith_gate_prob: List[float] = []
        self.win_arith_delta_s_norm: List[float] = []
        self.win_arith_rel_delta: List[float] = []
        self.win_arith_cos_sim: List[float] = []

    def add_group(
        self,
        total_rewards: List[float],
        group_std: float,
        math_exact_vals: List[float],
        judge_vals: List[float],
        judge_lens: List[float],
        judge_calls: int,
        judge_fails: int,
        format_ok_flags: List[float],
        think_lens: List[int],
        max_len_hits: List[float],
        entropies: List[float],
        acc_rewards: List[float],
        gen_lens: Optional[List[int]] = None,
        rep_flags: Optional[List[float]] = None,
    ):
        self.win_reward_mean.extend(total_rewards)
        self.win_reward_std.append(group_std)
        self.win_group_rewards_flat.extend(total_rewards)
        self.win_math_exact.extend(math_exact_vals)
        self.win_judge_score.extend(judge_vals)
        self.win_format_ok.extend(format_ok_flags)
        self.win_think_len.extend(think_lens)
        if gen_lens is not None:
            self.win_gen_len.extend(gen_lens)
        if rep_flags is not None:
            self.win_rep_rate.extend(rep_flags)
        self.win_max_len_hit.extend(max_len_hits)
        self.win_entropy.extend(entropies)

        self.win_judge_calls += judge_calls
        self.win_judge_fails += judge_fails
        self.win_judge_lens.extend(judge_lens)
        self.win_judge_vals.extend(judge_vals)

        self.hist_think_lens.extend(think_lens)
        self.hist_acc.extend(acc_rewards)
        if len(self.hist_think_lens) > 1000:
            self.hist_think_lens = self.hist_think_lens[-1000:]
            self.hist_acc = self.hist_acc[-1000:]

    def add_group_mode(self, zero_std: bool, do_rl: bool, do_sft: bool, anomaly_count: int = 0):
        self.win_zero_std.append(1.0 if zero_std else 0.0)
        self.win_do_rl.append(1.0 if do_rl else 0.0)
        self.win_do_sft.append(1.0 if do_sft else 0.0)
        self.win_anomalies += int(anomaly_count)

    def add_optim_step_stats(self, grad_norm: float, is_nan: bool = False):
        if is_nan:
            self.win_nan_grads += 1
        elif math.isfinite(grad_norm):
            self.win_grad_norm.append(float(grad_norm))

    def add_train_step_stats(
        self,
        kl: float,
        clip_frac: float,
        loss_val: float,
        delta_s_norm: float,
        ratio_max: float = 1.0,
        ratio_min: float = 1.0,
    ):
        self.win_kl.append(kl)
        self.win_kl_max.append(kl)
        self.win_ratio_max.append(ratio_max)
        self.win_ratio_min.append(ratio_min)
        self.win_clip_frac.append(clip_frac)
        self.win_loss.append(loss_val)
        if delta_s_norm > 0.0:
            self.win_delta_s_norm.append(delta_s_norm)

    def add_arith_stats(
        self,
        triggers_per_traj: Optional[List[float]] = None,
        gate_prob: Optional[float] = None,
        arith_delta_norm: Optional[float] = None,
        arith_rel_delta: Optional[float] = None,
        arith_cos_sim: Optional[float] = None,
    ):
        if triggers_per_traj:
            self.win_arith_triggers.extend(triggers_per_traj)
        if gate_prob is not None:
            self.win_arith_gate_prob.append(float(gate_prob))
        if arith_delta_norm is not None and arith_delta_norm > 0.0:
            self.win_arith_delta_s_norm.append(float(arith_delta_norm))
        if arith_rel_delta is not None and arith_rel_delta > 0.0:
            self.win_arith_rel_delta.append(float(arith_rel_delta))
        if arith_cos_sim is not None and arith_cos_sim != 0.0:
            self.win_arith_cos_sim.append(float(arith_cos_sim))

    @staticmethod
    def _mean(xs: List[float], default: float = 0.0) -> float:
        return float(sum(xs) / len(xs)) if xs else default

    def flush_and_log(
        self,
        step: int,
        writer,
        progress_md_path: str,
        hybrid,
        vram_gb: float,
        ram_mb: float,
    ) -> Dict[str, float]:
        stats = {
            "reward/total_mean": self._mean(self.win_reward_mean),
            "reward/total_std": self._mean(self.win_reward_std),
            "reward/math_exact": self._mean(self.win_math_exact),
            "reward/judge_score": self._mean(self.win_judge_score),
            "reward/format_compliance": self._mean(self.win_format_ok),
            "policy/kl_divergence": self._mean(self.win_kl),
            "policy/kl_max": max(self.win_kl_max) if self.win_kl_max else 0.0,
            "policy/ratio_max": max(self.win_ratio_max) if self.win_ratio_max else 1.0,
            "policy/ratio_min": min(self.win_ratio_min) if self.win_ratio_min else 1.0,
            "policy/clip_fraction": self._mean(self.win_clip_frac),
            "policy/entropy": self._mean(self.win_entropy),
            "policy/loss": self._mean(self.win_loss),
            "policy/grad_norm_pre_clip": self._mean(self.win_grad_norm),
            "policy/nan_grad_steps": float(self.win_nan_grads),
            "grpo/zero_std_skip_rate": self._mean(self.win_zero_std),
            "grpo/rl_step_rate": self._mean(self.win_do_rl),
            "grpo/sft_anchor_rate": self._mean(self.win_do_sft),
            "length/think_tokens_mean": self._mean(self.win_think_len),
            "length/gen_tokens_mean": self._mean(self.win_gen_len),
            "length/gen_tokens_min": float(min(self.win_gen_len)) if self.win_gen_len else 0.0,
            "length/gen_tokens_max": float(max(self.win_gen_len)) if self.win_gen_len else 0.0,
            "length/max_len_hit_rate": self._mean(self.win_max_len_hit),
            "anomaly/repetition_rate": self._mean(self.win_rep_rate),
            "anomaly/count_in_window": float(self.win_anomalies),
            "judge/parse_fail_rate": (self.win_judge_fails / self.win_judge_calls) if self.win_judge_calls > 0 else 0.0,
            "judge/length_bias_corr": _pearson_corr(self.win_judge_lens, self.win_judge_vals),
            "reinjection/delta_s_norm": self._mean(self.win_delta_s_norm),
        }

        # Гейты памяти и реинжекции
        with_mb = getattr(hybrid, "memory_bus", None)
        if with_mb is not None:
            import torch
            import torch.nn.functional as F
            alphas = torch.tanh(hybrid.state_reinjection.alpha).abs()
            stats["reinjection/alpha_mean_abs"] = float(alphas.mean().item())
            stats["reinjection/alpha_max_abs"] = float(alphas.max().item())
            stats["memory_bus/rosa_len_gain"] = float((0.05 + 0.25 * F.softplus(with_mb.symbolic.rosa.len_gain)).item())
            stats["memory_bus/engram_gate"] = float(torch.tanh(with_mb.symbolic.engram.gate).item())
            stats["memory_bus/larimar_norm"] = float(with_mb.larimar.M_ep.float().norm().item())
            stats["memory_bus/coverage_scale"] = float(with_mb.coverage.penalty_scale.abs().item())

        if getattr(hybrid, "enable_arith_module", False) and getattr(hybrid, "arith_module", None) is not None:
            import torch
            reinj = hybrid.arith_module.reinjection
            a_tanh = torch.tanh(reinj.alpha.detach().float())
            a_abs = a_tanh.abs()
            stats["arith/triggers_per_traj"] = self._mean(self.win_arith_triggers)
            stats["arith/gate_prob_mean"] = self._mean(self.win_arith_gate_prob)
            stats["arith/reinjection_alpha_abs"] = float(a_abs.mean().item())
            stats["arith/reinjection_alpha_max"] = float(a_abs.max().item())
            stats["arith/reinjection_alpha_signed"] = float(a_tanh.mean().item())
            if a_abs.numel() >= 24:
                stats["arith/reinj_alpha_early_0_7"] = float(a_abs[:8].mean().item())
                stats["arith/reinj_alpha_mid_8_15"] = float(a_abs[8:16].mean().item())
                stats["arith/reinj_alpha_late_16_23"] = float(a_abs[16:24].mean().item())
            stats["arith/delta_s_norm"] = self._mean(self.win_arith_delta_s_norm)
            stats["arith/reinj_rel_delta"] = self._mean(self.win_arith_rel_delta)
            stats["arith/reinj_cos_sim_batch"] = self._mean(self.win_arith_cos_sim)

        for k, v in stats.items():
            writer.add_scalar(k, v, step)
        writer.add_scalar("perf/vram_gb", vram_gb, step)
        writer.add_scalar("perf/ram_mb", ram_mb, step)

        # Pareto история
        self.pareto_steps.append(step)
        self.pareto_kls.append(stats["policy/kl_divergence"])
        self.pareto_rewards.append(stats["reward/total_mean"])

        # Group Reward Histogram в TensorBoard
        if self.win_group_rewards_flat:
            writer.add_histogram("viz/group_reward_hist", np.asarray(self.win_group_rewards_flat, dtype=np.float32), step)

        # Таблица в progress.md
        with open(progress_md_path, "a", encoding="utf-8") as f:
            f.write(
                f"| {step} | {stats['reward/total_mean']:.4f} | {stats['reward/total_std']:.3f} | "
                f"{stats['reward/math_exact']:.3f} | {stats['reward/judge_score']:.3f} | "
                f"{stats['reward/format_compliance']:.2f} | {stats['policy/kl_divergence']:.4f} | "
                f"{stats['policy/clip_fraction']:.3f} | {stats['length/think_tokens_mean']:.0f} | "
                f"{vram_gb:.2f} |\n"
            )

        if step % self.plot_every == 0:
            self._render_plots(step, writer)

        self.reset_window()
        return stats

    def _render_plots(self, step: int, writer):
        # 1. Reward vs KL Pareto Frontier
        try:
            fig, ax = plt.subplots(figsize=(6, 4), dpi=110)
            sc = ax.scatter(self.pareto_kls, self.pareto_rewards, c=self.pareto_steps, cmap="viridis", s=36)
            plt.colorbar(sc, ax=ax, label="Step")
            ax.set_xlabel("KL Divergence")
            ax.set_ylabel("Mean Reward")
            ax.set_title(f"Reward vs KL Pareto Frontier (step {step})")
            ax.grid(True, linestyle=":", alpha=0.5)
            fig.tight_layout()
            fig.savefig(os.path.join(self.log_dir, "pareto_reward_vs_kl.png"))
            writer.add_figure("viz/reward_vs_kl_pareto", fig, global_step=step)
            plt.close(fig)
        except Exception:
            pass

        # 2. Group Reward Distribution
        if self.win_group_rewards_flat:
            try:
                fig, ax = plt.subplots(figsize=(6, 4), dpi=110)
                ax.hist(self.win_group_rewards_flat, bins=12, color="steelblue", edgecolor="black", alpha=0.8)
                ax.set_xlabel("Trajectory Reward")
                ax.set_ylabel("Count")
                ax.set_title(f"Group Reward Distribution (step {step})")
                ax.grid(True, linestyle=":", alpha=0.5)
                fig.tight_layout()
                fig.savefig(os.path.join(self.log_dir, "group_reward_dist.png"))
                writer.add_figure("viz/group_reward_distribution", fig, global_step=step)
                plt.close(fig)
            except Exception:
                pass

        # 3. Think-Length vs Accuracy Heatmap
        if len(self.hist_think_lens) >= 8:
            try:
                fig, ax = plt.subplots(figsize=(6, 4), dpi=110)
                ax.hist2d(self.hist_think_lens, self.hist_acc, bins=[15, 5], cmap="YlGnBu")
                ax.set_xlabel("<think> Length (tokens)")
                ax.set_ylabel("Accuracy Reward")
                ax.set_title(f"Think-Length vs Accuracy (step {step})")
                fig.tight_layout()
                fig.savefig(os.path.join(self.log_dir, "think_len_vs_acc.png"))
                writer.add_figure("viz/think_length_vs_accuracy", fig, global_step=step)
                plt.close(fig)
            except Exception:
                pass
