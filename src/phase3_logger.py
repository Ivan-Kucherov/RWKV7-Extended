# src\phase3_logger.py
# phase3_logger.py
# =============================================================================
# МОНИТОРИНГ И ВИЗУАЛИЗАЦИИ ФАЗЫ 3 (TENSORBOARD + ROLLOUTS.JSONL + 4 ГРАФИКА)
# =============================================================================
import os
import re
import json
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


_MD_CODE_FENCE_RE = re.compile(r"```(?:python|py|c)\b", flags=re.IGNORECASE)
_CALL_PY_RE = re.compile(r'<tool_call\s+name="run_python">', flags=re.IGNORECASE)
_CALL_C_RE = re.compile(r'<tool_call\s+name="run_c">', flags=re.IGNORECASE)


def _pearson_corr(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 4:
        return 0.0
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    sx, sy = x.std(), y.std()
    if sx < 1e-9 or sy < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _safe_tb_codeblock(text: str, max_chars: int = 8000) -> str:
    """Оборачивает текст в кодовый блок, чтобы TensorBoard не вырезал XML-теги <think>/<tool_call>."""
    s = (text or "").replace("```", "'''")
    if len(s) > max_chars:
        s = s[: max_chars - 60] + "\n... [truncated for TB; full text in rollouts.jsonl]"
    return f"```text\n{s}\n```"


class Phase3MetricsTracker:
    """
    Накапливает метрики за окно log_every и логирует в TensorBoard (приоритетно),
    а также в progress.md, rollouts.jsonl, latest_samples.md и 4 графика.
    """
    def __init__(self, log_dir: str, log_every: int = 50, plot_every: int = 100):
        self.log_dir = log_dir
        self.log_every = max(1, int(log_every))
        self.plot_every = max(1, int(plot_every))
        os.makedirs(log_dir, exist_ok=True)
        self.rollouts_jsonl_path = os.path.join(log_dir, "rollouts.jsonl")
        self.latest_samples_md_path = os.path.join(log_dir, "latest_samples.md")
        self.reset_window()

        # История для Pareto Frontier и графика динамики тулов
        self.pareto_steps: List[int] = []
        self.pareto_kls: List[float] = []
        self.pareto_rewards: List[float] = []

        self.tool_hist_steps: List[int] = []
        self.tool_hist_call_rate: List[float] = []
        self.tool_hist_err_rate: List[float] = []
        self.tool_hist_acc_with: List[float] = []
        self.tool_hist_acc_no: List[float] = []

        self.pers_hist_steps: List[int] = []
        self.pers_hist_acc_p: List[float] = []
        self.pers_hist_acc_c: List[float] = []
        self.pers_hist_rew_p: List[float] = []
        self.pers_hist_rew_c: List[float] = []
        self.pers_hist_pass_p: List[float] = []
        self.pers_hist_pass_c: List[float] = []

        # Накопитель для Think-Length vs Accuracy Heatmap (последние 1000 траекторий)
        self.hist_think_lens: List[int] = []
        self.hist_acc: List[float] = []

    def reset_window(self):
        self.win_reward_mean: List[float] = []
        self.win_reward_std: List[float] = []
        self.win_group_rewards_flat: List[float] = []
        self.win_acc_mean: List[float] = []
        self.win_fmt_mean: List[float] = []
        self.win_pass_at_g: List[float] = []
        self.win_all_fail: List[float] = []
        self.win_all_pass: List[float] = []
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
        self.win_sft_ce: List[float] = []

        self.win_zero_std: List[float] = []
        self.win_do_rl: List[float] = []
        self.win_do_sft: List[float] = []
        self.win_rep_rate: List[float] = []
        self.win_grad_norm: List[float] = []
        self.win_nan_grads: int = 0
        self.win_anomalies: int = 0

        self.win_judge_calls: int = 0
        self.win_judge_ext_calls: int = 0
        self.win_judge_yes: int = 0
        self.win_judge_fails: int = 0
        self.win_judge_lens: List[float] = []
        self.win_judge_vals: List[float] = []

        # Инструменты (XML Вариант 1)
        self.win_tool_calls: List[float] = []
        self.win_tool_errors: List[float] = []
        self.win_tool_proto_err: List[float] = []
        self.win_tool_unclosed: List[float] = []
        self.win_tool_md_fence: List[float] = []
        self.win_tool_py_calls: List[float] = []
        self.win_tool_c_calls: List[float] = []
        self.win_tool_resp_frac: List[float] = []
        self.win_tool_penalties: List[float] = []
        self.win_tool_acc_with: List[float] = []
        self.win_tool_acc_no: List[float] = []

        # Производительность
        self.win_gen_sec: List[float] = []
        self.win_judge_sec: List[float] = []
        self.win_bwd_sec: List[float] = []
        self.win_mb_sec: List[float] = []
        self.win_tok_per_sec: List[float] = []

        self.win_delta_s_norm: List[float] = []
        self.win_arith_triggers: List[float] = []
        self.win_arith_gate_prob: List[float] = []
        self.win_arith_delta_s_norm: List[float] = []
        self.win_arith_rel_delta: List[float] = []
        self.win_arith_cos_sim: List[float] = []
        self.win_k2_on_rew: List[float] = []
        self.win_k2_off_rew: List[float] = []
        self.win_k2_delta_rew: List[float] = []
        self.win_k2_on_acc: List[float] = []
        self.win_k2_off_acc: List[float] = []
        self.win_k2_delta_acc: List[float] = []
        self.win_ukb_bus_gate: List[float] = []
        self.win_ukb_router: List[float] = []
        self.win_ukb_conf: List[float] = []
        self.win_ukb_sane_clip: List[float] = []
        self.win_gate_contrast_loss: List[float] = []
        self.win_gate_band_loss: List[float] = []
        self.win_sane_tau_mean: List[float] = []

        # Сравнение Persistent (первая половина группы) vs Clean (вторая половина)
        self.win_pers_rew: List[float] = []
        self.win_clean_rew: List[float] = []
        self.win_pers_acc: List[float] = []
        self.win_clean_acc: List[float] = []
        self.win_pers_fmt: List[float] = []
        self.win_clean_fmt: List[float] = []
        self.win_pers_pass: List[float] = []
        self.win_clean_pass: List[float] = []
        self.win_pers_think: List[float] = []
        self.win_clean_think: List[float] = []
        self.win_pers_rep: List[float] = []
        self.win_clean_rep: List[float] = []
        self.win_pers_maxhit: List[float] = []
        self.win_clean_maxhit: List[float] = []
        self.win_pers_state_norm: List[float] = []
        self.last_carry_streak: int = 0
        self.last_carry_tokens: int = 0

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
        fmt_rewards: Optional[List[float]] = None,
        ext_calls: int = 0,
        judge_yes: int = 0,
    ):
        self.win_reward_mean.extend(total_rewards)
        self.win_reward_std.append(group_std)
        self.win_group_rewards_flat.extend(total_rewards)
        self.win_acc_mean.extend(acc_rewards)
        if fmt_rewards is not None:
            self.win_fmt_mean.extend(fmt_rewards)
        if acc_rewards:
            self.win_pass_at_g.append(1.0 if any(a >= 0.99 for a in acc_rewards) else 0.0)
            self.win_all_fail.append(1.0 if all(a <= 0.0 for a in acc_rewards) else 0.0)
            self.win_all_pass.append(1.0 if all(a >= 0.99 for a in acc_rewards) else 0.0)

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

        self.win_judge_calls += int(judge_calls)
        self.win_judge_ext_calls += int(ext_calls)
        self.win_judge_yes += int(judge_yes)
        self.win_judge_fails += int(judge_fails)
        self.win_judge_lens.extend(judge_lens)
        self.win_judge_vals.extend(judge_vals)

        self.hist_think_lens.extend(think_lens)
        self.hist_acc.extend(acc_rewards)
        if len(self.hist_think_lens) > 1000:
            self.hist_think_lens = self.hist_think_lens[-1000:]
            self.hist_acc = self.hist_acc[-1000:]

    def add_tool_stats(
        self,
        tool_stats: List[Dict[str, int]],
        tool_penalties: List[float],
        completions: List[str],
        acc_rewards: List[float],
        tool_mask_list: Optional[List[Any]] = None,
    ):
        for i, st in enumerate(tool_stats):
            calls = int(st.get("calls", 0))
            errs = int(st.get("errors", 0))
            proto = int(st.get("protocol_errors", 0))
            comp = completions[i] if i < len(completions) else ""

            self.win_tool_calls.append(float(calls))
            self.win_tool_errors.append(float(errs))
            self.win_tool_proto_err.append(1.0 if proto > 0 else 0.0)
            self.win_tool_unclosed.append(1.0 if comp.count("<tool_call") != comp.count("</tool_call>") else 0.0)
            self.win_tool_md_fence.append(1.0 if _MD_CODE_FENCE_RE.search(comp) else 0.0)
            self.win_tool_py_calls.append(float(len(_CALL_PY_RE.findall(comp))))
            self.win_tool_c_calls.append(float(len(_CALL_C_RE.findall(comp))))
            if i < len(tool_penalties):
                self.win_tool_penalties.append(float(tool_penalties[i]))
            if tool_mask_list is not None and i < len(tool_mask_list) and tool_mask_list[i].numel() > 0:
                self.win_tool_resp_frac.append(float(1.0 - tool_mask_list[i].float().mean().item()))
            if i < len(acc_rewards):
                if calls > 0:
                    self.win_tool_acc_with.append(float(acc_rewards[i]))
                else:
                    self.win_tool_acc_no.append(float(acc_rewards[i]))

    def add_perf_stats(self, gen_sec: float, judge_sec: float, bwd_sec: float, mb_sec: float, total_gen_tokens: int):
        self.win_gen_sec.append(float(gen_sec))
        self.win_judge_sec.append(float(judge_sec))
        self.win_bwd_sec.append(float(bwd_sec))
        self.win_mb_sec.append(float(mb_sec))
        if gen_sec > 1e-4:
            self.win_tok_per_sec.append(float(total_gen_tokens / gen_sec))

    def add_sft_anchor_loss(self, ce_val: float):
        if math.isfinite(ce_val):
            self.win_sft_ce.append(float(ce_val))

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

    def add_ukb_contrast_stats(
        self,
        k2_on_rew: Optional[float] = None,
        k2_off_rew: Optional[float] = None,
        k2_on_acc: Optional[float] = None,
        k2_off_acc: Optional[float] = None,
        bus_gate: Optional[float] = None,
        router_prob: Optional[float] = None,
        conf_prob: Optional[float] = None,
        sane_clip: Optional[float] = None,
        gate_contrast_loss: Optional[float] = None,
        gate_band_loss: Optional[float] = None,
    ):
        if k2_on_rew is not None:
            self.win_k2_on_rew.append(float(k2_on_rew))
        if k2_off_rew is not None:
            self.win_k2_off_rew.append(float(k2_off_rew))
        if k2_on_rew is not None and k2_off_rew is not None:
            self.win_k2_delta_rew.append(float(k2_on_rew - k2_off_rew))
        if k2_on_acc is not None:
            self.win_k2_on_acc.append(float(k2_on_acc))
        if k2_off_acc is not None:
            self.win_k2_off_acc.append(float(k2_off_acc))
        if k2_on_acc is not None and k2_off_acc is not None:
            self.win_k2_delta_acc.append(float(k2_on_acc - k2_off_acc))
        if bus_gate is not None:
            self.win_ukb_bus_gate.append(float(bus_gate))
        if router_prob is not None:
            self.win_ukb_router.append(float(router_prob))
        if conf_prob is not None:
            self.win_ukb_conf.append(float(conf_prob))
        if sane_clip is not None:
            self.win_ukb_sane_clip.append(float(sane_clip))
        if gate_contrast_loss is not None:
            self.win_gate_contrast_loss.append(float(gate_contrast_loss))
        if gate_band_loss is not None:
            self.win_gate_band_loss.append(float(gate_band_loss))

    def add_persistent_stats(
        self,
        carry_mask: Optional[List[bool]],
        total_rewards: List[float],
        acc_rewards: List[float],
        fmt_rewards: List[float],
        think_lens: List[int],
        rep_flags: List[float],
        max_hits: List[float],
        carry_streak: int = 0,
        carry_accum_tokens: int = 0,
        carry_state_norm: Optional[float] = None,
        sane_tau_mean: Optional[float] = None,
    ):
        if sane_tau_mean is not None and sane_tau_mean > 0.0:
            self.win_sane_tau_mean.append(float(sane_tau_mean))
        if not carry_mask:
            return
        p_idxs = [i for i, c in enumerate(carry_mask) if c]
        c_idxs = [i for i, c in enumerate(carry_mask) if not c]
        if p_idxs:
            self.win_pers_rew.extend(total_rewards[i] for i in p_idxs)
            self.win_pers_acc.extend(acc_rewards[i] for i in p_idxs)
            self.win_pers_fmt.extend(fmt_rewards[i] for i in p_idxs)
            self.win_pers_think.extend(float(think_lens[i]) for i in p_idxs)
            self.win_pers_rep.extend(float(rep_flags[i]) for i in p_idxs)
            self.win_pers_maxhit.extend(float(max_hits[i]) for i in p_idxs)
            self.win_pers_pass.append(1.0 if any(acc_rewards[i] >= 0.99 for i in p_idxs) else 0.0)
        if c_idxs:
            self.win_clean_rew.extend(total_rewards[i] for i in c_idxs)
            self.win_clean_acc.extend(acc_rewards[i] for i in c_idxs)
            self.win_clean_fmt.extend(fmt_rewards[i] for i in c_idxs)
            self.win_clean_think.extend(float(think_lens[i]) for i in c_idxs)
            self.win_clean_rep.extend(float(rep_flags[i]) for i in c_idxs)
            self.win_clean_maxhit.extend(float(max_hits[i]) for i in c_idxs)
            self.win_clean_pass.append(1.0 if any(acc_rewards[i] >= 0.99 for i in c_idxs) else 0.0)
        self.last_carry_streak = int(carry_streak)
        self.last_carry_tokens = int(carry_accum_tokens)
        if carry_state_norm is not None and carry_state_norm > 0.0:
            self.win_pers_state_norm.append(float(carry_state_norm))

    def log_full_group_samples(
        self,
        writer,
        step: int,
        microbatch_idx: int,
        item: Dict[str, Any],
        k2_mask: List[bool],
        scored: Dict[str, Any],
        completions: List[str],
        gen_lens: List[int],
        think_lens: List[int],
        max_hits: List[float],
        tool_stats: List[Dict[str, int]],
        delta_r_k2: Optional[float],
        r_std_val: float,
        rl_tag: str = "",
        carry_mask: Optional[List[bool]] = None,
        carry_streak: int = 0,
        carry_accum_tokens: int = 0,
    ):
        ref_str = str(item.get("exact_target") or item.get("reference_text") or "")[:300].replace("\n", " ")
        q_str = str(item.get("question_text", "")).strip()
        dr_s = f"{delta_r_k2:+.3f}" if delta_r_k2 is not None else "N/A"
        tot_calls = sum(int(s.get("calls", 0)) for s in tool_stats)
        tot_errs = sum(int(s.get("errors", 0)) for s in tool_stats)
        tot_proto = sum(int(s.get("protocol_errors", 0)) for s in tool_stats)
        tool_pens = scored.get("tool_penalties", [0.0] * len(completions))
        has_carry = bool(carry_mask and any(carry_mask))

        pers_hdr = ""
        if has_carry:
            p_i = [i for i, c in enumerate(carry_mask) if c]
            c_i = [i for i, c in enumerate(carry_mask) if not c]
            p_acc = sum(scored["acc_rewards"][i] for i in p_i) / max(1, len(p_i))
            c_acc = sum(scored["acc_rewards"][i] for i in c_i) / max(1, len(c_i))
            p_rew = sum(scored["total_rewards"][i] for i in p_i) / max(1, len(p_i))
            c_rew = sum(scored["total_rewards"][i] for i in c_i) / max(1, len(c_i))
            pers_hdr = (
                f" | Persist(streak={carry_streak}, tok={carry_accum_tokens:,}): "
                f"Acc {p_acc:.2f} vs Clean {c_acc:.2f} | Rew {p_rew:.2f} vs {c_rew:.2f}"
            )

        grp_lines = [
            f"### GRPO Group (step={step}, mb={microbatch_idx}, src={item.get('source', '')}, mode={rl_tag}, "
            f"ΔR_K2={dr_s}, r_std={r_std_val:.3f}, tools={tot_calls}c/{tot_errs}e/{tot_proto}p{pers_hdr})\n",
            f"**Задача:**\n{_safe_tb_codeblock(q_str, max_chars=1500)}\n",
            f"**Эталон:** `{ref_str}`\n",
            "| # | Mem | K2 | Reward | Acc | Fmt | ToolPen | Calls/Err/Proto | Think/Gen | MaxHit | Pred |",
            "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
        ]
        for g_i in range(len(completions)):
            st = tool_stats[g_i] if g_i < len(tool_stats) else {}
            pred_s = str(scored["pred_answers"][g_i])[:90].replace("\n", " ").replace("|", "/")
            mem_tag = ("PERSIST" if carry_mask[g_i] else "CLEAN") if has_carry else "CLEAN"
            grp_lines.append(
                f"| {g_i} | {mem_tag} | {'ON' if k2_mask[g_i] else 'OFF'} | {scored['total_rewards'][g_i]:.2f} | "
                f"{scored['acc_rewards'][g_i]:.2f} | {scored['fmt_rewards'][g_i]:.2f} | "
                f"{tool_pens[g_i]:.2f} | {st.get('calls', 0)}/{st.get('errors', 0)}/{st.get('protocol_errors', 0)} | "
                f"{think_lens[g_i]}/{gen_lens[g_i]} | {'Y' if max_hits[g_i] >= 1.0 else 'N'} | `{pred_s}` |"
            )
        writer.add_text("samples/grpo_group", "\n".join(grp_lines), microbatch_idx)

        n_g = len(completions)
        pick_order: List[Tuple[str, int]] = []
        picked_set = set()
        if has_carry:
            p_idxs = [i for i, c in enumerate(carry_mask) if c]
            c_idxs = [i for i, c in enumerate(carry_mask) if not c]
            if p_idxs:
                bp = max(p_idxs, key=lambda i: (scored["total_rewards"][i], scored["acc_rewards"][i]))
                pick_order.append(("BEST_PERSIST", bp))
                picked_set.add(bp)
            if c_idxs:
                bc = max(c_idxs, key=lambda i: (scored["total_rewards"][i], scored["acc_rewards"][i]))
                pick_order.append(("BEST_CLEAN", bc))
                picked_set.add(bc)
        else:
            best_i = max(range(n_g), key=lambda i: (scored["total_rewards"][i], scored["acc_rewards"][i]))
            pick_order.append(("BEST", best_i))
            picked_set.add(best_i)

        worst_i = min(range(n_g), key=lambda i: (scored["total_rewards"][i], scored["acc_rewards"][i]))
        if worst_i not in picked_set:
            pick_order.append(("WORST", worst_i))
            picked_set.add(worst_i)

        full_tb_lines = [
            f"### Full Trajectories (step={step}, mb={microbatch_idx}, src={item.get('source', '')}, exact=`{ref_str}`{pers_hdr})\n",
            f"**Question:**\n{_safe_tb_codeblock(q_str, max_chars=1200)}\n",
        ]
        for label, gi in pick_order:
            st = tool_stats[gi]
            mem_tag = ("PERSIST" if carry_mask[gi] else "CLEAN") if has_carry else "CLEAN"
            full_tb_lines.append(
                f"#### [{label}] Cand #{gi} | Mem={mem_tag} | K2={'ON' if k2_mask[gi] else 'OFF'} | "
                f"Rew={scored['total_rewards'][gi]:.2f} (Acc={scored['acc_rewards'][gi]:.2f}, Fmt={scored['fmt_rewards'][gi]:.2f}) | "
                f"Len={gen_lens[gi]} (Think={think_lens[gi]})\n"
                f"{_safe_tb_codeblock(completions[gi], max_chars=7000)}\n"
            )
        writer.add_text("samples/full_trajectories", "\n".join(full_tb_lines), microbatch_idx)

        try:
            rec = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "step": int(step),
                "microbatch_idx": int(microbatch_idx),
                "source": item.get("source", ""),
                "eval_mode": item.get("eval_mode", ""),
                "rl_tag": rl_tag,
                "delta_r_k2": delta_r_k2,
                "r_std": float(r_std_val),
                "carry_streak": int(carry_streak),
                "carry_accum_tokens": int(carry_accum_tokens),
                "question_text": q_str,
                "exact_target": item.get("exact_target"),
                "reference_text": str(item.get("reference_text", ""))[:600],
                "candidates": [
                    {
                        "idx": g_i,
                        "is_persistent": bool(carry_mask[g_i]) if has_carry else False,
                        "k2_on": bool(k2_mask[g_i]),
                        "total_reward": float(scored["total_rewards"][g_i]),
                        "acc_reward": float(scored["acc_rewards"][g_i]),
                        "fmt_reward": float(scored["fmt_rewards"][g_i]),
                        "tool_penalty": float(tool_pens[g_i]),
                        "pred_answer": scored["pred_answers"][g_i],
                        "gen_len": int(gen_lens[g_i]),
                        "think_len": int(think_lens[g_i]),
                        "max_len_hit": bool(max_hits[g_i] >= 1.0),
                        "tool_stats": dict(tool_stats[g_i]),
                        "completion": completions[g_i],
                    }
                    for g_i in range(n_g)
                ],
            }
            with open(self.rollouts_jsonl_path, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            md_all = list(grp_lines) + ["\n---\n"]
            for g_i in range(n_g):
                st = tool_stats[g_i]
                mem_tag = ("PERSIST" if carry_mask[g_i] else "CLEAN") if has_carry else "CLEAN"
                md_all.append(
                    f"#### Cand #{g_i} | Mem={mem_tag} | K2={'ON' if k2_mask[g_i] else 'OFF'} | "
                    f"Rew={scored['total_rewards'][g_i]:.2f} (Acc={scored['acc_rewards'][g_i]:.2f}, Fmt={scored['fmt_rewards'][g_i]:.2f}) | "
                    f"Len={gen_lens[g_i]}\n"
                    f"```text\n{completions[g_i]}\n```\n"
                )
            with open(self.latest_samples_md_path, "w", encoding="utf-8") as mf:
                mf.write("\n".join(md_all))
        except Exception:
            pass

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
        vram_peak_gb: float = 0.0,
        lrs: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        tot_calls = sum(self.win_tool_calls)
        tot_errs = sum(self.win_tool_errors)
        tool_call_rate = self._mean([1.0 if c > 0.0 else 0.0 for c in self.win_tool_calls])
        tool_err_rate = float(tot_errs / tot_calls) if tot_calls > 0.0 else 0.0
        total_judge_any = self.win_judge_calls + self.win_judge_ext_calls

        stats = {
            "reward/total_mean": self._mean(self.win_reward_mean),
            "reward/total_std": self._mean(self.win_reward_std),
            "reward/acc_mean": self._mean(self.win_acc_mean),
            "reward/fmt_mean": self._mean(self.win_fmt_mean),
            "reward/pass_at_g": self._mean(self.win_pass_at_g),
            "reward/all_fail_rate": self._mean(self.win_all_fail),
            "reward/all_pass_rate": self._mean(self.win_all_pass),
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

            "judge/k2_calls_in_win": float(self.win_judge_calls),
            "judge/ext_calls_in_win": float(self.win_judge_ext_calls),
            "judge/yes_rate": (self.win_judge_yes / total_judge_any) if total_judge_any > 0 else 0.0,
            "judge/parse_fail_rate": (self.win_judge_fails / self.win_judge_calls) if self.win_judge_calls > 0 else 0.0,
            "judge/length_bias_corr": _pearson_corr(self.win_judge_lens, self.win_judge_vals),

            "tools/call_rate": tool_call_rate,
            "tools/calls_per_traj": self._mean(self.win_tool_calls),
            "tools/python_calls_per_traj": self._mean(self.win_tool_py_calls),
            "tools/c_calls_per_traj": self._mean(self.win_tool_c_calls),
            "tools/error_rate": tool_err_rate,
            "tools/protocol_error_rate": self._mean(self.win_tool_proto_err),
            "tools/unclosed_call_rate": self._mean(self.win_tool_unclosed),
            "tools/markdown_fence_rate": self._mean(self.win_tool_md_fence),
            "tools/response_token_frac": self._mean(self.win_tool_resp_frac),
            "tools/penalty_mean": self._mean(self.win_tool_penalties),

            "perf/gen_sec": self._mean(self.win_gen_sec),
            "perf/judge_sec": self._mean(self.win_judge_sec),
            "perf/bwd_sec": self._mean(self.win_bwd_sec),
            "perf/mb_total_sec": self._mean(self.win_mb_sec),
            "perf/gen_tok_per_sec": self._mean(self.win_tok_per_sec),

            "reinjection/delta_s_norm": self._mean(self.win_delta_s_norm),
        }

        if self.win_tool_acc_with:
            stats["tools/acc_with_tool"] = self._mean(self.win_tool_acc_with)
        if self.win_tool_acc_no:
            stats["tools/acc_no_tool"] = self._mean(self.win_tool_acc_no)
        if self.win_sft_ce:
            stats["policy/sft_anchor_ce"] = self._mean(self.win_sft_ce)
        if lrs and len(lrs) >= 4:
            stats["policy/lr_ukb"] = float(lrs[0])
            stats["policy/lr_mem_v3"] = float(lrs[1])
            stats["policy/lr_lora"] = float(lrs[2])
            stats["policy/lr_sym"] = float(lrs[3])
        elif lrs and len(lrs) >= 3:
            stats["policy/lr_ukb"] = float(lrs[0])
            stats["policy/lr_lora"] = float(lrs[1])
            stats["policy/lr_sym"] = float(lrs[2])

        # Гейты памяти, UKB v2.1 и ON/OFF контраста
        import torch
        import torch.nn.functional as F
        with_mb = getattr(hybrid, "memory_bus", None)
        if with_mb is not None:
            stats["memory_bus/rosa_len_gain"] = float((0.05 + F.softplus(with_mb.symbolic.rosa.len_gain.float())).item())
            stats["memory_bus/engram_gate"] = float(torch.tanh(with_mb.symbolic.engram.gate.float()).item())
            if getattr(with_mb, "enable_larimar", False):
                stats["memory_bus/larimar_norm"] = float(with_mb.larimar.M_ep.float().norm().item())
                stats["memory_bus/coverage_scale"] = float(with_mb.coverage.penalty_scale.abs().item())
            if getattr(with_mb, "enable_semantic", False) and hasattr(with_mb, "semantic"):
                arch = with_mb.semantic.archive
                if hasattr(arch, "logit_scale"):
                    stats["memory_bus/mplus_logit_scale"] = float(arch.logit_scale.detach().float().item())
                if hasattr(arch, "_archives"):
                    stats["memory_bus/mplus_archive_chunks"] = float(sum(int(getattr(a, "n_items", 0)) for a in arch._archives))
                elif hasattr(arch, "chunks_contig"):
                    stats["memory_bus/mplus_archive_chunks"] = float(sum(len(c) for c in arch.chunks_contig))
            if hasattr(with_mb, "vcro") and getattr(with_mb.vcro, "_slots", None):
                stats["memory_bus/vcro_chunks_slot0"] = float(with_mb.vcro._slots[0].n_chunks)
        rwkv_m = getattr(hybrid, "rwkv", None)
        if rwkv_m is not None:
            mac_r = getattr(rwkv_m, "mac_readouts", None)
            if mac_r and len(mac_r) > 0:
                g_vals = [float(torch.tanh(m.gate.detach().float()).abs().item()) for m in mac_r.values() if hasattr(m, "gate")]
                if g_vals:
                    stats["memory_bus/mac_gate_abs_mean"] = float(sum(g_vals) / len(g_vals))
            dm_m = getattr(rwkv_m, "ds_msh", None)
            if dm_m is not None and hasattr(dm_m, "w_slow_shift_raw"):
                stats["memory_bus/ds_msh_shift_mean"] = float(F.softplus(dm_m.w_slow_shift_raw.detach().float()).clamp(0.0, 4.0).mean().item())
            ph_m = getattr(rwkv_m, "pointer_head", None)
            if ph_m is not None and hasattr(ph_m, "ind2_gain"):
                stats["memory_bus/ptr_ind2_gain_mean"] = float(F.softplus(ph_m.ind2_gain.detach().float()).mean().item())
        ukb = getattr(hybrid, "ukb", None)
        if ukb is not None:
            v_sc = F.softplus(ukb.reinjection.v_scale_raw.float())
            stats["ukb/v_scale_mean"] = float(v_sc.mean().item())
            stats["ukb/bus_gate_mean"] = self._mean(self.win_ukb_bus_gate)
            stats["ukb/router_mean"] = self._mean(self.win_ukb_router)
            stats["ukb/conf_mean"] = self._mean(self.win_ukb_conf)
            stats["ukb/sane_clip_frac"] = self._mean(self.win_ukb_sane_clip)
            if self.win_sane_tau_mean:
                stats["ukb/sane_tau_mean"] = self._mean(self.win_sane_tau_mean)
            stats["ukb/gate_contrast_loss"] = self._mean(self.win_gate_contrast_loss)
            stats["ukb/gate_band_loss"] = self._mean(self.win_gate_band_loss)
        elif hasattr(hybrid, "state_reinjection"):
            alphas = torch.tanh(hybrid.state_reinjection.alpha).abs()
            stats["reinjection/alpha_mean_abs"] = float(alphas.mean().item())
            stats["reinjection/alpha_max_abs"] = float(alphas.max().item())
        if self.win_k2_delta_rew:
            stats["contrast/k2_on_reward"] = self._mean(self.win_k2_on_rew)
            stats["contrast/k2_off_reward"] = self._mean(self.win_k2_off_rew)
            stats["contrast/k2_delta_reward"] = self._mean(self.win_k2_delta_rew)
            stats["contrast/k2_on_acc"] = self._mean(self.win_k2_on_acc)
            stats["contrast/k2_off_acc"] = self._mean(self.win_k2_off_acc)
            stats["contrast/k2_delta_acc"] = self._mean(self.win_k2_delta_acc)

        if getattr(hybrid, "enable_arith_module", False) and getattr(hybrid, "arith_module", None) is not None:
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

        if self.win_pers_rew and self.win_clean_rew:
            p_rew = self._mean(self.win_pers_rew)
            c_rew = self._mean(self.win_clean_rew)
            p_acc = self._mean(self.win_pers_acc)
            c_acc = self._mean(self.win_clean_acc)
            p_pass = self._mean(self.win_pers_pass)
            c_pass = self._mean(self.win_clean_pass)
            stats["persistent/reward_persist"] = p_rew
            stats["persistent/reward_clean"] = c_rew
            stats["persistent/reward_delta"] = p_rew - c_rew
            stats["persistent/acc_persist"] = p_acc
            stats["persistent/acc_clean"] = c_acc
            stats["persistent/acc_delta"] = p_acc - c_acc
            stats["persistent/fmt_persist"] = self._mean(self.win_pers_fmt)
            stats["persistent/fmt_clean"] = self._mean(self.win_clean_fmt)
            stats["persistent/pass_at_half_persist"] = p_pass
            stats["persistent/pass_at_half_clean"] = c_pass
            stats["persistent/think_len_persist"] = self._mean(self.win_pers_think)
            stats["persistent/think_len_clean"] = self._mean(self.win_clean_think)
            stats["persistent/rep_rate_persist"] = self._mean(self.win_pers_rep)
            stats["persistent/rep_rate_clean"] = self._mean(self.win_clean_rep)
            stats["persistent/max_len_hit_persist"] = self._mean(self.win_pers_maxhit)
            stats["persistent/max_len_hit_clean"] = self._mean(self.win_clean_maxhit)
            stats["persistent/carry_streak"] = float(self.last_carry_streak)
            stats["persistent/carry_accum_tokens"] = float(self.last_carry_tokens)
            if self.win_pers_state_norm:
                stats["persistent/carry_state_norm"] = self._mean(self.win_pers_state_norm)

            self.pers_hist_steps.append(step)
            self.pers_hist_acc_p.append(p_acc)
            self.pers_hist_acc_c.append(c_acc)
            self.pers_hist_rew_p.append(p_rew)
            self.pers_hist_rew_c.append(c_rew)
            self.pers_hist_pass_p.append(p_pass)
            self.pers_hist_pass_c.append(c_pass)

        for k, v in stats.items():
            writer.add_scalar(k, v, step)
        writer.add_scalar("perf/vram_gb", vram_gb, step)
        if vram_peak_gb > 0.0:
            writer.add_scalar("perf/vram_peak_gb", vram_peak_gb, step)
        writer.add_scalar("perf/ram_mb", ram_mb, step)

        # Истории графиков
        self.pareto_steps.append(step)
        self.pareto_kls.append(stats["policy/kl_divergence"])
        self.pareto_rewards.append(stats["reward/total_mean"])

        self.tool_hist_steps.append(step)
        self.tool_hist_call_rate.append(tool_call_rate)
        self.tool_hist_err_rate.append(tool_err_rate)
        self.tool_hist_acc_with.append(stats.get("tools/acc_with_tool", float("nan")))
        self.tool_hist_acc_no.append(stats.get("tools/acc_no_tool", float("nan")))

        # Гистограммы в TensorBoard
        if self.win_group_rewards_flat:
            writer.add_histogram("viz/group_reward_hist", np.asarray(self.win_group_rewards_flat, dtype=np.float32), step)
        if self.win_gen_len:
            writer.add_histogram("viz/gen_len_hist", np.asarray(self.win_gen_len, dtype=np.float32), step)
        if self.win_tool_calls:
            writer.add_histogram("viz/tool_calls_hist", np.asarray(self.win_tool_calls, dtype=np.float32), step)

        # Таблица в progress.md (включая сравнение Persist vs Clean)
        p_acc = stats.get("persistent/acc_persist", float("nan"))
        c_acc = stats.get("persistent/acc_clean", float("nan"))
        d_acc = stats.get("persistent/acc_delta", 0.0)
        p_rew = stats.get("persistent/reward_persist", float("nan"))
        c_rew = stats.get("persistent/reward_clean", float("nan"))
        c_tok = int(stats.get("persistent/carry_accum_tokens", 0))
        s_norm = stats.get("persistent/carry_state_norm", 0.0)
        pc_acc_s = f"{p_acc:.2f}/{c_acc:.2f} ({d_acc:+.2f})" if math.isfinite(p_acc) else "—"
        pc_rew_s = f"{p_rew:.2f}/{c_rew:.2f}" if math.isfinite(p_rew) else "—"
        with open(progress_md_path, "a", encoding="utf-8") as f:
            f.write(
                f"| {step} | {stats['reward/total_mean']:.4f} | {stats['reward/total_std']:.3f} | "
                f"{stats['reward/math_exact']:.3f} | {stats['reward/pass_at_g']:.2f} | "
                f"{pc_acc_s} | {pc_rew_s} | {c_tok:,} | {s_norm:.1f} | "
                f"{stats['reward/format_compliance']:.2f} | {stats['policy/kl_divergence']:.4f} | "
                f"{stats['policy/clip_fraction']:.3f} | {stats['length/think_tokens_mean']:.0f} | "
                f"{stats['perf/gen_tok_per_sec']:.0f} | {vram_gb:.2f} |\n"
            )
            f.flush()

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

        # 4. Tool Usage & Accuracy Dynamics
        if len(self.tool_hist_steps) >= 2:
            try:
                fig, ax = plt.subplots(figsize=(6, 4), dpi=110)
                ax.plot(self.tool_hist_steps, self.tool_hist_call_rate, label="Tool Call Rate", marker="o", ms=3)
                ax.plot(self.tool_hist_steps, self.tool_hist_err_rate, label="Tool Error Rate", linestyle="--")
                ax.plot(self.tool_hist_steps, self.tool_hist_acc_with, label="Acc (With Tool)", linewidth=2)
                ax.plot(self.tool_hist_steps, self.tool_hist_acc_no, label="Acc (No Tool)", linestyle=":")
                ax.set_ylim(-0.05, 1.05)
                ax.set_xlabel("Microbatch")
                ax.set_ylabel("Rate / Accuracy")
                ax.set_title(f"Tool Usage & Accuracy Dynamics (mb {step})")
                ax.legend(loc="best", fontsize=8)
                ax.grid(True, linestyle=":", alpha=0.5)
                fig.tight_layout()
                fig.savefig(os.path.join(self.log_dir, "tool_dynamics.png"))
                writer.add_figure("viz/tool_dynamics", fig, global_step=step)
                plt.close(fig)
            except Exception:
                pass

        # 5. Persistent vs Clean Quality Dynamics
        if len(self.pers_hist_steps) >= 2:
            try:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=110)
                ax1.plot(self.pers_hist_steps, self.pers_hist_acc_p, label="Acc (PERSIST)", linewidth=2)
                ax1.plot(self.pers_hist_steps, self.pers_hist_acc_c, label="Acc (CLEAN)", linestyle="--", linewidth=2)
                ax1.plot(self.pers_hist_steps, self.pers_hist_pass_p, label="Pass@Half (PERSIST)", alpha=0.65)
                ax1.plot(self.pers_hist_steps, self.pers_hist_pass_c, label="Pass@Half (CLEAN)", linestyle=":", alpha=0.65)
                ax1.set_ylim(-0.05, 1.05)
                ax1.set_xlabel("Microbatch")
                ax1.set_ylabel("Accuracy / Pass@Half")
                ax1.set_title(f"Accuracy: Persistent vs Clean (mb {step})")
                ax1.legend(loc="best", fontsize=8)
                ax1.grid(True, linestyle=":", alpha=0.5)

                ax2.plot(self.pers_hist_steps, self.pers_hist_rew_p, label="Reward (PERSIST)", linewidth=2)
                ax2.plot(self.pers_hist_steps, self.pers_hist_rew_c, label="Reward (CLEAN)", linestyle="--", linewidth=2)
                ax2.set_xlabel("Microbatch")
                ax2.set_ylabel("Mean Reward")
                ax2.set_title(f"Reward: Persistent vs Clean (mb {step})")
                ax2.legend(loc="best", fontsize=8)
                ax2.grid(True, linestyle=":", alpha=0.5)

                fig.tight_layout()
                fig.savefig(os.path.join(self.log_dir, "persistent_vs_clean.png"))
                writer.add_figure("viz/persistent_vs_clean_dynamics", fig, global_step=step)
                plt.close(fig)
            except Exception:
                pass