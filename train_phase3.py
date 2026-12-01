# =============================================================================
# ФАЗА 3: CO-ADAPTATION ЧЕРЕЗ GRPO + LLM-JUDGE (K2-HORIZON 0.9B) НА RTX 3060 12 ГБ
# =============================================================================
import os
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import math
import time
import random
import argparse
import importlib.util
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

_orig_find_spec = importlib.util.find_spec
def _patched_find_spec(name, *args, **kwargs):
    if name == "torchaudio":
        return None
    return _orig_find_spec(name, *args, **kwargs)
importlib.util.find_spec = _patched_find_spec

import psutil
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from safetensors.torch import load_file
from transformers import AutoTokenizer
from tqdm import tqdm

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM
from src.phase3_dataset import Phase3GRPODataset
from src.phase3_verifier import K2JudgeVerifier
from src.phase3_logger import Phase3MetricsTracker
from src.rwkv_lora import apply_lora_to_rwkv, get_lora_state_dict, load_lora_state_dict

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False


def sample_top_p_batch(logits: torch.Tensor, temperature: float = 0.8, top_p: float = 0.95) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Батчевое стохастическое сэмплирование (temperature + top_p).
    logits: [G, V] (float32).
    Возвращает: (next_tokens [G], selected_logprobs [G], entropy [G]).
    """
    full_logprobs = F.log_softmax(logits.float(), dim=-1)
    full_probs = torch.exp(full_logprobs)
    entropy = -(full_probs * full_logprobs).sum(dim=-1)

    if temperature <= 1e-4:
        next_tok = torch.argmax(full_logprobs, dim=-1)
        sel_lp = full_logprobs.gather(1, next_tok.unsqueeze(-1)).squeeze(-1)
        return next_tok, sel_lp, entropy

    scaled = logits.float() / temperature
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
        remove_mask[:, 0] = False
        scaled_masked = scaled.clone()
        scaled_masked.scatter_(1, sorted_idx, sorted_logits.masked_fill(remove_mask, -float("inf")))
    else:
        scaled_masked = scaled

    probs_samp = torch.softmax(scaled_masked, dim=-1)
    next_tok = torch.multinomial(probs_samp, num_samples=1).squeeze(-1)
    sel_lp = full_logprobs.gather(1, next_tok.unsqueeze(-1)).squeeze(-1)
    return next_tok, sel_lp, entropy


@torch.no_grad()
def generate_grpo_group(
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer,
    prompt_text: str,
    group_size: int = 4,
    max_prompt_len: int = 256,
    max_new_tokens: int = 1024,
    temperature: float = 0.8,
    top_p: float = 0.95,
    chunk_size: int = 128,
    disable_bank: bool = False,
    shuffle_bank: bool = False,
    device: str = "cuda",
) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[str]]:
    """
    Генерирует группу из G кандидатов для одного промпта в рекуррентном режиме O(1).
    Возвращает:
      prompt_ids: [L_p]
      gen_ids_list: список из G тензоров длины L_i
      old_lp_list: список из G тензоров лог-вероятностей длины L_i
      completions: список из G декодированных строк
    """
    was_training = hybrid.training
    hybrid.eval()

    enc = tokenizer.encode(prompt_text, add_special_tokens=False)
    if len(enc) > max_prompt_len:
        enc = enc[-max_prompt_len:]
    prompt_ids = torch.tensor(enc, dtype=torch.long, device=device)  # [L_p]
    G = group_size
    prompt_batch = prompt_ids.unsqueeze(0).expand(G, -1).contiguous()

    use_mem = (hybrid.memory_bus is not None) and (not disable_bank)
    if use_mem:
        hybrid.memory_bus.reset_session()
    sym_hook = hybrid.memory_bus.apply_symbolic_step if use_mem else None

    states = hybrid.rwkv.get_initial_states(G, device, dtype=torch.bfloat16)
    for st in states:
        st["att"]["att"] = st["att"]["att"].float()

    # Prefill по чанкам chunk_size
    L_p = prompt_batch.shape[1]
    logits = None
    for start in range(0, L_p, chunk_size):
        p_chunk = prompt_batch[:, start : start + chunk_size]
        logits, states, _, _, hiddens = hybrid.rwkv(
            idx=p_chunk, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook
        )
        if not disable_bank:
            states, _ = hybrid.forward_chunk_knowledge(
                current_states=states,
                layer_hiddens=hiddens,
                disable_knowledge_bank=False,
                shuffle_bank=shuffle_bank,
                disable_memory_bus=False,
            )

    eos_id = tokenizer.eos_token_id
    gen_tokens_per_b: List[List[int]] = [[] for _ in range(G)]
    gen_lps_per_b: List[List[float]] = [[] for _ in range(G)]
    gen_ent_per_b: List[List[float]] = [[] for _ in range(G)]
    finished = [False] * G
    active_orig = list(range(G))

    cur_logits = logits[:, -1, :]
    for step in range(max_new_tokens):
        next_tok, sel_lp, ent_t = sample_top_p_batch(cur_logits, temperature=temperature, top_p=top_p)
        tok_list = next_tok.tolist()
        lp_list = sel_lp.tolist()
        ent_list = ent_t.tolist()

        for local_b, b in enumerate(active_orig):
            t_id = int(tok_list[local_b])
            if t_id == 0 or (eos_id is not None and t_id == eos_id):
                finished[b] = True
                continue
            gen_tokens_per_b[b].append(t_id)
            gen_lps_per_b[b].append(float(lp_list[local_b]))
            gen_ent_per_b[b].append(float(ent_list[local_b]))
            if len(gen_tokens_per_b[b]) >= 4 and len(gen_tokens_per_b[b]) % 4 == 0:
                tail = tokenizer.decode(gen_tokens_per_b[b][-16:], skip_special_tokens=False)
                if "</answer>" in tail or "\n\nUser:" in tail or "<think>" in tail:
                    finished[b] = True
                elif "</think>" in tail or "\\boxed{" in tail or "Answer:" in tail or "Ответ:" in tail:
                    full_b = tokenizer.decode(gen_tokens_per_b[b], skip_special_tokens=False)
                    if full_b.count("</think>") >= 2:
                        finished[b] = True
                    elif "</think>" in full_b:
                        think_part, after_t = full_b.split("</think>", 1)
                        if after_t.count("\\boxed{") >= 2 or after_t.count("Answer:") >= 2 or after_t.count("Ответ:") >= 2:
                            finished[b] = True
                        elif ("\\boxed{" in after_t and "}" in after_t.split("\\boxed{", 1)[1] and ("\n" in tail or tail.endswith("."))) or len(after_t) > 400:
                            finished[b] = True
                    else:
                        # До </think> допускаем до 3 промежуточных \boxed{...}; обрываем только при >3 или повторе Answer:/Ответ:
                        if full_b.count("\\boxed{") > 3 or full_b.count("Answer:") >= 2 or full_b.count("Ответ:") >= 2:
                            finished[b] = True

        if all(finished):
            break

        # Динамическое сжатие батча: исключаем завершившиеся траектории из вычислений
        keep_local = [lb for lb, orig_b in enumerate(active_orig) if not finished[orig_b]]
        if len(keep_local) < len(active_orig):
            keep_idx = torch.tensor(keep_local, dtype=torch.long, device=device)
            next_tok = next_tok[keep_idx]
            # Создаём новый список словарей, чтобы не мутировать кэш CUDA Graph (cg_states) на месте
            states = [
                {
                    "att": {
                        "shift": st["att"]["shift"][keep_idx].clone(),
                        "att": st["att"]["att"][keep_idx].clone(),
                    },
                    "ffn": {
                        "shift": st["ffn"]["shift"][keep_idx].clone(),
                    },
                }
                for st in states
            ]
            if use_mem and hasattr(hybrid.memory_bus, "slice_batch"):
                hybrid.memory_bus.slice_batch(keep_local)
            active_orig = [active_orig[lb] for lb in keep_local]

        nx = next_tok.unsqueeze(1)  # [B_active, 1]
        logits_step, states, _, _, hiddens = hybrid.rwkv(
            idx=nx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook
        )
        cur_logits = logits_step[:, -1, :]
        if (not disable_bank) and ((step + 1) % chunk_size == 0):
            states, _ = hybrid.forward_chunk_knowledge(
                current_states=states,
                layer_hiddens=hiddens,
                disable_knowledge_bank=False,
                shuffle_bank=shuffle_bank,
                disable_memory_bus=False,
            )

    if was_training:
        hybrid.train()

    gen_ids_list = [torch.tensor(t if t else [eos_id or 0], dtype=torch.long, device=device) for t in gen_tokens_per_b]
    old_lp_list = [torch.tensor(lp if lp else [0.0], dtype=torch.float32, device=device) for lp in gen_lps_per_b]
    completions = [tokenizer.decode(t, skip_special_tokens=False) for t in gen_tokens_per_b]
    mean_entropies = [float(sum(e) / len(e)) if e else 0.0 for e in gen_ent_per_b]
    max_len_hits = [0.0 if finished[b] else 1.0 for b in range(G)]
    think_lens = []
    for comp, tids in zip(completions, gen_tokens_per_b):
        if "</think>" in comp:
            t_part = comp.split("</think>", 1)[0]
            think_lens.append(len(tokenizer.encode(t_part, add_special_tokens=False)))
        else:
            think_lens.append(len(tids))
    return prompt_ids, gen_ids_list, old_lp_list, completions, mean_entropies, max_len_hits, think_lens


def compute_sequence_logprobs_chunked(
    hybrid: HybridRWKV7KnowledgeBank,
    prompt_ids: torch.Tensor,
    gen_ids: torch.Tensor,
    chunk_size: int = 128,
    disable_bank: bool = False,
    with_grad: bool = True,
) -> Tuple[torch.Tensor, float]:
    """
    Прогоняет [prompt_ids, gen_ids] чанками по 128 токенов через forward_tbptt
    и возвращает (log-probs для gen_ids [L_gen], средняя норма Фробениуса Delta S_l).
    """
    full_seq = torch.cat([prompt_ids, gen_ids], dim=0)  # [L_p + L_g]
    x_in = full_seq[:-1].unsqueeze(0)  # [1, L-1]
    y_tgt = full_seq[1:].unsqueeze(0)  # [1, L-1]
    L_total = x_in.shape[1]
    L_p = prompt_ids.shape[0]
    L_g = gen_ids.shape[0]

    pad_rem = (chunk_size - (L_total % chunk_size)) % chunk_size
    if pad_rem > 0:
        x_in = F.pad(x_in, (0, pad_rem), value=0)
        y_tgt = F.pad(y_tgt, (0, pad_rem), value=-100)

    num_chunks = x_in.shape[1] // chunk_size
    in_chunks = [x_in[:, i * chunk_size : (i + 1) * chunk_size] for i in range(num_chunks)]
    tgt_chunks = [y_tgt[:, i * chunk_size : (i + 1) * chunk_size] for i in range(num_chunks)]

    init_st = None
    if with_grad:
        init_st = hybrid.rwkv.get_initial_states(1, prompt_ids.device, dtype=torch.bfloat16)
        for st in init_st:
            st["att"]["att"] = st["att"]["att"].float()

    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        logits_list, _, delta_states, _ = hybrid.forward_tbptt(
            token_chunks=in_chunks,
            initial_states=init_st,
            modality_dropout=0.0,
            disable_knowledge_bank=disable_bank,
            shuffle_bank=False,
            reset_memory_bus=(not disable_bank),
            disable_memory_bus=disable_bank,
        )
        all_lp = []
        for lc, tc in zip(logits_list, tgt_chunks):
            lp_c = -F.cross_entropy(
                lc.float().reshape(-1, lc.size(-1)),
                tc.reshape(-1),
                reduction="none",
                ignore_index=-100,
            ).view(tc.shape[1])
            all_lp.append(lp_c)

        ds_norm = 0.0
        if delta_states:
            norms = [ds.detach().float().norm().item() for dl in delta_states for ds in dl]
            if norms:
                ds_norm = float(sum(norms) / len(norms))

        flat_lp = torch.cat(all_lp, dim=0)
        return flat_lp[L_p - 1 : L_p - 1 + L_g], ds_norm


@torch.no_grad()
def compute_batch_ref_logprobs_chunked(
    hybrid: HybridRWKV7KnowledgeBank,
    prompt_ids: torch.Tensor,
    gen_ids_list: List[torch.Tensor],
    chunk_size: int = 128,
) -> List[torch.Tensor]:
    """
    Батчевый расчёт ref_lp (disable_bank=True, no_grad) сразу для всей группы G траекторий.
    """
    G = len(gen_ids_list)
    if G == 0:
        return []
    L_p = int(prompt_ids.shape[0])
    max_total = max(L_p + int(g.shape[0]) for g in gen_ids_list)
    L_seq = max_total - 1
    pad_rem = (chunk_size - (L_seq % chunk_size)) % chunk_size
    L_pad = L_seq + pad_rem

    device = prompt_ids.device
    x_batch = torch.zeros((G, L_pad), dtype=torch.long, device=device)
    y_batch = torch.full((G, L_pad), -100, dtype=torch.long, device=device)
    for i, g_ids in enumerate(gen_ids_list):
        full_i = torch.cat([prompt_ids, g_ids], dim=0)
        len_i = int(full_i.shape[0]) - 1
        x_batch[i, :len_i] = full_i[:-1]
        y_batch[i, :len_i] = full_i[1:]

    num_chunks = L_pad // chunk_size
    in_chunks = [x_batch[:, c * chunk_size : (c + 1) * chunk_size] for c in range(num_chunks)]
    tgt_chunks = [y_batch[:, c * chunk_size : (c + 1) * chunk_size] for c in range(num_chunks)]

    logits_list, _, _, _ = hybrid.forward_tbptt(
        token_chunks=in_chunks,
        initial_states=None,
        modality_dropout=0.0,
        disable_knowledge_bank=True,
        shuffle_bank=False,
        reset_memory_bus=False,
        disable_memory_bus=True,
    )
    all_lp = []
    for lc, tc in zip(logits_list, tgt_chunks):
        lp_c = -F.cross_entropy(
            lc.float().reshape(-1, lc.size(-1)),
            tc.reshape(-1),
            reduction="none",
            ignore_index=-100,
        ).view(G, chunk_size)
        all_lp.append(lp_c)

    flat_lp = torch.cat(all_lp, dim=1)
    return [
        flat_lp[i, L_p - 1 : L_p - 1 + int(gen_ids_list[i].shape[0])].detach()
        for i in range(G)
    ]


def compute_batch_logprobs_chunked_with_grad(
    hybrid: HybridRWKV7KnowledgeBank,
    prompt_ids: torch.Tensor,
    gen_ids_list: List[torch.Tensor],
    chunk_size: int = 128,
    disable_bank: bool = False,
) -> Tuple[List[torch.Tensor], float]:
    """
    Батчевый расчёт log-probs с градиентами для мини-батча (например, B=2) через forward_tbptt.
    """
    B = len(gen_ids_list)
    if B == 0:
        return [], 0.0
    L_p = int(prompt_ids.shape[0])
    max_total = max(L_p + int(g.shape[0]) for g in gen_ids_list)
    L_seq = max_total - 1
    pad_rem = (chunk_size - (L_seq % chunk_size)) % chunk_size
    L_pad = L_seq + pad_rem

    device = prompt_ids.device
    x_batch = torch.zeros((B, L_pad), dtype=torch.long, device=device)
    y_batch = torch.full((B, L_pad), -100, dtype=torch.long, device=device)
    for i, g_ids in enumerate(gen_ids_list):
        full_i = torch.cat([prompt_ids, g_ids], dim=0)
        len_i = int(full_i.shape[0]) - 1
        x_batch[i, :len_i] = full_i[:-1]
        y_batch[i, :len_i] = full_i[1:]

    num_chunks = L_pad // chunk_size
    in_chunks = [x_batch[:, c * chunk_size : (c + 1) * chunk_size] for c in range(num_chunks)]
    tgt_chunks = [y_batch[:, c * chunk_size : (c + 1) * chunk_size] for c in range(num_chunks)]

    init_st = hybrid.rwkv.get_initial_states(B, device, dtype=torch.bfloat16)
    for st in init_st:
        st["att"]["att"] = st["att"]["att"].float()

    logits_list, _, delta_states, _ = hybrid.forward_tbptt(
        token_chunks=in_chunks,
        initial_states=init_st,
        modality_dropout=0.0,
        disable_knowledge_bank=disable_bank,
        shuffle_bank=False,
        reset_memory_bus=(not disable_bank),
        disable_memory_bus=disable_bank,
    )
    all_lp = []
    for lc, tc in zip(logits_list, tgt_chunks):
        lp_c = -F.cross_entropy(
            lc.float().reshape(-1, lc.size(-1)),
            tc.reshape(-1),
            reduction="none",
            ignore_index=-100,
        ).view(B, chunk_size)
        all_lp.append(lp_c)

    ds_norm = 0.0
    if delta_states:
        norms = [ds.detach().float().norm().item() for dl in delta_states for ds in dl]
        if norms:
            ds_norm = float(sum(norms) / len(norms))

    flat_lp = torch.cat(all_lp, dim=1)
    return [
        flat_lp[i, L_p - 1 : L_p - 1 + int(gen_ids_list[i].shape[0])]
        for i in range(B)
    ], ds_norm


@torch.no_grad()
def run_ablation_eval(
    hybrid: HybridRWKV7KnowledgeBank,
    rwkv_tok,
    verifier: K2JudgeVerifier,
    eval_samples: List[Dict[str, Any]],
    step: int,
    writer,
    chunk_size: int = 128,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Контрольная валидация:
      - Hybrid vs No-Bank (Delta S = 0) vs Shuffle-Bank
      - Ложные срабатывания K2-судьи на точных задачах (judge/false_positive_on_exact)
      - Fixed Prompt Trajectory Diff в TensorBoard (add_text)
    """
    modes = [
        ("hybrid", False, False),
        ("no_bank", True, False),
        ("shuffle_bank", False, True),
    ]
    results: Dict[str, float] = {}
    outputs_by_mode: Dict[str, List[str]] = {m[0]: [] for m in modes}
    exact_wrong_for_fp: List[Dict[str, str]] = []

    for m_name, dis_bank, shuf_bank in modes:
        acc_sum = 0.0
        fmt_sum = 0.0
        for ex in eval_samples:
            _, _, _, comps, _, _, _ = generate_grpo_group(
                hybrid=hybrid,
                tokenizer=rwkv_tok,
                prompt_text=ex["prompt_text"],
                group_size=2,
                max_prompt_len=256,
                max_new_tokens=384,
                temperature=0.0,
                top_p=1.0,
                chunk_size=chunk_size,
                disable_bank=dis_bank,
                shuffle_bank=shuf_bank,
                device=device,
            )
            outputs_by_mode[m_name].append(comps[0])
            scored = verifier.score_group(
                completions=[comps[0]],
                question_text=ex["question_text"],
                reference_text=ex["reference_text"],
                exact_target=ex["exact_target"],
                eval_mode=ex["eval_mode"],
            )
            acc_sum += scored["acc_rewards"][0]
            fmt_sum += scored["fmt_rewards"][0]
            if m_name == "hybrid" and ex.get("exact_target"):
                exact_wrong_for_fp.append({
                    "question_text": ex["question_text"],
                    "reference_text": ex["reference_text"],
                    "pred_answer": scored["pred_answers"][0],
                    "exact_target": ex["exact_target"],
                })
        n = max(1, len(eval_samples))
        results[f"eval/{m_name}_acc"] = acc_sum / n
        results[f"eval/{m_name}_fmt"] = fmt_sum / n

    results["ablation/delta_s_gain"] = results["eval/hybrid_acc"] - results["eval/no_bank_acc"]
    results["ablation/shuffle_bank_drop"] = results["eval/hybrid_acc"] - results["eval/shuffle_bank_acc"]
    results["judge/false_positive_on_exact"] = verifier.measure_judge_false_positive(exact_wrong_for_fp)

    # Fixed Prompt Trajectory Diff (сравнение Hybrid vs No-Bank)
    diff_rows = [
        f"### Fixed Prompt Trajectory Diff (step {step})\n",
        "| Задача | Эталон | Hybrid (K2+Mem) | No-Bank (ΔS=0) |",
        "|:---|:---:|:---|:---|",
    ]
    for idx_ex, ex in enumerate(eval_samples[:5]):
        q_short = ex["question_text"][:150].replace("\n", " ").replace("|", "/")
        ref_short = (ex.get("exact_target") or ex["reference_text"])[:60].replace("\n", " ").replace("|", "/")
        h_short = outputs_by_mode["hybrid"][idx_ex][-450:].replace("\n", " ").replace("|", "/")
        nb_short = outputs_by_mode["no_bank"][idx_ex][-450:].replace("\n", " ").replace("|", "/")
        diff_rows.append(f"| `{q_short}` | `{ref_short}` | `{h_short}` | `{nb_short}` |")
    writer.add_text("viz/fixed_prompt_trajectory_diff", "\n".join(diff_rows), global_step=step)
    return results


def save_phase3_checkpoint(
    hybrid: HybridRWKV7KnowledgeBank,
    step: int,
    avg_reward: float,
    consumed_prompts: int,
    path: str,
    microbatch_idx: int = 0,
):
    lora_sd = get_lora_state_dict(hybrid.rwkv)
    payload = {
        "step": step,
        "microbatch_idx": microbatch_idx,
        "reward": avg_reward,
        "consumed_prompts": consumed_prompts,
        "phase": "3",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "memory_probes": {k: v.cpu() for k, v in hybrid.memory_probes.state_dict().items()},
        "query_proj": {k: v.cpu() for k, v in hybrid.query_proj.state_dict().items()},
        "perceiver": {k: v.cpu() for k, v in hybrid.perceiver.state_dict().items()},
        "cross_attn": {k: v.cpu() for k, v in hybrid.cross_attn.state_dict().items()},
        "state_reinjection": {k: v.cpu() for k, v in hybrid.state_reinjection.state_dict().items()},
    }
    if lora_sd:
        payload["rwkv_lora"] = lora_sd
    else:
        payload["rwkv"] = {k: v.cpu() for k, v in hybrid.rwkv.state_dict().items()}
    if hybrid.memory_bus is not None:
        payload["memory_bus"] = {k: v.cpu() for k, v in hybrid.memory_bus.state_dict().items()}
    torch.save(payload, path)
    print(f"\n[Checkpoint Phase 3] Сохранено -> {path} (step={step}, reward={avg_reward:.4f})", flush=True)

    # Авто-ротация: оставляем только 5 последних phase3_mb_*.pt, чтобы не переполнять диск
    try:
        import glob
        ckpt_dir = os.path.dirname(path)
        mb_files = sorted(glob.glob(os.path.join(ckpt_dir, "phase3_mb_*.pt")))
        if len(mb_files) > 5:
            for old_f in mb_files[:-5]:
                os.remove(old_f)
    except Exception:
        pass


def train_phase3():
    parser = argparse.ArgumentParser(description="Фаза 3: Co-Adaptation через GRPO + K2-Judge на RTX 3060 12 ГБ")
    parser.add_argument("--exp_name", type=str, default="exp_001_phase3_grpo")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--phase25_ckpt", type=str, default=r"checkpoints/phase2_5/phase2_5_best.pt")
    parser.add_argument("--resume_ckpt", type=str, default=None)
    parser.add_argument("--dataset_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_unified.parquet")
    parser.add_argument("--dm_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_arith_dm_only.parquet")
    parser.add_argument("--use_deepmind_math", action="store_true", help="Использовать только DeepMind Math")
    parser.add_argument("--group_size", type=int, default=4, help="Число роллаутов G на один запрос")
    parser.add_argument("--grad_accum", type=int, default=4, help="Число групп на 1 шаг оптимизатора (4 * 4 = 16 траекторий)")
    parser.add_argument("--bwd_mini_batch", type=int, default=2, help="Размер мини-батча при backward в GRPO")
    parser.add_argument("--max_prompt_len", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--adapter_lr", type=float, default=5e-5)
    parser.add_argument("--rwkv_lr", type=float, default=1e-5, help="LR для LoRA на RWKV-7 (или полного FT при --no_lora)")
    parser.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=True, help="Использовать LoRA на RWKV-7 (экономия ~5-6 ГБ VRAM)")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_beta", type=float, default=0.08)
    parser.add_argument("--modality_dropout", type=float, default=0.15)
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--log_every", type=int, default=3, help="Интервал усреднённого логирования (в микробатчах)")
    parser.add_argument("--text_log_every", type=int, default=1, help="Интервал подробного логирования текстов групп GRPO в TensorBoard (в микробатчах)")
    parser.add_argument("--plot_every", type=int, default=50, help="Интервал перерисовки графиков Фазы 3 (в микробатчах)")
    parser.add_argument("--save_every", type=int, default=50, help="Интервал сохранения чекпоинтов (в микробатчах)")
    parser.add_argument("--eval_every", type=int, default=50, help="Интервал ablation-оценки Hybrid vs No-Bank (в шагах оптимизатора)")
    parser.add_argument("--gemma_model", type=str, default="models/gemma-4-31b-it", help="Арбитр Gemma 4 31B по Gemini API")
    parser.add_argument("--gemma_audit_rate", type=float, default=0.05, help="Доля сложных случаев для аудита через Gemma 4 31B")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start_step", type=int, default=0, help="Начальный шаг прогресс-бара (при старте с нового phase25_ckpt)")
    parser.add_argument("--skip_prompts", type=int, default=-1, help="Сколько промптов датасета пропустить (-1 = auto: start_step * grad_accum)")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_ckpt_dir = os.path.join("checkpoints", "phase3")
    log_dir = os.path.join("logs", "phase3", args.exp_name)
    os.makedirs(out_ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    print("=" * 80)
    print(" ФАЗА 3: CO-ADAPTATION (GRPO + K2-0.9B LLM-JUDGE) НА RTX 3060 12 ГБ")
    print(f" G={args.group_size} | grad_accum={args.grad_accum} | adapter_lr={args.adapter_lr} | rwkv_lr={args.rwkv_lr}")
    print("=" * 80)

    # 1. Загрузка K2-Horizon (0.9B) в BF16 (заморожена: Банк знаний + LLM-Judge)
    print("[1/4] Загрузка K2-Horizon (0.9B)...")
    k2_tok = AutoTokenizer.from_pretrained(args.k2_path, trust_remote_code=True)
    k2_cfg = K2HorizonConfig()
    k2_model = K2HorizonForCausalLM(k2_cfg)
    sf_file = os.path.join(args.k2_path, "model-00000-of-00001.safetensors")
    if os.path.exists(sf_file):
        k2_model.load_state_dict(load_file(sf_file, device="cpu"), strict=False)
    k2_model = k2_model.to(device=device, dtype=torch.bfloat16)
    k2_model.eval()
    for p in k2_model.parameters():
        p.requires_grad = False

    # 2. Загрузка RWKV-7 (1.5B) в BF16 с обязательным gradient_checkpointing
    print("[2/4] Загрузка RWKV-7 (1.5B)...")
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)
    rwkv_model.gradient_checkpointing = True
    rwkv_model.train()
    for p in rwkv_model.parameters():
        p.requires_grad = True

    # 3. Сборка гибрида с активной шиной памяти
    print("[3/4] Сборка HybridRWKV7KnowledgeBank (enable_memory_bus=True)...")
    bank = K2HorizonKnowledgeBank(device=device)
    bank.hf_model = k2_model
    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model,
        knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=512, k_tokens=8, n_probes=8, rank=4,
        enable_memory_bus=True,
    ).to(device=device, dtype=torch.bfloat16)

    start_step = max(0, int(args.start_step))
    microbatch_idx = start_step * args.grad_accum
    consumed_prompts = args.skip_prompts if args.skip_prompts >= 0 else (start_step * args.grad_accum)
    ckpt_obj = None
    ckpt_to_load = args.resume_ckpt if (args.resume_ckpt and os.path.exists(args.resume_ckpt)) else args.phase25_ckpt
    # Если резюмируем из Phase 3 LoRA-чекпоинта, сначала подгружаем базу Phase 2.5
    if args.resume_ckpt and os.path.exists(args.resume_ckpt) and args.phase25_ckpt and os.path.exists(args.phase25_ckpt):
        print(f"  -> Предзагрузка базы Фазы 2.5: {args.phase25_ckpt}")
        base_ckpt = torch.load(args.phase25_ckpt, map_location="cpu", weights_only=True)
        if "rwkv" in base_ckpt:
            hybrid.rwkv.load_state_dict(base_ckpt["rwkv"], strict=False)
    if ckpt_to_load and os.path.exists(ckpt_to_load):
        print(f"  -> Загрузка чекпоинта: {ckpt_to_load}")
        ckpt_obj = torch.load(ckpt_to_load, map_location="cpu", weights_only=True)
        if "rwkv" in ckpt_obj:
            hybrid.rwkv.load_state_dict(ckpt_obj["rwkv"], strict=False)
        for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
            if name in ckpt_obj and hasattr(hybrid, name):
                getattr(hybrid, name).load_state_dict(ckpt_obj[name], strict=False)
        if "memory_bus" in ckpt_obj and hybrid.memory_bus is not None:
            hybrid.memory_bus.load_state_dict(ckpt_obj["memory_bus"], strict=False)
        if args.resume_ckpt and ckpt_to_load == args.resume_ckpt:
            start_step = int(ckpt_obj.get("step", 0))
            microbatch_idx = int(ckpt_obj.get("microbatch_idx", 0))
            consumed_prompts = int(ckpt_obj.get("consumed_prompts", 0))

    if args.use_lora:
        rwkv_trainable, rwkv_total = apply_lora_to_rwkv(
            hybrid.rwkv,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
        if ckpt_obj is not None and "rwkv_lora" in ckpt_obj:
            n_loaded = load_lora_state_dict(hybrid.rwkv, ckpt_obj["rwkv_lora"])
            print(f"  -> Загружены веса LoRA: {n_loaded} тензоров")
        print(f"[LoRA] RWKV-7: обучаемо {rwkv_trainable / 1e6:.2f}M / {rwkv_total / 1e6:.2f}M параметров (r={args.lora_r}, alpha={args.lora_alpha})")

    # Защита скалярных вентилей в float32 от ULP-залипания в bfloat16
    mb = hybrid.memory_bus
    mb.symbolic.rosa.len_gain.data = mb.symbolic.rosa.len_gain.data.float()
    mb.symbolic.rosa.len_bias.data = mb.symbolic.rosa.len_bias.data.float()
    mb.symbolic.engram.gate.data = mb.symbolic.engram.gate.data.float()
    mb.coverage.penalty_scale.data = mb.coverage.penalty_scale.data.float()

    # Разделение параметров на группы (адаптеры + memory_bus vs RWKV-7)
    adapter_params = [
        p for n, p in hybrid.named_parameters()
        if p.requires_grad and not n.startswith("rwkv.") and not n.startswith("knowledge_bank.")
    ]
    rwkv_params = [p for p in rwkv_model.parameters() if p.requires_grad]
    param_groups = [
        {"params": adapter_params, "lr": args.adapter_lr, "weight_decay": 0.01},
        {"params": rwkv_params, "lr": args.rwkv_lr, "weight_decay": 0.01},
    ]
    if HAS_BNB:
        print("[Memory Guard] Оптимизатор: bitsandbytes.optim.AdamW8bit")
        optimizer = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.98))
    else:
        print("[Warning] bitsandbytes не найден, используется torch.optim.AdamW")
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    # 4. Датасет и Verifier
    active_parquet = args.dm_parquet if args.use_deepmind_math else args.dataset_parquet
    print(f"[4/4] Загрузка датасета: {active_parquet} (use_deepmind_math={args.use_deepmind_math})")
    dataset = Phase3GRPODataset(
        parquet_path=active_parquet,
        seed=args.seed,
        start_step=consumed_prompts,
    )
    data_iter = iter(dataset)
    eval_samples = [next(data_iter) for _ in range(6)]
    verifier = K2JudgeVerifier(
        k2_model=k2_model,
        k2_tokenizer=k2_tok,
        device=device,
        gemma_model=args.gemma_model,
        gemma_audit_rate=args.gemma_audit_rate,
    )

    writer = SummaryWriter(log_dir=log_dir)
    tracker = Phase3MetricsTracker(log_dir=log_dir, log_every=args.log_every, plot_every=args.plot_every)
    progress_md = os.path.join(log_dir, "progress.md")
    if not os.path.exists(progress_md):
        with open(progress_md, "w", encoding="utf-8") as f:
            f.write("# Прогресс обучения Фазы 3 (GRPO + K2-Judge, среднее за окно)\n\n")
            f.write(f"- **Старт**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("| Шаг | Reward | Grp Std | Math Exact | Judge Score | Format | KL | Clip | Think Len | VRAM (GB) |\n")
            f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")

    step = start_step
    best_reward = -float("inf")
    last_window_reward = 0.0
    running_reward = 0.0
    worst_win = {"reward": float("inf"), "acc": 0.0, "fmt": 0.0, "q": "", "ref": "", "pred": "", "comp": "", "len": 0}
    best_win = {"reward": -float("inf"), "acc": 0.0, "fmt": 0.0, "q": "", "ref": "", "pred": "", "comp": "", "len": 0}
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(total=args.max_steps, initial=step, desc="Фаза 3: GRPO")

    while step < args.max_steps:
        step_rewards = []
        valid_groups = 0

        for mb_idx in range(args.grad_accum):
            t_mb0 = time.perf_counter()
            item = next(data_iter)
            consumed_prompts += 1
            drop_k2 = random.random() < args.modality_dropout

            t_g0 = time.perf_counter()
            prompt_ids, gen_ids_list, old_lp_list, completions, mean_ents, max_hits, think_lens = generate_grpo_group(
                hybrid=hybrid,
                tokenizer=rwkv_tok,
                prompt_text=item["prompt_text"],
                group_size=args.group_size,
                max_prompt_len=args.max_prompt_len,
                max_new_tokens=args.max_new_tokens,
                temperature=0.8,
                top_p=0.95,
                chunk_size=args.chunk_size,
                disable_bank=drop_k2,
                shuffle_bank=False,
                device=device,
            )
            t_gen = time.perf_counter() - t_g0

            t_j0 = time.perf_counter()
            gen_lens = [int(g.shape[0]) for g in gen_ids_list]
            scored = verifier.score_group(
                completions=completions,
                question_text=item["question_text"],
                reference_text=item["reference_text"],
                exact_target=item["exact_target"],
                eval_mode=item["eval_mode"],
                gen_lens=gen_lens,
                max_len_hits=max_hits,
            )
            t_judge = time.perf_counter() - t_j0
            rewards_t = torch.tensor(scored["total_rewards"], dtype=torch.float32, device=device)
            r_std = rewards_t.std(unbiased=False)
            step_rewards.extend(scored["total_rewards"])

            if scored["total_rewards"]:
                ref_str = str(item.get("exact_target") or item.get("reference_text") or "")[:300].replace("\n", " ")
                q_str = str(item["question_text"])[:1200]
                w_i = min(range(len(scored["total_rewards"])), key=lambda idx: scored["total_rewards"][idx])
                w_rew = float(scored["total_rewards"][w_i])
                if w_rew < worst_win["reward"]:
                    worst_win = {
                        "reward": w_rew,
                        "acc": float(scored["acc_rewards"][w_i]),
                        "fmt": float(scored["fmt_rewards"][w_i]),
                        "q": q_str,
                        "ref": ref_str,
                        "pred": str(scored["pred_answers"][w_i])[:200],
                        "comp": str(completions[w_i]),
                        "len": int(len(gen_ids_list[w_i])),
                    }
                b_i = max(range(len(scored["total_rewards"])), key=lambda idx: scored["total_rewards"][idx])
                b_rew = float(scored["total_rewards"][b_i])
                if b_rew > best_win["reward"]:
                    best_win = {
                        "reward": b_rew,
                        "acc": float(scored["acc_rewards"][b_i]),
                        "fmt": float(scored["fmt_rewards"][b_i]),
                        "q": q_str,
                        "ref": ref_str,
                        "pred": str(scored["pred_answers"][b_i])[:200],
                        "comp": str(completions[b_i]),
                        "len": int(len(gen_ids_list[b_i])),
                    }

                if microbatch_idx % max(1, args.text_log_every) == 0:
                    grp_lines = [
                        f"### GRPO Group (step={step}, mb={microbatch_idx}, mode={item['eval_mode']}, "
                        f"bank={'OFF (dropout)' if drop_k2 else 'ON'}, r_std={float(r_std.item()):.3f}, "
                        f"k2_judge={scored['judge_calls']}, ext_judge={scored.get('ext_calls', 0)})\n",
                        f"**Задача:**\n> {q_str.replace(chr(10), ' ')}\n",
                        f"**Эталон:** `{ref_str}`\n",
                        "| # | Reward | Acc | Fmt | FmtOK | Tokens | Pred |",
                        "|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
                    ]
                    for g_i in range(len(completions)):
                        pred_s = str(scored["pred_answers"][g_i])[:80].replace("\n", " ").replace("|", "/")
                        grp_lines.append(
                            f"| {g_i} | {scored['total_rewards'][g_i]:.2f} | {scored['acc_rewards'][g_i]:.2f} | "
                            f"{scored['fmt_rewards'][g_i]:.2f} | {scored['format_ok_flags'][g_i]:.0f} | "
                            f"{len(gen_ids_list[g_i])} | `{pred_s}` |"
                        )
                    grp_lines.append("")
                    for g_i, comp_txt in enumerate(completions):
                        grp_lines.append(
                            f"#### Кандидат #{g_i} (rew={scored['total_rewards'][g_i]:.2f}, len={len(gen_ids_list[g_i])} tok)\n"
                            f"```text\n{str(comp_txt)[:4000]}\n```"
                        )
                    writer.add_text("samples/grpo_group", "\n".join(grp_lines), microbatch_idx)

            gen_lens = [int(g.shape[0]) for g in gen_ids_list]
            rep_flags = []
            for g in gen_ids_list:
                t_seq = g.tolist()
                if len(t_seq) >= 12:
                    ngrams = [tuple(t_seq[k : k + 6]) for k in range(len(t_seq) - 5)]
                    rep_rate_i = 1.0 - (len(set(ngrams)) / max(1, len(ngrams)))
                    rep_flags.append(1.0 if rep_rate_i > 0.25 else 0.0)
                else:
                    rep_flags.append(0.0)

            tracker.add_group(
                total_rewards=scored["total_rewards"],
                group_std=float(r_std.item()),
                math_exact_vals=scored["math_exact_vals"],
                judge_vals=scored["judge_vals"],
                judge_lens=scored["judge_lens"],
                judge_calls=scored["judge_calls"],
                judge_fails=scored["judge_fails"],
                format_ok_flags=scored["format_ok_flags"],
                think_lens=think_lens,
                max_len_hits=max_hits,
                entropies=mean_ents,
                acc_rewards=scored["acc_rewards"],
                gen_lens=gen_lens,
                rep_flags=rep_flags,
            )

            t_b0 = time.perf_counter()
            mean_r = float(rewards_t.mean().item())
            running_reward = 0.9 * running_reward + 0.1 * mean_r
            do_rl_bwd = False
            do_sft_anchor = False

            if r_std >= 1e-6:
                advantages = (rewards_t - rewards_t.mean()) / (r_std + 1e-8)
                do_rl_bwd = True
                rl_tag = "grpo"
            elif mean_r < 0.0:
                # Мягкий Global-Baseline REINFORCE при отрицательной награде + SFT-якорь
                adv_val = max(-0.5, min(-0.15, mean_r - running_reward))
                advantages = torch.full_like(rewards_t, adv_val)
                do_rl_bwd = True
                do_sft_anchor = True
                rl_tag = f"neg_rl({adv_val:.2f})+sft"
            elif mean_r >= 1.0:
                # Вся группа решила задачу верно (std=0) -> классический GRPO skip
                rl_tag = "skip_all_ok"
            else:
                # Все ответы 0.0 без дегенерации -> лёгкий SFT-якорь по эталону
                do_sft_anchor = True
                rl_tag = "sft_anchor"

            mb_kl_max = 0.0
            mb_clip_max = 0.0
            mb_ratio_max = 1.0
            mb_ratio_min = 1.0

            if do_rl_bwd:
                valid_groups += 1
                # Батчевый расчёт ref_lp без градиентов + последовательный backward для new_lp (минимум VRAM)
                ref_lp_list = compute_batch_ref_logprobs_chunked(
                    hybrid=hybrid,
                    prompt_ids=prompt_ids,
                    gen_ids_list=gen_ids_list,
                    chunk_size=args.chunk_size,
                )
                scale = 1.0 / (args.grad_accum * args.group_size)
                bwd_mb = max(1, int(args.bwd_mini_batch))
                for mb_start in range(0, args.group_size, bwd_mb):
                    mb_end = min(args.group_size, mb_start + bwd_mb)
                    new_lp_sub, ds_norm = compute_batch_logprobs_chunked_with_grad(
                        hybrid=hybrid,
                        prompt_ids=prompt_ids,
                        gen_ids_list=gen_ids_list[mb_start:mb_end],
                        chunk_size=args.chunk_size,
                        disable_bank=drop_k2,
                    )
                    pair_loss = None
                    for local_idx, i in enumerate(range(mb_start, mb_end)):
                        old_lp = old_lp_list[i].detach()
                        adv_i = advantages[i].detach()
                        ref_lp = ref_lp_list[i]
                        new_lp = new_lp_sub[local_idx]

                        ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                        r_max_i = float(ratio.max().item())
                        r_min_i = float(ratio.min().item())
                        clip_frac = float(((ratio < (1.0 - args.clip_eps)) | (ratio > (1.0 + args.clip_eps))).float().mean().item())
                        surr1 = ratio * adv_i
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_i
                        policy_loss = -torch.min(surr1, surr2).mean()

                        # Несмещённая оценка KL >= 0
                        kl_diff = (ref_lp - new_lp).clamp(-10.0, 10.0)
                        kl_div = (torch.exp(kl_diff) - kl_diff - 1.0).mean()
                        kl_i = float(kl_div.item())

                        mb_kl_max = max(mb_kl_max, kl_i)
                        mb_clip_max = max(mb_clip_max, clip_frac)
                        mb_ratio_max = max(mb_ratio_max, r_max_i)
                        mb_ratio_min = min(mb_ratio_min, r_min_i)

                        traj_loss = (policy_loss + args.kl_beta * kl_div) * scale
                        pair_loss = traj_loss if pair_loss is None else (pair_loss + traj_loss)

                        tracker.add_train_step_stats(
                            kl=kl_i,
                            clip_frac=clip_frac,
                            loss_val=float((policy_loss + args.kl_beta * kl_div).item()),
                            delta_s_norm=ds_norm,
                            ratio_max=r_max_i,
                            ratio_min=r_min_i,
                        )
                    if pair_loss is not None:
                        pair_loss.backward()

            if do_sft_anchor:
                ref_txt = str(item.get("reference_text", "")).strip()
                ex_tgt = item.get("exact_target")
                if ref_txt or ex_tgt:
                    if ex_tgt:
                        sft_str = f"{ref_txt}\n</think>\nAnswer: $\\boxed{{{ex_tgt}}}$" if ref_txt else f"</think>\nAnswer: $\\boxed{{{ex_tgt}}}$"
                    else:
                        sft_str = f"{ref_txt}\n</think>\n{ref_txt[:120]}"
                    eos_id = getattr(rwkv_tok, "eos_token_id", None) or 0
                    sft_ids_list = rwkv_tok.encode(sft_str, add_special_tokens=False) + [eos_id]
                    # Не режем эталон посередине (убираем [:256]): учим только если решение целиком укладывается в 1024 токена
                    if 4 <= len(sft_ids_list) <= 1024:
                        if not do_rl_bwd:
                            valid_groups += 1
                        sft_ids = torch.tensor(sft_ids_list, dtype=torch.long, device=device)
                        sft_lp, _ = compute_sequence_logprobs_chunked(
                            hybrid=hybrid, prompt_ids=prompt_ids, gen_ids=sft_ids,
                            chunk_size=args.chunk_size, disable_bank=drop_k2, with_grad=True,
                        )
                        sft_loss = (-sft_lp.mean()) * (0.05 / args.grad_accum)
                        sft_loss.backward()

            if do_rl_bwd or do_sft_anchor:
                bwd_str = f"bwd={time.perf_counter() - t_b0:.1f}s ({rl_tag})"
            else:
                bwd_str = "bwd=0.0s (skip)"

            avg_gen_len = sum(gen_lens) / max(1, len(gen_lens))
            microbatch_idx += 1

            # Детектор аномалий микробатча
            anom_reasons = []
            mean_ent = sum(mean_ents) / max(1, len(mean_ents))
            if mb_kl_max > 0.5:
                anom_reasons.append(f"KL_SPIKE={mb_kl_max:.3f}")
            if mb_clip_max > 0.35:
                anom_reasons.append(f"HIGH_CLIP={mb_clip_max:.2f}")
            if mb_ratio_max > 5.0 or mb_ratio_min < 0.2:
                anom_reasons.append(f"RATIO=[{mb_ratio_min:.2f},{mb_ratio_max:.2f}]")
            if all(h >= 1.0 for h in max_hits):
                anom_reasons.append(f"ALL_HIT_MAX_LEN({args.max_new_tokens})")
            if any(rep_flags):
                anom_reasons.append(f"REPETITION({int(sum(rep_flags))}/{len(rep_flags)})")
            if mean_ent < 0.05:
                anom_reasons.append(f"LOW_ENTROPY={mean_ent:.3f}")
            elif mean_ent > 3.5:
                anom_reasons.append(f"HIGH_ENTROPY={mean_ent:.3f}")

            tracker.add_group_mode(
                zero_std=(float(r_std.item()) < 1e-6),
                do_rl=do_rl_bwd,
                do_sft=do_sft_anchor,
                anomaly_count=len(anom_reasons),
            )
            if anom_reasons:
                print(f"  [ANOMALY @ mb {microbatch_idx}] {', '.join(anom_reasons)}", flush=True)
                writer.add_text(
                    "samples/anomalies",
                    f"**[ANOMALY @ step={step}, mb={microbatch_idx}]** `{', '.join(anom_reasons)}`\n\n"
                    f"**Q:** {str(item['question_text'])[:600]}\n\n"
                    f"**Rewards:** {[round(r, 2) for r in scored['total_rewards']]} | "
                    f"**Lens:** {gen_lens}\n\n"
                    f"```text\n{str(completions[0])[:2500]}\n```",
                    microbatch_idx,
                )

            print(
                f"[step {step+1} mb {mb_idx+1}/{args.grad_accum} | #{microbatch_idx}] "
                f"gen={t_gen:.1f}s (L_p={prompt_ids.shape[0]}, avg_L_g={avg_gen_len:.0f}) | "
                f"judge={t_judge:.1f}s (k2={scored['judge_calls']}, ext={scored.get('ext_calls', 0)}) | "
                f"{bwd_str} | tot={time.perf_counter()-t_mb0:.1f}s",
                flush=True,
            )

            if microbatch_idx % args.log_every == 0:
                vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
                avg_stats = tracker.flush_and_log(microbatch_idx, writer, progress_md, hybrid, vram_gb, ram_mb)
                last_window_reward = avg_stats["reward/total_mean"]
                print(
                    f"[Avg @ mb {microbatch_idx} (за {args.log_every} mb)] "
                    f"rew={avg_stats['reward/total_mean']:.4f} | std={avg_stats['reward/total_std']:.3f} | "
                    f"math={avg_stats['reward/math_exact']:.3f} | judge={avg_stats['reward/judge_score']:.3f} | "
                    f"fmt={avg_stats['reward/format_compliance']:.2f} | kl={avg_stats['policy/kl_divergence']:.4f}",
                    flush=True,
                )
                if worst_win["comp"] or worst_win["reward"] < float("inf"):
                    w_txt = worst_win["comp"]
                    writer.add_text(
                        "worst_response/sample",
                        f"**rew={worst_win['reward']:.2f}** (acc={worst_win['acc']:.2f}, "
                        f"fmt={worst_win['fmt']:.2f}, len={worst_win['len']} tok)\n\n"
                        f"**Q:** {worst_win['q']}\n\n"
                        f"**Эталон:** `{worst_win['ref']}` | **Pred:** `{worst_win['pred']}`\n\n"
                        f"```text\n{w_txt[:4000]}\n```",
                        microbatch_idx,
                    )
                if best_win["comp"] or best_win["reward"] > -float("inf"):
                    bw_md = (
                        f"### Лучший vs Худший ответ за окно (mb {microbatch_idx})\n\n"
                        f"#### BEST: rew={best_win['reward']:.2f} (acc={best_win['acc']:.2f}, "
                        f"fmt={best_win['fmt']:.2f}, len={best_win['len']} tok)\n"
                        f"**Q:** {best_win['q']}\n\n**Эталон:** `{best_win['ref']}` | **Pred:** `{best_win['pred']}`\n"
                        f"```text\n{best_win['comp'][:4000]}\n```\n\n"
                        f"#### WORST: rew={worst_win['reward']:.2f} (acc={worst_win['acc']:.2f}, "
                        f"fmt={worst_win['fmt']:.2f}, len={worst_win['len']} tok)\n"
                        f"**Q:** {worst_win['q']}\n\n**Эталон:** `{worst_win['ref']}` | **Pred:** `{worst_win['pred']}`\n"
                        f"```text\n{worst_win['comp'][:4000]}\n```"
                    )
                    writer.add_text("samples/best_and_worst", bw_md, microbatch_idx)
                worst_win = {"reward": float("inf"), "acc": 0.0, "fmt": 0.0, "math": 0.0, "judge": 0.0, "q": "", "ref": "", "pred": "", "comp": "", "len": 0}
                best_win = {"reward": -float("inf"), "acc": 0.0, "fmt": 0.0, "math": 0.0, "judge": 0.0, "q": "", "ref": "", "pred": "", "comp": "", "len": 0}

            if microbatch_idx % args.save_every == 0:
                save_phase3_checkpoint(
                    hybrid, step, last_window_reward, consumed_prompts,
                    os.path.join(out_ckpt_dir, f"phase3_mb_{microbatch_idx:06d}.pt"),
                    microbatch_idx=microbatch_idx,
                )
                if last_window_reward > best_reward:
                    best_reward = last_window_reward
                    save_phase3_checkpoint(
                        hybrid, step, last_window_reward, consumed_prompts,
                        os.path.join(out_ckpt_dir, "phase3_best.pt"),
                        microbatch_idx=microbatch_idx,
                    )

        if valid_groups > 0:
            gnorm = float(torch.nn.utils.clip_grad_norm_(hybrid.parameters(), 1.0).item())
            is_nan_g = not math.isfinite(gnorm)
            tracker.add_optim_step_stats(grad_norm=gnorm, is_nan=is_nan_g)
            if is_nan_g or gnorm > 10.0:
                print(f"  [ANOMALY @ step {step+1}] grad_norm_pre_clip={gnorm}", flush=True)
                writer.add_text(
                    "samples/anomalies",
                    f"**[GRAD ANOMALY @ step={step+1}, mb={microbatch_idx}]** `grad_norm_pre_clip={gnorm}`",
                    microbatch_idx,
                )
            if not is_nan_g:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        step += 1
        pbar.update(1)

        vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        cur_r = sum(step_rewards) / max(1, len(step_rewards))
        pbar.set_postfix({"rew": f"{cur_r:.3f}", "v_grp": valid_groups, "vram": f"{vram_gb:.2f}G"})

        if step % args.eval_every == 0:
            ev = run_ablation_eval(
                hybrid, rwkv_tok, verifier, eval_samples,
                step=step, writer=writer, chunk_size=args.chunk_size, device=device,
            )
            for ek, ev_val in ev.items():
                writer.add_scalar(ek, ev_val, step)
            print(f"\n[Ablation @ {step}] " + " | ".join(f"{k}={v:.3f}" for k, v in ev.items()), flush=True)

    writer.close()
    print("[Done] Фаза 3 завершена!")


if __name__ == "__main__":
    train_phase3()
