# train_phase3_arith.py
# =============================================================================
# ФАЗА 3 ARITH: GRPO ДЛЯ АРИФМЕТИЧЕСКОГО МОДУЛЯ (STATE_GATE + REINJECTION)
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
from train_phase3 import sample_top_p_batch, compute_batch_ref_logprobs_chunked

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False


def _sync_cuda_graph_states(hybrid: HybridRWKV7KnowledgeBank, states: List[Dict[str, Any]]):
    for cg_attr in ("_cg_cache", "_cg_split_cache"):
        cg_dict = getattr(hybrid.rwkv, cg_attr, None)
        if isinstance(cg_dict, dict):
            for cache in cg_dict.values():
                c_st = cache.get("states")
                if c_st and c_st[0]["att"]["att"].shape[0] == states[0]["att"]["att"].shape[0]:
                    for l in range(hybrid.n_layer):
                        c_st[l]["att"]["att"].copy_(states[l]["att"]["att"])


@torch.no_grad()
def generate_grpo_group_arith(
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
    device: str = "cuda",
    gate_temp: float = 1.5,
    explore_bias: float = 2.5,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[str], List[float], List[float], List[int], List[List[float]], List[List[float]], float, List[List[str]]]:
    was_training = hybrid.training
    hybrid.eval()

    enc = tokenizer.encode(prompt_text, add_special_tokens=False)
    if len(enc) > max_prompt_len:
        enc = enc[-max_prompt_len:]
    prompt_ids = torch.tensor(enc, dtype=torch.long, device=device)
    G = group_size
    prompt_batch = prompt_ids.unsqueeze(0).expand(G, -1).contiguous()

    use_mem = (hybrid.memory_bus is not None) and (not disable_bank)
    if use_mem:
        hybrid.memory_bus.reset_session()
    sym_hook = hybrid.memory_bus.apply_symbolic_step if use_mem else None

    states = hybrid.rwkv.get_initial_states(G, device, dtype=torch.bfloat16)
    for st in states:
        st["att"]["att"] = st["att"]["att"].float()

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
                shuffle_bank=False,
                disable_memory_bus=False,
            )

    eos_id = tokenizer.eos_token_id
    gen_tokens_per_b: List[List[int]] = [[] for _ in range(G)]
    gen_lps_per_b: List[List[float]] = [[] for _ in range(G)]
    gen_ent_per_b: List[List[float]] = [[] for _ in range(G)]
    gen_gate_acts: List[List[float]] = [[] for _ in range(G)]
    gen_gate_lps: List[List[float]] = [[] for _ in range(G)]
    gen_gate_details: List[List[str]] = [[] for _ in range(G)]
    gate_probs_all: List[float] = []
    rel_deltas_all: List[float] = []
    cos_sims_all: List[float] = []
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
                        _, after_t = full_b.split("</think>", 1)
                        if after_t.count("\\boxed{") >= 2 or after_t.count("Answer:") >= 2 or after_t.count("Ответ:") >= 2:
                            finished[b] = True
                        elif ("\\boxed{" in after_t and "}" in after_t.split("\\boxed{", 1)[1] and ("\n" in tail or tail.endswith("."))) or len(after_t) > 400:
                            finished[b] = True
                    else:
                        if full_b.count("\\boxed{") > 3 or full_b.count("Answer:") >= 2 or full_b.count("Ответ:") >= 2:
                            finished[b] = True

        if all(finished):
            break

        keep_local = [lb for lb, orig_b in enumerate(active_orig) if not finished[orig_b]]
        if len(keep_local) < len(active_orig):
            keep_idx = torch.tensor(keep_local, dtype=torch.long, device=device)
            next_tok = next_tok[keep_idx]
            states = [
                {
                    "att": {
                        "shift": st["att"]["shift"][keep_idx].clone(),
                        "att": st["att"]["att"][keep_idx].clone(),
                    },
                    "ffn": {"shift": st["ffn"]["shift"][keep_idx].clone()},
                }
                for st in states
            ]
            if use_mem and hasattr(hybrid.memory_bus, "slice_batch"):
                hybrid.memory_bus.slice_batch(keep_local)
            active_orig = [active_orig[lb] for lb in keep_local]

        nx = next_tok.unsqueeze(1)
        logits_step, states, _, _, hiddens = hybrid.rwkv(
            idx=nx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook
        )
        cur_logits = logits_step[:, -1, :]

        # Оценка state_gate после чтения очередного сгенерированного токена nx
        # Оценка state_gate после чтения очередного сгенерированного токена nx
        if getattr(hybrid, "enable_arith_module", False) and hybrid.arith_module is not None:
            g_logits = hybrid.arith_module.predict_gate(hiddens).float()
            g_logits_scaled = g_logits / max(1e-4, float(gate_temp))
            g_probs = torch.sigmoid(g_logits_scaled)

            # Стратифицированное исследование: вторая половина группы получает explore_bias (не более 6 срабатываний),
            # чтобы в каждой группе GRPO были траектории как С вызовом ALU, так и БЕЗ него.
            if temperature > 1e-4 and explore_bias > 0.0:
                bias_vec = torch.tensor(
                    [
                        explore_bias if (orig_b >= (G // 2) and sum(gen_gate_acts[orig_b]) < 6) else 0.0
                        for orig_b in active_orig
                    ],
                    dtype=torch.float32,
                    device=device,
                )
                g_probs_samp = torch.sigmoid(g_logits_scaled + bias_vec)
                g_act = torch.bernoulli(g_probs_samp)
            elif temperature > 1e-4:
                g_act = torch.bernoulli(g_probs)
            else:
                g_act = (g_probs > hybrid.arith_gate_threshold).float()

            # old_lp считаем по базовой политике g_logits_scaled (без bias), чтобы PPO ratio был честным
            g_lp = -F.binary_cross_entropy_with_logits(g_logits_scaled, g_act, reduction="none")

            act_list = g_act.tolist()
            glp_list = g_lp.tolist()
            gp_list = g_probs.tolist()
            for local_b, orig_b in enumerate(active_orig):
                gen_gate_acts[orig_b].append(float(act_list[local_b]))
                gen_gate_lps[orig_b].append(float(glp_list[local_b]))
                gate_probs_all.append(float(gp_list[local_b]))

            if (g_act > 0.5).any():
                win_prev = getattr(hybrid.arith_module, "win_len", 32) - 1
                recent_ids = torch.cat(
                    [
                        torch.tensor(
                            (gen_tokens_per_b[orig_b][-win_prev:] if len(gen_tokens_per_b[orig_b]) >= win_prev else enc[-(win_prev - len(gen_tokens_per_b[orig_b])):] + gen_tokens_per_b[orig_b])
                            + [int(tok_list[local_b])],
                            device=device,
                            dtype=torch.long,
                        ).unsqueeze(0)
                        for local_b, orig_b in enumerate(active_orig)
                    ],
                    dim=0,
                )
                recent_emb = hybrid.rwkv.emb(recent_ids).detach()
                states, _, _ = hybrid.apply_arithmetic_step(
                    states, hiddens, override_trigger_mask=g_act, recent_embeds=recent_emb
                )
                _sync_cuda_graph_states(hybrid, states)
                rd = float(getattr(hybrid, "_last_arith_rel_delta", 0.0))
                cs = float(getattr(hybrid, "_last_arith_cos_sim", 0.0))
                if rd > 0.0:
                    rel_deltas_all.append(rd)
                if cs != 0.0:
                    cos_sims_all.append(cs)

                ext = getattr(hybrid, "_last_arith_extracted", None)
                if ext is not None:
                    op_ids = ext["op_logits"].argmax(dim=-1).tolist()
                    a_vals = ext["a"]["value_f64"].tolist()
                    b_vals = ext["b"]["value_f64"].tolist()
                    y_vals = ext["y_f64"].tolist()
                    inv_vals = ext["is_invalid"].tolist() if "is_invalid" in ext else [0.0] * len(op_ids)
                    for local_b, orig_b in enumerate(active_orig):
                        if act_list[local_b] > 0.5:
                            op_s = _OP_NAMES[op_ids[local_b]] if 0 <= op_ids[local_b] < len(_OP_NAMES) else "?"
                            y_str = "INV" if inv_vals[local_b] > 0.5 else f"{y_vals[local_b]:.6g}"
                            if op_s == "NOP":
                                det_str = "NOP"
                            elif op_s in ("sqrt", "log", "sign", "abs"):
                                det_str = f"{op_s}({a_vals[local_b]:.6g})={y_str}"
                            else:
                                det_str = f"{a_vals[local_b]:.6g}{op_s}{b_vals[local_b]:.6g}={y_str}"
                            gen_gate_details[orig_b].append(det_str)
                        else:
                            gen_gate_details[orig_b].append("")
                else:
                    for orig_b in active_orig:
                        gen_gate_details[orig_b].append("")
            else:
                for orig_b in active_orig:
                    gen_gate_details[orig_b].append("")

        if (not disable_bank) and ((step + 1) % chunk_size == 0):
            states, _ = hybrid.forward_chunk_knowledge(
                current_states=states,
                layer_hiddens=hiddens,
                disable_knowledge_bank=False,
                shuffle_bank=False,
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
    mean_gate_prob = float(sum(gate_probs_all) / len(gate_probs_all)) if gate_probs_all else 0.0
    hybrid._rollout_arith_rel_delta = float(sum(rel_deltas_all) / len(rel_deltas_all)) if rel_deltas_all else 0.0
    hybrid._rollout_arith_cos_sim = float(sum(cos_sims_all) / len(cos_sims_all)) if cos_sims_all else 0.0
    # Выравниваем длину gen_gate_acts/lps/details под gen_ids_list (последний токен после eos/завершения имеет 0)
    for b in range(G):
        need_len = int(gen_ids_list[b].shape[0])
        while len(gen_gate_acts[b]) < need_len:
            gen_gate_acts[b].append(0.0)
            gen_gate_lps[b].append(0.0)
        while len(gen_gate_details[b]) < need_len:
            gen_gate_details[b].append("")
        gen_gate_acts[b] = gen_gate_acts[b][:need_len]
        gen_gate_lps[b] = gen_gate_lps[b][:need_len]
        gen_gate_details[b] = gen_gate_details[b][:need_len]
    return (
        prompt_ids, gen_ids_list, old_lp_list, completions, mean_entropies,
        max_len_hits, think_lens, gen_gate_acts, gen_gate_lps, mean_gate_prob, gen_gate_details
    )


def compute_batch_logprobs_arith_replay(
    hybrid: HybridRWKV7KnowledgeBank,
    prompt_ids: torch.Tensor,
    gen_ids_list: List[torch.Tensor],
    gate_acts_list: List[List[float]],
    chunk_size: int = 128,
    disable_bank: bool = False,
    gate_temp: float = 1.5,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], float, float]:
    """
    Батчевый расчёт (tok_logprobs, gate_logprobs) с точным реплеем срабатываний state_gate.
    """
    B = len(gen_ids_list)
    if B == 0:
        return [], [], 0.0, 0.0
    L_p = int(prompt_ids.shape[0])
    max_total = max(L_p + int(g.shape[0]) for g in gen_ids_list)
    L_seq = max_total - 1
    pad_rem = (chunk_size - (L_seq % chunk_size)) % chunk_size
    L_pad = L_seq + pad_rem

    device = prompt_ids.device
    x_batch = torch.zeros((B, L_pad), dtype=torch.long, device=device)
    y_batch = torch.full((B, L_pad), -100, dtype=torch.long, device=device)
    # Карта бинарных действий гейта на позициях входных токенов x_batch
    g_act_batch = torch.zeros((B, L_pad), dtype=torch.float32, device=device)

    for i, g_ids in enumerate(gen_ids_list):
        full_i = torch.cat([prompt_ids, g_ids], dim=0)
        len_i = int(full_i.shape[0]) - 1
        x_batch[i, :len_i] = full_i[:-1]
        y_batch[i, :len_i] = full_i[1:]
        # Первый сгенерированный токен g_ids[0] стоит в x_batch на индексе L_p
        acts_i = gate_acts_list[i]
        n_g = min(len(acts_i), max(0, len_i - L_p))
        if n_g > 0:
            g_act_batch[i, L_p : L_p + n_g] = torch.tensor(acts_i[:n_g], dtype=torch.float32, device=device)

    states = hybrid.rwkv.get_initial_states(B, device, dtype=torch.bfloat16)
    for st in states:
        st["att"]["att"] = st["att"]["att"].float()

    use_mem = (hybrid.memory_bus is not None) and (not disable_bank)
    if use_mem:
        hybrid.memory_bus.reset_session()
    sym_hook = hybrid.memory_bus.apply_symbolic_step if use_mem else None

    num_chunks = L_pad // chunk_size
    all_tok_lp: List[torch.Tensor] = []
    all_gate_lp: List[torch.Tensor] = []
    delta_norms: List[float] = []
    arith_delta_norms: List[float] = []

    am = hybrid.arith_module
    gate_w_dtype = am.state_gate[1].weight.dtype
    hybrid.rwkv._gate_layer_idx = am.gate_layer_idx

    try:
        for c_idx in range(num_chunks):
            c_start = c_idx * chunk_size
            chunk_idx = x_batch[:, c_start : c_start + chunk_size]
            tgt_chunk = y_batch[:, c_start : c_start + chunk_size]
            g_chunk = g_act_batch[:, c_start : c_start + chunk_size]

            # Позиции внутри чанка, где хотя бы у одного элемента батча gate_act == 1
            trig_mask_any = (g_chunk > 0.5).any(dim=0)
            split_points = torch.nonzero(trig_mask_any, as_tuple=False).squeeze(-1).tolist()

            logits_parts: List[torch.Tensor] = []
            gate_hidden_parts: List[torch.Tensor] = []
            start = 0
            last_hiddens: List[torch.Tensor] = []

            for pos in split_points:
                sub_idx = chunk_idx[:, start : pos + 1]
                logits_sub, states, _, _, last_hiddens = hybrid.rwkv(
                    idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook
                )
                logits_parts.append(logits_sub)
                gate_hidden_parts.append(hybrid.rwkv._last_gate_hidden)

                abs_pos = c_start + pos
                win_w = getattr(hybrid.arith_module, "win_len", 32)
                w_start = max(0, abs_pos + 1 - win_w)
                recent_emb = hybrid.rwkv.emb(x_batch[:, w_start : abs_pos + 1]).detach()
                states, _, _ = hybrid.apply_arithmetic_step(
                    states, last_hiddens, override_trigger_mask=g_chunk[:, pos], recent_embeds=recent_emb
                )
                if getattr(hybrid, "_last_arith_delta_norm", 0.0) > 0.0:
                    arith_delta_norms.append(hybrid._last_arith_delta_norm)
                start = pos + 1

            if start < chunk_size:
                sub_idx = chunk_idx[:, start:chunk_size]
                logits_sub, states, _, _, last_hiddens = hybrid.rwkv(
                    idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook
                )
                logits_parts.append(logits_sub)
                gate_hidden_parts.append(hybrid.rwkv._last_gate_hidden)

            logits_c = torch.cat(logits_parts, dim=1) if len(logits_parts) > 1 else logits_parts[0]
            gate_h_c = torch.cat(gate_hidden_parts, dim=1) if len(gate_hidden_parts) > 1 else gate_hidden_parts[0]

            tok_lp_c = -F.cross_entropy(
                logits_c.float().reshape(-1, logits_c.size(-1)),
                tgt_chunk.reshape(-1),
                reduction="none",
                ignore_index=-100,
            ).view(B, chunk_size)
            all_tok_lp.append(tok_lp_c)

            gate_logits_c = am.state_gate(gate_h_c.to(dtype=gate_w_dtype)).squeeze(-1).float() / max(1e-4, float(gate_temp))
            gate_lp_c = -F.binary_cross_entropy_with_logits(gate_logits_c, g_chunk, reduction="none")
            all_gate_lp.append(gate_lp_c)

            if c_idx < num_chunks - 1 and not disable_bank:
                with torch.no_grad():
                    det_states = [
                        {
                            "att": {"shift": s["att"]["shift"].detach(), "att": s["att"]["att"].detach()},
                            "ffn": {"shift": s["ffn"]["shift"].detach()},
                        }
                        for s in states
                    ]
                    det_hiddens = [h.detach() for h in last_hiddens]
                    _, d_list = hybrid.forward_chunk_knowledge(
                        current_states=det_states,
                        layer_hiddens=det_hiddens,
                        disable_knowledge_bank=False,
                        shuffle_bank=False,
                        disable_memory_bus=False,
                    )
                if d_list:
                    for l in range(hybrid.n_layer):
                        states[l]["att"]["att"] = states[l]["att"]["att"] + d_list[l].to(
                            dtype=states[l]["att"]["att"].dtype
                        )
                    delta_norms.extend([ds.detach().float().norm().item() for ds in d_list])
    finally:
        hybrid.rwkv._gate_layer_idx = None

    flat_tok_lp = torch.cat(all_tok_lp, dim=1)
    flat_gate_lp = torch.cat(all_gate_lp, dim=1)

    tok_lp_out = []
    gate_lp_out = []
    for i in range(B):
        lg = int(gen_ids_list[i].shape[0])
        tok_lp_out.append(flat_tok_lp[i, L_p - 1 : L_p - 1 + lg])
        # Сдвигаем на +1: действие гейта для токена g_ids[k] вычисляется на позиции L_p + k
        g_slice = flat_gate_lp[i, L_p : L_p + lg].clone()
        if g_slice.shape[0] < lg:
            g_slice = F.pad(g_slice, (0, lg - g_slice.shape[0]), value=0.0)
        # Последний токен (EOS / завершение) не оценивался гейтом при роллауте -> обнуляем logp
        if lg > 0:
            g_slice[-1] = 0.0
        gate_lp_out.append(g_slice)

    ds_norm = float(sum(delta_norms) / len(delta_norms)) if delta_norms else 0.0
    arith_ds = float(sum(arith_delta_norms) / len(arith_delta_norms)) if arith_delta_norms else 0.0
    return tok_lp_out, gate_lp_out, ds_norm, arith_ds


def save_phase3_arith_checkpoint(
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
        "phase": "3_arith",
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
    if getattr(hybrid, "arith_module", None) is not None:
        payload["arith_module"] = {k: v.cpu() for k, v in hybrid.arith_module.state_dict().items()}
    torch.save(payload, path)
    print(f"\n[Checkpoint Phase 3 Arith] Сохранено -> {path} (step={step}, reward={avg_reward:.4f})", flush=True)


_OP_NAMES = ["+", "-", "*", "/", "^", "sqrt", "log", "sign", "abs", "%", "NOP"]


def _format_text_with_gate_marks(
    tokenizer,
    token_ids: List[int],
    gate_acts: List[float],
    gate_details: Optional[List[str]] = None,
    max_chars: int = 4500,
) -> str:
    """Подсвечивает токены срабатывания state_gate тегом 【токен⚡ a op b = y】."""
    parts: List[str] = []
    details = gate_details if gate_details is not None else [""] * len(token_ids)
    for tid, act, det in zip(token_ids, gate_acts, details):
        tok_str = tokenizer.decode([int(tid)], skip_special_tokens=False)
        if act > 0.5:
            if det:
                parts.append(f"【{tok_str}⚡ {det}】")
            else:
                parts.append(f"【{tok_str}⚡】")
        else:
            parts.append(tok_str)
    return "".join(parts)[:max_chars]


def _get_last_alu_snapshot(hybrid: HybridRWKV7KnowledgeBank) -> str:
    """Возвращает краткую сводку последних декодированных операндов (a, b, op -> y) на сработавших триггерах."""
    ext = getattr(hybrid, "_last_arith_extracted", None)
    mask = getattr(hybrid, "_last_arith_trigger_mask", None)
    if ext is None or mask is None:
        return ""
    active = torch.nonzero(mask > 0.5, as_tuple=False).squeeze(-1).tolist()
    if not active:
        return ""
    op_ids = ext["op_logits"].argmax(dim=-1).tolist()
    a_vals = ext["a"]["value_f64"].tolist()
    b_vals = ext["b"]["value_f64"].tolist()
    y_vals = ext["y_f64"].tolist()
    rows = []
    for idx in active[:4]:
        op_s = _OP_NAMES[op_ids[idx]] if 0 <= op_ids[idx] < len(_OP_NAMES) else "?"
        if op_s in ("sqrt", "log", "sign", "abs"):
            rows.append(f"cand#{idx}: `{op_s}({a_vals[idx]:.4g}) -> {y_vals[idx]:.4g}`")
        else:
            rows.append(f"cand#{idx}: `{a_vals[idx]:.4g} {op_s} {b_vals[idx]:.4g} -> {y_vals[idx]:.4g}`")
    return " | ".join(rows)


def train_phase3_arith():
    parser = argparse.ArgumentParser(description="Фаза 3 Arith: GRPO для арифметического модуля (state_gate + reinjection)")
    parser.add_argument("--exp_name", type=str, default="exp_002_phase3_arith")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--phase25_ckpt", type=str, default=r"checkpoints/phase3/phase3_mb_000250.pt")
    parser.add_argument("--arith_ckpt", type=str, default=r"checkpoints/phase2_arith/phase2_memory_best.pt")
    parser.add_argument("--resume_ckpt", type=str, default=None)
    parser.add_argument("--dataset_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_unified.parquet")
    parser.add_argument("--dm_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_arith_dm_only.parquet")
    parser.add_argument("--use_deepmind_math", action="store_true", help="Использовать только DeepMind Math (вместо классического датасета)")
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--bwd_mini_batch", type=int, default=1)
    parser.add_argument("--max_prompt_len", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--arith_lr", type=float, default=1e-4)
    parser.add_argument("--rwkv_lr", type=float, default=1e-5)
    parser.add_argument("--arith_group_size", type=int, default=4)
    parser.add_argument("--gate_lp_weight", type=float, default=0.8)
    parser.add_argument("--gate_temp", type=float, default=1.5)
    parser.add_argument("--gate_explore_bias", type=float, default=1.2, help="Смещение логитов state_gate для второй половины группы GRPO")
    parser.add_argument("--trigger_penalty", type=float, default=0.015)
    parser.add_argument("--len_penalty_max", type=float, default=0.15, help="Макс. относительный штраф за избыточную длину среди верных ответов в группе")
    parser.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_beta", type=float, default=0.08)
    parser.add_argument("--max_steps", type=int, default=3000)
    parser.add_argument("--log_every", type=int, default=2, help="Интервал логирования метрик (в микробатчах, ~1 мин)")
    parser.add_argument("--text_log_every", type=int, default=3, help="Интервал логирования текстов групп GRPO в TensorBoard (в микробатчах, ~1.5-2 мин)")
    parser.add_argument("--plot_every", type=int, default=50, help="Интервал построения графиков (в микробатчах)")
    parser.add_argument("--save_every", type=int, default=25, help="Интервал сохранения чекпоинтов (в микробатчах)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_ckpt_dir = os.path.join("checkpoints", "phase3_arith")
    log_dir = os.path.join("logs", "phase3_arith", args.exp_name)
    os.makedirs(out_ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    print("=" * 80)
    print(" ФАЗА 3 ARITH: GRPO ДЛЯ ARITH_MODULE (ВСЁ ОСТАЛЬНОЕ ЗАМОРОЖЕНО + K2-JUDGE)")
    print(f" G={args.group_size} | grad_accum={args.grad_accum} | arith_lr={args.arith_lr} | gate_lp_w={args.gate_lp_weight}")
    print("=" * 80)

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

    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)
    rwkv_model.gradient_checkpointing = True

    bank = K2HorizonKnowledgeBank(device=device)
    bank.hf_model = k2_model
    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model,
        knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=512, k_tokens=8, n_probes=8, rank=4,
        enable_memory_bus=True,
        enable_arith_module=True,
        arith_group_size=args.arith_group_size,
    ).to(device=device, dtype=torch.bfloat16)

    # Загружаем базу (адаптеры, memory_bus, LoRA)
    start_step = 0
    microbatch_idx = 0
    consumed_prompts = 0
    base_ckpt_path = args.resume_ckpt if (args.resume_ckpt and os.path.exists(args.resume_ckpt)) else args.phase25_ckpt
    ckpt_obj = None
    if base_ckpt_path and os.path.exists(base_ckpt_path):
        print(f"  -> Загрузка чекпоинта: {base_ckpt_path}")
        ckpt_obj = torch.load(base_ckpt_path, map_location="cpu", weights_only=True)
        for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
            if name in ckpt_obj and hasattr(hybrid, name):
                getattr(hybrid, name).load_state_dict(ckpt_obj[name], strict=False)
        if "memory_bus" in ckpt_obj and hybrid.memory_bus is not None:
            hybrid.memory_bus.load_state_dict(ckpt_obj["memory_bus"], strict=False)
        if args.resume_ckpt and base_ckpt_path == args.resume_ckpt:
            start_step = int(ckpt_obj.get("step", 0))
            microbatch_idx = int(ckpt_obj.get("microbatch_idx", 0))
            consumed_prompts = int(ckpt_obj.get("consumed_prompts", 0))

    if args.use_lora:
        apply_lora_to_rwkv(hybrid.rwkv, r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0)
        if ckpt_obj is not None and "rwkv_lora" in ckpt_obj:
            n_l = load_lora_state_dict(hybrid.rwkv, ckpt_obj["rwkv_lora"])
            print(f"  -> Загружены веса LoRA: {n_l} тензоров")
        else:
            print("  ⚠️ ВНИМАНИЕ: ключ 'rwkv_lora' не найден в чекпоинте, LoRA стартует с нуля!")

    # Загружаем обученный SFT-прогревом arith_module
    # Приоритет: resume_ckpt -> явный --arith_ckpt -> arith_module внутри phase25_ckpt
    arith_src = None
    if args.resume_ckpt and ckpt_obj is not None and "arith_module" in ckpt_obj:
        arith_src = ckpt_obj
    elif args.arith_ckpt and os.path.exists(args.arith_ckpt):
        print(f"  -> Загрузка arith_module из: {args.arith_ckpt}")
        arith_src = torch.load(args.arith_ckpt, map_location="cpu", weights_only=True)
    elif ckpt_obj is not None and "arith_module" in ckpt_obj:
        arith_src = ckpt_obj

    if arith_src is not None and "arith_module" in arith_src:
        cur_sd = hybrid.arith_module.state_dict()
        fixed_sd = {}
        for k, v in arith_src["arith_module"].items():
            if k in cur_sd and cur_sd[k].shape != v.shape and v.ndim == 2 and cur_sd[k].ndim == 2:
                if cur_sd[k].shape[0] == v.shape[0] and cur_sd[k].shape[1] > v.shape[1]:
                    padded = cur_sd[k].clone().zero_()
                    padded[:, : v.shape[1]] = v.to(dtype=padded.dtype)
                    fixed_sd[k] = padded
                    continue
            fixed_sd[k] = v
        hybrid.arith_module.load_state_dict(fixed_sd, strict=False)
        print("  ✓ Веса arith_module загружены")

    # Замораживаем ВСЁ, кроме state_gate (и опционально result_encoder + reinjection)
    for p in hybrid.parameters():
        p.requires_grad = False
    hybrid.arith_module.float()
    hybrid.arith_module.tf_prob = 0.0
    for p in hybrid.arith_module.parameters():
        p.requires_grad = True
    for sub_name in (
        "state_reader", "hiddens_proj",
        "win_proj", "win_conv", "win_self_attn", "win_self_norm", "win_attn", "win_norm",
        "mlp_op", "mlp_a", "mlp_b", "b_to_a_proj", "head_a", "head_b", "op_head", "arith_probes",
        # Раскомментируйте строки ниже, чтобы учить ТОЛЬКО state_gate + LoRA:
        # "result_encoder", "reinjection",
    ):
        sub = getattr(hybrid.arith_module, sub_name, None)
        if sub is not None:
            for p in sub.parameters():
                p.requires_grad = False
    for p_name in ("hidden_layer_weights", "win_pos_emb", "win_queries", "win_ctx_gate", "stream_mhc_logits"):
        p_obj = getattr(hybrid.arith_module, p_name, None)
        if p_obj is not None:
            p_obj.requires_grad = False

    arith_rl_params = [p for p in hybrid.arith_module.parameters() if p.requires_grad]
    lora_params = []
    if args.use_lora:
        for n, p in hybrid.rwkv.named_parameters():
            if "lora_A." in n or "lora_B." in n:
                p.requires_grad = True
                lora_params.append(p)

    trainable_params = arith_rl_params + lora_params
    print(
        f"[Freeze] Обучаются гейт/реинжекция arith_module ({sum(p.numel() for p in arith_rl_params):,}) "
        f"+ LoRA RWKV-7 ({sum(p.numel() for p in lora_params):,})"
    )

    gate_params = list(hybrid.arith_module.state_gate.parameters())
    gate_ids = {id(p) for p in gate_params}
    reinj_params = [p for p in arith_rl_params if id(p) not in gate_ids]

    param_groups = [
        {"params": reinj_params, "lr": args.arith_lr, "weight_decay": 0.01},
        {"params": gate_params, "lr": args.arith_lr * 3.0, "weight_decay": 0.01},
    ]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.rwkv_lr, "weight_decay": 0.01})
    optimizer = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.98)) if HAS_BNB else torch.optim.AdamW(param_groups, betas=(0.9, 0.98))

    active_parquet = args.dm_parquet if args.use_deepmind_math else args.dataset_parquet
    print(f"[Dataset] Загрузка: {active_parquet} (use_deepmind_math={args.use_deepmind_math})")
    dataset = Phase3GRPODataset(parquet_path=active_parquet, seed=args.seed, start_step=consumed_prompts)
    data_iter = iter(dataset)

    # Чисто локальный K2-Horizon как судья (без скрытых сетевых вызовов OpenRouter/Gemma)
    verifier = K2JudgeVerifier(
        k2_model=k2_model,
        k2_tokenizer=k2_tok,
        device=device,
        k2_prob=1.0,
        gemma_audit_rate=0.0,
        ernie_reasoning_audit_rate=0.0,
    )

    writer = SummaryWriter(log_dir=log_dir)
    tracker = Phase3MetricsTracker(log_dir=log_dir, log_every=args.log_every, plot_every=args.plot_every)
    progress_md = os.path.join(log_dir, "progress.md")
    if not os.path.exists(progress_md):
        with open(progress_md, "w", encoding="utf-8") as f:
            f.write("# Прогресс Фазы 3 Arith (GRPO для state_gate + reinjection)\n\n")
            f.write(f"- **Старт**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("| Шаг | Reward | Grp Std | Math Exact | Judge Score | Format | KL | Clip | Think Len | VRAM (GB) |\n")
            f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")

    step = start_step
    best_reward = -float("inf")
    last_window_reward = 0.0
    worst_win = {"reward": float("inf"), "acc": 0.0, "fmt": 0.0, "trig": 0, "q": "", "ref": "", "pred": "", "comp": "", "len": 0}
    best_win = {"reward": -float("inf"), "acc": 0.0, "fmt": 0.0, "trig": 0, "q": "", "ref": "", "pred": "", "comp": "", "len": 0}
    pbar = tqdm(total=args.max_steps, initial=step, desc="Фаза 3 Arith")

    while step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        valid_groups = 0
        step_rewards = []

        for mb_idx in range(args.grad_accum):
            item = next(data_iter)
            consumed_prompts += 1

            (
                prompt_ids, gen_ids_list, old_tok_lps, completions, mean_ents,
                max_hits, think_lens, gen_gate_acts, gen_gate_lps, mean_gp, gen_gate_details
            ) = generate_grpo_group_arith(
                hybrid=hybrid,
                tokenizer=rwkv_tok,
                prompt_text=item["prompt_text"],
                group_size=args.group_size,
                max_prompt_len=args.max_prompt_len,
                max_new_tokens=args.max_new_tokens,
                chunk_size=args.chunk_size,
                disable_bank=False,
                device=device,
                gate_temp=args.gate_temp,
                explore_bias=args.gate_explore_bias,
            )

            gen_lens = [int(g.shape[0]) for g in gen_ids_list]
            scored = verifier.score_group(
                completions=completions,
                question_text=item["question_text"],
                reference_text=item["reference_text"],
                exact_target=item["exact_target"],
                eval_mode=item["eval_mode"],
                gen_lens=gen_lens,
                max_len_hits=max_hits,
                judge_non_numeric_exact=True,
            )

            # Относительная оценка эффективности длины внутри группы (только среди правильных ответов)
            # Приоритет: короткий без вызова > средне-короткий с вызовом > длинный без вызова > длинный с вызовом
            # 1. Баланс длины и полезности ALU среди правильных ответов в группе
            ok_indices = [i for i in range(args.group_size) if scored["acc_rewards"][i] >= 0.99]
            if len(ok_indices) >= 2:
                eff_lens = {}
                for i in ok_indices:
                    n_tr = sum(gen_gate_acts[i])
                    # Вызов ALU компенсирует до 60 токенов рассуждений
                    eff_lens[i] = max(1.0, float(gen_lens[i]) - (60.0 if 1 <= n_tr <= 4 else 0.0))

                min_eff = min(eff_lens.values())
                max_eff = max(eff_lens.values())
                span = max_eff - min_eff
                if span >= 15.0:
                    for i in ok_indices:
                        rel_excess = (eff_lens[i] - min_eff) / span
                        scored["total_rewards"][i] -= args.len_penalty_max * rel_excess

            # 2. Награда за результативное использование ALU и штраф только за спам / холостые срабатывания
            for i in range(args.group_size):
                n_trig = sum(gen_gate_acts[i])
                is_ok = scored["acc_rewards"][i] >= 0.99
                if is_ok and 1 <= n_trig <= 3 and gen_lens[i] >= 25:
                    # Если задача нетривиальная (>=25 токенов) и ALU помог решить её верно — поощряем
                    scored["total_rewards"][i] += 0.20
                elif n_trig > 3:
                    # Анти-спам за избыточные вызовы
                    scored["total_rewards"][i] -= min(0.25, args.trigger_penalty * (n_trig - 3))
                elif (not is_ok) and n_trig > 0:
                    # Лёгкий штраф за ложные срабатывания, не давшие правильного ответа
                    scored["total_rewards"][i] -= min(0.10, 0.5 * args.trigger_penalty * n_trig)

            alu_snap = _get_last_alu_snapshot(hybrid)
            marked_comps = [
                _format_text_with_gate_marks(
                    rwkv_tok,
                    gen_ids_list[i].tolist(),
                    gen_gate_acts[i],
                    gen_gate_details[i],
                )
                for i in range(args.group_size)
            ]

            if scored["total_rewards"]:
                ref_str = str(item.get("exact_target") or item.get("reference_text") or "")[:300].replace("\n", " ")
                q_str = str(item["question_text"])[:1200]
                w_i = min(range(args.group_size), key=lambda idx: scored["total_rewards"][idx])
                if float(scored["total_rewards"][w_i]) < worst_win["reward"]:
                    worst_win = {
                        "reward": float(scored["total_rewards"][w_i]),
                        "acc": float(scored["acc_rewards"][w_i]),
                        "fmt": float(scored["fmt_rewards"][w_i]),
                        "trig": int(sum(gen_gate_acts[w_i])),
                        "q": q_str, "ref": ref_str,
                        "pred": str(scored["pred_answers"][w_i])[:200],
                        "comp": marked_comps[w_i],
                        "len": int(gen_ids_list[w_i].shape[0]),
                    }
                b_i = max(range(args.group_size), key=lambda idx: scored["total_rewards"][idx])
                if float(scored["total_rewards"][b_i]) > best_win["reward"]:
                    best_win = {
                        "reward": float(scored["total_rewards"][b_i]),
                        "acc": float(scored["acc_rewards"][b_i]),
                        "fmt": float(scored["fmt_rewards"][b_i]),
                        "trig": int(sum(gen_gate_acts[b_i])),
                        "q": q_str, "ref": ref_str,
                        "pred": str(scored["pred_answers"][b_i])[:200],
                        "comp": marked_comps[b_i],
                        "len": int(gen_ids_list[b_i].shape[0]),
                    }

                if (microbatch_idx + 1) % max(1, args.text_log_every) == 0:
                    r_std_val = float(torch.tensor(scored["total_rewards"], dtype=torch.float32).std(unbiased=False).item())
                    grp_lines = [
                        f"### GRPO Arith Group (step={step}, mb={microbatch_idx + 1}, src={item.get('source', '?')}, "
                        f"r_std={r_std_val:.3f}, mean_gp={mean_gp:.3f}, k2_judge={scored['judge_calls']})\n",
                        f"**Задача:**\n> {q_str.replace(chr(10), ' ')}\n",
                        f"**Эталон:** `{ref_str}`\n",
                    ]
                    if alu_snap:
                        grp_lines.append(f"**Последний срез ALU:** {alu_snap}\n")
                    grp_lines.extend([
                        "| # | Reward | Acc | Fmt | Triggers | Tokens | Pred |",
                        "|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
                    ])
                    for g_i in range(args.group_size):
                        pred_s = str(scored["pred_answers"][g_i])[:80].replace("\n", " ").replace("|", "/")
                        n_tr = int(sum(gen_gate_acts[g_i]))
                        grp_lines.append(
                            f"| {g_i} | {scored['total_rewards'][g_i]:.2f} | {scored['acc_rewards'][g_i]:.2f} | "
                            f"{scored['fmt_rewards'][g_i]:.2f} | {n_tr} | {gen_lens[g_i]} | `{pred_s}` |"
                        )
                    grp_lines.append("")
                    for g_i in range(args.group_size):
                        n_tr = int(sum(gen_gate_acts[g_i]))
                        grp_lines.append(
                            f"#### Кандидат #{g_i} (rew={scored['total_rewards'][g_i]:.2f}, trig={n_tr}, len={gen_lens[g_i]} tok)\n"
                            f"```text\n{marked_comps[g_i]}\n```"
                        )
                    writer.add_text("samples/grpo_group", "\n".join(grp_lines), microbatch_idx + 1)

            rewards_t = torch.tensor(scored["total_rewards"], dtype=torch.float32, device=device)
            r_mean = rewards_t.mean()
            r_std = rewards_t.std(unbiased=False)
            step_rewards.extend(scored["total_rewards"])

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
            )

            do_rl_bwd = float(r_std.item()) > 1e-6
            tracker.add_group_mode(zero_std=(not do_rl_bwd), do_rl=do_rl_bwd, do_sft=False, anomaly_count=0)

            arith_ds_norm = 0.0
            if do_rl_bwd:
                valid_groups += 1
                advantages = (rewards_t - r_mean) / (r_std + 1e-4)
                ref_lp_list = compute_batch_ref_logprobs_chunked(
                    hybrid=hybrid, prompt_ids=prompt_ids, gen_ids_list=gen_ids_list, chunk_size=args.chunk_size,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                scale = 1.0 / (args.grad_accum * args.group_size)
                bwd_mb = max(1, int(args.bwd_mini_batch))

                for mb_start in range(0, args.group_size, bwd_mb):
                    mb_end = min(args.group_size, mb_start + bwd_mb)
                    new_tok_sub, new_gate_sub, ds_norm, a_ds = compute_batch_logprobs_arith_replay(
                        hybrid=hybrid,
                        prompt_ids=prompt_ids,
                        gen_ids_list=gen_ids_list[mb_start:mb_end],
                        gate_acts_list=gen_gate_acts[mb_start:mb_end],
                        chunk_size=args.chunk_size,
                        disable_bank=False,
                        gate_temp=args.gate_temp,
                    )
                    if a_ds > 0.0:
                        arith_ds_norm = a_ds
                    pair_loss = None
                    for local_idx, i in enumerate(range(mb_start, mb_end)):
                        old_tok = old_tok_lps[i].detach()
                        old_gate = torch.tensor(gen_gate_lps[i], dtype=torch.float32, device=device)
                        old_lp = old_tok + args.gate_lp_weight * old_gate

                        new_tok = new_tok_sub[local_idx]
                        new_gate = new_gate_sub[local_idx]
                        new_lp = new_tok + args.gate_lp_weight * new_gate

                        adv_i = advantages[i].detach()
                        ref_lp = ref_lp_list[i]

                        ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                        r_max_i = float(ratio.max().item())
                        r_min_i = float(ratio.min().item())
                        clip_frac = float(((ratio < (1.0 - args.clip_eps)) | (ratio > (1.0 + args.clip_eps))).float().mean().item())
                        surr1 = ratio * adv_i
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_i
                        policy_loss = -torch.min(surr1, surr2).mean()

                        kl_diff = (ref_lp - new_tok).clamp(-10.0, 10.0)
                        kl_div = (torch.exp(kl_diff) - kl_diff - 1.0).mean()
                        kl_i = float(kl_div.item())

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

            tracker.add_arith_stats(
                triggers_per_traj=[float(sum(a)) for a in gen_gate_acts],
                gate_prob=mean_gp,
                arith_delta_norm=arith_ds_norm,
                arith_rel_delta=float(getattr(hybrid, "_rollout_arith_rel_delta", 0.0)),
                arith_cos_sim=float(getattr(hybrid, "_rollout_arith_cos_sim", 0.0)),
            )

            microbatch_idx += 1
            # Детектор повторов и аномалий (включая спам или молчание state_gate)
            rep_flags = []
            for g in gen_ids_list:
                t_seq = g.tolist()
                if len(t_seq) >= 12:
                    ngrams = [tuple(t_seq[k : k + 6]) for k in range(len(t_seq) - 5)]
                    rep_flags.append(1.0 if (1.0 - len(set(ngrams)) / max(1, len(ngrams))) > 0.25 else 0.0)
                else:
                    rep_flags.append(0.0)

            anom_reasons = []
            mean_ent = sum(mean_ents) / max(1, len(mean_ents))
            avg_trigs = sum(sum(a) for a in gen_gate_acts) / max(1, args.group_size)
            if avg_trigs > 12.0:
                anom_reasons.append(f"GATE_SPAM={avg_trigs:.1f}")
            elif avg_trigs == 0.0 and max(gen_lens) > 16:
                anom_reasons.append("GATE_DEAD(0_trig)")
            if all(h >= 1.0 for h in max_hits):
                anom_reasons.append(f"ALL_HIT_MAX_LEN({args.max_new_tokens})")
            if any(rep_flags):
                anom_reasons.append(f"REPETITION({int(sum(rep_flags))}/{len(rep_flags)})")
            if mean_ent < 0.05:
                anom_reasons.append(f"LOW_ENTROPY={mean_ent:.3f}")

            if anom_reasons:
                writer.add_text(
                    "samples/anomalies",
                    f"**[ANOMALY @ step={step}, mb={microbatch_idx}]** `{', '.join(anom_reasons)}`\n\n"
                    f"**Q:** {str(item['question_text'])[:600]}\n\n"
                    f"**Rewards:** {[round(r, 2) for r in scored['total_rewards']]} | "
                    f"**Triggers:** {[int(sum(a)) for a in gen_gate_acts]}\n\n"
                    f"```text\n{marked_comps[0][:2500]}\n```",
                    microbatch_idx,
                )

            if microbatch_idx % args.log_every == 0:
                vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
                avg_stats = tracker.flush_and_log(microbatch_idx, writer, progress_md, hybrid, vram_gb, ram_mb)
                last_window_reward = avg_stats["reward/total_mean"]
                print(
                    f"[Avg @ mb {microbatch_idx}] rew={avg_stats['reward/total_mean']:.4f} | "
                    f"trig={avg_stats.get('arith/triggers_per_traj', 0.0):.2f} | "
                    f"math={avg_stats['reward/math_exact']:.3f} | kl={avg_stats['policy/kl_divergence']:.4f}",
                    flush=True,
                )
                if best_win["comp"] or worst_win["comp"]:
                    bw_md = (
                        f"### Лучший vs Худший ответ за окно (mb {microbatch_idx})\n\n"
                        f"#### BEST: rew={best_win['reward']:.2f} (acc={best_win['acc']:.2f}, "
                        f"fmt={best_win['fmt']:.2f}, trig={best_win['trig']}, len={best_win['len']} tok)\n"
                        f"**Q:** {best_win['q']}\n\n**Эталон:** `{best_win['ref']}` | **Pred:** `{best_win['pred']}`\n"
                        f"```text\n{best_win['comp']}\n```\n\n"
                        f"#### WORST: rew={worst_win['reward']:.2f} (acc={worst_win['acc']:.2f}, "
                        f"fmt={worst_win['fmt']:.2f}, trig={worst_win['trig']}, len={worst_win['len']} tok)\n"
                        f"**Q:** {worst_win['q']}\n\n**Эталон:** `{worst_win['ref']}` | **Pred:** `{worst_win['pred']}`\n"
                        f"```text\n{worst_win['comp']}\n```"
                    )
                    writer.add_text("samples/best_and_worst", bw_md, microbatch_idx)
                worst_win = {"reward": float("inf"), "acc": 0.0, "fmt": 0.0, "trig": 0, "q": "", "ref": "", "pred": "", "comp": "", "len": 0}
                best_win = {"reward": -float("inf"), "acc": 0.0, "fmt": 0.0, "trig": 0, "q": "", "ref": "", "pred": "", "comp": "", "len": 0}

            if microbatch_idx % args.save_every == 0:
                save_phase3_arith_checkpoint(
                    hybrid, step, last_window_reward, consumed_prompts,
                    os.path.join(out_ckpt_dir, f"phase3_arith_mb_{microbatch_idx:06d}.pt"),
                    microbatch_idx=microbatch_idx,
                )
                if last_window_reward > best_reward:
                    best_reward = last_window_reward
                    save_phase3_arith_checkpoint(
                        hybrid, step, last_window_reward, consumed_prompts,
                        os.path.join(out_ckpt_dir, "phase3_arith_best.pt"),
                        microbatch_idx=microbatch_idx,
                    )

        if valid_groups > 0:
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            is_nan_g = not math.isfinite(gnorm)
            tracker.add_optim_step_stats(grad_norm=gnorm, is_nan=is_nan_g)
            if not is_nan_g:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        step += 1
        pbar.update(1)

    writer.close()
    print("[Done] Фаза 3 Arith завершена!")


if __name__ == "__main__":
    train_phase3_arith()
