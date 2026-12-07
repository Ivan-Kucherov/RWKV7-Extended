# benchmarks\eval_simple_test.py
# =============================================================================
# SIMPLE TEST (AMC 8 / AMC 10): СРАВНЕНИЕ РЕЖИМОВ СО СТИРАНИЕМ ПАМЯТИ И БЕЗ
# =============================================================================
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

import json
import time
import argparse
import importlib.util
from typing import Any, Dict, List, Optional, Tuple

_orig_find_spec = importlib.util.find_spec
def _patched_find_spec(name, *args, **kwargs):
    if name == "torchaudio":
        return None
    return _orig_find_spec(name, *args, **kwargs)
importlib.util.find_spec = _patched_find_spec

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM
from eval_aime_2026 import extract_aime_answer, normalize_problem_text


@torch.no_grad()
def merge_dual_lora_from_ckpt(rwkv_model: nn.Module, lora_sd: Dict[str, torch.Tensor]) -> int:
    """Вплавляет Dual-LoRA (r_mem=16 на 0..5, r_main=32 на 6..23) напрямую в nn.Linear слои RWKV-7."""
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if k.endswith(".lora_A"):
            pairs.setdefault(k[: -len(".lora_A")], {})["A"] = v
        elif k.endswith(".lora_B"):
            pairs.setdefault(k[: -len(".lora_B")], {})["B"] = v

    merged = 0
    for base_k, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        mod = rwkv_model
        ok = True
        for p in base_k.split("."):
            if hasattr(mod, p):
                mod = getattr(mod, p)
            elif p.isdigit() and isinstance(mod, (nn.ModuleList, list)):
                mod = mod[int(p)]
            else:
                ok = False
                break
        if ok and isinstance(mod, nn.Linear):
            a_t = ab["A"].to(device=mod.weight.device, dtype=torch.float32)
            b_t = ab["B"].to(device=mod.weight.device, dtype=torch.float32)
            delta = b_t @ a_t
            mod.weight.data.copy_((mod.weight.data.float() + delta).to(dtype=mod.weight.dtype))
            merged += 1
    return merged


def prepare_fp32_scalars(hybrid: HybridRWKV7KnowledgeBank) -> None:
    mb = getattr(hybrid, "memory_bus", None)
    if mb is not None and hasattr(mb, "symbolic"):
        sym = mb.symbolic
        sym.rosa.in_proj.float()
        sym.rosa.out_proj.float()
        sym.rosa.len_gain.data = sym.rosa.len_gain.data.float()
        sym.rosa.len_bias.data = sym.rosa.len_bias.data.float()
        sym.rosa.occ_scale.data = sym.rosa.occ_scale.data.float()
        sym.engram.read_proj.float()
        sym.engram.write_proj.float()
        sym.engram.key_proj.float()
        sym.engram.gate.data = sym.engram.gate.data.float()
    if mb is not None:
        if hasattr(mb, "coverage") and hasattr(mb.coverage, "penalty_scale"):
            mb.coverage.penalty_scale.data = mb.coverage.penalty_scale.data.float()
        if hasattr(mb, "semantic"):
            if hasattr(mb.semantic.fifo, "layer_mix_logits"):
                mb.semantic.fifo.layer_mix_logits.data = mb.semantic.fifo.layer_mix_logits.data.float()
            if hasattr(mb.semantic.archive, "logit_scale"):
                mb.semantic.archive.logit_scale.data = mb.semantic.archive.logit_scale.data.float()
    if mb is not None and hasattr(mb, "semantic") and hasattr(mb.semantic.fifo, "group_layer_mix_logits"):
        for _gp in mb.semantic.fifo.group_layer_mix_logits:
            _gp.data = _gp.data.float()
    rwkv_m = getattr(hybrid, "rwkv", None)
    if rwkv_m is not None:
        for _m in getattr(rwkv_m, "mac_readouts", {}).values():
            if hasattr(_m, "gate"):
                _m.gate.data = _m.gate.data.float()
        _dm = getattr(rwkv_m, "ds_msh", None)
        if _dm is not None and hasattr(_dm, "w_slow_shift_raw"):
            _dm.w_slow_shift_raw.data = _dm.w_slow_shift_raw.data.float()
        _ph = getattr(rwkv_m, "pointer_head", None)
        if _ph is not None:
            for _pa in ("ind1_gain", "ind2_gain", "ind3_gain"):
                _pp = getattr(_ph, _pa, None)
                if _pp is not None and hasattr(_pp, "data"):
                    _pp.data = _pp.data.float()
    ukb = getattr(hybrid, "ukb", None)
    if ukb is not None:
        ukb.query_hub.mhc_req_logits.data = ukb.query_hub.mhc_req_logits.data.float()
        ukb.mhc_resp_logits.data = ukb.mhc_resp_logits.data.float()
        for _attr in ("v_scale_raw", "w_preserve_raw", "v_write_logit", "a_erase_logit", "sane_tau_proj"):
            _p = getattr(ukb.reinjection, _attr, None)
            if _p is not None and hasattr(_p, "data"):
                _p.data = _p.data.float()


def _sample_next_token(
    logits: torch.Tensor,
    occ: Dict[int, float],
    temperature: float = 0.4,
    top_p: float = 0.88,
    presence_penalty: float = 0.25,
    frequency_penalty: float = 0.45,
) -> int:
    lf = logits.float().clone()
    if occ and (presence_penalty > 0.0 or frequency_penalty > 0.0):
        for tid, cnt in occ.items():
            if cnt > 0.01 and 0 <= tid < lf.numel():
                lf[tid] -= (presence_penalty + frequency_penalty * cnt)
    if temperature <= 1e-4:
        return int(torch.argmax(lf).item())
    scaled = lf / temperature
    k_cap = min(256, scaled.numel())
    top_l, top_i = torch.topk(scaled, k=k_cap)
    probs = torch.softmax(top_l, dim=-1)
    if top_p < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        mask = cum > top_p
        mask[1:] = mask[:-1].clone()
        mask[0] = False
        probs = probs.masked_fill(mask, 0.0)
        probs = probs / probs.sum().clamp_min(1e-8)
    pick = int(torch.multinomial(probs, 1).item())
    return int(top_i[pick].item())


def _accumulate_chunk_hiddens(
    chunk_h_sum: Optional[List[torch.Tensor]],
    chunk_h_cnt: int,
    hiddens: List[torch.Tensor],
    chunk_means: Optional[List[torch.Tensor]],
    n_tokens: int,
) -> Tuple[List[torch.Tensor], int]:
    """Суммирует 2D-тензоры [B, 2048] из rwkv._last_chunk_means (prefill) или hiddens (T=1)."""
    src = chunk_means if (chunk_means is not None and len(chunk_means) == len(hiddens)) else hiddens
    w = float(n_tokens)
    if chunk_h_sum is None:
        chunk_h_sum = [m.float() * w for m in src]
        chunk_h_cnt = int(n_tokens)
    else:
        for l in range(len(src)):
            chunk_h_sum[l].add_(src[l].float() * w)
        chunk_h_cnt += int(n_tokens)
    return chunk_h_sum, chunk_h_cnt


@torch.inference_mode()
def generate_with_optional_carry(
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer,
    prompt: str,
    states: Optional[List[Dict[str, Any]]],
    global_pos: int,
    chunk_h_sum: Optional[List[torch.Tensor]],
    chunk_h_cnt: int,
    reset_memory: bool,
    max_tokens: int = 8192,
    disable_knowledge_bank: bool = True,
    disable_memory_bus: bool = False,
    use_mem_v3: bool = True,
    temperature: float = 0.4,
    top_p: float = 0.88,
    presence_penalty: float = 0.25,
    frequency_penalty: float = 0.45,
    penalty_decay: float = 0.996,
    stream_print: bool = True,
    device: str = "cuda",
    chunk_size: int = 128,
    prepend_bos0: bool = False,
) -> Tuple[str, int, bool, bool, float, List[Dict[str, Any]], int, Optional[List[torch.Tensor]], int]:
    t0 = time.perf_counter()
    use_mem = (getattr(hybrid, "memory_bus", None) is not None) and (not disable_memory_bus)
    ukb = getattr(hybrid, "ukb", None)
    need_ukb = (not disable_knowledge_bank) or (use_mem and use_mem_v3 and ukb is not None)

    if reset_memory or states is None:
        if use_mem:
            hybrid.memory_bus.reset_session()
        hybrid.rwkv.clear_mac_context()
        states = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
        for st in states:
            st["att"]["att"] = st["att"]["att"].float()
        global_pos = 0
        chunk_h_sum = None
        chunk_h_cnt = 0

    sym_hook = hybrid.memory_bus.apply_symbolic_step if use_mem else None
    enc_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if prepend_bos0 and (reset_memory or global_pos == 0):
        enc_ids = [0] + enc_ids
    p_tensor = torch.tensor([enc_ids], dtype=torch.long, device=device)
    p_cpu = torch.tensor([enc_ids], dtype=torch.int64, device="cpu")

    hybrid.rwkv._collect_chunk_means = need_ukb
    logits = None
    s = 0
    while s < len(enc_ids):
        step_len = min(len(enc_ids) - s, max(1, chunk_size - chunk_h_cnt)) if need_ukb else min(len(enc_ids) - s, chunk_size)
        p_ch = p_tensor[:, s : s + step_len]
        c_ch = p_cpu[:, s : s + step_len]
        clen = int(p_ch.shape[1])
        s += clen
        hybrid.rwkv._last_chunk_means = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, states, _, _, hiddens = hybrid.rwkv(
                idx=p_ch,
                states=states,
                return_layer_hiddens=need_ukb,
                symbolic_contour=sym_hook,
                tok_cpu=c_ch,
            )
        global_pos += clen
        if need_ukb:
            rwkv_means = getattr(hybrid.rwkv, "_last_chunk_means", None)
            hybrid.rwkv._last_chunk_means = None
            chunk_h_sum, chunk_h_cnt = _accumulate_chunk_hiddens(chunk_h_sum, chunk_h_cnt, hiddens, rwkv_means, clen)
            if chunk_h_cnt >= chunk_size:
                c_means = [(t / max(1, chunk_h_cnt)).to(dtype=hiddens[0].dtype) for t in chunk_h_sum]
                hybrid.rwkv._last_chunk_means = c_means
                states, _ = hybrid.forward_chunk_knowledge(
                    current_states=states,
                    layer_hiddens=hiddens,
                    disable_knowledge_bank=disable_knowledge_bank,
                    shuffle_bank=False,
                    disable_memory_bus=(not (use_mem and use_mem_v3)),
                    chunk_tok_cpu=c_ch,
                )
                hybrid.rwkv._last_chunk_means = None
                chunk_h_sum = None
                chunk_h_cnt = 0

    cur_logits = logits[0, -1, :]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    gen_ids: List[int] = []
    occ: Dict[int, float] = {}
    truncated = True
    loop_detected = False
    forced_injected = False
    printed_len = 0

    for step_i in range(max_tokens):
        if (not forced_injected) and step_i == max_tokens - 32:
            cur_txt = tokenizer.decode(gen_ids, skip_special_tokens=False)
            if "</think>" not in cur_txt:
                force_ids = tokenizer.encode("\n</think>\nAnswer: $\\boxed{", add_special_tokens=False)
                forced_injected = True
                for fid in force_ids:
                    gen_ids.append(fid)
                    nx = torch.tensor([[fid]], dtype=torch.long, device=device)
                    nc = torch.tensor([[fid]], dtype=torch.int64, device="cpu")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, states, _, _, hiddens = hybrid.rwkv(
                            idx=nx, states=states, return_layer_hiddens=need_ukb, symbolic_contour=sym_hook, tok_cpu=nc
                        )
                    cur_logits = lg[0, -1, :]
                    global_pos += 1
                    if need_ukb:
                        chunk_h_sum, chunk_h_cnt = _accumulate_chunk_hiddens(chunk_h_sum, chunk_h_cnt, hiddens, None, 1)
                continue

        tid = _sample_next_token(cur_logits, occ, temperature, top_p, presence_penalty, frequency_penalty)
        if tid == 0 or (eos_id is not None and tid == eos_id):
            truncated = False
            break

        gen_ids.append(tid)
        if penalty_decay < 1.0 and occ:
            for k in list(occ.keys()):
                occ[k] *= penalty_decay
        occ[tid] = occ.get(tid, 0.0) + 1.0

        nx = torch.tensor([[tid]], dtype=torch.long, device=device)
        nc = torch.tensor([[tid]], dtype=torch.int64, device="cpu")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, states, _, _, hiddens = hybrid.rwkv(
                idx=nx, states=states, return_layer_hiddens=need_ukb, symbolic_contour=sym_hook, tok_cpu=nc
            )
        cur_logits = lg[0, -1, :]
        global_pos += 1

        if need_ukb:
            chunk_h_sum, chunk_h_cnt = _accumulate_chunk_hiddens(chunk_h_sum, chunk_h_cnt, hiddens, None, 1)
            if chunk_h_cnt >= chunk_size:
                probs_e = torch.softmax(cur_logits.float(), dim=-1)
                last_ent = float(-(probs_e * torch.log(probs_e.clamp_min(1e-9))).sum().item())
                c_means = [(t / max(1, chunk_h_cnt)).to(dtype=hiddens[0].dtype) for t in chunk_h_sum]
                hybrid.rwkv._last_chunk_means = c_means
                states, _ = hybrid.forward_chunk_knowledge(
                    current_states=states,
                    layer_hiddens=hiddens,
                    disable_knowledge_bank=disable_knowledge_bank,
                    shuffle_bank=False,
                    last_entropy=last_ent,
                    disable_memory_bus=(not (use_mem and use_mem_v3)),
                )
                hybrid.rwkv._last_chunk_means = None
                chunk_h_sum = None
                chunk_h_cnt = 0

        if stream_print and len(gen_ids) % 16 == 0:
            txt_now = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if len(txt_now) > printed_len:
                print(txt_now[printed_len:], end="", flush=True)
                printed_len = len(txt_now)

        if len(gen_ids) >= 8 and len(gen_ids) % 4 == 0:
            if len(gen_ids) >= 96:
                ng = [tuple(gen_ids[j : j + 8]) for j in range(len(gen_ids) - 96, len(gen_ids) - 7)]
                if len(set(ng)) / max(1, len(ng)) < 0.25:
                    loop_detected = True
                    truncated = False
                    break
            tail = tokenizer.decode(gen_ids[-16:], skip_special_tokens=False)
            if "\n\nUser:" in tail or "</answer>" in tail:
                truncated = False
                break
            if "</think>" in tail or "\\boxed{" in tail:
                full_s = tokenizer.decode(gen_ids, skip_special_tokens=False)
                if "</think>" in full_s:
                    after = full_s.split("</think>", 1)[1]
                    if "\\boxed{" in after:
                        b0 = after.find("\\boxed{") + len("\\boxed{")
                        d, j = 1, b0
                        while j < len(after) and d > 0:
                            if after[j] == "{":
                                d += 1
                            elif after[j] == "}":
                                d -= 1
                            j += 1
                        if d == 0 and (len(after[j:]) >= 4 or "\n" in after[j:] or after[j:].endswith(".")):
                            truncated = False
                            break

    full_output = tokenizer.decode(gen_ids, skip_special_tokens=True)
    if stream_print and len(full_output) > printed_len:
        print(full_output[printed_len:], flush=True)
    elif stream_print:
        print("", flush=True)

    dt = time.perf_counter() - t0
    return full_output, len(gen_ids), truncated, loop_detected, dt, states, global_pos, chunk_h_sum, chunk_h_cnt



@torch.inference_mode()
def generate_batch_reset(
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer,
    prompts: List[str],
    max_tokens: int = 2048,
    disable_knowledge_bank: bool = True,
    disable_memory_bus: bool = False,
    use_mem_v3: bool = True,
    temperature: float = 0.0,
    top_p: float = 0.88,
    presence_penalty: float = 0.25,
    frequency_penalty: float = 0.45,
    penalty_decay: float = 0.996,
    device: str = "cuda",
    chunk_size: int = 128,
    prepend_bos0: bool = False,
) -> List[Tuple[str, int, bool, bool, float, float, int]]:
    t0 = time.perf_counter()
    B = len(prompts)
    use_mem = (getattr(hybrid, "memory_bus", None) is not None) and (not disable_memory_bus)
    ukb = getattr(hybrid, "ukb", None)
    need_ukb = (not disable_knowledge_bank) or (use_mem and use_mem_v3 and ukb is not None)

    if use_mem:
        hybrid.memory_bus.reset_session()
    hybrid.rwkv.clear_mac_context()
    states = hybrid.rwkv.get_initial_states(B, device, dtype=torch.bfloat16)
    for st in states:
        st["att"]["att"] = st["att"]["att"].float()

    sym_hook = hybrid.memory_bus.apply_symbolic_step if use_mem else None
    enc_list = []
    for p in prompts:
        ids = tokenizer.encode(p, add_special_tokens=False)
        if prepend_bos0:
            ids = [0] + ids
        enc_list.append(ids)

    max_p = max(len(x) for x in enc_list)
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    pad_tok = int(nl_ids[0]) if nl_ids else 11
    padded_cpu = torch.full((B, max_p), pad_tok, dtype=torch.int64, device="cpu")
    for b, ids in enumerate(enc_list):
        padded_cpu[b, max_p - len(ids) :] = torch.tensor(ids, dtype=torch.int64)
    padded_gpu = padded_cpu.to(device=device, dtype=torch.long)

    hybrid.rwkv._collect_chunk_means = need_ukb
    chunk_h_sum: Optional[List[torch.Tensor]] = None
    chunk_h_cnt = 0
    logits = None
    s = 0
    while s < max_p:
        step_len = min(max_p - s, max(1, chunk_size - chunk_h_cnt)) if need_ukb else min(max_p - s, chunk_size)
        p_ch = padded_gpu[:, s : s + step_len]
        c_ch = padded_cpu[:, s : s + step_len]
        clen = int(p_ch.shape[1])
        s += clen
        hybrid.rwkv._last_chunk_means = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, states, _, _, hiddens = hybrid.rwkv(
                idx=p_ch,
                states=states,
                return_layer_hiddens=need_ukb,
                symbolic_contour=sym_hook,
                tok_cpu=c_ch,
            )
        if need_ukb:
            rwkv_means = getattr(hybrid.rwkv, "_last_chunk_means", None)
            hybrid.rwkv._last_chunk_means = None
            chunk_h_sum, chunk_h_cnt = _accumulate_chunk_hiddens(chunk_h_sum, chunk_h_cnt, hiddens, rwkv_means, clen)
            if chunk_h_cnt >= chunk_size:
                c_means = [(t / max(1, chunk_h_cnt)).to(dtype=hiddens[0].dtype) for t in chunk_h_sum]
                hybrid.rwkv._last_chunk_means = c_means
                states, _ = hybrid.forward_chunk_knowledge(
                    current_states=states,
                    layer_hiddens=hiddens,
                    disable_knowledge_bank=disable_knowledge_bank,
                    shuffle_bank=False,
                    disable_memory_bus=(not (use_mem and use_mem_v3)),
                    chunk_tok_cpu=c_ch,
                )
                hybrid.rwkv._last_chunk_means = None
                chunk_h_sum = None
                chunk_h_cnt = 0

    cur_logits = logits[:, -1, :]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    occs: List[Dict[int, float]] = [{} for _ in range(B)]
    done = [False] * B
    truncated = [True] * B
    loop_detected = [False] * B

    for _step_i in range(max_tokens):
        next_toks = [0] * B
        for b in range(B):
            if done[b]:
                next_toks[b] = 0
                continue
            tid = _sample_next_token(cur_logits[b], occs[b], temperature, top_p, presence_penalty, frequency_penalty)
            if tid == 0 or (eos_id is not None and tid == eos_id):
                done[b] = True
                truncated[b] = False
                next_toks[b] = 0
                continue
            gen_ids[b].append(tid)
            next_toks[b] = tid
            if penalty_decay < 1.0 and occs[b]:
                for k in list(occs[b].keys()):
                    occs[b][k] *= penalty_decay
            occs[b][tid] = occs[b].get(tid, 0.0) + 1.0

            if len(gen_ids[b]) >= 8 and len(gen_ids[b]) % 4 == 0:
                if len(gen_ids[b]) >= 96:
                    ng = [tuple(gen_ids[b][j : j + 8]) for j in range(len(gen_ids[b]) - 96, len(gen_ids[b]) - 7)]
                    if len(set(ng)) / max(1, len(ng)) < 0.25:
                        loop_detected[b] = True
                        truncated[b] = False
                        done[b] = True
                        continue
                tail = tokenizer.decode(gen_ids[b][-16:], skip_special_tokens=False)
                if "\n\nUser:" in tail or "</answer>" in tail:
                    truncated[b] = False
                    done[b] = True
                    continue
                if "</think>" in tail or "\\boxed{" in tail:
                    full_s = tokenizer.decode(gen_ids[b], skip_special_tokens=False)
                    if "</think>" in full_s:
                        after = full_s.split("</think>", 1)[1]
                        if "\\boxed{" in after:
                            b0 = after.find("\\boxed{") + len("\\boxed{")
                            d, j = 1, b0
                            while j < len(after) and d > 0:
                                if after[j] == "{":
                                    d += 1
                                elif after[j] == "}":
                                    d -= 1
                                j += 1
                            if d == 0 and (len(after[j:]) >= 4 or "\n" in after[j:] or after[j:].endswith(".")):
                                truncated[b] = False
                                done[b] = True

        if all(done):
            break

        nc = torch.tensor(next_toks, dtype=torch.int64, device="cpu").unsqueeze(1)
        nx = nc.to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, states, _, _, hiddens = hybrid.rwkv(
                idx=nx, states=states, return_layer_hiddens=need_ukb, symbolic_contour=sym_hook, tok_cpu=nc
            )
        cur_logits = lg[:, -1, :]

        if need_ukb:
            chunk_h_sum, chunk_h_cnt = _accumulate_chunk_hiddens(chunk_h_sum, chunk_h_cnt, hiddens, None, 1)
            if chunk_h_cnt >= chunk_size:
                c_means = [(t / max(1, chunk_h_cnt)).to(dtype=hiddens[0].dtype) for t in chunk_h_sum]
                hybrid.rwkv._last_chunk_means = c_means
                states, _ = hybrid.forward_chunk_knowledge(
                    current_states=states,
                    layer_hiddens=hiddens,
                    disable_knowledge_bank=disable_knowledge_bank,
                    shuffle_bank=False,
                    disable_memory_bus=(not (use_mem and use_mem_v3)),
                )
                hybrid.rwkv._last_chunk_means = None
                chunk_h_sum = None
                chunk_h_cnt = 0

    dt_per_item = (time.perf_counter() - t0) / max(1, B)
    out = []
    for b in range(B):
        s_norm = max(float(st["att"]["att"][b].float().norm().item()) for st in states) if states else 0.0
        txt = tokenizer.decode(gen_ids[b], skip_special_tokens=True)
        out.append((txt, len(gen_ids[b]), truncated[b], loop_detected[b], dt_per_item, s_norm, len(enc_list[b]) + len(gen_ids[b])))
    return out


def run_simple_eval(
    model_id: str,
    out_json_path: str,
    responses_md_path: str,
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer,
    tasks: list,
    disable_knowledge_bank: bool,
    max_tokens: int = 8192,
    temperature: float = 0.4,
    top_p: float = 0.88,
    presence_penalty: float = 0.25,
    frequency_penalty: float = 0.45,
    penalty_decay: float = 0.996,
    device: str = "cuda",
    disable_memory_bus: bool = False,
    use_mem_v3: bool = True,
    persistent_memory: bool = False,
    prepend_bos0: bool = False,
    batch_size: int = 8,
):
    use_mem = (getattr(hybrid, "memory_bus", None) is not None) and (not disable_memory_bus)
    mode_lbl = "PERSIST (без стирания)" if persistent_memory else "RESET (со стиранием)"
    print("\n" + "=" * 80, flush=True)
    print(f" SIMPLE TEST: {model_id}", flush=True)
    print(
        f" Задач: {len(tasks)} | max_tokens: {max_tokens} | Режим памяти: {mode_lbl} | "
        f"K2: {'OFF' if disable_knowledge_bank else 'ON'} | MemBus: {'ON' if use_mem else 'OFF'}",
        flush=True,
    )
    print("=" * 80, flush=True)

    hybrid.eval()
    correct = 0
    truncated_cnt = 0
    details = []
    t_start = time.time()

    states = None
    global_pos = 0
    chunk_h_sum = None
    chunk_h_cnt = 0

    with open(responses_md_path, "w", encoding="utf-8") as rf:
        rf.write(f"# Ответы модели {model_id} на Simple Test ({mode_lbl})\n\n")

    sys_p = (
        "You are a mathematical reasoning assistant. Solve the problem step by step inside <think>...</think>. "
        "After </think>, write only the concise final answer inside \\boxed{answer}."
    )
    if (not persistent_memory) and batch_size > 1:
        for b_start in range(0, len(tasks), batch_size):
            chunk_tasks = tasks[b_start : b_start + batch_size]
            prompts = [
                f"System: {sys_p}\n\nUser: {normalize_problem_text(t['problem'])}\n\nAssistant: <think>\n"
                for t in chunk_tasks
            ]
            b_res = generate_batch_reset(
                hybrid=hybrid, tokenizer=tokenizer, prompts=prompts,
                max_tokens=max_tokens, disable_knowledge_bank=disable_knowledge_bank,
                disable_memory_bus=disable_memory_bus, use_mem_v3=use_mem_v3,
                temperature=temperature, top_p=top_p,
                presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                penalty_decay=penalty_decay, device=device, prepend_bos0=prepend_bos0,
            )
            for offset_i, (task, (full_output, n_tok, truncated, loop_detected, dt, max_s_norm, ctx_tot)) in enumerate(zip(chunk_tasks, b_res)):
                idx_all = b_start + offset_i
                tid, title, gt = task["id"], task["title"], str(int(task["answer"]))
                pred = extract_aime_answer(full_output)
                is_ok = (pred == gt)
                correct += int(is_ok)
                truncated_cnt += int(truncated)
                print(
                    f">>> [{idx_all+1}/{len(tasks)}] #{tid} ({title}): Pred={pred or '-'} vs GT={gt} [{'OK' if is_ok else 'MISS'}] | "
                    f"{n_tok} tok ({n_tok/max(dt,1e-3):.1f} tok/s) | Счёт: {correct}/{idx_all+1}",
                    flush=True,
                )
                details.append({
                    "id": tid, "category": task.get("category", "general"), "title": title,
                    "ground_truth": gt, "prediction": pred, "correct": is_ok,
                    "truncated": truncated, "loop_detected": loop_detected,
                    "tokens": n_tok, "context_tokens_total": ctx_tot,
                    "max_state_norm": round(max_s_norm, 2), "time_sec": round(dt, 2), "response": full_output,
                })
                with open(responses_md_path, "a", encoding="utf-8") as rf:
                    rf.write(f"## Задача #{tid}: {title}\n")
                    rf.write(f"- **Эталон:** `{gt}` | **Ответ:** `{pred}` | **Статус:** {'OK' if is_ok else 'MISS'} | **Токенов:** {n_tok}\n\n")
                    rf.write("```text\n" + full_output.strip() + "\n```\n\n---\n\n")
        tasks_iter = []
    else:
        tasks_iter = list(enumerate(tasks))

    for i, task in tasks_iter:
        tid = task["id"]
        title = task["title"]
        gt = str(int(task["answer"]))
        question = normalize_problem_text(task["problem"])
        prefix_sep = "\n\n" if (persistent_memory and i > 0) else ""
        prompt = f"{prefix_sep}System: {sys_p}\n\nUser: {question}\n\nAssistant: <think>\n"

        print(f"\n--- [{i+1}/{len(tasks)}] Задача #{tid}: {title} (Эталон: {gt}) [{mode_lbl}] ---", flush=True)
        full_output, n_tok, truncated, loop_detected, dt, states, global_pos, chunk_h_sum, chunk_h_cnt = generate_with_optional_carry(
            hybrid=hybrid,
            tokenizer=tokenizer,
            prompt=prompt,
            states=states,
            global_pos=global_pos,
            chunk_h_sum=chunk_h_sum,
            chunk_h_cnt=chunk_h_cnt,
            reset_memory=(not persistent_memory),
            max_tokens=max_tokens,
            disable_knowledge_bank=disable_knowledge_bank,
            disable_memory_bus=disable_memory_bus,
            use_mem_v3=use_mem_v3,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            penalty_decay=penalty_decay,
            stream_print=True,
            device=device,
            prepend_bos0=prepend_bos0,
        )

        max_s_norm = max(float(st["att"]["att"].float().norm().item()) for st in states) if states else 0.0
        pred = extract_aime_answer(full_output)
        is_ok = (pred == gt)
        if is_ok:
            correct += 1
        if truncated:
            truncated_cnt += 1

        tps = n_tok / max(dt, 0.001)
        print(
            f">>> ИТОГ #{tid} ({title}): Pred={pred or '-'} vs GT={gt} [{'OK' if is_ok else 'MISS'}] | "
            f"{n_tok} tok ({tps:.1f} tok/s, {dt:.1f}s) | Max‖S‖={max_s_norm:.1f} | ctx_tok={global_pos} | Счёт: {correct}/{i+1}",
            flush=True,
        )

        item_res = {
            "id": tid,
            "category": task.get("category", "general"),
            "title": title,
            "ground_truth": gt,
            "prediction": pred,
            "correct": is_ok,
            "truncated": truncated,
            "loop_detected": loop_detected,
            "tokens": n_tok,
            "context_tokens_total": global_pos,
            "max_state_norm": round(max_s_norm, 2),
            "time_sec": round(dt, 2),
            "response": full_output,
        }
        details.append(item_res)

        with open(responses_md_path, "a", encoding="utf-8") as rf:
            rf.write(f"## Задача #{tid}: {title}\n")
            rf.write(
                f"- **Эталон:** `{gt}` | **Ответ модели:** `{pred}` | **Статус:** {'OK' if is_ok else 'MISS'} | "
                f"**Токенов:** {n_tok} | **Ctx:** {global_pos} | **Max‖S‖:** {max_s_norm:.1f} | **Loop:** {loop_detected}\n\n"
            )
            rf.write("```text\n" + full_output.strip() + "\n```\n\n---\n\n")

    total_time = time.time() - t_start
    acc = correct / max(len(tasks), 1) * 100.0
    res = {
        "model_id": model_id,
        "persistent_memory": bool(persistent_memory),
        "correct": correct,
        "total": len(tasks),
        "accuracy_pct": round(acc, 2),
        "truncated_count": truncated_cnt,
        "total_time_sec": round(total_time, 1),
        "details": details,
    }
    with open(out_json_path, "w", encoding="utf-8") as jf:
        json.dump(res, jf, ensure_ascii=False, indent=2)

    print("-" * 80, flush=True)
    print(f" ФИНАЛ ({model_id}): {correct}/{len(tasks)} ({acc:.1f}%) за {total_time:.1f}s", flush=True)
    print("-" * 80, flush=True)
    return res


def safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name).strip("_")


def rebuild_simple_comparison(out_dir: str):
    entries = []
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith(".json") or fn == "tasks.json":
            continue
        with open(os.path.join(out_dir, fn), "r", encoding="utf-8") as f:
            entries.append(json.load(f))
    entries.sort(key=lambda x: (0 if "RWKV7-G1k-1.5B" == x.get("model_id") else 1, x.get("model_id", "")))
    if not entries:
        return

    n_tasks = entries[0].get("total", len(entries[0].get("details", [])))
    cats = []
    for d in entries[0].get("details", []):
        c = d.get("category", "general")
        if c not in cats:
            cats.append(c)

    if len(cats) > 1:
        hdr = "| Модель / Версия | Итого | " + " | ".join(cats) + " | Время |"
        sep = "|:---|:---:|" + ":---:|" * len(cats) + ":---:|"
        lines = [f"# Сравнительная таблица: Simple Test Extended ({n_tasks} задач)\n", hdr, sep]
        for r in entries:
            by_cat = {c: [0, 0] for c in cats}
            for det in r.get("details", []):
                c = det.get("category", "general")
                if c in by_cat:
                    by_cat[c][1] += 1
                    by_cat[c][0] += int(bool(det.get("correct")))
            c_cols = [f"{by_cat[c][0]}/{by_cat[c][1]}" for c in cats]
            lines.append(
                f"| **{r['model_id']}** | {r['correct']}/{r['total']} ({r['accuracy_pct']}%) | "
                + " | ".join(c_cols)
                + f" | {r['total_time_sec']}s |"
            )
        lines.append("\n## Детализация по задачам\n")
        lines.append("| # | Категория | Задача | Эталон | " + " | ".join(r["model_id"] for r in entries) + " |")
        lines.append("|:---:|:---|:---|:---:|" + ":---:|" * len(entries))
        for idx_t, base_d in enumerate(entries[0].get("details", [])):
            m_cols = []
            for r in entries:
                dets = r.get("details", [])
                if idx_t < len(dets):
                    d_i = dets[idx_t]
                    m_cols.append(f"{d_i.get('prediction') or '-'} ({'OK' if d_i.get('correct') else 'MISS'})")
                else:
                    m_cols.append("-")
            lines.append(
                f"| {base_d['id']} | `{base_d.get('category', '-')}` | {base_d['title']} | `{base_d['ground_truth']}` | "
                + " | ".join(m_cols) + " |"
            )
    else:
        hdr_tasks = " | ".join(f"#{d['id']} ({d['ground_truth']})" for d in entries[0].get("details", []))
        lines = [
            f"# Сравнительная таблица результатов: Simple Test ({n_tasks} задач)\n",
            f"| Модель / Версия | Точность | {hdr_tasks} | Время |",
            "|:---|:---:|" + ":---:|" * n_tasks + ":---:|",
        ]
        for r in entries:
            cols = [f"{det['prediction'] or '-'} ({'OK' if det['correct'] else 'MISS'})" for det in r["details"]]
            lines.append(
                f"| **{r['model_id']}** | {r['correct']}/{r['total']} ({r['accuracy_pct']}%) | "
                + " | ".join(cols)
                + f" | {r['total_time_sec']}s |"
            )

    comp_path = os.path.join(out_dir, "comparison.md")
    with open(comp_path, "w", encoding="utf-8") as cf:
        cf.write("\n".join(lines) + "\n")
    print(f"\n[Done] Сводная таблица обновлена: {comp_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--adapter_ckpt", type=str, default=r"checkpoints/phase2/phase2_adapter_step_00500.pt")
    parser.add_argument("--model_name", type=str, default="", help="Отображаемое имя модели в сравнении")
    parser.add_argument("--skip_baseline", action="store_true", help="Не перепрогонять чистый RWKV7-G1k-1.5B")
    parser.add_argument("--tasks_json", type=str, default=r"benchmarks/simple_test/tasks.json")
    parser.add_argument("--out_dir", type=str, default=r"benchmarks/simple_test")
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--enable_memory_bus", action="store_true", help="Активировать шину памяти MultiContourMemoryBus")
    parser.add_argument("--mem_v3", action="store_true", help="Включить полный 3-контурный Memory v3 (ROSA+Engram+M++Larimar+SANE)")
    parser.add_argument("--memory_ckpt", type=str, default="", help="Отдельный чекпоинт весов memory_bus")
    parser.add_argument("--disable_memory_bus", action="store_true", help="Принудительно отключить memory_bus при оценке")
    parser.add_argument("--run_rwkv_memory", action="store_true", help="Прогнать RWKV7+Memory без K2-Horizon")
    parser.add_argument("--rwkv_memory_name", type=str, default="RWKV7-G1k-1.5B+Memory", help="Имя для RWKV+Memory в сравнении")
    parser.add_argument("--skip_hybrid", action="store_true", help="Не прогонять гибридную версию с K2")
    parser.add_argument("--symbolic_only", action="store_true", help="Без K2-0.9B: Dual-LoRA + память")
    parser.add_argument("--persistent_memory", action="store_true", help="Не очищать память и S_l между задачами")
    parser.add_argument("--compare_reset_vs_persist", action="store_true", help="Прогнать оба режима: Reset (со стиранием) и Persist (без стирания)")
    parser.add_argument("--d_bus", type=int, default=768, help="Размерность шины памяти v4.6 (768)")
    parser.add_argument("--rank", type=int, default=12, help="Ранг реинжекции (12)")
    parser.add_argument("--disable_mac_readout", action="store_true")
    parser.add_argument("--disable_ds_msh", action="store_true")
    parser.add_argument("--disable_vcro", action="store_true")
    parser.add_argument("--disable_pointer_copy", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--batch_size", type=int, default=8, help="Размер батча в режиме RESET")
    parser.add_argument("--prepend_bos0", action="store_true", help="Добавлять токен 0 (<|endoftext|>) при старте с нулевого состояния")
    parser.add_argument("--ab_bos0", action="store_true", help="A/B-замер: без ведущего 0 vs с ведущим 0")
    args = parser.parse_args()

    model_id = args.model_name or os.path.basename(args.adapter_ckpt)
    safe_id = safe_filename(model_id)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.tasks_json, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Init] Загрузка токенизатора и RWKV-7 (1.5B) на {device}...", flush=True)
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)
    # Отключаем CUDA Graph, т.к. forward_chunk_knowledge пересоздаёт tensors внутри states каждые 128 токенов
    rwkv_model.use_cuda_graph = True

    if args.symbolic_only:
        args.enable_memory_bus = True
        args.run_rwkv_memory = True
        args.skip_hybrid = True
        if args.rwkv_memory_name == "RWKV7-G1k-1.5B+Memory" and args.model_name:
            args.rwkv_memory_name = args.model_name

    if args.skip_hybrid and (not args.ab_bos0) and (not args.compare_reset_vs_persist):
        args.run_rwkv_memory = True
        if args.rwkv_memory_name == "RWKV7-G1k-1.5B+Memory" and args.model_name:
            args.rwkv_memory_name = args.model_name

    k2_model = None
    if not args.skip_hybrid:
        print(f"[Init] Загрузка K2-Horizon (0.9B) на {device}...", flush=True)
        k2_cfg = K2HorizonConfig()
        k2_model = K2HorizonForCausalLM(k2_cfg)
        sf_file = os.path.join(args.k2_path, "model-00000-of-00001.safetensors")
        if os.path.exists(sf_file):
            weights = load_file(sf_file, device="cpu")
            k2_model.load_state_dict(weights, strict=False)
            del weights
        k2_model = k2_model.to(device=device, dtype=torch.bfloat16)

    if args.skip_hybrid:
        bank = K2HorizonKnowledgeBank.__new__(K2HorizonKnowledgeBank)
        nn.Module.__init__(bank)
        bank.selected_layers = (9, 14, 20, 27)
        bank.hf_model = None
        bank.native_decoder = None
        bank.device = "cpu"
    else:
        bank = K2HorizonKnowledgeBank(device=device)
        bank.hf_model = k2_model

    use_mem_arch = args.enable_memory_bus or args.mem_v3 or bool(args.memory_ckpt)
    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model,
        knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=args.d_bus, k_tokens=8, n_probes=8, rank=args.rank,
        enable_memory_bus=use_mem_arch,
        enable_ukb_v2=True,
        ukb_m_slots=8, ukb_k_soft=16, ukb_k_resp=8, ukb_sane_a=3.0,
        enable_virtual_wkv=False,
        enable_mac_readout=(not args.disable_mac_readout),
        enable_ds_msh=(not args.disable_ds_msh),
        enable_vcro=(not args.disable_vcro),
        enable_pointer_copy=(not args.disable_pointer_copy),
    ).to(device=device, dtype=torch.bfloat16)

    print(f"[Init] Загрузка адаптеров ({model_id}): {args.adapter_ckpt}", flush=True)
    ckpt = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=True)
    if "rwkv_lora" in ckpt:
        n_m = merge_dual_lora_from_ckpt(hybrid.rwkv, ckpt["rwkv_lora"])
        print(f"  ✓ Dual-LoRA (0..5 r=16, 6..23 r=32) вплавлен в {n_m} линейных слоёв RWKV-7", flush=True)
    elif "lora" in ckpt:
        n_m = merge_dual_lora_from_ckpt(hybrid.rwkv, ckpt["lora"])
        print(f"  ✓ LoRA вплавлен в {n_m} линейных слоёв RWKV-7", flush=True)

    for k_name in ("memory_probes", "query_proj", "ukb", "memory_bus", "perceiver", "cross_attn", "state_reinjection"):
        if k_name in ckpt and getattr(hybrid, k_name, None) is not None:
            miss, unexp = getattr(hybrid, k_name).load_state_dict(ckpt[k_name], strict=False)
            print(f"  ✓ {k_name}: loaded (missing={len(miss)}, unexpected={len(unexp)})", flush=True)
    if "rwkv_mac_readouts" in ckpt and len(hybrid.rwkv.mac_readouts) > 0:
        miss, unexp = hybrid.rwkv.mac_readouts.load_state_dict(ckpt["rwkv_mac_readouts"], strict=False)
        print(f"  ✓ rwkv_mac_readouts: loaded (missing={len(miss)}, unexpected={len(unexp)})", flush=True)
    if "rwkv_ds_msh" in ckpt and getattr(hybrid.rwkv, "ds_msh", None) is not None:
        miss, unexp = hybrid.rwkv.ds_msh.load_state_dict(ckpt["rwkv_ds_msh"], strict=False)
        print(f"  ✓ rwkv_ds_msh: loaded (missing={len(miss)}, unexpected={len(unexp)})", flush=True)
    if "rwkv_pointer_head" in ckpt and getattr(hybrid.rwkv, "pointer_head", None) is not None:
        miss, unexp = hybrid.rwkv.pointer_head.load_state_dict(ckpt["rwkv_pointer_head"], strict=False)
        print(f"  ✓ rwkv_pointer_head: loaded (missing={len(miss)}, unexpected={len(unexp)})", flush=True)

    if use_mem_arch and args.memory_ckpt and os.path.exists(args.memory_ckpt):
        mem_ckpt = torch.load(args.memory_ckpt, map_location="cpu", weights_only=True)
        if "memory_bus" in mem_ckpt and hybrid.memory_bus is not None:
            hybrid.memory_bus.load_state_dict(mem_ckpt["memory_bus"], strict=False)
            print(f"  ✓ Веса memory_bus загружены из {args.memory_ckpt} (шаг: {mem_ckpt.get('step')})", flush=True)

    if hybrid.memory_bus is not None:
        hybrid.memory_bus.enable_semantic = bool(args.mem_v3)
        hybrid.memory_bus.enable_larimar = bool(args.mem_v3)
        hybrid.memory_bus.symbolic.enable_rosa = True
        hybrid.memory_bus.symbolic.enable_engram = True
        hybrid.memory_bus.symbolic.rosa.enable_undo_log = False
        hybrid.memory_bus.symbolic.engram.enable_undo_log = False
        if getattr(hybrid.memory_bus.symbolic.rosa, "_frozen_emb_ref", False):
            hybrid.memory_bus.symbolic.rosa.rosa_embed.to("cpu")
    if hybrid.ukb is not None:
        hybrid.ukb.force_bypass_gates = bool(args.mem_v3 and args.skip_hybrid)
        hybrid.ukb.force_disable_memory_bus = (not args.mem_v3)
    prepare_fp32_scalars(hybrid)

    if not args.skip_baseline:
        run_simple_eval(
            model_id="RWKV7-G1k-1.5B",
            out_json_path=os.path.join(args.out_dir, "RWKV7-G1k-1.5B.json"),
            responses_md_path=os.path.join(args.out_dir, "responses_RWKV7-G1k-1.5B.md"),
            hybrid=hybrid,
            tokenizer=rwkv_tok,
            tasks=tasks,
            disable_knowledge_bank=True,
            max_tokens=args.max_tokens,
            device=device,
            disable_memory_bus=True,
            use_mem_v3=False,
            persistent_memory=False,
        )

    if args.ab_bos0:
        base_lbl = args.model_name or args.rwkv_memory_name
        for use_b0, suffix in ((False, "NoBOS0"), (True, "BOS0")):
            lbl = f"{base_lbl} [{suffix}]"
            s_lbl = safe_filename(lbl)
            run_simple_eval(
                model_id=lbl,
                out_json_path=os.path.join(args.out_dir, f"{s_lbl}.json"),
                responses_md_path=os.path.join(args.out_dir, f"responses_{s_lbl}.md"),
                hybrid=hybrid,
                tokenizer=rwkv_tok,
                tasks=tasks,
                disable_knowledge_bank=args.skip_hybrid,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                device=device,
                disable_memory_bus=args.disable_memory_bus,
                use_mem_v3=args.mem_v3,
                persistent_memory=args.persistent_memory,
                prepend_bos0=use_b0,
                batch_size=args.batch_size,
            )
        rebuild_simple_comparison(args.out_dir)
        return

    if args.compare_reset_vs_persist:
        base_lbl = args.model_name or args.rwkv_memory_name
        for is_pers, suffix in ((False, "Reset"), (True, "Persist")):
            lbl = f"{base_lbl} [{suffix}]"
            s_lbl = safe_filename(lbl)
            run_simple_eval(
                model_id=lbl,
                out_json_path=os.path.join(args.out_dir, f"{s_lbl}.json"),
                responses_md_path=os.path.join(args.out_dir, f"responses_{s_lbl}.md"),
                hybrid=hybrid,
                tokenizer=rwkv_tok,
                tasks=tasks,
                disable_knowledge_bank=args.skip_hybrid,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                device=device,
                disable_memory_bus=False,
                use_mem_v3=args.mem_v3,
                persistent_memory=is_pers,
                prepend_bos0=args.prepend_bos0,
                batch_size=args.batch_size,
            )
        rebuild_simple_comparison(args.out_dir)
        return

    if args.run_rwkv_memory:
        rwkv_mem_id = args.rwkv_memory_name
        rwkv_mem_safe = safe_filename(rwkv_mem_id)
        run_simple_eval(
            model_id=rwkv_mem_id,
            out_json_path=os.path.join(args.out_dir, f"{rwkv_mem_safe}.json"),
            responses_md_path=os.path.join(args.out_dir, f"responses_{rwkv_mem_safe}.md"),
            hybrid=hybrid,
            tokenizer=rwkv_tok,
            tasks=tasks,
            disable_knowledge_bank=True,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            device=device,
            disable_memory_bus=False,
            use_mem_v3=args.mem_v3,
            persistent_memory=args.persistent_memory,
            batch_size=args.batch_size,
        )

    if not args.skip_hybrid:
        run_simple_eval(
            model_id=model_id,
            out_json_path=os.path.join(args.out_dir, f"{safe_id}.json"),
            responses_md_path=os.path.join(args.out_dir, f"responses_{safe_id}.md"),
            hybrid=hybrid,
            tokenizer=rwkv_tok,
            tasks=tasks,
            disable_knowledge_bank=False,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            device=device,
            disable_memory_bus=args.disable_memory_bus or (not use_mem_arch),
            use_mem_v3=args.mem_v3,
            persistent_memory=args.persistent_memory,
            batch_size=args.batch_size,
        )

    rebuild_simple_comparison(args.out_dir)


if __name__ == "__main__":
    main()
