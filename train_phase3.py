# train_phase3.py
# =============================================================================
# ФАЗА 3 v2.1: CO-ADAPTATION (GRPO + UKB v2.1 + DUAL-LORA + ROSA/ENGRAM)
#   - Прямой Split-Group контраст (K2 ON vs K2 OFF внутри одной группы, без shuffle)
#   - Компенсированная калибровка гейтов (Reward-Conditional BCE + Deadband [0.25, 0.72])
#   - Честный KL-якорь по замороженной стартовой копии Dual-LoRA (~50 МБ)
#   - Точное совпадение 128-токенных границ UKB между rollout и backward
# =============================================================================
import os
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

import glob
import math
import shutil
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from safetensors.torch import load_file
from transformers import AutoTokenizer
from tqdm import tqdm

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors, load_rwkv7_t1_fused_cuda
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM
from src.phase3_dataset import Phase3GRPODataset
from src.phase3_verifier import K2JudgeVerifier
from src.phase3_logger import Phase3MetricsTracker
from src.memory.memory_hygiene import MemoryHygiene
from src.memory.write_trainer import WriteSalienceFilter
from src.memory.phase3_write_trainer import (
    PersistentEpisodicLedger,
    inject_task_header_into_prompt,
    split_prompt_body_and_tail,
    commit_winner_turn_tail_to_memory,
    compute_online_write_back_step,
)
from src.tool_sandbox import find_new_tool_call, execute_tool_call, tokenize_tir_with_response_mask

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False


# =============================================================================
# 1. DUAL-LORA (100% СОВМЕСТИМОСТЬ С ЧЕКПОИНТАМИ ФАЗЫ 2 v2.1)
# =============================================================================

class LoRALinearWrapper(nn.Module):
    """Лёгкая обёртка LoRA поверх замороженного nn.Linear (совместима с Phase2LightningModule)."""

    def __init__(self, base: nn.Linear, r: int, alpha: Optional[float] = None, group_name: str = "main"):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha if alpha is not None else r)
        self.scaling = self.alpha / float(self.r)
        self.group_name = group_name

        for p in self.base.parameters():
            p.requires_grad = False

        in_f = base.in_features
        out_f = base.out_features
        dt = base.weight.dtype
        dev = base.weight.device

        self.lora_A = nn.Parameter(torch.empty((self.r, in_f), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self._base_cpu_orig = base.weight.detach().to("cpu").clone()
        self._merged_for_rollout = False

    @torch.no_grad()
    def merge_for_rollout(self) -> None:
        if self._merged_for_rollout:
            return
        w_base = self._base_cpu_orig.to(device=self.base.weight.device, dtype=torch.float32)
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        self.base.weight.data.copy_((w_base + delta).to(dtype=self.base.weight.dtype))
        self._merged_for_rollout = True

    @torch.no_grad()
    def unmerge_after_rollout(self) -> None:
        if not self._merged_for_rollout:
            return
        self.base.weight.data.copy_(self._base_cpu_orig.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        self._merged_for_rollout = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self._merged_for_rollout:
            return out
        x_dt = x.to(dtype=self.lora_A.dtype)
        delta = F.linear(F.linear(x_dt, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(dtype=out.dtype)


def inject_dual_lora_into_rwkv(
    rwkv_model: nn.Module,
    lora_main_r: int = 32,
    lora_mem_r: int = 16,
    early_layers: int = 6,
) -> Dict[str, int]:
    target_names = {"receptance", "key", "value", "output"}
    stats = {"mem_layers": 0, "main_layers": 0, "mem_params": 0, "main_params": 0}
    blocks = getattr(rwkv_model, "blocks", None)
    if blocks is None:
        return stats

    for l_idx, block in enumerate(blocks):
        is_early = l_idx < early_layers
        r_use = lora_mem_r if is_early else lora_main_r
        g_name = "mem" if is_early else "main"
        if r_use <= 0:
            continue
        for sub_name in ("att", "ffn"):
            sub = getattr(block, sub_name, None)
            if sub is None:
                continue
            for attr_name, child in list(sub.named_children()):
                if attr_name in target_names and isinstance(child, nn.Linear):
                    wrapped = LoRALinearWrapper(child, r=r_use, alpha=float(r_use), group_name=g_name)
                    setattr(sub, attr_name, wrapped)
                    n_p = wrapped.lora_A.numel() + wrapped.lora_B.numel()
                    stats[f"{g_name}_layers"] += 1
                    stats[f"{g_name}_params"] += n_p
    return stats


def detect_dual_lora_ranks(lora_sd: Dict[str, torch.Tensor], default_mem_r: int = 16, default_main_r: int = 32) -> Tuple[int, int]:
    mem_r, main_r = default_mem_r, default_main_r
    for k, v in lora_sd.items():
        if k.endswith(".lora_A") and v.ndim == 2:
            parts = k.split(".")
            if len(parts) >= 2 and parts[0] == "blocks" and parts[1].isdigit():
                lid = int(parts[1])
                if lid < 6:
                    mem_r = int(v.shape[0])
                else:
                    main_r = int(v.shape[0])
    return mem_r, main_r


def get_dual_lora_state_dict(rwkv_model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in rwkv_model.named_parameters() if "lora_" in name}


def load_dual_lora_state_dict(rwkv_model: nn.Module, sd: Dict[str, torch.Tensor]) -> int:
    own = dict(rwkv_model.named_parameters())
    loaded = 0
    for name, tensor in sd.items():
        if name in own and own[name].shape == tensor.shape:
            own[name].data.copy_(tensor.to(device=own[name].device, dtype=own[name].dtype))
            loaded += 1
    return loaded


def migrate_ukb_v2_checkpoint_weights(hybrid: HybridRWKV7KnowledgeBank, ukb_sd: Optional[Dict[str, torch.Tensor]] = None) -> None:
    ukb = getattr(hybrid, "ukb", None)
    if ukb is None:
        return
    with torch.no_grad():
        # 1. Если module_id_embed пришёл из старого чекпоинта с RMS ~ 1.0 -> масштабируем в 0.02 (Дефект 10)
        mod_w = ukb.module_id_embed.weight
        rms_mod = float(mod_w.detach().float().pow(2).mean().sqrt().item())
        if rms_mod > 0.10:
            mod_w.mul_(0.02 / max(rms_mod, 1e-6))
            print(f"  [Migrate UKB] module_id_embed RMS {rms_mod:.3f} -> 0.020")
        # 2. Если в чекпоинте не было раздельного mem_gate -> копируем веса из обученного bus_gate (Дефект 11)
        has_mem_gate = bool(ukb_sd and any(k.startswith("query_hub.mem_gate.") for k in ukb_sd.keys()))
        if (not has_mem_gate) and hasattr(ukb.query_hub, "mem_gate") and hasattr(ukb.query_hub, "bus_gate"):
            ukb.query_hub.mem_gate.load_state_dict(ukb.query_hub.bus_gate.state_dict())
            print("  [Migrate UKB] query_hub.mem_gate инициализирован из query_hub.bus_gate")


def ensure_phase3_fp32_scalars(hybrid: HybridRWKV7KnowledgeBank) -> None:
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

    ukb = getattr(hybrid, "ukb", None)
    if ukb is not None:
        ukb.query_hub.mhc_req_logits.data = ukb.query_hub.mhc_req_logits.data.float()
        ukb.mhc_resp_logits.data = ukb.mhc_resp_logits.data.float()
        for _attr in ("v_scale_raw", "w_preserve_raw", "v_write_logit", "a_erase_logit", "sane_tau_proj"):
            _p = getattr(ukb.reinjection, _attr, None)
            if _p is not None and hasattr(_p, "data"):
                _p.data = _p.data.float()
        if hasattr(ukb.reinjection, "sane_tau_proj"):
            ukb.reinjection.sane_tau_proj.data = ukb.reinjection.sane_tau_proj.data.float()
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
    if mb is not None:
        if hasattr(mb, "coverage") and hasattr(mb.coverage, "penalty_scale"):
            mb.coverage.penalty_scale.data = mb.coverage.penalty_scale.data.float()
        if hasattr(mb, "semantic"):
            if hasattr(mb.semantic.fifo, "layer_mix_logits"):
                mb.semantic.fifo.layer_mix_logits.data = mb.semantic.fifo.layer_mix_logits.data.float()
            if hasattr(mb.semantic.fifo, "group_layer_mix_logits"):
                for _gp in mb.semantic.fifo.group_layer_mix_logits:
                    _gp.data = _gp.data.float()
            if hasattr(mb.semantic.archive, "logit_scale"):
                mb.semantic.archive.logit_scale.data = mb.semantic.archive.logit_scale.data.float()
    if ukb is not None and "k2_horizon" in ukb.plugins:
            k2p = ukb.plugins["k2_horizon"]
            for attr in ("enc_scale", "h_pre_logits", "h_post_logits", "readout_mix"):
                if hasattr(k2p, attr):
                    getattr(k2p, attr).data = getattr(k2p, attr).data.float()


# =============================================================================
# 2. СЭМПЛИРОВАНИЕ И SPLIT-GROUP ROLLOUT (K2 ON vs OFF НА ОДНОМ ПРОМПТЕ)
# =============================================================================

def sample_top_p_batch(logits: torch.Tensor, temperature: float = 0.8, top_p: float = 0.95) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.ndim == 2
        and (logits.size(-1) % 8 == 0)
        and (temperature <= 1e-4 or top_p < 1.0)
        and load_rwkv7_t1_fused_cuda(verbose=False)
    ):
        lg_c = logits.contiguous()
        logz, entropy = torch.ops.rwkv7_t1_fused.logits_logz_entropy_bf16(lg_c)
        if temperature <= 1e-4:
            next_tok = torch.argmax(lg_c, dim=-1)
            sel_z = torch.nan_to_num(lg_c.gather(1, next_tok.unsqueeze(-1)).squeeze(-1).float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            return next_tok, sel_z - logz, entropy
        k_cap = min(256, lg_c.size(-1))
        top_bf, top_idx = torch.topk(lg_c, k=k_cap, dim=-1, sorted=True)
        top_f = torch.nan_to_num(top_bf.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
        probs = torch.softmax((top_f / temperature).clamp(-1e4, 1e4), dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
        remove_mask[:, 0] = False
        probs = torch.nan_to_num(probs.masked_fill(remove_mask, 0.0), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        p_sum = probs.sum(dim=-1, keepdim=True)
        bad_row = p_sum <= 1e-12
        probs_fb = torch.zeros_like(probs)
        probs_fb[:, 0] = 1.0
        probs = torch.where(bad_row, probs_fb, probs)
        p_sum = torch.where(bad_row, torch.ones_like(p_sum), p_sum)
        probs = probs / p_sum.clamp_min(1e-8)
        pick = torch.multinomial(probs, num_samples=1)
        next_tok = top_idx.gather(1, pick).squeeze(-1)
        sel_z = top_f.gather(1, pick).squeeze(-1)
        return next_tok, sel_z - logz, entropy

    logits_f = torch.nan_to_num(logits.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
    full_logprobs = F.log_softmax(logits_f, dim=-1)
    full_probs = torch.exp(full_logprobs)
    entropy = -(full_probs * full_logprobs).sum(dim=-1)

    if temperature <= 1e-4:
        next_tok = torch.argmax(full_logprobs, dim=-1)
        sel_lp = full_logprobs.gather(1, next_tok.unsqueeze(-1)).squeeze(-1)
        return next_tok, sel_lp, entropy

    scaled = (logits_f / temperature).clamp(-1e4, 1e4)
    if top_p < 1.0:
        k_cap = min(256, scaled.size(-1))
        top_logits, top_idx = torch.topk(scaled, k=k_cap, dim=-1, sorted=True)
        probs = torch.softmax(top_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
        remove_mask[:, 0] = False
        probs = probs.masked_fill(remove_mask, 0.0)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        p_sum = probs.sum(dim=-1, keepdim=True)
        bad_row = p_sum <= 1e-12
        if bad_row.any():
            probs = torch.where(bad_row, torch.zeros_like(probs), probs)
            probs[bad_row.squeeze(-1), 0] = 1.0
            p_sum = probs.sum(dim=-1, keepdim=True)
        probs = probs / p_sum.clamp_min(1e-8)
        pick = torch.multinomial(probs, num_samples=1)
        next_tok = top_idx.gather(1, pick).squeeze(-1)
    else:
        probs_samp = torch.softmax(scaled, dim=-1)
        probs_samp = torch.nan_to_num(probs_samp, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        p_sum = probs_samp.sum(dim=-1, keepdim=True)
        bad_row = p_sum <= 1e-12
        if bad_row.any():
            probs_samp = torch.where(bad_row, torch.zeros_like(probs_samp), probs_samp)
            probs_samp[bad_row.squeeze(-1), 0] = 1.0
            p_sum = probs_samp.sum(dim=-1, keepdim=True)
        probs_samp = probs_samp / p_sum.clamp_min(1e-8)
        next_tok = torch.multinomial(probs_samp, num_samples=1).squeeze(-1)
    sel_lp = full_logprobs.gather(1, next_tok.unsqueeze(-1)).squeeze(-1)
    return next_tok, sel_lp, entropy


@torch.no_grad()
def _apply_ukb_to_masked_batch(
    hybrid: HybridRWKV7KnowledgeBank,
    states: List[Dict[str, Any]],
    hiddens: List[torch.Tensor],
    chunk_means: Optional[List[torch.Tensor]],
    active_orig: List[int],
    k2_enabled_mask: List[bool],
    last_entropy: float = 0.0,
    use_chunk_memory: bool = False,
    chunk_tok_cpu: Optional[torch.Tensor] = None,
    query_tok_cpu: Optional[torch.Tensor] = None,
    write_only: bool = False,
    skip_vcro_append: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, float]]]:
    on_local = [lb for lb, orig_b in enumerate(active_orig) if k2_enabled_mask[orig_b]]
    if not on_local:
        if not use_chunk_memory:
            return states, None
        hybrid.rwkv._last_chunk_means = chunk_means
        upd_states, _ = hybrid.forward_chunk_knowledge(
            current_states=states,
            layer_hiddens=hiddens,
            disable_knowledge_bank=True,
            shuffle_bank=False,
            last_entropy=last_entropy,
            disable_memory_bus=False,
            query_tok_cpu=query_tok_cpu,
            chunk_tok_cpu=chunk_tok_cpu,
            skip_vcro_append=skip_vcro_append,
            write_only=write_only,
        )
        diag = dict(getattr(hybrid.ukb, "last_diag", {})) if getattr(hybrid, "ukb", None) is not None else None
        return upd_states, diag

    if len(on_local) == len(active_orig):
        hybrid.rwkv._last_chunk_means = chunk_means
        upd_states, _ = hybrid.forward_chunk_knowledge(
            current_states=states,
            layer_hiddens=hiddens,
            disable_knowledge_bank=False,
            shuffle_bank=False,
            last_entropy=last_entropy,
            disable_memory_bus=(not use_chunk_memory),
        )
        diag = dict(getattr(hybrid.ukb, "last_diag", {})) if getattr(hybrid, "ukb", None) is not None else None
        return upd_states, diag

    dev = states[0]["att"]["att"].device
    on_idx = torch.tensor(on_local, dtype=torch.long, device=dev)
    sub_states = [
        {
            "att": {"shift": st["att"]["shift"][on_idx].clone(), "att": st["att"]["att"][on_idx].clone()},
            "ffn": {"shift": st["ffn"]["shift"][on_idx].clone()},
        }
        for st in states
    ]
    sub_hiddens = [h[on_idx] for h in hiddens]
    sub_means = [m[on_idx] for m in chunk_means] if chunk_means is not None else None

    hybrid.rwkv._last_chunk_means = sub_means
    try:
        upd_sub, _ = hybrid.forward_chunk_knowledge(
            current_states=sub_states,
            layer_hiddens=sub_hiddens,
            disable_knowledge_bank=False,
            shuffle_bank=False,
            last_entropy=last_entropy,
            disable_memory_bus=True,
        )
    finally:
        hybrid.rwkv._last_chunk_means = None
    for l in range(len(states)):
        states[l]["att"]["att"][on_idx] = upd_sub[l]["att"]["att"].to(dtype=states[l]["att"]["att"].dtype)

    diag = dict(getattr(hybrid.ukb, "last_diag", {})) if getattr(hybrid, "ukb", None) is not None else None
    return states, diag


def set_rwkv_lora_rollout_merged(rwkv_model: nn.Module, merged: bool) -> None:
    for mod in rwkv_model.modules():
        if isinstance(mod, LoRALinearWrapper):
            if merged:
                mod.merge_for_rollout()
            else:
                mod.unmerge_after_rollout()


@torch.no_grad()
def generate_grpo_group(
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer,
    prompt_text: str,
    group_size: int = 4,
    max_prompt_len: int = 512,
    max_new_tokens: int = 1024,
    temperature: float = 0.8,
    top_p: float = 0.95,
    chunk_size: int = 128,
    k2_enabled_mask: Optional[List[bool]] = None,
    use_symbolic_memory: bool = True,
    use_chunk_memory: bool = False,
    carry_mask: Optional[List[bool]] = None,
    carry_state_snap: Optional[List[Dict[str, Any]]] = None,
    carry_mem_snap: Optional[Dict[str, Any]] = None,
    eval_mode: str = "exact_or_judge",
    device: str = "cuda",
    enable_tools: bool = False,
    max_tool_calls: int = 3,
    return_tool_info: bool = False,
):
    was_training = hybrid.training
    hybrid.eval()
    set_rwkv_lora_rollout_merged(hybrid.rwkv, True)
    try:
        return _generate_grpo_group_inner(
            hybrid=hybrid, tokenizer=tokenizer, prompt_text=prompt_text,
            group_size=group_size, max_prompt_len=max_prompt_len, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p, chunk_size=chunk_size,
            k2_enabled_mask=k2_enabled_mask, use_symbolic_memory=use_symbolic_memory,
            use_chunk_memory=use_chunk_memory, carry_mask=carry_mask,
            carry_state_snap=carry_state_snap, carry_mem_snap=carry_mem_snap,
            eval_mode=eval_mode, device=device,
            enable_tools=enable_tools, max_tool_calls=max_tool_calls, return_tool_info=return_tool_info,
        )
    finally:
        set_rwkv_lora_rollout_merged(hybrid.rwkv, False)
        if was_training:
            hybrid.train()


@torch.no_grad()
def _generate_grpo_group_inner(
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer,
    prompt_text: str,
    group_size: int = 4,
    max_prompt_len: int = 512,
    max_new_tokens: int = 1024,
    temperature: float = 0.8,
    top_p: float = 0.95,
    chunk_size: int = 128,
    k2_enabled_mask: Optional[List[bool]] = None,
    use_symbolic_memory: bool = True,
    use_chunk_memory: bool = False,
    carry_mask: Optional[List[bool]] = None,
    carry_state_snap: Optional[List[Dict[str, Any]]] = None,
    carry_mem_snap: Optional[Dict[str, Any]] = None,
    eval_mode: str = "exact_or_judge",
    device: str = "cuda",
    enable_tools: bool = False,
    max_tool_calls: int = 3,
    return_tool_info: bool = False,
):

    enc = tokenizer.encode(prompt_text, add_special_tokens=False)
    if len(enc) > max_prompt_len:
        enc = enc[-max_prompt_len:]
    v_lim = int(getattr(hybrid.rwkv, "vocab_size", 65536)) - 1
    bad_enc = [(i, int(t)) for i, t in enumerate(enc) if int(t) < 0 or int(t) > v_lim]
    if bad_enc:
        print(f"  [Warn TokGuard] Вне диапазона vocab в prompt_ids: {bad_enc[:12]} (len={len(enc)})", flush=True)
        enc = [max(0, min(v_lim, int(t))) for t in enc]
    prompt_ids = torch.tensor(enc, dtype=torch.long, device=device)
    G = group_size
    if k2_enabled_mask is None:
        k2_enabled_mask = [True] * G

    body_ids, tail_ids = split_prompt_body_and_tail(prompt_ids, tokenizer)
    body_batch = body_ids.unsqueeze(0).expand(G, -1).contiguous()
    tail_batch = tail_ids.unsqueeze(0).expand(G, -1).contiguous()
    use_mem = (hybrid.memory_bus is not None) and (use_symbolic_memory or use_chunk_memory)
    has_carry = bool(carry_mask and any(carry_mask))
    if use_mem:
        if has_carry and carry_mem_snap is not None:
            hybrid.memory_bus.import_broadcast_state(carry_mem_snap, G)
            hybrid.memory_bus.reset_slots([not c for c in carry_mask])
        else:
            hybrid.memory_bus.reset_session()
    hybrid.rwkv.clear_mac_context()
    sym_hook = hybrid.memory_bus.apply_symbolic_step if (hybrid.memory_bus is not None and use_symbolic_memory) else None

    states = hybrid.rwkv.get_initial_states(G, device, dtype=torch.bfloat16)
    for l_i, st in enumerate(states):
        st["att"]["att"] = st["att"]["att"].float()
        if has_carry and carry_state_snap is not None:
            for b_i, is_c in enumerate(carry_mask):
                if is_c:
                    st["att"]["shift"][b_i].copy_(carry_state_snap[l_i]["att"]["shift"][0])
                    st["att"]["att"][b_i].copy_(carry_state_snap[l_i]["att"]["att"][0])
                    st["ffn"]["shift"][b_i].copy_(carry_state_snap[l_i]["ffn"]["shift"][0])

    L_b = int(body_batch.shape[1])
    L_t = int(tail_batch.shape[1])
    L_p = L_b + L_t
    ukb_diags: List[Dict[str, float]] = []
    active_orig = list(range(G))

    need_ukb = any(k2_enabled_mask) or use_chunk_memory
    hybrid.rwkv._collect_chunk_means = need_ukb
    # 1. Прогон body_ids: ранние чанки write_only=True, последний чанк body делает чтение M+ + VCRO -> MAC + Pointer!
    for start in range(0, L_b, chunk_size):
        p_chunk = body_batch[:, start : start + chunk_size]
        is_last_b = (start + chunk_size >= L_b)
        p_cpu = p_chunk.detach().to("cpu", dtype=torch.int64)
        hybrid.rwkv._last_chunk_means = None
        hybrid.rwkv._last_token_hiddens = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, states, _, _, hiddens = hybrid.rwkv(
                idx=p_chunk, states=states, return_layer_hiddens=need_ukb,
                symbolic_contour=sym_hook, compute_logits=False, tok_cpu=p_cpu
            )
        if need_ukb:
            c_means = getattr(hybrid.rwkv, "_last_chunk_means", None)
            hybrid.rwkv._last_chunk_means = None
            states, diag = _apply_ukb_to_masked_batch(
                hybrid, states, hiddens, c_means, active_orig, k2_enabled_mask,
                last_entropy=0.0, use_chunk_memory=use_chunk_memory,
                chunk_tok_cpu=p_cpu,
                query_tok_cpu=(p_cpu if is_last_b else None),
                write_only=(not is_last_b),
                skip_vcro_append=is_last_b,
            )
            if diag:
                ukb_diags.append(diag)

    # 2. Прогон tail_ids ('\n\nAssistant: <think>\n') поверх активных MAC + PointerCopyHead
    t_cpu = tail_batch.detach().to("cpu", dtype=torch.int64)
    hybrid.rwkv._last_chunk_means = None
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, states, _, _, tail_hiddens = hybrid.rwkv(
            idx=tail_batch, states=states, return_layer_hiddens=need_ukb,
            symbolic_contour=sym_hook, compute_logits=True, last_token_only=True, tok_cpu=t_cpu
        )
    t_means = getattr(hybrid.rwkv, "_last_chunk_means", None)
    hybrid.rwkv._last_chunk_means = None
    chunk_h_sum: Optional[List[torch.Tensor]] = (
        [m.float() * float(L_t) for m in (t_means if t_means is not None else tail_hiddens)]
        if need_ukb else None
    )
    chunk_h_cnt = L_t
    chunk_tok_buf: List[torch.Tensor] = [t_cpu]

    eos_id = tokenizer.eos_token_id
    gen_tokens_per_b: List[List[int]] = [[] for _ in range(G)]
    gen_lps_per_b: List[List[float]] = [[] for _ in range(G)]
    gen_ent_per_b: List[List[float]] = [[] for _ in range(G)]
    gen_tool_mask_per_b: List[List[float]] = [[] for _ in range(G)]
    pending_inject_per_b: List[List[int]] = [[] for _ in range(G)]
    tool_stats_per_b: List[Dict[str, int]] = [{"calls": 0, "errors": 0, "protocol_errors": 0, "injected_responses": 0} for _ in range(G)]
    last_tool_char_pos: List[int] = [0] * G
    finished = [False] * G

    cur_logits = logits[:, -1, :]
    global_pos = L_p
    prev_h_ok = torch.ones((G,), dtype=torch.float32, device=device)
    think_close_tok_pos = [-1] * G
    last_hiddens_ref = None

    for step in range(max_new_tokens):
        next_tok, sel_lp, ent_t = sample_top_p_batch(cur_logits, temperature=temperature, top_p=top_p)
        # 1 объединённый GPU->CPU трансфер вместо 4 раздельных синхронизаций
        step_meta = torch.stack([next_tok.to(torch.float32), sel_lp, ent_t, prev_h_ok], dim=0).cpu().tolist()
        tok_list = [int(x) for x in step_meta[0]]
        lp_list = step_meta[1]
        ent_list = step_meta[2]
        h_ok_list = step_meta[3]

        for local_b, b in enumerate(active_orig):
            if finished[b]:
                tok_list[local_b] = 0
                continue
            if h_ok_list[local_b] < 0.5:
                first_l = (
                    next((l_i for l_i, h_l in enumerate(last_hiddens_ref) if not bool(torch.isfinite(h_l[local_b]).all().item())), -1)
                    if last_hiddens_ref else -1
                )
                tail_txt = repr(tokenizer.decode(gen_tokens_per_b[b][-6:], skip_special_tokens=False))
                print(
                    f"  [Warn RolloutNaN] step={step-1} slot={b} (persist={bool(carry_mask and carry_mask[b])}): "
                    f"first_nan_layer={first_l} | tail={tail_txt}",
                    flush=True,
                )
                finished[b] = True
                tok_list[local_b] = 0
                continue
            if pending_inject_per_b[b]:
                inj_id = int(pending_inject_per_b[b].pop(0))
                tok_list[local_b] = inj_id
                gen_tokens_per_b[b].append(inj_id)
                gen_lps_per_b[b].append(0.0)
                gen_ent_per_b[b].append(0.0)
                gen_tool_mask_per_b[b].append(0.0)
                continue
            t_id = int(tok_list[local_b])
            if t_id == 0 or (eos_id is not None and t_id == eos_id):
                finished[b] = True
                continue
            gen_tokens_per_b[b].append(t_id)
            gen_lps_per_b[b].append(float(lp_list[local_b]))
            gen_ent_per_b[b].append(float(ent_list[local_b]))
            gen_tool_mask_per_b[b].append(1.0)
            if enable_tools and eval_mode != "exact_str" and len(gen_tokens_per_b[b]) >= 4:
                recent_s = tokenizer.decode(gen_tokens_per_b[b][-6:], skip_special_tokens=False)
                if "<tool_response" in recent_s:
                    full_cur = tokenizer.decode(gen_tokens_per_b[b], skip_special_tokens=False)
                    if full_cur.count("<tool_response") > tool_stats_per_b[b]["injected_responses"]:
                        tool_stats_per_b[b]["protocol_errors"] += 1
                        finished[b] = True
                        continue
                if "</tool_call>" in recent_s and tool_stats_per_b[b]["calls"] < max_tool_calls:
                    full_cur = tokenizer.decode(gen_tokens_per_b[b], skip_special_tokens=False)
                    if "</think>" not in full_cur:
                        blk = find_new_tool_call(full_cur, last_tool_char_pos[b])
                        if blk is not None:
                            t_name, t_body, t_end = blk
                            last_tool_char_pos[b] = t_end
                            tool_stats_per_b[b]["calls"] += 1
                            t_res = execute_tool_call(t_name, t_body, timeout=3.0)
                            if not t_res.ok:
                                tool_stats_per_b[b]["errors"] += 1
                            prefix_nl = "" if full_cur.endswith("\n") else "\n"
                            inj_txt = f'{prefix_nl}<tool_response name="{t_name}">\n{t_res.output}\n</tool_response>\n'
                            tool_stats_per_b[b]["injected_responses"] += 1
                            pending_inject_per_b[b].extend(tokenizer.encode(inj_txt, add_special_tokens=False))
                            continue

            if eval_mode == "exact_str":
                if len(gen_tokens_per_b[b]) >= 2:
                    tail = tokenizer.decode(gen_tokens_per_b[b][-8:], skip_special_tokens=False)
                    if "\n" in tail or "Question:" in tail or "Вопрос:" in tail:
                        finished[b] = True
            elif len(gen_tokens_per_b[b]) >= 4 and len(gen_tokens_per_b[b]) % 4 == 0:
                tail = tokenizer.decode(gen_tokens_per_b[b][-16:], skip_special_tokens=False)
                if "</answer>" in tail or "\n\nUser:" in tail or "<think>" in tail:
                    finished[b] = True
                elif think_close_tok_pos[b] >= 0 or "</think>" in tail or "\\boxed{" in tail or "Answer:" in tail or "Ответ:" in tail:
                    if think_close_tok_pos[b] < 0 and "</think>" in tail:
                        think_close_tok_pos[b] = max(0, len(gen_tokens_per_b[b]) - 16)
                    if think_close_tok_pos[b] >= 0:
                        post_txt = tokenizer.decode(gen_tokens_per_b[b][think_close_tok_pos[b]:], skip_special_tokens=False)
                        if post_txt.count("</think>") >= 2:
                            finished[b] = True
                        elif "</think>" in post_txt:
                            _, after_t = post_txt.split("</think>", 1)
                            if after_t.count("\\boxed{") >= 2 or after_t.count("Answer:") >= 2 or after_t.count("Ответ:") >= 2:
                                finished[b] = True
                            elif len(after_t) > 400:
                                finished[b] = True
                            elif "\\boxed{" in after_t:
                                b_start = after_t.find("\\boxed{") + len("\\boxed{")
                                depth = 1
                                j = b_start
                                while j < len(after_t) and depth > 0:
                                    if after_t[j] == "{":
                                        depth += 1
                                    elif after_t[j] == "}":
                                        depth -= 1
                                    j += 1
                                if depth == 0:
                                    post_box = after_t[j:]
                                    if "\n" in post_box or post_box.endswith(".") or len(post_box) >= 6:
                                        finished[b] = True
                    else:
                        full_b = tokenizer.decode(gen_tokens_per_b[b], skip_special_tokens=False)
                        if full_b.count("\\boxed{") > 3 or full_b.count("Answer:") >= 2 or full_b.count("Ответ:") >= 2:
                            finished[b] = True

        if all(finished):
            break

        # Фиксированный батч B=G: один CUDA Graph без рекомпиляции; tok_cpu собран из tok_list без 2-й синхронизации
        nx = torch.tensor(tok_list, dtype=torch.long, device=device).unsqueeze(1)
        tok_cpu_step = torch.tensor(tok_list, dtype=torch.int64).unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits_step, states, _, _, hiddens = hybrid.rwkv(
                idx=nx, states=states, return_layer_hiddens=need_ukb, symbolic_contour=sym_hook, tok_cpu=tok_cpu_step
            )
        if hiddens:
            prev_h_ok = torch.isfinite(hiddens[-1]).all(dim=-1).to(dtype=torch.float32)
            last_hiddens_ref = hiddens
        cur_logits = logits_step[:, -1, :]
        global_pos += 1

        if need_ukb:
            chunk_tok_buf.append(tok_cpu_step)
            if chunk_h_sum is None:
                chunk_h_sum = [h.float().clone() for h in hiddens]
                chunk_h_cnt = 1
            else:
                for l in range(len(hiddens)):
                    chunk_h_sum[l].add_(hiddens[l].float())
                chunk_h_cnt += 1

            if chunk_h_cnt >= chunk_size:
                c_means = [(t / max(1, chunk_h_cnt)).to(dtype=hiddens[0].dtype) for t in chunk_h_sum]
                cat_tok_cpu = torch.cat(chunk_tok_buf, dim=1)
                states, diag = _apply_ukb_to_masked_batch(
                    hybrid, states, hiddens, c_means, active_orig, k2_enabled_mask,
                    last_entropy=float(ent_t.mean().item()), use_chunk_memory=use_chunk_memory,
                    chunk_tok_cpu=cat_tok_cpu,
                    write_only=True,
                )
                if diag:
                    ukb_diags.append(diag)
                chunk_h_sum = None
                chunk_h_cnt = 0
                chunk_tok_buf = []


    hybrid._last_rollout_trailing_toks = torch.cat(chunk_tok_buf, dim=1) if chunk_tok_buf else None
    hybrid._last_rollout_states = [
        {
            "att": {"shift": st["att"]["shift"].detach().clone(), "att": st["att"]["att"].detach().clone()},
            "ffn": {"shift": st["ffn"]["shift"].detach().clone()},
        }
        for st in states
    ] if has_carry else None
    gen_ids_list = [torch.tensor(t if t else [eos_id or 0], dtype=torch.long, device=device) for t in gen_tokens_per_b]
    old_lp_list = [torch.tensor(lp if lp else [0.0], dtype=torch.float32, device=device) for lp in gen_lps_per_b]
    completions = [tokenizer.decode(t, skip_special_tokens=False) for t in gen_tokens_per_b]
    mean_entropies = [float(sum(e) / len(e)) if e else 0.0 for e in gen_ent_per_b]
    max_len_hits = [0.0 if finished[b] else 1.0 for b in range(G)]
    think_lens = []
    for comp, tids in zip(completions, gen_tokens_per_b):
        if "</think>" in comp:
            think_lens.append(len(tokenizer.encode(comp.split("</think>", 1)[0], add_special_tokens=False)))
        else:
            think_lens.append(len(tids))
    tool_mask_list = [
        torch.tensor(m if m else [1.0], dtype=torch.float32, device=device)
        for m in gen_tool_mask_per_b
    ]
    if return_tool_info:
        return prompt_ids, gen_ids_list, old_lp_list, completions, mean_entropies, max_len_hits, think_lens, ukb_diags, tool_mask_list, tool_stats_per_b
    return prompt_ids, gen_ids_list, old_lp_list, completions, mean_entropies, max_len_hits, think_lens, ukb_diags


# =============================================================================
# 3. РАСЧЁТ LOG-PROBS (С ЧЕСТНЫМ REF-LORA И СБОРОМ ГЕЙТОВ UKB)
# =============================================================================

@torch.no_grad()
def compute_batch_ref_logprobs_chunked(
    hybrid: HybridRWKV7KnowledgeBank,
    ref_lora_sd: Dict[str, torch.Tensor],
    prompt_ids: torch.Tensor,
    gen_ids_list: List[torch.Tensor],
    tokenizer: Any = None,
    chunk_size: int = 128,
    use_chunk_memory: bool = True,
    carry_mask: Optional[List[bool]] = None,
    carry_state_snap: Optional[List[Dict[str, Any]]] = None,
    carry_mem_snap: Optional[Dict[str, Any]] = None,
) -> List[torch.Tensor]:
    """
    Считает ref_lp по замороженной копии стартовых весов Dual-LoRA Фазы 2 (disable_knowledge_bank=True),
    сохраняя и восстанавливая живые веса LoRA на месте (совместимо с CUDA Graph).
    """
    G = len(gen_ids_list)
    if G == 0:
        return []

    own_params = dict(hybrid.rwkv.named_parameters())
    saved_live: Dict[str, torch.Tensor] = {}
    for k, ref_t in ref_lora_sd.items():
        if k in own_params:
            saved_live[k] = own_params[k].data.to(device=ref_t.device, copy=True)
            own_params[k].data.copy_(ref_t.to(device=own_params[k].device, dtype=own_params[k].dtype))

    try:
        device = prompt_ids.device
        body_ids, tail_ids = split_prompt_body_and_tail(prompt_ids, tokenizer) if tokenizer is not None else (prompt_ids[:-4], prompt_ids[-4:])
        L_b = int(body_ids.shape[0])
        L_t = int(tail_ids.shape[0])
        body_batch = body_ids.unsqueeze(0).expand(G, -1).contiguous()

        max_tg = max(L_t + int(g.shape[0]) for g in gen_ids_list)
        L_seq = max_tg - 1
        pad_rem = (chunk_size - (L_seq % chunk_size)) % chunk_size
        L_pad = L_seq + pad_rem
        x_tg = torch.zeros((G, L_pad), dtype=torch.long, device=device)
        y_tg = torch.full((G, L_pad), -100, dtype=torch.long, device=device)
        for i, g_ids in enumerate(gen_ids_list):
            seq_i = torch.cat([tail_ids, g_ids], dim=0)
            len_i = int(seq_i.shape[0]) - 1
            x_tg[i, :len_i] = seq_i[:-1]
            y_tg[i, :len_i] = seq_i[1:]

        cur_ref_states = hybrid.rwkv.get_initial_states(G, device, dtype=torch.bfloat16)
        for l_i, st in enumerate(cur_ref_states):
            st["att"]["att"] = st["att"]["att"].float()
            if carry_mask and any(carry_mask) and carry_state_snap is not None:
                for b_i, is_c in enumerate(carry_mask):
                    if is_c:
                        st["att"]["shift"][b_i].copy_(carry_state_snap[l_i]["att"]["shift"][0])
                        st["att"]["att"][b_i].copy_(carry_state_snap[l_i]["att"]["att"][0])
                        st["ffn"]["shift"][b_i].copy_(carry_state_snap[l_i]["ffn"]["shift"][0])
        if hybrid.memory_bus is not None:
            if carry_mask and any(carry_mask) and carry_mem_snap is not None:
                hybrid.memory_bus.import_broadcast_state(carry_mem_snap, G)
                hybrid.memory_bus.reset_slots([not c for c in carry_mask])
            else:
                hybrid.memory_bus.reset_session()
        hybrid.rwkv.clear_mac_context()
        sym_hook = hybrid.memory_bus.apply_symbolic_step if hybrid.memory_bus is not None else None
        hybrid.rwkv._collect_chunk_means = use_chunk_memory

        for start in range(0, L_b, chunk_size):
            p_ch = body_batch[:, start : start + chunk_size]
            is_last_b = (start + chunk_size >= L_b)
            p_cpu = p_ch.detach().to("cpu", dtype=torch.int64)
            hybrid.rwkv._last_chunk_means = None
            hybrid.rwkv._last_token_hiddens = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, cur_ref_states, _, _, hid_b = hybrid.rwkv(
                    idx=p_ch, states=cur_ref_states, return_layer_hiddens=use_chunk_memory,
                    symbolic_contour=sym_hook, compute_logits=False, tok_cpu=p_cpu,
                )
                if use_chunk_memory:
                    cur_ref_states, _ = hybrid.forward_chunk_knowledge(
                        current_states=cur_ref_states, layer_hiddens=hid_b,
                        disable_knowledge_bank=True, shuffle_bank=False, disable_memory_bus=False,
                        query_tok_cpu=(p_cpu if is_last_b else None),
                        chunk_tok_cpu=p_cpu, skip_vcro_append=is_last_b, write_only=(not is_last_b),
                    )

        all_lp = []
        num_tg_chunks = L_pad // chunk_size
        for c_i in range(num_tg_chunks):
            ic = x_tg[:, c_i * chunk_size : (c_i + 1) * chunk_size]
            tc = y_tg[:, c_i * chunk_size : (c_i + 1) * chunk_size]
            ic_cpu = ic.detach().to("cpu", dtype=torch.int64)
            hybrid.rwkv._last_chunk_means = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lc, cur_ref_states, _, _, hid_g = hybrid.rwkv(
                    idx=ic, states=cur_ref_states, return_layer_hiddens=(use_chunk_memory and c_i < num_tg_chunks - 1),
                    symbolic_contour=sym_hook, compute_logits=True, tok_cpu=ic_cpu,
                )
                if use_chunk_memory and c_i < num_tg_chunks - 1:
                    cur_ref_states, _ = hybrid.forward_chunk_knowledge(
                        current_states=cur_ref_states, layer_hiddens=hid_g,
                        disable_knowledge_bank=True, shuffle_bank=False, disable_memory_bus=False,
                        chunk_tok_cpu=ic_cpu, write_only=True,
                    )
            n_cls = int(lc.size(-1))
            tc_flat = tc.reshape(-1)
            bad_t = (tc_flat != -100) & ((tc_flat < 0) | (tc_flat >= n_cls))
            if bad_t.any():
                bad_pos = torch.nonzero(bad_t, as_tuple=False).squeeze(-1)[:16].tolist()
                bad_vals = tc_flat[bad_t][:16].tolist()
                print(
                    f"  [Warn ref_lp LossGuard] c_i={c_i}, L_b={L_b}, L_t={L_t}, n_cls={n_cls}, "
                    f"bad_pos={bad_pos}, bad_vals={bad_vals}, tail_ids={tail_ids.tolist()[:12]}",
                    flush=True,
                )
                tc_flat = tc_flat.masked_fill(bad_t, -100)
            lp_c = -F.cross_entropy(
                lc.float().reshape(-1, n_cls), tc_flat, reduction="none", ignore_index=-100
            ).view(G, chunk_size)
            all_lp.append(lp_c)
        if hybrid.memory_bus is not None:
            hybrid.memory_bus.symbolic.engram.detach_session()
            hybrid.memory_bus.semantic.detach_session()
        hybrid.rwkv.clear_mac_context()

        flat_lp = torch.cat(all_lp, dim=1)
        return [
            flat_lp[i, L_t - 1 : L_t - 1 + int(gen_ids_list[i].shape[0])].detach()
            for i in range(G)
        ]
    finally:
        for k, live_t in saved_live.items():
            own_params[k].data.copy_(live_t)


def compute_batch_logprobs_chunked_with_grad(
    hybrid: HybridRWKV7KnowledgeBank,
    prompt_ids: torch.Tensor,
    gen_ids_list: List[torch.Tensor],
    tokenizer: Any = None,
    chunk_size: int = 128,
    disable_bank: bool = False,
    use_chunk_memory: bool = True,
    collect_gates: bool = False,
    carry_state_snap: Optional[List[Dict[str, Any]]] = None,
    carry_mem_snap: Optional[Dict[str, Any]] = None,
) -> Tuple[List[torch.Tensor], float, List[Dict[str, Optional[torch.Tensor]]]]:
    """
    Батчевый расчёт log-probs с градиентами через forward_tbptt:
- для длинных промптов (>512 ток.) ранние чанки промпта идут под no_grad (экономия VRAM);
- при collect_gates=True перехватывает тензоры гейтов UKB со всех границ чанков для калибровки.
    """
    B = len(gen_ids_list)
    if B == 0:
        return [], 0.0, []
    device = prompt_ids.device
    body_ids, tail_ids = split_prompt_body_and_tail(prompt_ids, tokenizer) if tokenizer is not None else (prompt_ids[:-4], prompt_ids[-4:])
    L_b = int(body_ids.shape[0])
    L_t = int(tail_ids.shape[0])
    body_batch = body_ids.unsqueeze(0).expand(B, -1).contiguous()

    max_tg = max(L_t + int(g.shape[0]) for g in gen_ids_list)
    L_seq = max_tg - 1
    pad_rem = (chunk_size - (L_seq % chunk_size)) % chunk_size
    L_pad = L_seq + pad_rem
    x_tg = torch.zeros((B, L_pad), dtype=torch.long, device=device)
    y_tg = torch.full((B, L_pad), -100, dtype=torch.long, device=device)
    for i, g_ids in enumerate(gen_ids_list):
        seq_i = torch.cat([tail_ids, g_ids], dim=0)
        len_i = int(seq_i.shape[0]) - 1
        x_tg[i, :len_i] = seq_i[:-1]
        y_tg[i, :len_i] = seq_i[1:]

    states = hybrid.rwkv.get_initial_states(B, device, dtype=torch.bfloat16)
    for l_i, st in enumerate(states):
        st["att"]["att"] = st["att"]["att"].float()
        if carry_state_snap is not None:
            st["att"]["shift"].copy_(carry_state_snap[l_i]["att"]["shift"].expand(B, -1, -1))
            st["att"]["att"].copy_(carry_state_snap[l_i]["att"]["att"].expand(B, -1, -1, -1))
            st["ffn"]["shift"].copy_(carry_state_snap[l_i]["ffn"]["shift"].expand(B, -1, -1))
    if hybrid.memory_bus is not None:
        if carry_mem_snap is not None:
            hybrid.memory_bus.import_broadcast_state(carry_mem_snap, B)
        else:
            hybrid.memory_bus.reset_session()
    hybrid.rwkv.clear_mac_context()
    sym_hook = hybrid.memory_bus.apply_symbolic_step if hybrid.memory_bus is not None else None
    need_ukb = (not disable_bank) or use_chunk_memory
    hybrid.rwkv._collect_chunk_means = need_ukb

    collected_gates: List[Dict[str, Optional[torch.Tensor]]] = []
    ukb = getattr(hybrid, "ukb", None)
    orig_fc = None
    if collect_gates and (not disable_bank) and ukb is not None:
        orig_fc = ukb.forward_chunk

        def _rec_fc(*fc_args, **fc_kwargs):
            out = orig_fc(*fc_args, **fc_kwargs)
            gt = getattr(ukb, "last_gate_tensors", None)
            if gt:
                collected_gates.append({
                    "bus_gate_logit": gt.get("bus_gate_logit"),
                    "router_logit": gt.get("router_logits", {}).get("k2_horizon"),
                    "conf_logit": gt.get("conf_logits", {}).get("k2_horizon"),
                })
            return out

        ukb.forward_chunk = _rec_fc

    delta_norms: List[float] = []
    all_lp = []
    try:
        # 1. Прогон body_ids: ранние длинные чанки под no_grad, последний чанк body С ГРАДИЕНТОМ
        for start in range(0, L_b, chunk_size):
            p_ch = body_batch[:, start : start + chunk_size]
            is_last_b = (start + chunk_size >= L_b)
            p_cpu = p_ch.detach().to("cpu", dtype=torch.int64)
            no_grad_pre = (not is_last_b) and (L_b > 512)
            hybrid.rwkv._last_chunk_means = None
            hybrid.rwkv._last_token_hiddens = None
            ctx_mgr = torch.no_grad() if no_grad_pre else torch.enable_grad()
            with ctx_mgr, torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, states, _, _, hid_b = hybrid.rwkv(
                    idx=p_ch, states=states, return_layer_hiddens=need_ukb,
                    symbolic_contour=sym_hook, compute_logits=False, tok_cpu=p_cpu,
                )
                if need_ukb:
                    states, d_l = hybrid.forward_chunk_knowledge(
                        current_states=states, layer_hiddens=hid_b,
                        disable_knowledge_bank=disable_bank, shuffle_bank=False,
                        disable_memory_bus=(not use_chunk_memory),
                        query_tok_cpu=(p_cpu if is_last_b else None),
                        chunk_tok_cpu=p_cpu, skip_vcro_append=is_last_b, write_only=(not is_last_b),
                    )
                    if d_l:
                        delta_norms.extend(ds.detach().float().norm().item() for ds in d_l)
            if no_grad_pre:
                states = [
                    {"att": {"shift": s["att"]["shift"].detach(), "att": s["att"]["att"].detach()}, "ffn": {"shift": s["ffn"]["shift"].detach()}}
                    for s in states
                ]
                if hybrid.memory_bus is not None:
                    hybrid.memory_bus.symbolic.engram.detach_session()
                    hybrid.memory_bus.semantic.detach_session()

        # 2. Прогон tail + gen (с активными MAC + Pointer от последнего чанка body)
        num_tg_chunks = L_pad // chunk_size
        for c_i in range(num_tg_chunks):
            ic = x_tg[:, c_i * chunk_size : (c_i + 1) * chunk_size]
            tc = y_tg[:, c_i * chunk_size : (c_i + 1) * chunk_size]
            ic_cpu = ic.detach().to("cpu", dtype=torch.int64)
            hybrid.rwkv._last_chunk_means = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lc, states, _, _, hid_g = hybrid.rwkv(
                    idx=ic, states=states, return_layer_hiddens=(need_ukb and c_i < num_tg_chunks - 1),
                    symbolic_contour=sym_hook, compute_logits=True, tok_cpu=ic_cpu,
                )
                if need_ukb and c_i < num_tg_chunks - 1:
                    states, _ = hybrid.forward_chunk_knowledge(
                        current_states=states, layer_hiddens=hid_g,
                        disable_knowledge_bank=disable_bank, shuffle_bank=False,
                        disable_memory_bus=(not use_chunk_memory),
                        chunk_tok_cpu=ic_cpu, write_only=True,
                    )
            n_cls = int(lc.size(-1))
            tc_flat = tc.reshape(-1)
            bad_t = (tc_flat != -100) & ((tc_flat < 0) | (tc_flat >= n_cls))
            if bad_t.any():
                bad_pos = torch.nonzero(bad_t, as_tuple=False).squeeze(-1)[:16].tolist()
                bad_vals = tc_flat[bad_t][:16].tolist()
                print(
                    f"  [Warn grad_lp LossGuard] c_i={c_i}, L_b={L_b}, L_t={L_t}, n_cls={n_cls}, "
                    f"bad_pos={bad_pos}, bad_vals={bad_vals}, tail_ids={tail_ids.tolist()[:12]}",
                    flush=True,
                )
                tc_flat = tc_flat.masked_fill(bad_t, -100)
            lp_c = -F.cross_entropy(
                lc.float().reshape(-1, n_cls), tc_flat, reduction="none", ignore_index=-100
            ).view(B, chunk_size)
            all_lp.append(lp_c)
    finally:
        if orig_fc is not None and ukb is not None:
            ukb.forward_chunk = orig_fc
        hybrid.rwkv.clear_mac_context()

    ds_norm = float(sum(delta_norms) / len(delta_norms)) if delta_norms else 0.0
    flat_lp = torch.cat(all_lp, dim=1)
    return [
        flat_lp[i, L_t - 1 : L_t - 1 + int(gen_ids_list[i].shape[0])]
        for i in range(B)
    ], ds_norm, collected_gates


def compute_compensated_ukb_gate_loss(
    collected_gates: List[Dict[str, Optional[torch.Tensor]]],
    delta_r_k2: Optional[float],
    mean_r_off: Optional[float],
    gate_min: float = 0.25,
    gate_max: float = 0.72,
    gate_contrast_w: float = 0.15,
    gate_band_w: float = 0.20,
    device: str = "cuda",
) -> Tuple[torch.Tensor, float, float]:
    """
    Компенсированная калибровка гейтов UKB без Dead-Gate Collapse:
      1) Причинный контрастный BCE по реальному выигрышу delta_r_k2 = R_on - R_off:
         - delta_r_k2 > +0.05  -> target=1.0 (активная компенсация вверх!)
         - delta_r_k2 < -0.05  -> target=0.0 (закрытие, если K2 помешала)
         - лёгкая ничья (R_off >= 0.95) -> мягкий target=0.25 (экономия вызовов)
         - тяжёлая ничья (обе провалились) -> без штрафа
      2) Двусторонний коридор [gate_min, gate_max] (Deadband):
         - ниже gate_min тянет ВВЕРХ (защита от вымирания K2)
         - выше gate_max тянет ВНИЗ (защита от 100% срабатывания и Loop@32k)
    """
    zero = torch.zeros((), device=device, dtype=torch.float32)
    if not collected_gates:
        return zero, 0.0, 0.0

    bus_l = [g["bus_gate_logit"].float() for g in collected_gates if g.get("bus_gate_logit") is not None and g["bus_gate_logit"].requires_grad]
    rtr_l = [g["router_logit"].float() for g in collected_gates if g.get("router_logit") is not None and g["router_logit"].requires_grad]
    cnf_l = [g["conf_logit"].float() for g in collected_gates if g.get("conf_logit") is not None and g["conf_logit"].requires_grad]

    logit_groups = [torch.cat(lst, dim=0) for lst in (bus_l, rtr_l, cnf_l) if lst]
    if not logit_groups:
        return zero, 0.0, 0.0

    # 1. Причинный контрастный сигнал
    loss_contrast = zero
    if delta_r_k2 is not None and gate_contrast_w > 0.0:
        tgt_val = None
        strength = 0.0
        if delta_r_k2 > 0.05:
            tgt_val = 1.0
            strength = min(1.5, float(delta_r_k2))
        elif delta_r_k2 < -0.05:
            tgt_val = 0.0
            strength = min(1.5, float(abs(delta_r_k2)))
        elif mean_r_off is not None and mean_r_off >= 0.95:
            tgt_val = 0.25
            strength = 0.25

        if tgt_val is not None and strength > 0.0:
            c_terms = [
                F.binary_cross_entropy_with_logits(lg, torch.full_like(lg, tgt_val))
                for lg in logit_groups
            ]
            loss_contrast = (sum(c_terms) / len(c_terms)) * strength

    # 2. Коридорный регуляризатор (Deadband [gate_min, gate_max])
    loss_band = zero
    if gate_band_w > 0.0:
        b_terms = []
        for lg in logit_groups:
            p_mean = torch.sigmoid(lg).mean()
            b_terms.append(F.relu(gate_min - p_mean).pow(2) + F.relu(p_mean - gate_max).pow(2))
        loss_band = sum(b_terms) / len(b_terms)

    total = gate_contrast_w * loss_contrast + gate_band_w * loss_band
    return total, float(loss_contrast.detach().item()), float(loss_band.detach().item())


# =============================================================================
# 4. ВАЛИДАЦИЯ (HYBRID vs NO-K2 vs SOLO, БЕЗ SHUFFLE) И ЧЕКПОИНТИНГ
# =============================================================================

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
    enable_tools: bool = False,
    max_tool_calls: int = 3,
    symbolic_only: bool = False,
    use_chunk_memory: bool = False,
) -> Dict[str, float]:
    modes = (
        [
            ("no_k2", False, True),        # Dual-LoRA + ROSA/Engram
            ("solo_lora", False, False),   # Чистая RWKV + Dual-LoRA
        ]
        if symbolic_only
        else [
            ("hybrid", True, True),        # UKB+K2 ON + ROSA/Engram ON
            ("no_k2", False, True),        # UKB+K2 OFF + ROSA/Engram ON
            ("solo_lora", False, False),   # Чистая RWKV + Dual-LoRA
        ]
    )
    results: Dict[str, float] = {}
    outputs_by_mode: Dict[str, List[str]] = {m[0]: [] for m in modes}
    exact_wrong_for_fp: List[Dict[str, str]] = []

    prev_cg = hybrid.rwkv.use_cuda_graph
    hybrid.rwkv.use_cuda_graph = False
    try:
      for m_name, use_k2, use_sym in modes:
        acc_sum = 0.0
        fmt_sum = 0.0
        tool_calls_sum = 0.0
        for ex in eval_samples:
            _, _, _, comps, _, _, _, _, _, ev_tstats = generate_grpo_group(
                hybrid=hybrid,
                tokenizer=rwkv_tok,
                prompt_text=ex["prompt_text"],
                group_size=1,
                max_prompt_len=int(ex.get("max_prompt_len", 512)),
                max_new_tokens=int(ex.get("max_new_tokens", 512)),
                temperature=0.0,
                top_p=1.0,
                chunk_size=chunk_size,
                k2_enabled_mask=[use_k2],
                use_symbolic_memory=use_sym,
                use_chunk_memory=(use_chunk_memory and use_sym),
                eval_mode=ex["eval_mode"],
                device=device,
                enable_tools=enable_tools,
                max_tool_calls=max_tool_calls,
                return_tool_info=True,
            )
            tool_calls_sum += float(ev_tstats[0].get("calls", 0))
            outputs_by_mode[m_name].append(comps[0])
            scored = verifier.score_group(
                completions=[comps[0]],
                question_text=ex["question_text"],
                reference_text=ex["reference_text"],
                exact_target=ex["exact_target"],
                eval_mode=ex["eval_mode"],
                tool_stats=ev_tstats if enable_tools else None,
            )
            acc_sum += scored["acc_rewards"][0]
            fmt_sum += scored["fmt_rewards"][0]
            if m_name == "hybrid" and ex.get("exact_target") and ex["eval_mode"] != "exact_str":
                exact_wrong_for_fp.append({
                    "question_text": ex["question_text"],
                    "reference_text": ex["reference_text"],
                    "pred_answer": scored["pred_answers"][0],
                    "exact_target": ex["exact_target"],
                })
        n = max(1, len(eval_samples))
        results[f"eval/{m_name}_acc"] = acc_sum / n
        results[f"eval/{m_name}_fmt"] = fmt_sum / n
        results[f"eval/{m_name}_tool_calls"] = tool_calls_sum / n

    finally:
        hybrid.rwkv.use_cuda_graph = prev_cg

    results["ablation/mem_gain"] = results["eval/no_k2_acc"] - results["eval/solo_lora_acc"]
    if not symbolic_only:
        results["ablation/k2_gain"] = results["eval/hybrid_acc"] - results["eval/no_k2_acc"]
        results["ablation/full_gain"] = results["eval/hybrid_acc"] - results["eval/solo_lora_acc"]
    results["judge/false_positive_on_exact"] = verifier.measure_judge_false_positive(exact_wrong_for_fp)

    col_a = "no_k2" if symbolic_only else "hybrid"
    col_b = "solo_lora" if symbolic_only else "no_k2"
    hdr_a = "Symbolic (LoRA+ROSA+Engram)" if symbolic_only else "Hybrid (UKB+K2+Mem)"
    hdr_b = "Solo LoRA" if symbolic_only else "No-K2 (ROSA+Engram)"
    diff_rows = [
        f"### Fixed Prompt Trajectory Diff (step {step})\n",
        f"| Задача | Эталон | {hdr_a} | {hdr_b} |",
        "|:---|:---:|:---|:---|",
    ]
    for idx_ex, ex in enumerate(eval_samples[:5]):
        q_short = ex["question_text"][:150].replace("\n", " ").replace("|", "/")
        ref_short = (ex.get("exact_target") or ex["reference_text"])[:60].replace("\n", " ").replace("|", "/")
        h_short = outputs_by_mode[col_a][idx_ex][-420:].replace("\n", " ").replace("|", "/")
        nb_short = outputs_by_mode[col_b][idx_ex][-420:].replace("\n", " ").replace("|", "/")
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
    payload: Dict[str, Any] = {
        "step": int(step),
        "microbatch_idx": int(microbatch_idx),
        "reward": float(avg_reward),
        "consumed_prompts": int(consumed_prompts),
        "phase": "3_v2.1",
        "ukb_v2": True,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_names = ("memory_probes", "query_proj", "ukb", "memory_bus") if getattr(hybrid, "enable_ukb_v2", False) else (
        "memory_probes", "query_proj", "ukb", "memory_bus", "perceiver", "cross_attn", "state_reinjection"
    )
    for name in save_names:
        mod = getattr(hybrid, name, None)
        if mod is not None:
            payload[name] = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    lora_sd = get_dual_lora_state_dict(hybrid.rwkv)
    if lora_sd:
        payload["rwkv_lora"] = lora_sd
    if hasattr(hybrid.rwkv, "mac_readouts") and len(hybrid.rwkv.mac_readouts) > 0:
        payload["rwkv_mac_readouts"] = {k: v.detach().cpu().clone() for k, v in hybrid.rwkv.mac_readouts.state_dict().items()}
    if getattr(hybrid.rwkv, "ds_msh", None) is not None:
        payload["rwkv_ds_msh"] = {k: v.detach().cpu().clone() for k, v in hybrid.rwkv.ds_msh.state_dict().items()}
    if getattr(hybrid.rwkv, "pointer_head", None) is not None:
        payload["rwkv_pointer_head"] = {k: v.detach().cpu().clone() for k, v in hybrid.rwkv.pointer_head.state_dict().items()}
    wg_ref = getattr(hybrid, "_write_gate_ref", None)
    if wg_ref and wg_ref[0] is not None:
        payload["write_salience_gate"] = {k: v.detach().cpu().clone() for k, v in wg_ref[0].state_dict().items()}

    tmp = path + ".tmp"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
        print(f"\n[Checkpoint Phase 3 v2.1] Сохранено -> {path} (step={step}, reward={avg_reward:.4f})", flush=True)
    except Exception as save_err:
        free_gb = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free / (1024 ** 3)
        print(f"\n[Warn Checkpoint] Не удалось сохранить {path} (free={free_gb:.2f} GiB): {save_err}", flush=True)
        return False
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

    try:
        ckpt_dir = os.path.dirname(path)
        mb_files = sorted(glob.glob(os.path.join(ckpt_dir, "phase3_mb_*.pt")))
        if len(mb_files) > 5:
            for old_f in mb_files[:-5]:
                os.remove(old_f)
    except Exception:
        pass
    return True


# =============================================================================
# 5. ОСНОВНОЙ ЦИКЛ ФАЗЫ 3 v2.1
# =============================================================================

def train_phase3():
    parser = argparse.ArgumentParser(description="Фаза 3 v2.1: GRPO + UKB v2.1 + Dual-LoRA + ROSA/Engram")
    parser.add_argument("--exp_name", type=str, default="exp_001_phase3_v2_grpo")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--phase2_ckpt", type=str, default=r"checkpoints\phase2_v2\phase2_adapter_periodic.pt")
    parser.add_argument("--resume_ckpt", type=str, default=None)
    parser.add_argument("--dataset_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_unified.parquet")
    parser.add_argument("--dm_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_arith_dm_only.parquet")
    parser.add_argument("--use_deepmind_math", action="store_true")
    parser.add_argument("--babilong_manifest", type=str, default=None, help="Опционально: манифест babilong_0_4k")
    parser.add_argument("--babilong_tokens", type=str, default=None)
    parser.add_argument("--babilong_mask", type=str, default=None)
    parser.add_argument("--memory_mix_ratio", type=float, default=0.0, help="Доля эпизодов памяти (напр. 0.15)")

    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--bwd_mini_batch", type=int, default=2)
    parser.add_argument("--k2_contrast_ratio", type=float, default=0.5, help="Доля OFF-траекторий в группе (0.5 -> 2 ON + 2 OFF при G=4)")
    parser.add_argument("--max_prompt_len", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--chunk_size", type=int, default=128)

    parser.add_argument("--adapter_lr", type=float, default=3e-5)
    parser.add_argument("--rwkv_lr", type=float, default=1.5e-5, help="LR для Dual-LoRA")
    parser.add_argument("--sym_lr", type=float, default=1e-4, help="LR для ROSA / DynamicSessionEngram")
    parser.add_argument("--lora_mem_r", type=int, default=16)
    parser.add_argument("--lora_main_r", type=int, default=32)

    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_beta", type=float, default=0.05)
    parser.add_argument("--gate_min", type=float, default=0.25, help="Нижний барьер коридора гейта UKB (защита от вымирания K2)")
    parser.add_argument("--gate_max", type=float, default=0.72, help="Верхний барьер коридора гейта UKB (защита от Loop@32k)")
    parser.add_argument("--gate_contrast_w", type=float, default=0.15, help="Вес причинного контрастного BCE гейтов UKB")
    parser.add_argument("--gate_band_w", type=float, default=0.20, help="Вес коридорного регуляризатора гейтов UKB")

    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--log_every", type=int, default=3)
    parser.add_argument("--text_log_every", type=int, default=2)
    parser.add_argument("--plot_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--gemma_model", type=str, default="models/gemma-4-31b-it")
    parser.add_argument("--gemma_audit_rate", type=float, default=0.05)
    parser.add_argument("--enable_tools", action="store_true", help="Включить выполнение Python/C тулов в GRPO rollout")
    parser.add_argument("--symbolic_only", action="store_true", help="Отключить K2, UKB, M+, Larimar и KalmaNet; оставить только Dual-LoRA + ROSA + Engram")
    parser.add_argument("--disable_k2", action="store_true", help="Отключить K2-Horizon 0.9B, сохранив полный 3-контурный Memory v3 + SANE")
    parser.add_argument("--enable_mem_v3", action="store_true", help="Включить семантический и стабилизационный контуры (M+ / Larimar / KalmaNet / Coverage)")
    parser.add_argument("--d_bus", type=int, default=768, help="Размерность шины памяти v4.5 (768)")
    parser.add_argument("--disable_mac_readout", action="store_true", help="Отключить MACResidualReadout в Фазе 3")
    parser.add_argument("--disable_ds_msh", action="store_true", help="Отключить DS-MSH + CALM-Router в Фазе 3")
    parser.add_argument("--disable_vcro", action="store_true", help="Отключить VCRO Ring Buffer в Фазе 3")
    parser.add_argument("--mem_lr", type=float, default=2e-4, help="Повышенный LR для семантической и эпизодической памяти (M+/Larimar)")
    parser.add_argument("--drill_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_math_drill.parquet", help="Путь к Math Drill parquet")
    parser.add_argument("--drill_weight_mult", type=float, default=1.0, help="Множитель веса задач Math Drill (0 = отключить)")
    parser.add_argument("--eval_holdout_frac", type=float, default=0.20, help="Доля хвоста каждого source строго под eval (0% утечки)")
    parser.add_argument("--persistent_half", action="store_true", help="Половина группы (напр. 4 из 8) не очищает состояние RWKV и Memory v3 между задачами")
    parser.add_argument("--carry_reset_every", type=int, default=0, help="Принудительный сброс persistent-половины раз в N задач (0 = никогда)")
    parser.add_argument("--callback_every", type=int, default=6, help="Как часто (в микробатчах) вставлять Cross-Task Callback + Hindsight Write-Back (0 = выкл)")
    parser.add_argument("--write_back_weight", type=float, default=0.25, help="Вес онлайн Hindsight Write-Back (InfoNCE + Zero-Sl Write-to-Read)")
    parser.add_argument("--mem_grad_clip", type=float, default=0.5, help="Мягкий клип градиента для контура памяти v4.6")
    parser.add_argument("--dedup_sim_thresh", type=float, default=0.90, help="Порог косинусного сходства для дедупликации однотипных записей M+")
    parser.add_argument("--dedup_keep", type=int, default=2, help="Сколько представителей сохранять в кластере однотипных задач M+")
    parser.add_argument("--disable_hygiene", action="store_true", help="Отключить карантин коммита и дедупликацию дубликатов")
    parser.add_argument("--max_tool_calls", type=int, default=3, help="Максимум вызовов тула на одну траекторию")
    parser.add_argument("--tool_error_penalty", type=float, default=0.10, help="Штраф за каждую ошибку выполнения тула")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--skip_prompts", type=int, default=-1)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_ckpt_dir = os.path.join("checkpoints", "phase3_v2")
    log_dir = os.path.join("logs", "phase3_v2", args.exp_name)
    os.makedirs(out_ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    print("=" * 84)
    print(" ФАЗА 3 v2.1: GRPO (UKB v2.1 + DUAL-LORA + ROSA/ENGRAM + SPLIT-GROUP ON/OFF)")
    print(
        f" G={args.group_size} (k2_off_ratio={args.k2_contrast_ratio}) | accum={args.grad_accum} | "
        f"gate_band=[{args.gate_min}, {args.gate_max}] | lr(ukb={args.adapter_lr}, lora={args.rwkv_lr})"
    )
    print("=" * 84)

    no_k2 = bool(args.symbolic_only or args.disable_k2)
    use_mem_v3 = bool(args.enable_mem_v3 and (not args.symbolic_only))
    if no_k2:
        print(f"[1/4] K2-Horizon (0.9B) отключена (symbolic_only={args.symbolic_only}, enable_mem_v3={use_mem_v3}).")
        k2_tok, k2_model = None, None
    else:
        print("[1/4] Загрузка K2-Horizon (0.9B)...")
        k2_tok = AutoTokenizer.from_pretrained(args.k2_path, trust_remote_code=True)
        k2_model = K2HorizonForCausalLM(K2HorizonConfig())
        sf_file = os.path.join(args.k2_path, "model-00000-of-00001.safetensors")
        if os.path.exists(sf_file):
            k2_model.load_state_dict(load_file(sf_file, device="cpu"), strict=False)
        k2_model = k2_model.to(device=device, dtype=torch.bfloat16)
        k2_model.eval()
        if hasattr(k2_model, "model"):
            k2_model.model.gradient_checkpointing = True
        for p in k2_model.parameters():
            p.requires_grad = False

    # 2. RWKV-7 (1.5B, база заморожена, поверх Dual-LoRA)
    print("[2/4] Загрузка RWKV-7 (1.5B)...")
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)
    rwkv_model.gradient_checkpointing = True

    # 3. Сборка HybridRWKV7KnowledgeBank под v2.1
    print("[3/4] Сборка HybridRWKV7KnowledgeBank (UKB v2.1, ROSA + Engram, без legacy M+/Larimar)...")
    if no_k2:
        bank = K2HorizonKnowledgeBank.__new__(K2HorizonKnowledgeBank)
        nn.Module.__init__(bank)
        bank.selected_layers = (9, 14, 20, 27)
        bank.hf_model = None
        bank.native_decoder = None
        bank.device = "cpu"
    else:
        bank = K2HorizonKnowledgeBank(device=device)
        bank.hf_model = k2_model
    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model,
        knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=args.d_bus, k_tokens=8, n_probes=8, rank=12,
        enable_memory_bus=True,
        enable_arith_module=False,
        enable_ukb_v2=True,
        ukb_m_slots=8,
        ukb_k_soft=16,
        ukb_k_resp=8,
        ukb_sane_a=3.0,
        enable_virtual_wkv=False,
        enable_mac_readout=(not args.disable_mac_readout),
        enable_ds_msh=(not args.disable_ds_msh),
        enable_vcro=(not args.disable_vcro),
        enable_pointer_copy=(not args.disable_vcro),
    ).to(device=device, dtype=torch.bfloat16)

    ensure_phase3_fp32_scalars(hybrid)

    hybrid.memory_bus.enable_semantic = use_mem_v3
    hybrid.memory_bus.enable_larimar = use_mem_v3
    hybrid.memory_bus.symbolic.enable_rosa = True
    hybrid.memory_bus.symbolic.enable_engram = True
    hybrid.memory_bus.symbolic.rosa.enable_undo_log = False
    hybrid.memory_bus.symbolic.engram.enable_undo_log = False
    hybrid.ukb.force_bypass_gates = bool(use_mem_v3 and no_k2)
    hybrid.ukb.force_disable_memory_bus = (not use_mem_v3)
    hybrid.ukb.enable_query_hub = False
    hybrid.ukb.vcro_dropout_prob = 0.0  # Строгий паритет rollout и backward в GRPO
    if getattr(hybrid.memory_bus.symbolic.rosa, "_frozen_emb_ref", False):
        hybrid.memory_bus.symbolic.rosa.rosa_embed.to("cpu")
    unused_hybrid_attrs = ["arith_module", "perceiver", "cross_attn", "state_reinjection"]
    if args.symbolic_only:
        unused_hybrid_attrs.extend(["ukb", "memory_probes", "query_proj"])
    for unused_attr in unused_hybrid_attrs:
        mod_u = getattr(hybrid, unused_attr, None)
        if mod_u is not None:
            mod_u.to("cpu")
    if not use_mem_v3:
        for unused_mb in ("semantic", "larimar", "coverage", "kalman", "kalmanet", "fifo"):
            mod_mb = getattr(hybrid.memory_bus, unused_mb, None)
            if mod_mb is not None:
                mod_mb.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Загрузка базового чекпоинта Фазы 2 v2.1 + фиксация KL-якоря Dual-LoRA
    start_step = max(0, int(args.start_step))
    microbatch_idx = start_step * args.grad_accum
    consumed_prompts = args.skip_prompts if args.skip_prompts >= 0 else (start_step * args.grad_accum)

    r_mem, r_main = args.lora_mem_r, args.lora_main_r
    has_p2 = bool(args.phase2_ckpt and args.phase2_ckpt.lower() != "none" and os.path.exists(args.phase2_ckpt))
    p2_ckpt = torch.load(args.phase2_ckpt, map_location="cpu", weights_only=True) if has_p2 else None
    if p2_ckpt is not None and "rwkv_lora" in p2_ckpt:
        r_mem, r_main = detect_dual_lora_ranks(p2_ckpt["rwkv_lora"], r_mem, r_main)
    l_stats = inject_dual_lora_into_rwkv(hybrid.rwkv, lora_main_r=r_main, lora_mem_r=r_mem, early_layers=6)
    print(
        f"  ✓ Dual-LoRA встроен: mem(r={r_mem})={l_stats['mem_params']/1e6:.2f}M, "
        f"main(r={r_main})={l_stats['main_params']/1e6:.2f}M"
    )
    if p2_ckpt is not None:
        print(f"  -> Загрузка базы Фазы 2: {args.phase2_ckpt}")
        for key in ("memory_probes", "query_proj", "ukb", "memory_bus"):
            if key in p2_ckpt and getattr(hybrid, key, None) is not None:
                miss, unexp = getattr(hybrid, key).load_state_dict(p2_ckpt[key], strict=False)
                print(f"  ✓ {key}: loaded (missing={len(miss)}, unexpected={len(unexp)})")
        migrate_ukb_v2_checkpoint_weights(hybrid, p2_ckpt.get("ukb"))
        if "rwkv_lora" in p2_ckpt:
            n_l = load_dual_lora_state_dict(hybrid.rwkv, p2_ckpt["rwkv_lora"])
            print(f"  ✓ Dual-LoRA загружен ({n_l} тензоров)")
        if "rwkv_mac_readouts" in p2_ckpt and len(hybrid.rwkv.mac_readouts) > 0:
            hybrid.rwkv.mac_readouts.load_state_dict(p2_ckpt["rwkv_mac_readouts"], strict=False)
        if "rwkv_ds_msh" in p2_ckpt and getattr(hybrid.rwkv, "ds_msh", None) is not None:
            hybrid.rwkv.ds_msh.load_state_dict(p2_ckpt["rwkv_ds_msh"], strict=False)
        if "rwkv_pointer_head" in p2_ckpt and getattr(hybrid.rwkv, "pointer_head", None) is not None:
            hybrid.rwkv.pointer_head.load_state_dict(p2_ckpt["rwkv_pointer_head"], strict=False)
        saved_wg_sd = p2_ckpt.get("write_salience_gate")
        del p2_ckpt
    else:
        saved_wg_sd = None
        print("  -> Чистый старт с базовой M0 RWKV-7 1.5B + свежие Dual-LoRA и Memory v3")

    write_gate = WriteSalienceFilter(hidden_size=2048, d_hidden=256).to(device=device, dtype=torch.float32)
    if saved_wg_sd is not None:
        write_gate.load_state_dict(saved_wg_sd, strict=False)
        print("  ✓ write_salience_gate загружен из чекпоинта Фазы 2.5")
    hybrid._write_gate_ref = [write_gate]

    # Замороженная копия Dual-LoRA Фазы 2 для честного KL-якоря (~50 МБ, в --symbolic_only держим на GPU)
    ref_dev = device if args.symbolic_only else "cpu"
    ref_lora_sd = {
        k: p.detach().to(device=ref_dev, dtype=p.dtype).clone()
        for k, p in hybrid.rwkv.named_parameters()
        if "lora_" in k
    }

    # Если передан resume_ckpt Фазы 3 — накатываем поверх
    if args.resume_ckpt and os.path.exists(args.resume_ckpt):
        print(f"  -> Resume Фазы 3: {args.resume_ckpt}")
        r_ckpt = torch.load(args.resume_ckpt, map_location="cpu", weights_only=True)
        for key in ("memory_probes", "query_proj", "ukb", "memory_bus"):
            if key in r_ckpt and getattr(hybrid, key, None) is not None:
                getattr(hybrid, key).load_state_dict(r_ckpt[key], strict=False)
        migrate_ukb_v2_checkpoint_weights(hybrid, r_ckpt.get("ukb"))
        if "rwkv_lora" in r_ckpt:
            load_dual_lora_state_dict(hybrid.rwkv, r_ckpt["rwkv_lora"])
        if "rwkv_mac_readouts" in r_ckpt and len(hybrid.rwkv.mac_readouts) > 0:
            hybrid.rwkv.mac_readouts.load_state_dict(r_ckpt["rwkv_mac_readouts"], strict=False)
        if "rwkv_ds_msh" in r_ckpt and getattr(hybrid.rwkv, "ds_msh", None) is not None:
            hybrid.rwkv.ds_msh.load_state_dict(r_ckpt["rwkv_ds_msh"], strict=False)
        if "rwkv_pointer_head" in r_ckpt and getattr(hybrid.rwkv, "pointer_head", None) is not None:
            hybrid.rwkv.pointer_head.load_state_dict(r_ckpt["rwkv_pointer_head"], strict=False)
        if "write_salience_gate" in r_ckpt:
            write_gate.load_state_dict(r_ckpt["write_salience_gate"], strict=False)
        start_step = int(r_ckpt.get("step", start_step))
        microbatch_idx = int(r_ckpt.get("microbatch_idx", microbatch_idx))
        consumed_prompts = int(r_ckpt.get("consumed_prompts", consumed_prompts))
        del r_ckpt

    # Строгая настройка requires_grad (в --symbolic_only обучаем ТОЛЬКО Dual-LoRA и ROSA+Engram)
    for p in hybrid.parameters():
        p.requires_grad = False
    if not args.symbolic_only:
        for p in hybrid.memory_probes.parameters():
            p.requires_grad = True
        for p in hybrid.query_proj.parameters():
            p.requires_grad = True
        for p in hybrid.ukb.parameters():
            p.requires_grad = True
    if k2_model is not None:
        for p in k2_model.parameters():
            p.requires_grad = False
    for name, p in hybrid.rwkv.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
    if no_k2 and hybrid.ukb is not None:
        for p in hybrid.ukb.plugins.parameters():
            p.requires_grad = False
        for p in hybrid.ukb.query_hub.parameters():
            p.requires_grad = False
    if getattr(hybrid, "enable_mac_readout", False) and (not getattr(hybrid, "enable_virtual_wkv", False)) and hybrid.ukb is not None:
        for unused_u in (hybrid.ukb.bus_cross_attn, hybrid.ukb.ln_q, hybrid.ukb.ln_kv, hybrid.ukb.ffn, hybrid.ukb.ln_ffn):
            for p in unused_u.parameters():
                p.requires_grad = False
        for rn, rp in hybrid.ukb.reinjection.named_parameters():
            if "sane_tau_proj" not in rn:
                rp.requires_grad = False
    if use_mem_v3:
        for p in hybrid.memory_bus.parameters():
            p.requires_grad = True
        for p in hybrid.memory_bus.kalmanet.parameters():
            p.requires_grad = False
        if hasattr(hybrid.memory_bus.semantic.archive, "query_encoder") and getattr(hybrid.ukb, "question_query_head", None) is not None:
            for p in hybrid.memory_bus.semantic.archive.query_encoder.parameters():
                p.requires_grad = False
            hybrid.memory_bus.semantic.archive.query_encoder.to("cpu")
        if hasattr(hybrid.memory_bus, "experimental_plugins"):
            for pl in hybrid.memory_bus.experimental_plugins.values():
                if not pl.enabled:
                    for p in pl.parameters():
                        p.requires_grad = False
        for p in hybrid.rwkv.mac_readouts.parameters():
            p.requires_grad = True
        if getattr(hybrid.rwkv, "ds_msh", None) is not None:
            for p in hybrid.rwkv.ds_msh.parameters():
                p.requires_grad = True
        if getattr(hybrid.rwkv, "pointer_head", None) is not None:
            for p in hybrid.rwkv.pointer_head.parameters():
                p.requires_grad = True
    for name, p in hybrid.memory_bus.symbolic.named_parameters():
        if name == "rosa.rosa_embed.weight" and getattr(hybrid.memory_bus.symbolic.rosa, "_frozen_emb_ref", False):
            p.requires_grad = False
        else:
            p.requires_grad = True

    ensure_phase3_fp32_scalars(hybrid)

    ukb_params = [
        p for n, p in hybrid.named_parameters()
        if p.requires_grad and (n.startswith("ukb.") or n.startswith("memory_probes.") or n.startswith("query_proj."))
    ]
    sym_params = [
        p for n, p in hybrid.named_parameters()
        if p.requires_grad and n.startswith("memory_bus.symbolic.")
    ]
    mem_v3_params = [
        p for n, p in hybrid.named_parameters()
        if p.requires_grad and (
            (n.startswith("memory_bus.") and not n.startswith("memory_bus.symbolic."))
            or n.startswith("rwkv.mac_readouts.")
            or n.startswith("rwkv.ds_msh.")
            or n.startswith("rwkv.pointer_head.")
        )
    ] + ([p for p in write_gate.parameters() if p.requires_grad] if use_mem_v3 else [])
    lora_mem_params = [
        p for n, p in hybrid.rwkv.named_parameters()
        if p.requires_grad and "lora_" in n and any(n.startswith(f"blocks.{l}.") for l in range(6))
    ]
    lora_main_params = [
        p for n, p in hybrid.rwkv.named_parameters()
        if p.requires_grad and "lora_" in n and not any(n.startswith(f"blocks.{l}.") for l in range(6))
    ]
    mem_all_params = ukb_params + sym_params + mem_v3_params
    all_train_params = mem_all_params + lora_mem_params + lora_main_params
    n_tot_train = sum(p.numel() for p in all_train_params)
    print(
        f"  ✓ Обучаемых параметров: {n_tot_train/1e6:.2f}M "
        f"(UKB={sum(p.numel() for p in ukb_params)/1e6:.2f}M, "
        f"MemV46+MAC+Ptr={sum(p.numel() for p in mem_v3_params)/1e6:.2f}M, "
        f"DualLoRA={sum(p.numel() for p in lora_mem_params+lora_main_params)/1e6:.2f}M, "
        f"ROSA+Engram={sum(p.numel() for p in sym_params)/1e6:.2f}M)"
    )

    param_groups = [
        pg for pg in [
            {"params": ukb_params, "lr": args.adapter_lr, "weight_decay": 0.01},
            {"params": mem_v3_params, "lr": args.mem_lr, "weight_decay": 0.01},
            {"params": lora_main_params, "lr": args.rwkv_lr, "weight_decay": 0.01},
            {"params": lora_mem_params, "lr": args.rwkv_lr * 0.5, "weight_decay": 0.01},
            {"params": sym_params, "lr": args.sym_lr, "weight_decay": 0.0},
        ] if len(pg["params"]) > 0
    ]
    if HAS_BNB:
        print("[Memory Guard] Оптимизатор: bitsandbytes.optim.AdamW8bit")
        optimizer = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.98), eps=1e-6)
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    # 4. Датасет и Verifier
    active_parquet = args.dm_parquet if args.use_deepmind_math else args.dataset_parquet
    print(f"[4/4] Датасет: {active_parquet} (memory_mix={args.memory_mix_ratio})")
    extra_pqs = [args.drill_parquet] if (args.drill_parquet and args.drill_weight_mult > 0.0 and os.path.exists(args.drill_parquet)) else []
    dataset = Phase3GRPODataset(
        parquet_path=active_parquet,
        extra_parquets=extra_pqs,
        drill_weight_mult=args.drill_weight_mult,
        seed=args.seed,
        start_step=consumed_prompts,
        split="train",
        eval_holdout_frac=args.eval_holdout_frac,
        babilong_manifest=args.babilong_manifest,
        babilong_tokens=args.babilong_tokens,
        babilong_mask=args.babilong_mask,
        memory_mix_ratio=args.memory_mix_ratio,
        tokenizer=rwkv_tok,
        enable_tools=args.enable_tools,
    )
    eval_dataset = Phase3GRPODataset(
        parquet_path=active_parquet,
        extra_parquets=extra_pqs,
        drill_weight_mult=args.drill_weight_mult,
        seed=args.seed + 999,
        split="eval",
        eval_holdout_frac=args.eval_holdout_frac,
        tokenizer=rwkv_tok,
        enable_tools=args.enable_tools,
    )
    data_iter = iter(dataset)
    eval_samples = eval_dataset.sample_stratified_eval(n_total=8, seed=2026)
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
            f.write("# Прогресс обучения Фазы 3 v2.1 (GRPO + UKB v2.1 + Split-Group ON/OFF)\n\n")
            f.write(f"- **Старт**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("| Шаг | Reward | Grp Std | Math Exact | Pass@G | Acc P/C (Δ) | Rew P/C | CarryTok | Carry‖S‖ | Format | KL | Clip | Think Len | tok/s | VRAM (GB) |\n")
            f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")

    step = start_step
    best_reward = -float("inf")
    last_window_reward = 0.0
    running_reward = 0.0
    last_time_save = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(total=args.max_steps, initial=step, desc="Фаза 3 v2.1: GRPO")

    if no_k2:
        n_off_default = args.group_size
        n_on_default = 0
    else:
        n_off_default = int(round(args.group_size * max(0.0, min(0.75, args.k2_contrast_ratio))))
        if args.k2_contrast_ratio > 0.0 and args.group_size >= 2:
            n_off_default = max(1, min(args.group_size - 1, n_off_default))
        n_on_default = args.group_size - n_off_default

    carry_state_snap: Optional[List[Dict[str, Any]]] = None
    carry_mem_snap: Optional[Dict[str, Any]] = None
    episodic_ledger = PersistentEpisodicLedger(max_entries=64, chunk_size=args.chunk_size)
    cb_rng = random.Random(args.seed + 777)
    carry_streak = 0
    carry_accum_tokens = 0
    consec_wrong_commits = 0
    consec_quarantines = 0
    quarantine_rollbacks = 0
    total_dedup_removed = 0
    n_carry = (args.group_size // 2) if (args.persistent_half and args.group_size >= 2) else 0
    carry_mask_default = [True] * n_carry + [False] * (args.group_size - n_carry)
    if n_carry > 0:
        print(f"[Persistent-Half GRPO] Активен: слоты 0..{n_carry-1} PERSIST ({n_carry}) + {n_carry}..{args.group_size-1} CLEAN ({args.group_size - n_carry}), reset_every={args.carry_reset_every}")

    while step < args.max_steps:
        step_rewards = []
        valid_groups = 0

        for mb_idx in range(args.grad_accum):
            t_mb0 = time.perf_counter()
            if args.carry_reset_every > 0 and carry_streak >= args.carry_reset_every:
                carry_state_snap, carry_mem_snap, carry_streak, carry_accum_tokens = None, None, 0, 0
                consec_wrong_commits = 0
                episodic_ledger.reset()

            do_callback = (
                n_carry > 0
                and use_mem_v3
                and args.callback_every > 0
                and carry_streak >= 3
                and ((microbatch_idx + 1) % args.callback_every == 0)
                and episodic_ledger.can_sample_callback(min_gap=2)
            )
            cur_task_num, cur_task_code = 0, ""
            if do_callback:
                item = episodic_ledger.build_callback_item(cb_rng, min_gap=2)
                if item is None:
                    do_callback = False
            if not do_callback:
                item = next(data_iter)
                consumed_prompts += 1
                if n_carry > 0 and use_mem_v3 and item.get("eval_mode") != "exact_str":
                    cur_task_num, cur_task_code = episodic_ledger.next_task_tag(cb_rng)
                    item = dict(item)
                    item["prompt_text"] = inject_task_header_into_prompt(item["prompt_text"], cur_task_num, cur_task_code)

            # Split-Group маска: n_on с K2 ON, n_off с K2 OFF на одном и том же промпте
            k2_mask = [True] * n_on_default + [False] * n_off_default
            item_max_p = int(item.get("max_prompt_len", args.max_prompt_len))
            item_max_new = int(item.get("max_new_tokens", args.max_new_tokens))
            pre_carry_state = carry_state_snap
            pre_carry_mem = carry_mem_snap
            cur_carry_mask = list(carry_mask_default) if n_carry > 0 else None

            t_g0 = time.perf_counter()
            prompt_ids, gen_ids_list, old_lp_list, completions, mean_ents, max_hits, think_lens, ukb_diags, tool_mask_list, tool_stats = generate_grpo_group(
                hybrid=hybrid,
                tokenizer=rwkv_tok,
                prompt_text=item["prompt_text"],
                group_size=args.group_size,
                max_prompt_len=item_max_p,
                max_new_tokens=item_max_new,
                temperature=0.8,
                top_p=0.95,
                chunk_size=args.chunk_size,
                k2_enabled_mask=k2_mask,
                use_symbolic_memory=True,
                use_chunk_memory=use_mem_v3,
                carry_mask=cur_carry_mask,
                carry_state_snap=pre_carry_state,
                carry_mem_snap=pre_carry_mem,
                eval_mode=item["eval_mode"],
                device=device,
                enable_tools=args.enable_tools,
                max_tool_calls=args.max_tool_calls,
                return_tool_info=True,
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
                tool_stats=tool_stats if args.enable_tools else None,
                tool_error_penalty=args.tool_error_penalty,
            )
            t_judge = time.perf_counter() - t_j0
            rewards_t = torch.tensor(scored["total_rewards"], dtype=torch.float32, device=device)
            carry_state_norm = None
            if n_carry > 0 and getattr(hybrid, "_last_rollout_states", None) is not None:
                carry_idxs = [i for i, c in enumerate(cur_carry_mask) if c]
                roll_st = hybrid._last_rollout_states
                hybrid._last_rollout_states = None
                if args.disable_hygiene:
                    healthy_carry = carry_idxs
                    cjk_hits = 0
                else:
                    healthy_carry = []
                    cjk_hits = 0
                    for ci in carry_idxs:
                        sn_ci = max(float(st["att"]["att"][ci].float().norm().item()) for st in roll_st)
                        ok_h, _, hm = MemoryHygiene.check_trajectory_health(
                            completion=completions[ci],
                            prompt_text=item["question_text"],
                            eval_mode=item["eval_mode"],
                            max_len_hit=(max_hits[ci] >= 1.0),
                            state_norm=sn_ci,
                        )
                        cjk_hits += int(hm["cjk_glitch"] > 0.5)
                        if ok_h and scored["fmt_rewards"][ci] >= 0.0:
                            healthy_carry.append(ci)
                writer.add_scalar("persistent/healthy_rate", len(healthy_carry) / max(1, len(carry_idxs)), microbatch_idx)
                writer.add_scalar("persistent/cjk_glitch_rate", cjk_hits / max(1, len(carry_idxs)), microbatch_idx)
                if healthy_carry:
                    best_c = max(healthy_carry, key=lambda i: (scored["total_rewards"][i], scored["acc_rewards"][i], -gen_lens[i]))
                    best_is_ok = (scored["acc_rewards"][best_c] >= 0.99)
                    allow_commit = best_is_ok or (consec_wrong_commits < 2)
                else:
                    best_c, best_is_ok, allow_commit = -1, False, False
                if allow_commit:
                    consec_wrong_commits = 0 if best_is_ok else (consec_wrong_commits + 1)
                    consec_quarantines = 0
                    cand_state_snap = MemoryHygiene.clone_states_snap(roll_st, batch_idx=best_c)
                    cand_mem_snap = carry_mem_snap
                    if hybrid.memory_bus is not None:
                        if cur_task_num > 0 and use_mem_v3:
                            full_t = prompt_ids.detach().cpu().tolist() + gen_ids_list[best_c].detach().cpu().tolist()
                            cand_state_snap, cand_mem_snap, f128_toks, f_tag, f_hmean = commit_winner_turn_tail_to_memory(
                                hybrid=hybrid, tokenizer=rwkv_tok,
                                winner_state_b1=cand_state_snap, winner_mem_snap=(pre_carry_mem or {}),
                                trailing_toks_cpu=[], task_num=cur_task_num, code=cur_task_code,
                                full_turn_toks=full_t, device=device,
                                clean_replay_from_pre=True,
                                pre_carry_state=pre_carry_state,
                                pre_carry_mem=pre_carry_mem,
                            )
                            if item.get("exact_target"):
                                episodic_ledger.record(
                                    task_num=cur_task_num, code=cur_task_code,
                                    question_text=item["question_text"], exact_target=item.get("exact_target"),
                                    model_pred=scored["pred_answers"][best_c],
                                    final_chunk_toks=f128_toks, final_chunk_tag=f_tag,
                                    h_mean_cpu=f_hmean, is_callback=False, is_correct=best_is_ok,
                                )
                        else:
                            hybrid.memory_bus.slice_batch([best_c])
                            cand_mem_snap = hybrid.memory_bus.export_session_state()
                        if not args.disable_hygiene and cand_mem_snap is not None:
                            cand_mem_snap, d_st = MemoryHygiene.deduplicate_redundant_archive(
                                cand_mem_snap,
                                sim_thresh=args.dedup_sim_thresh,
                                keep_per_cluster=args.dedup_keep,
                                inplace=True,
                            )
                            if d_st["dedup_removed"] > 0:
                                total_dedup_removed += d_st["dedup_removed"]
                                writer.add_scalar("persistent/dedup_removed_total", float(total_dedup_removed), microbatch_idx)
                    st_ok = all(torch.isfinite(s["att"]["att"]).all() for s in cand_state_snap)
                    lm_t = cand_mem_snap.get("larimar_M") if isinstance(cand_mem_snap, dict) else None
                    mem_ok = (lm_t is None) or bool(torch.isfinite(lm_t).all().item())
                    if st_ok and mem_ok:
                        carry_state_snap = cand_state_snap
                        carry_mem_snap = cand_mem_snap
                        carry_streak += 1
                        carry_accum_tokens += int(prompt_ids.shape[0]) + int(gen_lens[best_c])
                    else:
                        print("  [Warn CarryReset] Обнаружен NaN в cand_state/cand_mem — аварийный сброс PERSIST!", flush=True)
                        carry_state_snap, carry_mem_snap, carry_streak, carry_accum_tokens = None, None, 0, 0
                        consec_wrong_commits, consec_quarantines = 0, 0
                        episodic_ledger.reset()
                elif not healthy_carry:
                    # Реальный карантин: 0 здоровых persistent-кандидатов -> при 2 подряд сбрасываем снимок
                    quarantine_rollbacks += 1
                    consec_quarantines += 1
                    writer.add_scalar("persistent/quarantine_rollbacks", float(quarantine_rollbacks), microbatch_idx)
                    if consec_quarantines >= 2:
                        print(f"  [Warn CarryReset] {consec_quarantines} полных карантинов подряд (0 healthy) -> аварийный сброс PERSIST!", flush=True)
                        carry_state_snap, carry_mem_snap, carry_streak, carry_accum_tokens = None, None, 0, 0
                        consec_wrong_commits, consec_quarantines = 0, 0
                        episodic_ledger.reset()
                else:
                    # Кандидаты здоровы, просто пропущен коммит 3+ неверной задачи подряд -> память сохраняем
                    consec_quarantines = 0
                if carry_state_snap is not None:
                    carry_state_norm = max(float(st["att"]["att"].float().norm().item()) for st in carry_state_snap)
            r_std = rewards_t.std(unbiased=False)
            step_rewards.extend(scored["total_rewards"])

            # Парный ON vs OFF сигнал для компенсированной калибровки гейтов UKB
            on_idxs = [i for i, m in enumerate(k2_mask) if m]
            off_idxs = [i for i, m in enumerate(k2_mask) if not m]
            mean_r_on = sum(scored["total_rewards"][i] for i in on_idxs) / len(on_idxs) if on_idxs else None
            mean_r_off = sum(scored["total_rewards"][i] for i in off_idxs) / len(off_idxs) if off_idxs else None
            mean_acc_on = sum(scored["acc_rewards"][i] for i in on_idxs) / len(on_idxs) if on_idxs else None
            mean_acc_off = sum(scored["acc_rewards"][i] for i in off_idxs) / len(off_idxs) if off_idxs else None
            delta_r_k2 = (mean_r_on - mean_r_off) if (mean_r_on is not None and mean_r_off is not None) else None

            roll_bus_g = sum(d.get("bus_gate", 0.0) for d in ukb_diags) / len(ukb_diags) if ukb_diags else None
            roll_rtr_g = sum(d.get("router_mean", 0.0) for d in ukb_diags) / len(ukb_diags) if ukb_diags else None
            roll_cnf_g = sum(d.get("conf_mean", 0.0) for d in ukb_diags) / len(ukb_diags) if ukb_diags else None
            roll_clip = sum(d.get("sane_clip_frac", 0.0) for d in ukb_diags) / len(ukb_diags) if ukb_diags else None
            tau_vals = [d["sane_tau_mean"] for d in ukb_diags if "sane_tau_mean" in d]
            roll_sane_tau = (sum(tau_vals) / len(tau_vals)) if tau_vals else None

            rep_flags = []
            for g in gen_ids_list:
                t_seq = g.tolist()
                if len(t_seq) >= 12:
                    ngrams = [tuple(t_seq[k : k + 6]) for k in range(len(t_seq) - 5)]
                    rep_flags.append(1.0 if (1.0 - len(set(ngrams)) / max(1, len(ngrams))) > 0.25 else 0.0)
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
                fmt_rewards=scored["fmt_rewards"],
                ext_calls=scored.get("ext_calls", 0),
                judge_yes=scored.get("judge_yes", 0),
            )
            tracker.add_tool_stats(
                tool_stats=tool_stats,
                tool_penalties=scored.get("tool_penalties", [0.0] * len(completions)),
                completions=completions,
                acc_rewards=scored["acc_rewards"],
                tool_mask_list=tool_mask_list,
            )
            tracker.add_persistent_stats(
                carry_mask=cur_carry_mask,
                total_rewards=scored["total_rewards"],
                acc_rewards=scored["acc_rewards"],
                fmt_rewards=scored["fmt_rewards"],
                think_lens=think_lens,
                rep_flags=rep_flags,
                max_hits=max_hits,
                carry_streak=carry_streak,
                carry_accum_tokens=carry_accum_tokens,
                carry_state_norm=carry_state_norm,
                sane_tau_mean=roll_sane_tau,
            )

            t_b0 = time.perf_counter()
            mean_r = float(rewards_t.mean().item())
            running_reward = 0.9 * running_reward + 0.1 * mean_r
            do_rl_bwd = False
            do_sft_anchor = False

            if scored.get("judge_unverified", False):
                rl_tag = "skip_judge_fail"
            elif r_std >= 1e-6:
                advantages = (rewards_t - rewards_t.mean()) / (r_std + 1e-8)
                do_rl_bwd = True
                rl_tag = "grpo_split"
            elif mean_r < 0.0:
                adv_val = max(-0.5, min(-0.15, mean_r - running_reward))
                advantages = torch.full_like(rewards_t, adv_val)
                do_rl_bwd = True
                do_sft_anchor = (item["eval_mode"] != "exact_str")
                rl_tag = f"neg_rl({adv_val:.2f})"
            elif mean_r >= 1.0:
                rl_tag = "skip_all_ok"
            else:
                do_sft_anchor = (item["eval_mode"] != "exact_str")
                rl_tag = "sft_anchor" if do_sft_anchor else "skip_mem_zero"

            if microbatch_idx % max(1, args.text_log_every) == 0:
                tracker.log_full_group_samples(
                    writer=writer,
                    step=step,
                    microbatch_idx=microbatch_idx,
                    item=item,
                    k2_mask=k2_mask,
                    scored=scored,
                    completions=completions,
                    gen_lens=gen_lens,
                    think_lens=think_lens,
                    max_hits=max_hits,
                    tool_stats=tool_stats,
                    delta_r_k2=delta_r_k2,
                    r_std_val=float(r_std.item()),
                    rl_tag=rl_tag,
                    carry_mask=cur_carry_mask,
                    carry_streak=carry_streak,
                    carry_accum_tokens=carry_accum_tokens,
                )

            mb_kl_max, mb_clip_max = 0.0, 0.0
            mb_ratio_max, mb_ratio_min = 1.0, 1.0
            g_con_val, g_bnd_val = None, None

            if do_rl_bwd:
                valid_groups += 1
                ref_lp_list = compute_batch_ref_logprobs_chunked(
                    hybrid=hybrid,
                    ref_lora_sd=ref_lora_sd,
                    prompt_ids=prompt_ids,
                    gen_ids_list=gen_ids_list,
                    tokenizer=rwkv_tok,
                    chunk_size=args.chunk_size,
                    use_chunk_memory=use_mem_v3,
                    carry_mask=cur_carry_mask,
                    carry_state_snap=pre_carry_state,
                    carry_mem_snap=pre_carry_mem,
                )
                scale = 1.0 / (args.grad_accum * args.group_size)
                bwd_mb = max(1, int(args.bwd_mini_batch))

                # Бакеты по (is_k2_on, is_carry) для точного совпадения rollout и backward
                bwd_buckets = []
                for is_k2_on, base_idxs in ((True, on_idxs), (False, off_idxs)):
                    if cur_carry_mask is not None:
                        bwd_buckets.append((is_k2_on, False, [i for i in base_idxs if not cur_carry_mask[i]]))
                        bwd_buckets.append((is_k2_on, True, [i for i in base_idxs if cur_carry_mask[i]]))
                    else:
                        bwd_buckets.append((is_k2_on, False, base_idxs))

                for is_k2_on, is_carry_b, idxs_bucket in bwd_buckets:
                    for sub_s in range(0, len(idxs_bucket), bwd_mb):
                        sub_ids = idxs_bucket[sub_s : sub_s + bwd_mb]
                        sub_gens = [gen_ids_list[i] for i in sub_ids]
                        new_lp_sub, ds_norm, col_gates = compute_batch_logprobs_chunked_with_grad(
                            hybrid=hybrid,
                            prompt_ids=prompt_ids,
                            gen_ids_list=sub_gens,
                            tokenizer=rwkv_tok,
                            chunk_size=args.chunk_size,
                            disable_bank=(not is_k2_on),
                            use_chunk_memory=use_mem_v3,
                            collect_gates=is_k2_on,
                            carry_state_snap=(pre_carry_state if is_carry_b else None),
                            carry_mem_snap=(pre_carry_mem if is_carry_b else None),
                        )
                        pair_loss = None
                        kl_w = (args.kl_beta * 0.25) if is_k2_on else args.kl_beta
                        for loc_i, orig_i in enumerate(sub_ids):
                            old_lp = old_lp_list[orig_i].detach()
                            adv_i = advantages[orig_i].detach()
                            ref_lp = ref_lp_list[orig_i]
                            new_lp = new_lp_sub[loc_i]

                            t_mask = tool_mask_list[orig_i][: new_lp.shape[0]]
                            m_sum = t_mask.sum().clamp_min(1.0)
                            ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                            active_r = ratio[t_mask > 0.5]
                            r_max_i = float(active_r.max().item()) if active_r.numel() > 0 else 1.0
                            r_min_i = float(active_r.min().item()) if active_r.numel() > 0 else 1.0
                            clip_frac = float((((ratio < (1.0 - args.clip_eps)) | (ratio > (1.0 + args.clip_eps))).float() * t_mask).sum().item() / m_sum.item())
                            surr1 = ratio * adv_i
                            surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_i
                            policy_loss = -(torch.min(surr1, surr2) * t_mask).sum() / m_sum

                            kl_diff = (ref_lp - new_lp).clamp(-10.0, 10.0)
                            kl_div = ((torch.exp(kl_diff) - kl_diff - 1.0) * t_mask).sum() / m_sum
                            kl_i = float(kl_div.item())

                            mb_kl_max = max(mb_kl_max, kl_i)
                            mb_clip_max = max(mb_clip_max, clip_frac)
                            mb_ratio_max = max(mb_ratio_max, r_max_i)
                            mb_ratio_min = min(mb_ratio_min, r_min_i)

                            traj_loss = (policy_loss + kl_w * kl_div) * scale
                            pair_loss = traj_loss if pair_loss is None else (pair_loss + traj_loss)
                            tracker.add_train_step_stats(
                                kl=kl_i, clip_frac=clip_frac,
                                loss_val=float((policy_loss + kl_w * kl_div).item()),
                                delta_s_norm=ds_norm, ratio_max=r_max_i, ratio_min=r_min_i,
                            )

                        # Компенсированная калибровка гейтов UKB (только на K2 ON подгруппе)
                        if is_k2_on and col_gates and pair_loss is not None:
                            g_loss, lc_v, lb_v = compute_compensated_ukb_gate_loss(
                                collected_gates=col_gates,
                                delta_r_k2=delta_r_k2,
                                mean_r_off=mean_r_off,
                                gate_min=args.gate_min,
                                gate_max=args.gate_max,
                                gate_contrast_w=args.gate_contrast_w,
                                gate_band_w=args.gate_band_w,
                                device=device,
                            )
                            pair_loss = pair_loss + g_loss * (1.0 / args.grad_accum)
                            g_con_val, g_bnd_val = lc_v, lb_v

                        if pair_loss is not None:
                            if torch.isfinite(pair_loss):
                                pair_loss.backward()
                            else:
                                print(f"  [Warn BwdNaN] Пропуск pair_loss.backward() (is_carry={is_carry_b}, sub_ids={sub_ids})", flush=True)
                        hybrid.memory_bus.symbolic.engram.detach_session()
                        hybrid.memory_bus.semantic.detach_session()
                if (int(prompt_ids.shape[0]) + (max(gen_lens) if gen_lens else 0)) >= 768 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if do_sft_anchor:
                sft_full = str(item.get("sft_solution", "")).strip()
                ref_txt = str(item.get("reference_text", "")).strip()
                ex_tgt = item.get("exact_target")
                if sft_full or ref_txt or ex_tgt:
                    sft_str = sft_full if sft_full else (
                        f"{ref_txt}\n</think>\nAnswer: $\\boxed{{{ex_tgt}}}$" if (ex_tgt and ref_txt)
                        else (f"</think>\nAnswer: $\\boxed{{{ex_tgt}}}$" if ex_tgt else f"{ref_txt}\n</think>\n{ref_txt[:120]}")
                    )
                    eos_id = getattr(rwkv_tok, "eos_token_id", None) or 0
                    sft_ids_list, sft_m_list = tokenize_tir_with_response_mask(sft_str, rwkv_tok)
                    sft_ids_list = sft_ids_list + [eos_id]
                    sft_m_list = sft_m_list + [1]
                    sft_max_lim = max(1024, int(args.max_new_tokens))
                    if 4 <= len(sft_ids_list) <= sft_max_lim:
                        if not do_rl_bwd:
                            valid_groups += 1
                        v_lim_sft = int(getattr(hybrid.rwkv, "vocab_size", 65536)) - 1
                        sft_ids = torch.tensor(sft_ids_list, dtype=torch.long, device=device).clamp(0, v_lim_sft)
                        sft_m = torch.tensor(sft_m_list, dtype=torch.float32, device=device)
                        sft_lp_l, _, _ = compute_batch_logprobs_chunked_with_grad(
                            hybrid=hybrid, prompt_ids=prompt_ids, gen_ids_list=[sft_ids],
                            tokenizer=rwkv_tok, chunk_size=args.chunk_size, disable_bank=no_k2,
                            use_chunk_memory=use_mem_v3, collect_gates=False,
                            carry_state_snap=(pre_carry_state if do_callback else None),
                            carry_mem_snap=(pre_carry_mem if do_callback else None),
                        )
                        sft_ce = -(sft_lp_l[0] * sft_m).sum() / sft_m.sum().clamp_min(1.0)
                        tracker.add_sft_anchor_loss(float(sft_ce.detach().item()))
                        sft_loss = sft_ce * (0.06 / args.grad_accum)
                        sft_loss.backward()
                        hybrid.memory_bus.symbolic.engram.detach_session()
                        hybrid.memory_bus.semantic.detach_session()

            if do_callback and cur_carry_mask:
                p_idx_v = [i for i, c in enumerate(cur_carry_mask) if c]
                c_idx_v = [i for i, c in enumerate(cur_carry_mask) if not c]
                if p_idx_v:
                    cb_acc = sum(scored["acc_rewards"][i] for i in p_idx_v) / len(p_idx_v)
                    cb_src = str(item.get("source", ""))
                    if item.get("is_verify_callback", False) or cb_src == "persist_callback_verify":
                        writer.add_scalar("persistent/verify_callback_acc", cb_acc, microbatch_idx)
                    elif cb_src == "persist_callback_comp":
                        writer.add_scalar("persistent/callback_comp_acc", cb_acc, microbatch_idx)
                    elif cb_src == "persist_callback_exact":
                        writer.add_scalar("persistent/callback_exact_acc", cb_acc, microbatch_idx)
                if c_idx_v:
                    cb_clean_acc = sum(scored["acc_rewards"][i] for i in c_idx_v) / len(c_idx_v)
                    writer.add_scalar("persistent/callback_clean_acc", cb_clean_acc, microbatch_idx)
            if do_callback and args.write_back_weight > 0.0 and use_mem_v3:
                wb_m = compute_online_write_back_step(
                    hybrid=hybrid, tokenizer=rwkv_tok, callback_item=item,
                    pre_carry_mem=pre_carry_mem, write_gate=write_gate, ledger=episodic_ledger,
                    write_weight=(args.write_back_weight / float(args.grad_accum)),
                    rng=cb_rng, device=device,
                )
                if wb_m:
                    valid_groups += 1
                    for wk, wv in wb_m.items():
                        writer.add_scalar(wk, wv, microbatch_idx)

            tracker.add_ukb_contrast_stats(
                k2_on_rew=mean_r_on, k2_off_rew=mean_r_off,
                k2_on_acc=mean_acc_on, k2_off_acc=mean_acc_off,
                bus_gate=roll_bus_g, router_prob=roll_rtr_g, conf_prob=roll_cnf_g,
                sane_clip=roll_clip, gate_contrast_loss=g_con_val, gate_band_loss=g_bnd_val,
            )

            t_bwd = (time.perf_counter() - t_b0) if (do_rl_bwd or do_sft_anchor) else 0.0
            t_tot = time.perf_counter() - t_mb0
            tracker.add_perf_stats(gen_sec=t_gen, judge_sec=t_judge, bwd_sec=t_bwd, mb_sec=t_tot, total_gen_tokens=sum(gen_lens))
            bwd_str = f"bwd={t_bwd:.1f}s ({rl_tag})"
            microbatch_idx += 1

            anom_reasons = []
            if mb_kl_max > 0.5:
                anom_reasons.append(f"KL_SPIKE={mb_kl_max:.3f}")
            if mb_clip_max > 0.35:
                anom_reasons.append(f"HIGH_CLIP={mb_clip_max:.2f}")
            if any(rep_flags):
                anom_reasons.append(f"REP({int(sum(rep_flags))}/{len(rep_flags)})")
            tracker.add_group_mode(
                zero_std=(float(r_std.item()) < 1e-6),
                do_rl=do_rl_bwd, do_sft=do_sft_anchor, anomaly_count=len(anom_reasons),
            )

            dr_p = f"{delta_r_k2:+.2f}" if delta_r_k2 is not None else "N/A"
            bg_p = f"{roll_bus_g:.2f}" if roll_bus_g is not None else "-"
            mb_tc = sum(s.get("calls", 0) for s in tool_stats)
            mb_te = sum(s.get("errors", 0) for s in tool_stats)
            mb_tp = sum(s.get("protocol_errors", 0) for s in tool_stats)
            tok_s = sum(gen_lens) / max(t_gen, 1e-4)
            print(
                f"[step {step+1} mb {mb_idx+1}/{args.grad_accum} | #{microbatch_idx}] "
                f"gen={t_gen:.1f}s ({tok_s:.0f}t/s, L_p={prompt_ids.shape[0]}, avg_L_g={sum(gen_lens)/len(gen_lens):.0f}, max_L_g={max(gen_lens)}) | "
                f"tools={mb_tc}c/{mb_te}e/{mb_tp}p | ΔR_K2={dr_p} gate={bg_p} | judge={t_judge:.1f}s | {bwd_str} | tot={t_tot:.1f}s",
                flush=True,
            )

            if microbatch_idx % args.log_every == 0:
                vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                vram_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
                cur_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
                avg_stats = tracker.flush_and_log(
                    microbatch_idx, writer, progress_md, hybrid, vram_gb, ram_mb,
                    vram_peak_gb=vram_peak_gb, lrs=cur_lrs,
                )
                last_window_reward = avg_stats["reward/total_mean"]
                pc_str = ""
                if "persistent/acc_persist" in avg_stats:
                    pc_str = (
                        f" | P/C acc={avg_stats['persistent/acc_persist']:.2f}/{avg_stats['persistent/acc_clean']:.2f} "
                        f"(Δ={avg_stats['persistent/acc_delta']:+.2f}) "
                        f"rew={avg_stats['persistent/reward_persist']:.2f}/{avg_stats['persistent/reward_clean']:.2f} "
                        f"tok={int(avg_stats['persistent/carry_accum_tokens']):,} ‖S‖={avg_stats.get('persistent/carry_state_norm', 0.0):.1f}"
                    )
                print(
                    f"[Avg @ mb {microbatch_idx}] rew={avg_stats['reward/total_mean']:.4f} | "
                    f"math={avg_stats['reward/math_exact']:.3f} pass@G={avg_stats['reward/pass_at_g']:.2f}{pc_str} | "
                    f"kl={avg_stats['policy/kl_divergence']:.4f} | {avg_stats['perf/gen_tok_per_sec']:.0f}t/s | peakVRAM={vram_peak_gb:.2f}G",
                    flush=True,
                )

            now_t = time.monotonic()
            if microbatch_idx % args.save_every == 0 or (now_t - last_time_save) >= 1800.0:
                last_time_save = now_t
                mb_ckpt_path = os.path.join(out_ckpt_dir, f"phase3_mb_{microbatch_idx:06d}.pt")
                saved_ok = save_phase3_checkpoint(
                    hybrid, step, last_window_reward, consumed_prompts,
                    mb_ckpt_path,
                    microbatch_idx=microbatch_idx,
                )
                if saved_ok and last_window_reward > best_reward:
                    best_path = os.path.join(out_ckpt_dir, "phase3_best.pt")
                    best_tmp = best_path + ".tmp"
                    try:
                        shutil.copyfile(mb_ckpt_path, best_tmp)
                        os.replace(best_tmp, best_path)
                        best_reward = last_window_reward
                        print(f"\n[Checkpoint Phase 3 v2.1] Обновлён best -> {best_path} (reward={best_reward:.4f})", flush=True)
                    except Exception as best_err:
                        print(f"\n[Warn Checkpoint] Не удалось обновить {best_path}: {best_err}", flush=True)
                    finally:
                        if os.path.exists(best_tmp):
                            try:
                                os.remove(best_tmp)
                            except OSError:
                                pass

        if valid_groups > 0:
            mem_gn = float(torch.nn.utils.clip_grad_norm_(mem_all_params, args.mem_grad_clip).item()) if (mem_all_params and args.mem_grad_clip > 0.0) else 0.0
            gnorm = float(torch.nn.utils.clip_grad_norm_(all_train_params, 1.0).item())
            is_nan_g = (not math.isfinite(mem_gn)) or (not math.isfinite(gnorm))
            tracker.add_optim_step_stats(grad_norm=(gnorm if math.isfinite(gnorm) else 0.0), is_nan=is_nan_g)
            if not is_nan_g:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        step += 1
        pbar.update(1)
        vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        pbar.set_postfix({"rew": f"{sum(step_rewards)/max(1,len(step_rewards)):.3f}", "v_grp": valid_groups, "vram": f"{vram_gb:.2f}G"})

        if step % args.eval_every == 0:
            ev = run_ablation_eval(
                hybrid, rwkv_tok, verifier, eval_samples,
                step=step, writer=writer, chunk_size=args.chunk_size, device=device,
                enable_tools=args.enable_tools, max_tool_calls=args.max_tool_calls,
                symbolic_only=no_k2,
                use_chunk_memory=use_mem_v3,
            )
            for ek, ev_val in ev.items():
                writer.add_scalar(ek, ev_val, step)
            print(f"\n[Ablation @ {step}] " + " | ".join(f"{k}={v:.3f}" for k, v in ev.items()), flush=True)

    writer.close()
    print("[Done] Фаза 3 v2.1 завершена!")


if __name__ == "__main__":
    train_phase3()