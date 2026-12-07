# src/w8a16_linear.py
# =============================================================================
# W8A16 (INT8 PER-CHANNEL WEIGHT-ONLY + BF16 ACTIVATIONS) ДЛЯ RWKV-7 ИНФЕРЕНСА
#   - Квантует только 144 линейных слоя блоков (att.r/k/v/o + ffn.key/value)
#   - Оставляет lm_head, emb, w/a/v/g, ln, MAC, Pointer, ROSA, Engram в bf16/fp32
#   - M = B*T <= 8: кастомное CUDA-ядро rwkv7_w8a16::gemv_bf16 (CUDA Graph safe)
#   - M > 8 (prefill): деквантизация на лету + cuBLAS F.linear
# =============================================================================
from __future__ import annotations

import os
import warnings
from typing import Dict, Set

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load

from model import get_compiler_flags, _resolve_kernel_source

_W8A16_STATE = {"loaded": False, "ok": False}


def load_rwkv7_w8a16_cuda(verbose: bool = False) -> bool:
    if _W8A16_STATE["loaded"]:
        return _W8A16_STATE["ok"]
    _W8A16_STATE["loaded"] = True
    if not torch.cuda.is_available():
        return False
    cu_path = _resolve_kernel_source("rwkv7_w8a16.cu")
    cpp_path = _resolve_kernel_source("rwkv7_w8a16.cpp")
    if not (os.path.exists(cu_path) and os.path.exists(cpp_path)):
        return False
    try:
        major, minor = torch.cuda.get_device_capability()
        c_flags, cuda_flags = get_compiler_flags([f"-arch=sm_{major}{minor}"])
        load(
            name="rwkv7_w8a16_lib",
            sources=[cpp_path, cu_path],
            is_python_module=False,
            verbose=verbose,
            extra_cflags=c_flags,
            extra_cuda_cflags=cuda_flags,
        )
        _W8A16_STATE["ok"] = hasattr(torch.ops, "rwkv7_w8a16")
    except Exception as e:
        warnings.warn(f"[RWKV7 W8A16] Ошибка JIT-компиляции rwkv7_w8a16: {e}")
        _W8A16_STATE["ok"] = False
    return _W8A16_STATE["ok"]


class W8A16Linear(nn.Module):
    """Per-output-channel symmetric INT8 weight-only Linear (без bias)."""

    def __init__(self, weight_bf16: torch.Tensor):
        super().__init__()
        w_f32 = weight_bf16.detach().float()
        out_f, in_f = int(w_f32.shape[0]), int(w_f32.shape[1])
        self.in_features = in_f
        self.out_features = out_f
        scales = w_f32.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        w_q = torch.round(w_f32 / scales.unsqueeze(1)).clamp(-127.0, 127.0).to(dtype=torch.int8)
        self.register_buffer("weight_q", w_q.contiguous())
        self.register_buffer("scales", scales.to(dtype=torch.float32).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, self.in_features).to(dtype=torch.bfloat16).contiguous()
        M = int(x_2d.shape[0])
        if 1 <= M <= 8 and (self.in_features % 16 == 0) and x_2d.is_cuda and load_rwkv7_w8a16_cuda(verbose=False):
            y_2d = torch.ops.rwkv7_w8a16.gemv_bf16(x_2d, self.weight_q, self.scales)
        else:
            w_bf = (self.weight_q.to(dtype=torch.bfloat16) * self.scales.to(dtype=torch.bfloat16).unsqueeze(1))
            y_2d = F.linear(x_2d, w_bf)
        return y_2d.view(*orig_shape[:-1], self.out_features).to(dtype=orig_dtype)


@torch.no_grad()
def quantize_rwkv_blocks_w8a16(rwkv_model: nn.Module) -> Dict[str, float]:
    """
    Заменяет 144 матрицы blocks[0..23].{att.{r,k,v,o}, ffn.{key,value}} на W8A16Linear.
    При наличии LoRALinearWrapper предварительно вплавляет LoRA (w_base + B @ A * scaling).
    Очищает кэши CUDA Graph для перезахвата с ядром W8A16.
    """
    assert load_rwkv7_w8a16_cuda(verbose=True), "CUDA-ядро rwkv7_w8a16 недоступно!"
    target_names: Set[str] = {"receptance", "key", "value", "output"}
    n_quant = 0
    saved_bytes = 0

    for block in getattr(rwkv_model, "blocks", []):
        for sub_name in ("att", "ffn"):
            sub = getattr(block, sub_name, None)
            if sub is None:
                continue
            for attr_name, child in list(sub.named_children()):
                if attr_name not in target_names:
                    continue
                if isinstance(child, W8A16Linear):
                    continue
                w_eff = None
                if isinstance(child, nn.Linear) and child.bias is None:
                    w_eff = child.weight.detach()
                elif hasattr(child, "base") and hasattr(child, "lora_A") and hasattr(child, "lora_B"):
                    if getattr(child, "_merged_for_rollout", False):
                        w_eff = child.base.weight.detach()
                    else:
                        w_b = child.base.weight.detach().float()
                        delta = (child.lora_B.detach().float() @ child.lora_A.detach().float()) * float(child.scaling)
                        w_eff = (w_b + delta).to(dtype=child.base.weight.dtype)
                if w_eff is None or (w_eff.shape[1] % 16 != 0):
                    continue
                q_mod = W8A16Linear(w_eff).to(device=w_eff.device)
                setattr(sub, attr_name, q_mod)
                n_quant += 1
                saved_bytes += w_eff.numel()  # 2 байта -> 1 байт

    # Очищаем все кэши CUDA Graph, чтобы они перезахватили новые W8A16Linear
    for cg_attr in ("_cg_cache", "_cg_split_cache", "_cg_unified_cache", "_cg_spec_cache"):
        if hasattr(rwkv_model, cg_attr):
            setattr(rwkv_model, cg_attr, {})

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"quantized_layers": float(n_quant), "vram_saved_gb": saved_bytes / (1024 ** 3)}
