# model.py
import math
import os
import random
import warnings
from typing import Optional, Dict, Tuple, List, Union, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from torch.utils.cpp_extension import load
import torch._dynamo

# =============================================================================
# 1. CUDA KERNEL LOADER (с поддержкой быстрых Ampere-ядер и вспомогательных операций)
# =============================================================================
RWKV7_MODE = os.environ.get("RWKV7_MODE", "bf16")
CHUNK_LEN = 16
HEAD_SIZE = 64
RWKV_CUDA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rwkv_cuda")

def _resolve_kernel_source(path: str) -> str:
    """Разрешает путь к исходным кодам CUDA/C++ в папке rwkv_cuda или корне."""
    if os.path.exists(path):
        return path
    candidate = os.path.join(RWKV_CUDA_DIR, os.path.basename(path))
    if os.path.exists(candidate):
        return candidate
    return path

# Кэш статуса компиляции ядер
_loaded_kernels = {}  # {kernel_name: status (True/False)}
_cuda_kernels = {}    # {head_size: {'loaded': bool, 'op': class}}
_fast_infer_state = {'loaded': False, 'ok': False}
_t1_fused_state = {'loaded': False, 'ok': False}


def load_rwkv7_t1_fused_cuda(verbose: bool = False) -> bool:
    """JIT-компилирует и загружает быстрые T=1 CUDA-ядра rwkv7_t1_fused."""
    if _t1_fused_state['loaded']:
        return _t1_fused_state['ok']
    _t1_fused_state['loaded'] = True
    if not torch.cuda.is_available():
        return False
    cu_path = _resolve_kernel_source("rwkv7_t1_fused.cu")
    cpp_path = _resolve_kernel_source("rwkv7_t1_fused.cpp")
    if not (os.path.exists(cu_path) and os.path.exists(cpp_path)):
        return False
    try:
        major, minor = torch.cuda.get_device_capability()
        arch_flag = f"-arch=sm_{major}{minor}"
        c_flags, cuda_flags = get_compiler_flags([arch_flag])
        load(
            name="rwkv7_t1_fused_lib",
            sources=[cpp_path, cu_path],
            is_python_module=False,
            verbose=verbose,
            extra_cflags=c_flags,
            extra_cuda_cflags=cuda_flags,
        )
        _t1_fused_state['ok'] = hasattr(torch.ops, "rwkv7_t1_fused")
    except Exception as e:
        warnings.warn(f"[RWKV7 T1Fused] Ошибка JIT-компиляции rwkv7_t1_fused: {e}. Fallback на базовые ядра.")
        _t1_fused_state['ok'] = False
    return _t1_fused_state['ok']


def load_rwkv7_fast_infer_cuda(verbose: bool = False) -> bool:
    """JIT-компилирует и загружает быстрое инференс-ядро rwkv7_fast_infer (bf16 I/O + fp32 state + sampling)."""
    if _fast_infer_state['loaded']:
        return _fast_infer_state['ok']
    _fast_infer_state['loaded'] = True
    if not torch.cuda.is_available():
        return False
    cu_path = _resolve_kernel_source("rwkv7_fast_infer.cu")
    cpp_path = _resolve_kernel_source("rwkv7_fast_infer.cpp")
    if not (os.path.exists(cu_path) and os.path.exists(cpp_path)):
        return False
    try:
        major, minor = torch.cuda.get_device_capability()
        arch_flag = f"-arch=sm_{major}{minor}"
        c_flags, cuda_flags = get_compiler_flags([arch_flag, f"-D_N_={HEAD_SIZE}"])
        load(
            name="rwkv7_fast_infer_lib",
            sources=[cpp_path, cu_path],
            is_python_module=False,
            verbose=verbose,
            extra_cflags=c_flags,
            extra_cuda_cflags=cuda_flags,
        )
        _fast_infer_state['ok'] = hasattr(torch.ops, "rwkv7_fast_infer")
    except Exception as e:
        warnings.warn(f"[RWKV7 FastInfer] Ошибка JIT-компиляции rwkv7_fast_infer: {e}. Fallback на PyTorch.")
        _fast_infer_state['ok'] = False
    return _fast_infer_state['ok']

def get_compiler_flags(extra_cuda_defines=None):
    if extra_cuda_defines is None:
        extra_cuda_defines = []
    base_cuda_flags = [
        '-m64',
        '--allow-unsupported-compiler',
        '-res-usage',
        '--use_fast_math',
        '-O3',
        '-Xptxas', '-O3',
        '--extra-device-vectorization'
    ] + extra_cuda_defines

    if os.name == 'nt':  # Windows
        c_flags = [
            '/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH=1',
            '/Zc:preprocessor',
            '/Zc:__cplusplus',
            '/permissive'
        ]
        cuda_flags = base_cuda_flags + [
            '-Xcompiler', '/Zc:preprocessor',
            '-Xcompiler', '/permissive'
        ]
    else:  # Linux
        c_flags = [
            '-O3',
            '-std=c++17'
        ]
        cuda_flags = base_cuda_flags + [
            '-std=c++17'
        ]
    return c_flags, cuda_flags


def _try_load_kernel(kernel_name: str, sources: list) -> Optional[bool]:
    """
    Вспомогательный метод автоматической JIT-компиляции CUDA ядер.
    Возвращает True в случае успеха, None при неудаче (кэширует статус).
    """
    global _loaded_kernels
    if _loaded_kernels.get(kernel_name) is False:
        return None
    if _loaded_kernels.get(kernel_name) is True:
        return True
        
    try:
        import subprocess
        subprocess.run(["ninja", "--version"], capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        warnings.warn(f"[RWKV7 CUDA] ninja не найден. Пропускаем CUDA компиляцию '{kernel_name}'.")
        _loaded_kernels[kernel_name] = False
        return None

    # Проверка наличия исходных файлов на диске (в rwkv_cuda/ или корне)
    resolved_sources = [_resolve_kernel_source(src) for src in sources]
    for src in resolved_sources:
        if not os.path.exists(src):
            _loaded_kernels[kernel_name] = False
            return None

    try:
        c_flags, cuda_flags = get_compiler_flags()
        load(
            name=kernel_name,
            sources=resolved_sources,
            extra_cflags=c_flags,
            extra_cuda_cflags=cuda_flags,
            is_python_module=False,
            verbose=False
        )
        _loaded_kernels[kernel_name] = True
        return True
    except Exception as e:
        warnings.warn(f"[RWKV7 CUDA] Ошибка JIT-компиляции '{kernel_name}': {e}. Fallback на PyTorch.")
        _loaded_kernels[kernel_name] = False
        return None


# =============================================================================
# 2. АВТОГРАД-ОБЕРТКИ И FALLBACK-ОПЕРАЦИИ ДЛЯ ВСПОМОГАТЕЛЬНЫХ СЛОЕВ
# =============================================================================

@torch.jit.script
def tmix_mix6_fallback(
    x: torch.Tensor, x_r: torch.Tensor, x_w: torch.Tensor, 
    x_k: torch.Tensor, x_v: torch.Tensor, x_a: torch.Tensor, x_g: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    last_x = torch.cat([torch.zeros_like(x[:, :1, :]), x[:, :-1, :]], dim=1)
    xx = last_x - x
    mr, mw, mk, mv, ma, mg = [p.view(1, 1, -1) for p in (x_r, x_w, x_k, x_v, x_a, x_g)]
    return (
        x + xx * mr, x + xx * mw, x + xx * mk,
        x + xx * mv, x + xx * ma, x + xx * mg
    )

class _TmixMix6V5Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, x_r, x_w, x_k, x_v, x_a, x_g):
        x_c, x_r_c, x_w_c, x_k_c, x_v_c, x_a_c, x_g_c = [t.contiguous() for t in (x, x_r, x_w, x_k, x_v, x_a, x_g)]
        xr, xw, xk, xv, xa, xg = torch.ops.rwkv7_tmix_mix6_bf16_v5.forward(
            x_c, x_r_c, x_w_c, x_k_c, x_v_c, x_a_c, x_g_c
        )
        ctx.save_for_backward(x_c, x_r_c, x_w_c, x_k_c, x_v_c, x_a_c, x_g_c)
        return xr, xw, xk, xv, xa, xg

    @staticmethod
    def backward(ctx, grad_xr, grad_xw, grad_xk, grad_xv, grad_xa, grad_xg):
        x, x_r, x_w, x_k, x_v, x_a, x_g = ctx.saved_tensors
        grad_x, grad_x_r, grad_x_w, grad_x_k, grad_x_v, grad_x_a, grad_x_g = torch.ops.rwkv7_tmix_mix6_bf16_v5.backward(
            grad_xr.contiguous(), grad_xw.contiguous(), grad_xk.contiguous(),
            grad_xv.contiguous(), grad_xa.contiguous(), grad_xg.contiguous(),
            x, x_r, x_w, x_k, x_v, x_a, x_g
        )
        return grad_x, grad_x_r, grad_x_w, grad_x_k, grad_x_v, grad_x_a, grad_x_g

@torch._dynamo.disable
def RWKV7_TMIX_MIX6_BF16_V5_CUDA(x, x_r, x_w, x_k, x_v, x_a, x_g):
    use_cuda = (
        _try_load_kernel("rwkv7_tmix_mix6_bf16_v5", ["rwkv7_tmix_mix6_bf16_v5.cu", "rwkv7_tmix_mix6_bf16_v5.cpp"]) is not None
        and x.is_cuda and hasattr(torch.ops, "rwkv7_tmix_mix6_bf16_v5")
    )
    if use_cuda:
        x, x_r, x_w, x_k, x_v, x_a, x_g = [t.to(dtype=torch.bfloat16) for t in (x, x_r, x_w, x_k, x_v, x_a, x_g)]
        return _TmixMix6V5Fn.apply(x, x_r.squeeze(), x_w.squeeze(), x_k.squeeze(), x_v.squeeze(), x_a.squeeze(), x_g.squeeze())
    else:
        return tmix_mix6_fallback(x, x_r, x_w, x_k, x_v, x_a, x_g)


@torch.jit.script
def tmix_kk_pre_fallback(k, k_k, a, k_a, head_size: int):
    B, T, C = k.shape
    H = C // head_size
    u = k * k_k
    u_groups = u.view(B, T, H, head_size)
    norm = torch.sqrt(u_groups.pow(2).sum(dim=-1) + 1e-12)
    inv_d = 1.0 / norm
    new_k = k * (1.0 + (a - 1.0) * k_a)
    inv_d_exp = inv_d.unsqueeze(-1).expand(B, T, H, head_size).reshape(B, T, C)
    kk = u * inv_d_exp
    neg_kk = -kk
    kka = kk * a
    return new_k, neg_kk, kka

class _TmixKkPreLayerV5Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, k_k, a, k_a, head_size):
        k_c, k_k_c, a_c, k_a_c = [t.contiguous() for t in (k, k_k, a, k_a)]
        new_k, neg_kk, kka, inv_d = torch.ops.rwkv7_tmix_kk_pre_bf16_v5.forward(k_c, k_k_c, a_c, k_a_c, head_size)
        ctx.save_for_backward(k_c, k_k_c, a_c, k_a_c, inv_d)
        ctx.head_size = head_size
        return new_k, neg_kk, kka

    @staticmethod
    def backward(ctx, grad_new_k, grad_neg_kk, grad_kka):
        k, k_k, a, k_a, inv_d = ctx.saved_tensors
        head_size = ctx.head_size
        grad_k, grad_k_k, grad_a, grad_k_a = torch.ops.rwkv7_tmix_kk_pre_bf16_v5.backward(
            grad_new_k.contiguous(), grad_neg_kk.contiguous(), grad_kka.contiguous(),
            k, k_k, a, k_a, inv_d, head_size
        )
        return grad_k, grad_k_k, grad_a, grad_k_a, None

@torch._dynamo.disable
def RWKV7_TMIX_KK_PRE_BF16_V5_CUDA(k, k_k, a, k_a, head_size):
    use_cuda = (
        _try_load_kernel("rwkv7_tmix_kk_pre_bf16_v5", ["rwkv7_tmix_kk_pre_bf16_v5.cu", "rwkv7_tmix_kk_pre_bf16_v5.cpp"]) is not None
        and k.is_cuda and hasattr(torch.ops, "rwkv7_tmix_kk_pre_bf16_v5")
    )
    if use_cuda:
        k, k_k, a, k_a = [t.to(dtype=torch.bfloat16) for t in (k, k_k, a, k_a)]
        return _TmixKkPreLayerV5Fn.apply(k, k_k.squeeze(), a, k_a.squeeze(), head_size)
    else:
        return tmix_kk_pre_fallback(k, k_k, a, k_a, head_size)


@torch.jit.script
def tmix_vres_gate_fallback(v: torch.Tensor, v_first: torch.Tensor, v0: torch.Tensor, v12: torch.Tensor) -> torch.Tensor:
    gate = torch.sigmoid(v0 + v12)
    return v + (v_first - v) * gate

class _TmixVresGateLayerV1Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, v_first, v0, v12):
        v_c, v_first_c, v0_c, v12_c = [t.contiguous() for t in (v, v_first, v0, v12)]
        out = torch.ops.rwkv7_tmix_vres_gate_bf16_v1.forward(v_c, v_first_c, v0_c, v12_c)
        ctx.save_for_backward(v_c, v_first_c, v0_c, v12_c)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        v, v_first, v0, v12 = ctx.saved_tensors
        grad_v, grad_v_first, grad_pre = torch.ops.rwkv7_tmix_vres_gate_bf16_v1.backward(
            grad_out.contiguous(), v, v_first, v0, v12
        )
        grad_v0 = grad_pre.sum(dim=(0, 1), keepdim=True)
        grad_v12 = grad_pre.to(dtype=torch.bfloat16)
        return grad_v, grad_v_first, grad_v0, grad_v12

@torch._dynamo.disable
def RWKV7_TMIX_VRES_GATE_BF16_V1_CUDA(v, v_first, v0, v12):
    use_cuda = (
        _try_load_kernel("rwkv7_tmix_vres_gate_bf16_v1", ["rwkv7_tmix_vres_gate_bf16_v1.cu", "rwkv7_tmix_vres_gate_bf16_v1.cpp"]) is not None
        and v.is_cuda and hasattr(torch.ops, "rwkv7_tmix_vres_gate_bf16_v1")
    )
    if use_cuda:
        v, v_first, v0, v12 = [t.to(dtype=torch.bfloat16) for t in (v, v_first, v0, v12)]
        return _TmixVresGateLayerV1Fn.apply(v, v_first, v0.squeeze(), v12)
    else:
        return tmix_vres_gate_fallback(v, v_first, v0.squeeze(), v12)


@torch.jit.script
def tmix_a_gate_fallback(a0: torch.Tensor, a12: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(a0 + a12)

class _TmixAGateLayerFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a0, a12):
        a0_c, a12_c = a0.contiguous(), a12.contiguous()
        out = torch.ops.rwkv7_tmix_a_gate_bf16.forward(a0_c, a12_c)
        ctx.save_for_backward(a0_c, a12_c)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        a0, a12 = ctx.saved_tensors
        grad_a0, grad_a12 = torch.ops.rwkv7_tmix_a_gate_bf16.backward(grad_out.contiguous(), a0, a12)
        return grad_a0, grad_a12

@torch._dynamo.disable
def RWKV7_TMIX_A_GATE_BF16_CUDA(a0, a12):
    use_cuda = (
        _try_load_kernel("rwkv7_tmix_a_gate_bf16", ["rwkv7_tmix_a_gate_bf16.cu", "rwkv7_tmix_a_gate_bf16.cpp"]) is not None
        and a0.is_cuda and hasattr(torch.ops, "rwkv7_tmix_a_gate_bf16")
    )
    if use_cuda:
        a0, a12 = a0.to(dtype=torch.bfloat16), a12.to(dtype=torch.bfloat16)
        return _TmixAGateLayerFn.apply(a0.squeeze(), a12)
    else:
        return tmix_a_gate_fallback(a0.squeeze(), a12)


@torch.jit.script
def tmix_lnx_rkvres_xg_fallback(x, r, k, v, r_k, weight, bias, g, head_size: int):
    B, T, C = x.shape
    H = C // head_size
    x_2d = x.reshape(B * T, C)
    x_norm = F.group_norm(x_2d, H, weight, bias, eps=64e-5).view(B, T, C)
    r_g = r.view(B, T, H, head_size)
    k_g = k.view(B, T, H, head_size)
    r_k_exp = r_k.unsqueeze(0).unsqueeze(0)
    scale = (r_g * k_g * r_k_exp).sum(dim=-1)
    scale_exp = scale.unsqueeze(-1).expand(B, T, H, head_size).reshape(B, T, C)
    return (x_norm + scale_exp * v) * g

class _TmixLnxRkvresXgV1Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, k, v, r_k, weight, bias, g):
        x_c, r_c, k_c, v_c, r_k_c, weight_c, bias_c, g_c = [t.contiguous() for t in (x, r, k, v, r_k, weight, bias, g)]
        xg, mean, rstd = torch.ops.rwkv7_tmix_lnx_rkvres_xg_bf16_v1.forward(
            x_c, r_c, k_c, v_c, r_k_c, weight_c, bias_c, g_c
        )
        ctx.save_for_backward(x_c, r_c, k_c, v_c, r_k_c, weight_c, bias_c, g_c, mean, rstd)
        return xg

    @staticmethod
    def backward(ctx, grad_xg):
        x, r, k, v, r_k, weight, bias, g, mean, rstd = ctx.saved_tensors
        grad_x, grad_r, grad_k, grad_v, grad_r_k, grad_weight, grad_bias, grad_g = torch.ops.rwkv7_tmix_lnx_rkvres_xg_bf16_v1.backward(
            grad_xg.contiguous(), x, r, k, v, r_k, weight, bias, g, mean, rstd
        )
        return grad_x, grad_r, grad_k, grad_v, grad_r_k, grad_weight, grad_bias, grad_g

@torch._dynamo.disable
def RWKV7_TMIX_LNX_RKVRES_XG_BF16_V1_CUDA(x, r, k, v, r_k, weight, bias, g):
    use_cuda = (
        _try_load_kernel("rwkv7_tmix_lnx_rkvres_xg_bf16_v1", ["rwkv7_tmix_lnx_rkvres_xg_bf16_v1.cu", "rwkv7_tmix_lnx_rkvres_xg_bf16_v1.cpp"]) is not None
        and x.is_cuda and hasattr(torch.ops, "rwkv7_tmix_lnx_rkvres_xg_bf16_v1")
    )
    if use_cuda:
        x, r, k, v, r_k, weight, bias, g = [t.to(dtype=torch.bfloat16) for t in (x, r, k, v, r_k, weight, bias, g)]
        return _TmixLnxRkvresXgV1Fn.apply(x, r, k, v, r_k, weight, bias, g)
    else:
        H = r_k.shape[0]
        head_size = x.shape[-1] // H
        return tmix_lnx_rkvres_xg_fallback(x, r, k, v, r_k, weight, bias, g, head_size)


# =============================================================================
# 3. УЛЬТРА-БЫСТРОЕ ПЛИТОЧНОЕ AMPERE ЯДРО WKV (RWKV-7 CORE)
# =============================================================================

def _make_rwkv7_cuda_op(kernel_name: str, head_size: int):
    ops = getattr(torch.ops, kernel_name)

    class _Op(torch.autograd.Function):
        @staticmethod
        def forward(ctx, r, w, k, v, a, b, init_state=None):
            ctx.orig_dtype = r.dtype
            B, T, HN = r.shape
            H = HN // head_size
            N = head_size
            
            r_4d = r.view(B, T, H, N).to(dtype=torch.bfloat16).contiguous()
            w_4d = w.view(B, T, H, N).to(dtype=torch.bfloat16).contiguous()
            k_4d = k.view(B, T, H, N).to(dtype=torch.bfloat16).contiguous()
            v_4d = v.view(B, T, H, N).to(dtype=torch.bfloat16).contiguous()
            a_4d = a.view(B, T, H, N).to(dtype=torch.bfloat16).contiguous()
            b_4d = b.view(B, T, H, N).to(dtype=torch.bfloat16).contiguous()
            
            # Новое Ampere-ядро принимает bfloat16 состояние БЕЗ транспонирования
            if init_state is None:
                init_state_passed = torch.zeros(B, H, N, N, dtype=torch.bfloat16, device=r.device).contiguous()
            else:
                init_state_passed = init_state.to(dtype=torch.bfloat16, device=r.device).contiguous()
            
            if T % CHUNK_LEN != 0:
                pad_len = CHUNK_LEN - (T % CHUNK_LEN)
                r_4d = F.pad(r_4d, (0, 0, 0, 0, 0, pad_len)).contiguous()
                w_4d = F.pad(w_4d, (0, 0, 0, 0, 0, pad_len)).contiguous()
                k_4d = F.pad(k_4d, (0, 0, 0, 0, 0, pad_len)).contiguous()
                v_4d = F.pad(v_4d, (0, 0, 0, 0, 0, pad_len)).contiguous()
                a_4d = F.pad(a_4d, (0, 0, 0, 0, 0, pad_len)).contiguous()
                b_4d = F.pad(b_4d, (0, 0, 0, 0, 0, pad_len)).contiguous()
                T_padded = T + pad_len
            else:
                pad_len = 0
                T_padded = T
            
            y_4d = torch.empty_like(v_4d)
            s = torch.empty(B, H, T_padded // CHUNK_LEN, N, N, dtype=torch.bfloat16, device=r.device)
            s_final = torch.empty(B, H, N, N, dtype=torch.bfloat16, device=r.device)
            sa_dummy = torch.empty(0, dtype=torch.bfloat16, device=r.device)
            
            ops.forward(r_4d, w_4d, k_4d, v_4d, a_4d, b_4d, y_4d, s, sa_dummy, init_state_passed, s_final)
            
            ctx.save_for_backward(r_4d, w_4d, k_4d, v_4d, a_4d, b_4d, s, init_state_passed)
            ctx.pad_len = pad_len
            ctx.HN = HN
            ctx.orig_T = T
            ctx.head_size = head_size
            
            out_4d = y_4d[:, :T]
            out = out_4d.reshape(B, T, HN)
            
            return out.to(dtype=ctx.orig_dtype), s_final.clone().to(dtype=ctx.orig_dtype)
        
        @staticmethod
        def backward(ctx, dy, d_state=None):
            r_4d, w_4d, k_4d, v_4d, a_4d, b_4d, s, init_state_passed = ctx.saved_tensors
            pad_len = ctx.pad_len
            HN = ctx.HN
            T = ctx.orig_T
            head_size = ctx.head_size
            B, T_padded, H, N = r_4d.shape
            
            dy_4d = dy.view(B, T, H, N).to(dtype=torch.bfloat16).contiguous()
            if pad_len > 0:
                dy_4d = F.pad(dy_4d, (0, 0, 0, 0, 0, pad_len)).contiguous()
            
            dr_4d = torch.empty_like(r_4d)
            dw_4d = torch.empty_like(w_4d)
            dk_4d = torch.empty_like(k_4d)
            dv_4d = torch.empty_like(v_4d)
            da_4d = torch.empty_like(a_4d)
            db_4d = torch.empty_like(b_4d)
            
            d_init_state_4d = torch.zeros(B, H, N, N, dtype=torch.bfloat16, device=r_4d.device)
            d_state_passed = d_state.contiguous().to(dtype=torch.bfloat16) if d_state is not None else torch.zeros(B, H, N, N, dtype=torch.bfloat16, device=r_4d.device)
            sa_dummy = torch.empty(0, dtype=torch.bfloat16, device=r_4d.device)
            
            ops.backward(
                r_4d, w_4d, k_4d, v_4d, a_4d, b_4d, dy_4d, s, sa_dummy, 
                dr_4d, dw_4d, dk_4d, dv_4d, da_4d, db_4d, d_init_state_4d, d_state_passed
            )
            
            if pad_len > 0:
                dr_4d = dr_4d[:, :-pad_len]
                dw_4d = dw_4d[:, :-pad_len]
                dk_4d = dk_4d[:, :-pad_len]
                dv_4d = dv_4d[:, :-pad_len]
                da_4d = da_4d[:, :-pad_len]
                db_4d = db_4d[:, :-pad_len]
                
            dr = dr_4d.reshape(B, T, HN).to(dtype=ctx.orig_dtype)
            dw = dw_4d.reshape(B, T, HN).to(dtype=ctx.orig_dtype)
            dk = dk_4d.reshape(B, T, HN).to(dtype=ctx.orig_dtype)
            dv = dv_4d.reshape(B, T, HN).to(dtype=ctx.orig_dtype)
            da = da_4d.reshape(B, T, HN).to(dtype=ctx.orig_dtype)
            db = db_4d.reshape(B, T, HN).to(dtype=ctx.orig_dtype)
            
            d_init_state = d_init_state_4d.clone().to(dtype=ctx.orig_dtype) if ctx.needs_input_grad[6] else None
            return dr, dw, dk, dv, da, db, d_init_state

    return _Op


def _load_rwkv7_cuda_for_head_size(head_size: int, verbose: bool = True):
    global _cuda_kernels
    if head_size not in _cuda_kernels:
        _cuda_kernels[head_size] = {'loaded': False, 'op': None}
    if _cuda_kernels[head_size]['loaded']:
        return _cuda_kernels[head_size]['op']
    
    if RWKV7_MODE != "bf16" or not torch.cuda.is_available():
        _cuda_kernels[head_size]['loaded'] = True
        return None
    
    try:
        import subprocess
        result = subprocess.run(["ninja", "--version"], capture_output=True, text=True)
        ninja_ver = result.stdout.strip()
    except FileNotFoundError:
        warnings.warn("[RWKV7 CUDA] ninja НЕ установлен. JIT будет медленным.")
        _cuda_kernels[head_size]['loaded'] = True
        return None
    
    # Путь к ультра-быстрому плиточному ядру Ampere (в rwkv_cuda/ или корне)
    cu_path = _resolve_kernel_source("rwkv7_ampere_core.cu")
    if head_size == 64:
        kernel_name = "rwkv7_new"
        cpp_path = _resolve_kernel_source("rwkv7_new_wrapper.cpp")
    elif head_size == 32:
        kernel_name = "rwkv7_new_h32"
        cpp_path = _resolve_kernel_source("rwkv7_new_h32_wrapper.cpp")
    else:
        _cuda_kernels[head_size]['loaded'] = True
        return None
    
    if not os.path.exists(cpp_path) or not os.path.exists(cu_path):
        _cuda_kernels[head_size]['loaded'] = True
        return None
    
    try:
        flags = [
            '-m64',
            '-arch=sm_80',  # Универсальная база архитектуры Ampere+
            '--allow-unsupported-compiler',
            '-res-usage',
            f'-D_N_={head_size}',
            f"-D_CHUNK_LEN_={CHUNK_LEN}",
            f"-D_C_={head_size}",
            "--use_fast_math",
            "-O3",
            "-Xptxas", "-O3",
            "--extra-device-vectorization"
        ]
        
        if os.name == 'nt':  # Windows
            c_flags = [
                '/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH=1',
                '/Zc:preprocessor',
                '/Zc:__cplusplus',
                '/permissive'
            ]
            cuda_flags = flags + ["-Xcompiler", "/Zc:preprocessor", "-Xcompiler", "/permissive"]
        else:  # Linux
            c_flags = [
                '-O3',
                '-std=c++17'
            ]
            cuda_flags = flags + [
                '-std=c++17'
            ]
            
        load(
            name=kernel_name + "_lib",
            sources=[cu_path, cpp_path],
            is_python_module=False,
            verbose=verbose,
            extra_cflags=c_flags,
            extra_cuda_cflags=cuda_flags
        )
        
        _cuda_kernels[head_size]['op'] = _make_rwkv7_cuda_op(kernel_name, head_size)
        _cuda_kernels[head_size]['loaded'] = True
    except Exception as e:
        warnings.warn(f"[RWKV7 CUDA] Ошибка компиляции основного ядра '{kernel_name}': {e}. JIT-fallback.")
        _cuda_kernels[head_size]['op'] = None
        _cuda_kernels[head_size]['loaded'] = True
    
    return _cuda_kernels[head_size]['op']


@torch._dynamo.disable
def rwkv7_op(r, w, k, v, a, b, state=None, head_size=None, force_jit: bool = False, inplace_state: bool = False):
    B, T, C = r.shape
    if head_size is None:
        head_size = HEAD_SIZE
    H = C // head_size
    N = head_size

    # Ультра-быстрый путь инференса (без градиентов): BF16 I/O + FP32 state, работает для любых T >= 1 и B >= 1
    if (
        (not r.requires_grad)
        and (not torch.is_grad_enabled())
        and r.is_cuda
        and N == 64
        and (not force_jit)
        and load_rwkv7_fast_infer_cuda(verbose=False)
    ):
        orig_dtype = r.dtype
        r_bf = r.to(dtype=torch.bfloat16).contiguous()
        w_bf = w.to(dtype=torch.bfloat16).contiguous()
        k_bf = k.to(dtype=torch.bfloat16).contiguous()
        v_bf = v.to(dtype=torch.bfloat16).contiguous()
        a_bf = a.to(dtype=torch.bfloat16).contiguous()
        b_bf = b.to(dtype=torch.bfloat16).contiguous()
        if state is None:
            st_f32 = torch.zeros((B, H, 64, 64), dtype=torch.float32, device=r.device)
        elif inplace_state and state.dtype == torch.float32 and state.is_contiguous():
            st_f32 = state
        else:
            st_f32 = state.to(dtype=torch.float32, device=r.device).clone().contiguous()
        y_bf = torch.empty((B, T, C), dtype=torch.bfloat16, device=r.device)
        if T == 1 and load_rwkv7_t1_fused_cuda(verbose=False):
            torch.ops.rwkv7_t1_fused.wkv7_infer_t1_fast(st_f32, r_bf, w_bf, k_bf, v_bf, a_bf, b_bf, y_bf)
        else:
            torch.ops.rwkv7_fast_infer.forward(st_f32, r_bf, w_bf, k_bf, v_bf, a_bf, b_bf, y_bf)
        return y_bf.to(dtype=orig_dtype), st_f32

    cuda_op = _load_rwkv7_cuda_for_head_size(head_size, verbose=False)
    # Плиточное CUDA-ядро Ampere имеет размер тайла CHUNK_LEN=16.
    # Его можно использовать только если длина последовательности T кратна 16 (например, при обучении с чанками 128).
    # При T % 16 != 0 (включая инференс токен-за-токеном с T=1) паддинг стирает рекуррентное состояние затуханием,
    # поэтому используется математически точный PyTorch forward.
    can_cuda = (cuda_op is not None and r.is_cuda and RWKV7_MODE == "bf16" and not force_jit and T >= CHUNK_LEN)

    if can_cuda:
        orig_dtype = r.dtype
        T_cuda = (T // CHUNK_LEN) * CHUNK_LEN
        T_rem = T - T_cuda
        r_c, w_c, k_c, v_c, a_c, b_c = [t[:, :T_cuda].to(torch.bfloat16) for t in (r, w, k, v, a, b)]
        st_c = state.to(dtype=torch.bfloat16, device=r.device).contiguous() if state is not None else None
        out_c, mid_state = cuda_op.apply(r_c, w_c, k_c, v_c, a_c, b_c, st_c)
        if T_rem == 0:
            return out_c.to(orig_dtype), mid_state.to(orig_dtype)
        r_t, w_t, k_t, v_t, a_t, b_t = [t[:, T_cuda:].view(B, T_rem, H, N) for t in (r, w, k, v, a, b)]
        out_t, final_state = rwkv7_pytorch_forward(
            r_t, w_t, k_t, v_t, a_t, b_t, mid_state.to(orig_dtype), T_rem, H, N
        )
        return torch.cat([out_c.to(orig_dtype), out_t.view(B, T_rem, C)], dim=1), final_state
    else:
        r_4d, w_4d, k_4d, v_4d, a_4d, b_4d = [t.view(B, T, H, N) for t in (r, w, k, v, a, b)]
        out_4d, final_state = rwkv7_pytorch_forward(r_4d, w_4d, k_4d, v_4d, a_4d, b_4d, state, T, H, N)
        return out_4d.view(B, T, C), final_state


# =============================================================================
# 4. МАТЕМАТИЧЕСКИ ТОЧНЫЙ JIT FALLBACK ДЛЯ WKV КОР
# =============================================================================

def rwkv7_pytorch_forward(
    r: torch.Tensor,                # [B, T, H, N]
    w: torch.Tensor,                # [B, T, H, N]
    k: torch.Tensor,                # [B, T, H, N]
    v: torch.Tensor,                # [B, T, H, N]
    a: torch.Tensor,                # [B, T, H, N]
    b: torch.Tensor,                # [B, T, H, N]
    state: Optional[torch.Tensor],  # [B, H, N, N]
    T: int, H: int, N: int
) -> tuple[torch.Tensor, torch.Tensor]:
    B = r.shape[0]
    orig_dtype = r.dtype
    # При инференсе (без градиентов) аккумуляторы состояния считаем в float32 для защиты от деградации памяти
    acc_dtype = torch.float32 if not r.requires_grad else orig_dtype
    current_state = (
        torch.zeros(B, H, N, N, dtype=acc_dtype, device=r.device)
        if state is None else state.to(dtype=acc_dtype).clone()
    )
    r_acc, w_acc, k_acc, v_acc, a_acc, b_acc = [t.to(acc_dtype) for t in (r, w, k, v, a, b)]

    W_SCALE = -0.6065306597
    if T == 1:
        w_sig = torch.sigmoid(w_acc[:, 0])
        decay = torch.exp(W_SCALE * w_sig).unsqueeze(-2)  # [B, H, 1, N]
        sa = torch.matmul(current_state, a_acc[:, 0].unsqueeze(-1))  # [B, H, N, 1]
        current_state = (
            current_state * decay
            + sa * b_acc[:, 0].unsqueeze(-2)
            + v_acc[:, 0].unsqueeze(-1) * k_acc[:, 0].unsqueeze(-2)
        )
        out_t = torch.matmul(current_state, r_acc[:, 0].unsqueeze(-1)).squeeze(-1)
        return out_t.unsqueeze(1).to(orig_dtype), current_state

    out_list = []
    for t in range(T):
        w_sig = torch.sigmoid(w_acc[:, t])
        decay = torch.exp(W_SCALE * w_sig).unsqueeze(-2)  # [B, H, 1, N]

        vk = v_acc[:, t].unsqueeze(-1) * k_acc[:, t].unsqueeze(-2)
        ab = a_acc[:, t].unsqueeze(-1) * b_acc[:, t].unsqueeze(-2)

        current_state = current_state * decay + torch.matmul(current_state, ab) + vk
        out_t = torch.matmul(current_state, r_acc[:, t].unsqueeze(-1)).squeeze(-1)
        out_list.append(out_t)

    out = torch.stack(out_list, dim=1).to(orig_dtype)
    return out, current_state


# =============================================================================
# 5. ЧИСТЫЕ БЛОКИ RWKV-7a С ИНТЕГРАЦИЕЙ БЫСТРЫХ ОПЕРАЦИЙ
# =============================================================================

class RWKV7aTimeMix(nn.Module):
    def __init__(self, embed_dim: int, layer_id: int, num_layers: int, head_size: int, d_decay: int, d_aaa: int, d_mv: int, d_gate: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.layer_id = layer_id
        self.head_size = head_size
        self.n_head = embed_dim // head_size
        C = embed_dim
        H = self.n_head
        N = head_size
        
        self.x_r = nn.Parameter(torch.empty(C))
        self.x_w = nn.Parameter(torch.empty(C))
        self.x_k = nn.Parameter(torch.empty(C))
        self.x_v = nn.Parameter(torch.empty(C))
        self.x_a = nn.Parameter(torch.empty(C))
        self.x_g = nn.Parameter(torch.empty(C))
        
        self.w0 = nn.Parameter(torch.empty(C))
        self.w1 = nn.Parameter(torch.empty(C, d_decay))
        self.w2 = nn.Parameter(torch.empty(d_decay, C))
        
        self.a0 = nn.Parameter(torch.empty(C))
        self.a1 = nn.Parameter(torch.empty(C, d_aaa))
        self.a2 = nn.Parameter(torch.empty(d_aaa, C))
        
        self.v0 = nn.Parameter(torch.empty(C))
        self.v1 = nn.Parameter(torch.empty(C, d_mv))
        self.v2 = nn.Parameter(torch.empty(d_mv, C))
        
        self.g1 = nn.Parameter(torch.empty(C, d_gate))
        self.g2 = nn.Parameter(torch.empty(d_gate, C))
        
        self.k_k = nn.Parameter(torch.empty(C))
        self.k_a = nn.Parameter(torch.empty(C))
        self.r_k = nn.Parameter(torch.empty(H, N))
        
        self.receptance = nn.Linear(C, C, bias=False)
        self.key = nn.Linear(C, C, bias=False)
        self.value = nn.Linear(C, C, bias=False)
        self.output = nn.Linear(C, C, bias=False)
        self.ln_x = nn.GroupNorm(H, C, eps=64e-5)

    def forward(self, x, v_first, state=None, ds_msh=None, calm_cue=None):
        B, T, C = x.shape
        H, N = self.n_head, self.head_size
        
        if state is None:
            last_x = torch.zeros((B, 1, C), dtype=x.dtype, device=x.device)
            init_att = None
        else:
            last_x = state['shift']
            init_att = state['att']
            
        # 1. Временной сдвиг: при T==1 fused CUDA-ядро (1 лаунч вместо 13)
        if T == 1 and state is not None:
            if (
                not torch.is_grad_enabled()
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and last_x.dtype == torch.bfloat16
                and self.x_r.dtype == torch.bfloat16
                and load_rwkv7_t1_fused_cuda(verbose=False)
            ):
                xr, xw, xk, xv, xa, xg = torch.ops.rwkv7_t1_fused.tmix_shift_mix6_t1(
                    x.contiguous(), last_x.contiguous(),
                    self.x_r.view(-1), self.x_w.view(-1), self.x_k.view(-1),
                    self.x_v.view(-1), self.x_a.view(-1), self.x_g.view(-1),
                )
            else:
                xx = last_x - x
                xr = x + xx * self.x_r
                xw = x + xx * self.x_w
                xk = x + xx * self.x_k
                xv = x + xx * self.x_v
                xa = x + xx * self.x_a
                xg = x + xx * self.x_g
        else:
            x_ext = torch.cat([last_x, x], dim=1)
            xr, xw, xk, xv, xa, xg = RWKV7_TMIX_MIX6_BF16_V5_CUDA(
                x_ext, self.x_r, self.x_w, self.x_k, self.x_v, self.x_a, self.x_g
            )
            xr, xw, xk, xv, xa, xg = xr[:, 1:], xw[:, 1:], xk[:, 1:], xv[:, 1:], xa[:, 1:], xg[:, 1:]
        
        r = self.receptance(xr)
        w = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        if ds_msh is not None and not getattr(ds_msh, "_w_folded", False):
            w = ds_msh.apply_ds_msh_to_w(self.layer_id, w)
        k = self.key(xk)
        v = self.value(xv)
        
        # 2. Быстрое вычисление a-gate
        a12 = (xa @ self.a1) @ self.a2
        a = RWKV7_TMIX_A_GATE_BF16_CUDA(self.a0, a12)
        
        g = torch.sigmoid(xg @ self.g1) @ self.g2
        
        # 3. Быстрая пре-нормализация ключей k
        if N != 64:
            new_k, neg_kk, kka = tmix_kk_pre_fallback(k, self.k_k, a, self.k_a, N)
        else:
            new_k, neg_kk, kka = RWKV7_TMIX_KK_PRE_BF16_V5_CUDA(k, self.k_k, a, self.k_a, N)
        
        # 4. Быстрый перенос скрытого состояния v (state transfer) + CALM-Router
        if self.layer_id == 0:
            v_first = v
        else:
            v12 = (xv @ self.v1) @ self.v2
            v = RWKV7_TMIX_VRES_GATE_BF16_V1_CUDA(v, v_first, self.v0, v12)
        if ds_msh is not None and calm_cue is not None:
            v = ds_msh.apply_calm_to_v(self.layer_id, x, calm_cue, v)
            
        # 5. Вычисление основного оператора внимания
        spec_out_buf = getattr(self, "_spec_out_states_buf", None)
        if spec_out_buf is not None and init_att is not None and load_rwkv7_t1_fused_cuda(verbose=False):
            y_bf = torch.empty((B, T, C), dtype=torch.bfloat16, device=r.device)
            torch.ops.rwkv7_t1_fused.wkv7_infer_spec_save_states(
                init_att, r.to(torch.bfloat16).contiguous(), w.to(torch.bfloat16).contiguous(),
                new_k.to(torch.bfloat16).contiguous(), v.to(torch.bfloat16).contiguous(),
                neg_kk.to(torch.bfloat16).contiguous(), kka.to(torch.bfloat16).contiguous(),
                y_bf, spec_out_buf,
            )
            y = y_bf.to(dtype=r.dtype)
            final_att = spec_out_buf[-1]
        else:
            y, final_att = rwkv7_op(
                r, w, new_k, v, neg_kk, kka, state=init_att, head_size=N,
                inplace_state=getattr(self, "_inplace_wkv", False),
            )
        
        # 6. Групповая нормировка и рекуррентная коррекция в едином быстром ядре
        if N != 64:
            xg_out = tmix_lnx_rkvres_xg_fallback(y, r, new_k, v, self.r_k, self.ln_x.weight, self.ln_x.bias, g, N)
        elif (
            T == 1
            and not torch.is_grad_enabled()
            and y.is_cuda
            and y.dtype == torch.bfloat16
            and self.ln_x.weight.dtype == torch.bfloat16
            and load_rwkv7_t1_fused_cuda(verbose=False)
        ):
            xg_out = torch.ops.rwkv7_t1_fused.tmix_lnx_rkvres_xg_t1(
                y.contiguous(), r.contiguous(), new_k.contiguous(), v.contiguous(),
                self.r_k.contiguous(), self.ln_x.weight.contiguous(), self.ln_x.bias.contiguous(), g.contiguous(),
            )
        else:
            xg_out = RWKV7_TMIX_LNX_RKVRES_XG_BF16_V1_CUDA(y, r, new_k, v, self.r_k, self.ln_x.weight, self.ln_x.bias, g)
        
        next_state = {
            'shift': x[:, -1:, :].clone(),
            'att': final_att
        }
        return self.output(xg_out), v_first, next_state

    def write_virtual_tokens(
        self,
        x_virt: torch.Tensor,
        v_first: Optional[torch.Tensor],
        init_att: torch.Tensor,
        w_preserve_shift: torch.Tensor,
        v_scale: torch.Tensor,
        a_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Способ 4А: записывает K=16 виртуальных латентных токенов напрямую в матрицу состояния S_l
        через родные проекции RWKV-7 (W_k, W_v, W_w, W_a + Ampere-ядро rwkv7_op),
        не изменяя shift реального токена и защищая текущее состояние S_l сдвигом w_preserve_shift.
        """
        B, T, C = x_virt.shape
        N = self.head_size
        zero_first = torch.zeros((B, 1, C), dtype=x_virt.dtype, device=x_virt.device)
        shifted = torch.cat([zero_first, x_virt[:, :-1, :]], dim=1) if T > 1 else zero_first
        xx = shifted - x_virt

        xw = x_virt + xx * self.x_w
        xk = x_virt + xx * self.x_k
        xv = x_virt + xx * self.x_v
        xa = x_virt + xx * self.x_a

        w = self.w0 + torch.tanh(xw @ self.w1) @ self.w2 - w_preserve_shift.to(dtype=x_virt.dtype)
        k = self.key(xk)
        v = self.value(xv)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2) * a_scale.to(dtype=x_virt.dtype)

        H = C // N
        u_kk = (k * self.k_k).view(B, T, H, N)
        inv_d = torch.rsqrt(u_kk.float().pow(2).sum(dim=-1, keepdim=True) + 1e-12).to(dtype=k.dtype)
        kk = (u_kk * inv_d).reshape(B, T, C)
        new_k = k * (1.0 + (a - 1.0) * self.k_a)
        neg_kk = -kk
        kka = kk * a

        if self.layer_id == 0 or v_first is None:
            v_first_out = v
        else:
            v12 = (xv @ self.v1) @ self.v2
            v = v + (v_first - v) * torch.sigmoid(self.v0 + v12)
            v_first_out = v_first

        v_eff = v * v_scale.to(dtype=v.dtype)
        dummy_r = new_k.detach() * 0.0
        _, final_att = rwkv7_op(
            dummy_r, w, new_k, v_eff, neg_kk, kka,
            state=init_att,
            head_size=N,
            inplace_state=False,
        )
        return final_att, v_first_out


class RWKV7aChannelMix(nn.Module):
    def __init__(self, embed_dim: int, layer_id: int, vocab_size: int, dim_ffn: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.layer_id = layer_id
        C = embed_dim
        
        self.x_k = nn.Parameter(torch.empty(C))
        self.key = nn.Linear(C, dim_ffn, bias=False)
        self.value = nn.Linear(dim_ffn, C, bias=False)

    def forward(self, x, idx=None, state=None):
        B, T, C = x.shape
        
        if state is None:
            last_x = torch.zeros((B, 1, C), dtype=x.dtype, device=x.device)
        else:
            last_x = state['shift']
            
        if (
            T == 1
            and state is not None
            and not torch.is_grad_enabled()
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and last_x.dtype == torch.bfloat16
            and self.x_k.dtype == torch.bfloat16
            and load_rwkv7_t1_fused_cuda(verbose=False)
        ):
            k = torch.ops.rwkv7_t1_fused.cmix_shift_t1(x.contiguous(), last_x.contiguous(), self.x_k.view(-1))
            k = self.key(k)
            torch.ops.rwkv7_t1_fused.relu_sq_inplace(k)
            y = self.value(k)
        else:
            shifted_x = torch.cat([last_x, x[:, :-1]], dim=1) if T > 1 else last_x
            xx = shifted_x - x
            k = x + xx * self.x_k
            k = torch.relu(self.key(k)) ** 2
            y = self.value(k)
        
        next_state = {
            'shift': x[:, -1:, :].clone()
        }
        return y, next_state


class RWKV7aBlock(nn.Module):
    def __init__(self, embed_dim: int, layer_id: int, num_layers: int, head_size: int, vocab_size: int, dim_ffn: int, d_decay: int, d_aaa: int, d_mv: int, d_gate: int):
        super().__init__()
        self.layer_id = layer_id
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        
        self.att = RWKV7aTimeMix(embed_dim, layer_id, num_layers, head_size, d_decay, d_aaa, d_mv, d_gate)
        self.ffn = RWKV7aChannelMix(embed_dim, layer_id, vocab_size, dim_ffn)
        
        if layer_id == 0:
            self.ln0 = nn.LayerNorm(embed_dim)

    def forward(self, x, idx, v_first, state=None, ds_msh=None, calm_cue=None):
        if self.layer_id == 0:
            x = self.ln0(x)
            
        att_state = state['att'] if state is not None else None
        x_att_in = self.ln1(x)
        if getattr(self, "_spec_att_sh_buf", None) is not None:
            self._spec_att_sh_buf.copy_(x_att_in)
        xx, v_first, next_att_state = self.att(x_att_in, v_first, state=att_state, ds_msh=ds_msh, calm_cue=calm_cue)
        x = x + xx
        
        ffn_state = state['ffn'] if state is not None else None
        x_ffn_in = self.ln2(x)
        if getattr(self, "_spec_ffn_sh_buf", None) is not None:
            self._spec_ffn_sh_buf.copy_(x_ffn_in)
        xx, next_ffn_state = self.ffn(x_ffn_in, idx, state=ffn_state)
        x = x + xx
        
        next_block_state = {
            'att': next_att_state,
            'ffn': next_ffn_state
        }
        return x, v_first, next_block_state


# =============================================================================
# 6. АДАПТЕРЫ ИНТЕРФЕЙСА RWKV-7 (1.5B) + K2-HORIZON (0.9B) (39.06M параметров)
# =============================================================================

class DynamicMemoryProbes(nn.Module):
    """
    Зонды памяти P_l v3.1:
    - Уникальные базовые ключи P_base [N=24, M=8, H=32, d_h=64]
    - Погрупповая динамическая поправка delta_p на n_head_groups=4 групп голов (по 8 голов)
    - Исправленное считывание по оси ключа k матрицы S_l [B, H, d_v, d_k]:
        R_l = einsum('b m h k, b h d k -> b m h d', P_l, S_l)  (S_l @ P_l)
    """
    def __init__(
        self,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        n_probes: int = 8,
        hidden_size: int = 2048,
        n_head_groups: int = 4,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_probes = n_probes
        self.hidden_size = hidden_size
        self.n_head_groups = int(n_head_groups) if (n_heads % int(n_head_groups) == 0) else 1
        self.heads_per_group = n_heads // self.n_head_groups

        self.p_base = nn.Parameter(torch.randn(n_layer, n_probes, n_heads, head_dim) * 0.02)
        self.shared_proj = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.SiLU()
        )
        self.delta_proj = nn.Linear(256, n_probes * self.n_head_groups * head_dim)
        self.layer_scales = nn.Parameter(torch.ones(n_layer, 1, n_probes, self.n_head_groups, 1, head_dim) * 0.1)

    def forward(
        self,
        layer_idx: int,
        state_s: torch.Tensor,
        h_last: torch.Tensor
    ) -> torch.Tensor:
        B = state_s.shape[0]
        h_feat = self.shared_proj(h_last)
        delta_p = self.delta_proj(h_feat).view(B, self.n_probes, self.n_head_groups, 1, self.head_dim)
        delta_p = (delta_p * self.layer_scales[layer_idx]).expand(-1, -1, -1, self.heads_per_group, -1)
        delta_p = delta_p.reshape(B, self.n_probes, self.n_heads, self.head_dim)
        p_l = self.p_base[layer_idx].unsqueeze(0) + delta_p
        # Свёртка по последней оси k матрицы S_l [B, H, d, k] -> [B, M, H, d]
        r_l = torch.einsum('bmhk,bhdk->bmhd', p_l, state_s)
        return r_l.reshape(B, self.n_probes, self.n_heads * self.head_dim)

    def forward_all_layers(
        self,
        states_stack: torch.Tensor,
        h_last_stack: torch.Tensor
    ) -> torch.Tensor:
        B, L = states_stack.shape[0], states_stack.shape[1]
        h_feat = self.shared_proj(h_last_stack)
        delta_p = self.delta_proj(h_feat).view(B, L, self.n_probes, self.n_head_groups, 1, self.head_dim)
        scales = self.layer_scales.squeeze(1).unsqueeze(0)  # [1, L, M, G, 1, d_h]
        delta_p = (delta_p * scales).expand(-1, -1, -1, -1, self.heads_per_group, -1)
        delta_p = delta_p.reshape(B, L, self.n_probes, self.n_heads, self.head_dim)
        p_all = self.p_base.unsqueeze(0) + delta_p
        # Свёртка по последней оси k матрицы S_l [B, L, H, d, k] -> [B, L, M, H, d]
        r_all = torch.einsum('blmhk,blhdk->blmhd', p_all, states_stack)
        return r_all.reshape(B, L, self.n_probes, self.n_heads * self.head_dim)


class FactorizedQueryProjection(nn.Module):
    """
    Погрупповая проекция запросов W_q v3.1:
    Формирует z_groups=8 независимых векторов [B, 24, 8, 512] на слой (по 1 на 4 головы),
    расширяя пропускную способность bus_cross_attn в 8x при компактном бюджете весов.
    """
    def __init__(
        self,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        n_probes: int = 8,
        d_attn: int = 512,
        layer_rank: int = 32,
        z_groups: int = 8,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_probes = n_probes
        self.d_attn = d_attn
        self.layer_rank = int(layer_rank)
        self.z_groups = int(z_groups) if (n_heads % int(z_groups) == 0) else 1
        self.heads_per_z_group = n_heads // self.z_groups
        d_grp_in = self.heads_per_z_group * head_dim

        self.head_proj = nn.Linear(n_probes * head_dim, head_dim)
        self.base_proj = nn.Linear(d_grp_in, d_attn, bias=True)
        self.group_embed = nn.Parameter(torch.randn(1, 1, self.z_groups, d_attn) * 0.02)
        self.layer_lora_A = nn.Parameter(torch.randn(n_layer, self.layer_rank, d_grp_in) * 0.02)
        self.layer_lora_B = nn.Parameter(torch.zeros(n_layer, d_attn, self.layer_rank))
        self.layer_bias = nn.Parameter(torch.zeros(n_layer, d_attn))
        self._eval_wb_cache = None

    def forward(self, r_all_layers: Union[List[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        r_stack = torch.stack(r_all_layers, dim=1) if isinstance(r_all_layers, list) else r_all_layers
        B, L = r_stack.shape[0], r_stack.shape[1]
        r_heads = r_stack.view(B, L, self.n_probes, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        r_heads = r_heads.reshape(B, L, self.n_heads, self.n_probes * self.head_dim)
        head_out = self.head_proj(r_heads)  # [B, L, H, head_dim]
        grp_in = head_out.reshape(B, L, self.z_groups, self.heads_per_z_group * self.head_dim)

        dt = grp_in.dtype
        base_out = self.base_proj(grp_in)
        low = torch.einsum("blgd,lrd->blgr", grp_in, self.layer_lora_A.to(dtype=dt))
        delta = torch.einsum("blgr,lor->blgo", low, self.layer_lora_B.to(dtype=dt))
        out = base_out + delta + self.layer_bias.to(dtype=dt).view(1, L, 1, -1) + self.group_embed.to(dtype=dt)
        return out[:, :, 0, :] if self.z_groups == 1 else out


class PerceiverSoftPromptAggregator(nn.Module):
    """
    Агрегатор софт-промпта E^(c):
    Вход: 192 состояния (24 слоя * 8 зондов), каждое размерности 2048.
    Сжатие через Perceiver Resampler:
      - Добавление эмбеддингов слоев и зондов
      - Проекция 2048 -> d_proj=512
      - 2 блока Cross-Attention + Self-Attention со сжатием в K=8 софт-токенов
      - Выходная проекция 512 -> D_llm=1536
      - Выходная RMSNorm с калиброванным масштабом
    Бюджет параметров: ~9.55 млн.
    """
    def __init__(
        self,
        n_layer: int = 24,
        n_probes: int = 8,
        in_dim: int = 2048,
        d_proj: int = 512,
        k_tokens: int = 8,
        d_llm: int = 1536,
        init_scale: float = 0.02
    ):
        super().__init__()
        self.k_tokens = k_tokens
        self.d_proj = d_proj

        # Обучаемые эмбеддинги слоев [24, 1, in_dim] и проб [1, 8, in_dim]
        self.layer_embed = nn.Parameter(torch.randn(n_layer, 1, in_dim) * 0.02)
        self.probe_embed = nn.Parameter(torch.randn(1, n_probes, in_dim) * 0.02)

        # Входная проекция: 2048 -> 512
        self.in_proj = nn.Linear(in_dim, d_proj)

        # Обучаемые латенты софт-промпта: [8, 512]
        self.latents = nn.Parameter(torch.randn(k_tokens, d_proj) * 0.02)

        # 2 блока Perceiver Resampler (Cross-Attention + Self-Attention + FFN)
        ffn_dim = int(d_proj * 3)  # 1536 для точной калибровки бюджета ~9.55 млн
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                'cross_attn': nn.MultiheadAttention(d_proj, num_heads=8, batch_first=True),
                'cross_ln_latents': nn.LayerNorm(d_proj),
                'cross_ln_kv': nn.LayerNorm(d_proj),
                'self_attn': nn.MultiheadAttention(d_proj, num_heads=8, batch_first=True),
                'self_ln': nn.LayerNorm(d_proj),
                'ffn': nn.Sequential(
                    nn.Linear(d_proj, ffn_dim),
                    nn.SiLU(),
                    nn.Linear(ffn_dim, d_proj)
                ),
                'ffn_ln': nn.LayerNorm(d_proj)
            })
            for _ in range(2)
        ])

        # Выходная проекция: 512 -> 1536
        self.out_proj = nn.Linear(d_proj, d_llm)

        # RMSNorm с обучаемым масштабом, откалиброванным под матрицу эмбеддингов K2-Horizon
        self.rms_norm = nn.RMSNorm(d_llm)
        self.scale_factor = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))

    def forward(self, r_all_layers: Union[List[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """
        Args:
            r_all_layers: список из 24 тензоров R_l [B, 8, 2048] или тензор [B, 24, 8, 2048]
        Returns:
            E: софт-промпт [B, K=8, D_llm=1536]
        """
        r_stack = torch.stack(r_all_layers, dim=1) if isinstance(r_all_layers, list) else r_all_layers
        B = r_stack.shape[0]

        # Добавляем эмбеддинги слоев и проб: [B, 24, 8, 2048]
        r_embed = r_stack + self.layer_embed.unsqueeze(0) + self.probe_embed.unsqueeze(0)

        # Сворачиваем в последовательность 192 токенов: [B, 192, 2048]
        states_seq = r_embed.reshape(B, -1, r_embed.shape[-1])

        # Проецируем в d_proj=512: [B, 192, 512]
        states_proj = self.in_proj(states_seq)

        # Инициализируем латенты батчем: [B, K=8, 512]
        latents = self.latents.unsqueeze(0).expand(B, -1, -1)

        # 2 блока внимания Perceiver
        for block in self.blocks:
            # Cross-Attention: латенты опрашивают 192 состояния
            q = block['cross_ln_latents'](latents)
            kv = block['cross_ln_kv'](states_proj)
            attn_out, _ = block['cross_attn'](q, kv, kv)
            latents = latents + attn_out

            # Self-Attention между латентами
            q_self = block['self_ln'](latents)
            self_out, _ = block['self_attn'](q_self, q_self, q_self)
            latents = latents + self_out

            # FFN
            latents = latents + block['ffn'](block['ffn_ln'](latents))

        # Выходная проекция: [B, 8, 1536]
        e = self.out_proj(latents)

        # Калиброванный RMSNorm: масштабирует софт-токены под эмпирическую норму
        # матрицы embed_tokens модели K2-Horizon (~0.0237), предотвращая насыщение первых слоев
        e_norm = self.rms_norm(e) * self.scale_factor
        return e_norm


class KnowledgeBankCrossAttention(nn.Module):
    """
    Извлечение знаний из банка K2-Horizon и Multi-Head Cross-Attention с запросами RWKV-7:
    Входы:
      - Q: запросы слоев RWKV-7 [B, N=24, d_attn=512]
      - O: выходы 4 слоев банка K2-Horizon {9, 14, 20, 27} [B, 32, D_llm=1536]
    Выход:
      - Z: тензор извлеченных знаний [B, 24, 512]
    Бюджет параметров: ~2.62 млн.
    """
    def __init__(
        self,
        d_llm: int = 1536,
        d_attn: int = 512,
        num_heads: int = 8
    ):
        super().__init__()
        self.d_attn = d_attn

        # Проекция выходов банка: 1536 -> 512
        self.bank_proj = nn.Linear(d_llm, d_attn)

        # Multi-Head Cross-Attention
        self.cross_attn = nn.MultiheadAttention(d_attn, num_heads=num_heads, batch_first=True)
        self.ln_q = nn.LayerNorm(d_attn)
        self.ln_kv = nn.LayerNorm(d_attn)

        # FFN (калиброванный бюджет ~2.62 млн)
        self.ffn = nn.Sequential(
            nn.Linear(d_attn, 768),
            nn.SiLU(),
            nn.Linear(768, d_attn)
        )
        self.ln_ffn = nn.LayerNorm(d_attn)

    def forward(
        self,
        q: torch.Tensor,
        bank_outputs: torch.Tensor,
        session_kv: Optional[torch.Tensor] = None,
        source_type_embed: Optional[nn.Embedding] = None,
        coverage_penalty: Optional[Any] = None,
    ) -> torch.Tensor:
        """
        Args:
            q: тензор запросов RWKV-7 [B, 24, 512]
            bank_outputs: конкатенированные выходы слоев K2-Horizon [B, 32, 1536]
            session_kv: опциональные слоты сессионной памяти [B, M_sess, 512]
            source_type_embed: эмбеддинг типа источника (0=K2, 1=сессионная память)
            coverage_penalty: регуляризатор Coverage Penalty для подавления дубликатов
        Returns:
            Z: извлеченные знания для каждого слоя [B, 24, 512]
        """
        # Проекция банка: [B, 32, 512]
        kv = self.bank_proj(bank_outputs)

        # Единый Softmax на шине KV_bus при наличии сессионной памяти
        attn_mask = None
        num_bank_slots = kv.shape[1]
        if session_kv is not None:
            session_kv = session_kv.to(dtype=kv.dtype, device=kv.device)
            if source_type_embed is not None:
                bank_src_ids = torch.zeros((1, num_bank_slots), dtype=torch.long, device=kv.device)
                kv = kv + source_type_embed(bank_src_ids).to(dtype=kv.dtype)
            kv_bus = torch.cat([kv, session_kv], dim=1)  # [B, 32 + M_sess, 512]
            if coverage_penalty is not None:
                bias = coverage_penalty.compute_bias(
                    session_kv.shape[1], device=kv_bus.device, dtype=kv_bus.dtype, batch_size=q.shape[0]
                )  # [B, M_sess]
                B_sz, Q_len, K_len = q.shape[0], q.shape[1], kv_bus.shape[1]
                n_heads = self.cross_attn.num_heads
                attn_mask = torch.zeros((B_sz, Q_len, K_len), device=kv_bus.device, dtype=kv_bus.dtype)
                attn_mask[:, :, num_bank_slots:] = bias.unsqueeze(1)
                attn_mask = attn_mask.repeat_interleave(n_heads, dim=0)  # [B * H, Q, K]
        else:
            kv_bus = kv

        # Cross-Attention
        q_norm = self.ln_q(q)
        kv_norm = self.ln_kv(kv_bus)
        if attn_mask is not None:
            attn_out, attn_weights = self.cross_attn(
                q_norm, kv_norm, kv_norm, attn_mask=attn_mask, need_weights=True, average_attn_weights=True
            )
            if coverage_penalty is not None and attn_weights is not None:
                coverage_penalty.update(attn_weights[:, :, num_bank_slots:].mean(dim=1).detach())
        else:
            attn_out, _ = self.cross_attn(q_norm, kv_norm, kv_norm)
        x = q + attn_out

        # FFN
        z = x + self.ffn(self.ln_ffn(x))
        return z


class LowRankStateReinjection(nn.Module):
    """
    Низкоранговая реинжекция Delta S_l^(c) в ассоциативное состояние RWKV-7.
    Ранг r = 4.
    Поголовный генератор:
      - Обучаемые эмбеддинги 24 слоев x 512
      - Обучаемые эмбеддинги 32 голов x 64
      - Вход в MLP: [z_l + layer_emb, head_emb] in R^576
      - MLP: 576 -> 512 -> (2 * r * d_h = 2 * 4 * 64 = 512)
      - Разбиение на u in R^[B, r, d_h] и v in R^[B, r, d_h]
      - Внешнее произведение: Delta S_{l,h} = u @ v.T in R^[B, 64, 64]
      - Гейтированное обновление с нулевой инициализацией: S_l^(c+1) = S_l^(c) + tanh(alpha_l) * Delta S_l^(c)
    Бюджет параметров: ~0.58 млн.
    """
    def __init__(
        self,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        d_attn: int = 512,
        rank: int = 4,
        use_h_context: bool = False,
        hidden_size: int = 2048,
        use_state_rms: bool = False,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.rank = rank
        self.use_h_context = use_h_context
        self.use_state_rms = use_state_rms

        # Эмбеддинги слоев [24, 512] и голов [32, 64]
        self.layer_embed = nn.Parameter(torch.randn(n_layer, d_attn) * 0.02)
        self.head_embed = nn.Parameter(torch.randn(n_heads, head_dim) * 0.02)
        self.h_proj = nn.Linear(hidden_size, head_dim) if use_h_context else None

        # Общий MLP: Pre-Norm
        in_dim = d_attn + head_dim + (head_dim if use_h_context else 0)
        out_dim = 2 * rank * head_dim  # 2 * 4 * 64 = 512
        self.in_norm = nn.RMSNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim)
        )

        # Небольшая ненулевая инициализация ускоряет старт градиента в MLP
        self.alpha = nn.Parameter(torch.full((n_layer,), 0.05))

    def forward(
        self,
        layer_idx: int,
        z_l: torch.Tensor,
        state_s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            layer_idx: индекс слоя (0..23)
            z_l: вектор извлеченных знаний слоя l [B, 512]
            state_s: текущее состояние RWKV-7 [B, 32, 64, 64]
        Returns:
            updated_state_s: обновленное матричное состояние [B, 32, 64, 64]
            delta_s: дельта обновления [B, 32, 64, 64]
        """
        B = z_l.shape[0]

        # z_cond: [B, 512] + [512] -> [B, 1, 512] -> [B, 32, 512]
        z_cond = (z_l + self.layer_embed[layer_idx]).unsqueeze(1).expand(-1, self.n_heads, -1)

        # head_cond: [1, 32, 64] -> [B, 32, 64]
        head_cond = self.head_embed.unsqueeze(0).expand(B, -1, -1)

        # Общий вектор входа MLP с Pre-Norm: [B, 32, 576]
        mlp_in = self.in_norm(torch.cat([z_cond, head_cond], dim=-1))

        # Выход MLP: [B, 32, 512]
        mlp_out = self.mlp(mlp_in)

        # Разбиваем на u и v и применяем L2-нормализацию (||u_i v_i^T||_F = 1)
        factors = mlp_out.view(B, self.n_heads, 2, self.rank, self.head_dim)
        u = F.normalize(factors[:, :, 0], dim=-1, eps=1e-6)
        v = F.normalize(factors[:, :, 1], dim=-1, eps=1e-6)

        # Низкоранговое обновление Delta S: u @ v.T -> [B, 32, 64, 64]
        raw_delta_s = torch.einsum('b h r d, b h r k -> b h d k', u, v)

        # Гейтированное сложение: S^(c+1) = S^(c) + tanh(alpha_l) * Delta S_l
        gate = torch.tanh(self.alpha[layer_idx].float()).to(raw_delta_s.dtype)
        gated_delta_s = gate * raw_delta_s
        updated_state_s = state_s + gated_delta_s

        # Возвращаем gated_delta_s, чтобы L_norm штрафовал реальное изменение state_s
        return updated_state_s, gated_delta_s

    def forward_all_layers(
        self,
        z_all: torch.Tensor,
        states_stack: torch.Tensor,
        h_layers: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Векторизованная реинжекция сразу по всем 24 слоям без цикла:
            z_all: [B, 24, 512]
            states_stack: [B, 24, 32, 64, 64]
        Returns:
            updated_states: [B, 24, 32, 64, 64]
            gated_deltas: [B, 24, 32, 64, 64]
        """
        B, L = z_all.shape[0], z_all.shape[1]
        z_cond = (z_all + self.layer_embed.unsqueeze(0)).unsqueeze(2).expand(-1, -1, self.n_heads, -1)
        head_cond = self.head_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)

        if self.use_h_context and self.h_proj is not None:
            if h_layers is not None:
                h_ctx = self.h_proj(h_layers.to(dtype=z_cond.dtype)).unsqueeze(2).expand(-1, -1, self.n_heads, -1)
            else:
                h_ctx = torch.zeros((B, L, self.n_heads, self.head_dim), device=z_cond.device, dtype=z_cond.dtype)
            mlp_in = self.in_norm(torch.cat([z_cond, head_cond, h_ctx], dim=-1))
        else:
            mlp_in = self.in_norm(torch.cat([z_cond, head_cond], dim=-1))

        mlp_out = self.mlp(mlp_in)
        factors = mlp_out.view(B, L, self.n_heads, 2, self.rank, self.head_dim)
        u = F.normalize(factors[:, :, :, 0], dim=-1, eps=1e-6)
        v = F.normalize(factors[:, :, :, 1], dim=-1, eps=1e-6)

        raw_delta = torch.einsum('blhrd,blhrk->blhdk', u, v)
        gates = torch.tanh(self.alpha.float()).to(raw_delta.dtype).view(1, L, 1, 1, 1)
        if self.use_state_rms and states_stack.ndim == 5:
            s_rms = states_stack.detach().float().pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp(0.1, 10.0)
            gates = gates * s_rms.to(dtype=raw_delta.dtype)
        gated_deltas = gates * raw_delta
        return states_stack + gated_deltas, gated_deltas


# =============================================================================
# 7. ЧИСТАЯ ЯЗЫКОВАЯ МОДЕЛЬ RWKV-7 (1.5B) С ПОДДЕРЖКОЙ ЧАНКОВ И СОСТОЯНИЙ
# =============================================================================

class RWKV7aLM(nn.Module):
    """
    Рекуррентное ядро RWKV-7 (Goose, чистая RNN без Attention).
    Конфигурация 1.5B (RWKV/RWKV7-G1k-1.5B-20260930):
      - n_layer = 24
      - n_embd = 2048
      - n_head = 32 (head_size = 64)
      - dim_ffn = 8192
      - vocab_size = 65536
    """
    def __init__(
        self,
        vocab_size: int = 65536,
        n_embd: int = 2048,
        n_layer: int = 24,
        head_size: int = 64,
        dim_ffn: int = 8192,
        d_decay: int = 96,
        d_aaa: int = 96,
        d_mv: int = 64,
        d_gate: int = 256
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.head_size = head_size
        self.dim_ffn = dim_ffn

        self.emb = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList([
            RWKV7aBlock(n_embd, i, n_layer, head_size, vocab_size, dim_ffn, d_decay, d_aaa, d_mv, d_gate) 
            for i in range(n_layer)
        ])
        self.ln_out = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.gradient_checkpointing = True
        self.ckpt_stride = 1
        self.use_cuda_graph = True
        self._cg_cache = {}
        self._cg_split_cache = {}
        self._cg_unified_cache = {}
        self._cg_spec_cache = {}
        self.mac_readouts = nn.ModuleDict()
        self.ds_msh: Optional[nn.Module] = None
        self.pointer_head: Optional[nn.Module] = None
        self._active_mac_z: Optional[torch.Tensor] = None
        self._active_mac_mask: Optional[torch.Tensor] = None
        self._active_mac_kv: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None
        self._active_mac_kv_has_null: bool = False
        self._active_mac_scale: Optional[torch.Tensor] = None
        self._mac_ctx_version: int = 0
        self._cg_mac_max_slots: int = 544
        self._active_ptr_ctx: Optional[Dict[str, torch.Tensor]] = None
        self._active_ptr_scale: Optional[torch.Tensor] = None
        self._ptr_ctx_version: int = 0
        self._cg_ptr_max_slots: int = 512
        self._last_tail_toks: Optional[torch.Tensor] = None
        self._tail_toks_version: int = 0
        self._cg_prev1_ref: Optional[torch.Tensor] = None
        self._cg_prev2_ref: Optional[torch.Tensor] = None

    def train(self, mode: bool = True):
        super().train(mode)
        dm = getattr(self, "ds_msh", None)
        if dm is not None and hasattr(self, "blocks"):
            if mode:
                dm.unfold_from_rwkv(self.blocks)
            else:
                dm.fold_into_rwkv(self.blocks)
        return self

    def set_mac_context(
        self,
        z_mem: Optional[torch.Tensor],
        mem_mask: Optional[torch.Tensor] = None,
        precompute_kv: bool = False,
    ) -> None:
        self._active_mac_z = z_mem
        self._active_mac_mask = mem_mask
        if precompute_kv and (z_mem is not None) and len(self.mac_readouts) > 0:
            self._active_mac_kv = {k: m.precompute_kv(z_mem) for k, m in self.mac_readouts.items()}
        else:
            self._active_mac_kv = None
        self._mac_ctx_version += 1

    def set_pointer_context(
        self,
        vcro_slots: Optional[torch.Tensor],
        vcro_tok_ids: Optional[torch.Tensor],
        chunk_valid_mask: Optional[torch.Tensor] = None,
    ) -> None:
        if self.pointer_head is None or vcro_slots is None or vcro_tok_ids is None:
            self._active_ptr_ctx = None
        else:
            self._active_ptr_ctx = self.pointer_head.precompute_context(
                vcro_slots, vcro_tok_ids, self.emb, chunk_valid_mask=chunk_valid_mask
            )
        self._ptr_ctx_version += 1

    def clear_mac_context(self) -> None:
        self._active_mac_z = None
        self._active_mac_mask = None
        self._active_mac_kv = None
        self._mac_ctx_version += 1
        self._active_ptr_ctx = None
        self._ptr_ctx_version += 1
        self._last_tail_toks = None
        self._tail_toks_version += 1

    def _alloc_cg_ptr_bufs(self, B: int, device: torch.device) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.pointer_head is None:
            return None, None, None, None
        max_s = int(self._cg_ptr_max_slots)
        ph = self.pointer_head
        dt_p = ph.k_slot_proj.weight.dtype
        cg_ptr_ctx = {
            "k_sem": torch.zeros((B, ph.n_heads, max_s, ph.head_dim), dtype=dt_p, device=device),
            "toks": torch.zeros((B, max_s), dtype=torch.long, device=device),
            "prev1": torch.full((B, max_s), -1, dtype=torch.long, device=device),
            "prev2": torch.full((B, max_s), -1, dtype=torch.long, device=device),
            "prev3": torch.full((B, max_s), -1, dtype=torch.long, device=device),
            "mask": torch.zeros((B, max_s), dtype=torch.bool, device=device),
        }
        cg_ptr_active = torch.zeros((1,), dtype=torch.float32, device=device)
        cg_prev1 = torch.full((B, 1), -1, dtype=torch.long, device=device)
        cg_prev2 = torch.full((B, 1), -1, dtype=torch.long, device=device)
        return cg_ptr_ctx, cg_ptr_active, cg_prev1, cg_prev2

    def _sync_ptr_to_cg(self, cache: Dict[str, Any], B: int) -> None:
        cg_ptr_ctx = cache.get("ptr_ctx")
        if cg_ptr_ctx is None:
            return
        cur_tver = int(self._tail_toks_version)
        if cache.get("tail_ver", -1) != cur_tver:
            cache["tail_ver"] = cur_tver
            if self._last_tail_toks is not None and self._last_tail_toks.shape[0] >= B:
                cache["prev1"].copy_(self._last_tail_toks[:B, -1:])
                cache["prev2"].copy_(self._last_tail_toks[:B, -2:-1])
            else:
                cache["prev1"].fill_(-1)
                cache["prev2"].fill_(-1)
        cur_pver = int(self._ptr_ctx_version)
        if cache.get("ptr_ver", -1) == cur_pver:
            return
        cache["ptr_ver"] = cur_pver
        src = self._active_ptr_ctx
        if src is None:
            cache["ptr_active"].fill_(0.0)
            cg_ptr_ctx["mask"].zero_()
            return
        max_s = int(cg_ptr_ctx["mask"].shape[1])
        s_len = min(max_s, int(src["toks"].shape[1]))
        cg_ptr_ctx["k_sem"][:, :, :s_len, :].copy_(src["k_sem"][:B, :, :s_len, :])
        cg_ptr_ctx["toks"].zero_()
        cg_ptr_ctx["toks"][:, :s_len].copy_(src["toks"][:B, :s_len])
        for pk in ("prev1", "prev2", "prev3"):
            cg_ptr_ctx[pk].fill_(-1)
            cg_ptr_ctx[pk][:, :s_len].copy_(src[pk][:B, :s_len])
        cg_ptr_ctx["mask"].zero_()
        cg_ptr_ctx["mask"][:, :s_len].copy_(src["mask"][:B, :s_len])
        cache["ptr_active"].fill_(1.0)

    def _alloc_cg_mac_bufs(self, B: int, device: torch.device) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if len(self.mac_readouts) == 0:
            return {}, None, None
        max_s = int(self._cg_mac_max_slots)
        cg_mac_kv: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for k_name, mod in self.mac_readouts.items():
            dt_m = mod.k_proj.weight.dtype
            k_buf = torch.zeros((B, mod.num_heads, max_s + 1, mod.head_dim), dtype=dt_m, device=device)
            v_buf = torch.zeros((B, mod.num_heads, max_s + 1, mod.head_dim), dtype=dt_m, device=device)
            k_buf[:, :, 0:1, :].copy_(mod.k_null.to(device=device, dtype=dt_m).expand(B, -1, -1, -1))
            cg_mac_kv[k_name] = (k_buf, v_buf)
        cg_mac_mask = torch.zeros((B, max_s + 1), dtype=torch.bool, device=device)
        cg_mac_mask[:, 0] = True
        cg_mac_active = torch.zeros((1,), dtype=torch.float32, device=device)
        return cg_mac_kv, cg_mac_mask, cg_mac_active

    def _sync_mac_to_cg(self, cache: Dict[str, Any], B: int) -> None:
        cg_mac_kv = cache.get("mac_kv")
        if not cg_mac_kv:
            return
        cur_ver = int(self._mac_ctx_version)
        if cache.get("mac_ver", -1) == cur_ver:
            return
        cache["mac_ver"] = cur_ver
        src_kv = self._active_mac_kv
        if src_kv is None and self._active_mac_z is not None:
            src_kv = {k: m.precompute_kv(self._active_mac_z) for k, m in self.mac_readouts.items()}
            self._active_mac_kv = src_kv
        if src_kv is None:
            cache["mac_active"].fill_(0.0)
            cache["mac_mask"].zero_()
            cache["mac_mask"][:, 0] = True
            return
        max_s = int(cache["mac_mask"].shape[1]) - 1
        s_len = min(max_s, int(next(iter(src_kv.values()))[0].shape[2]))
        for k_name, (cg_k, cg_v) in cg_mac_kv.items():
            mod = self.mac_readouts[k_name]
            cg_k[:, :, 0:1, :].copy_(mod.k_null.to(device=cg_k.device, dtype=cg_k.dtype).expand(B, -1, -1, -1))
            cg_v[:, :, 0:1, :].zero_()
            sk, sv = src_kv[k_name]
            cg_k[:, :, 1 : 1 + s_len, :].copy_(sk[:B, :, :s_len, :])
            cg_v[:, :, 1 : 1 + s_len, :].copy_(sv[:B, :, :s_len, :])
        cache["mac_mask"].zero_()
        cache["mac_mask"][:, 0] = True
        if self._active_mac_mask is not None:
            cache["mac_mask"][:, 1 : 1 + s_len].copy_(self._active_mac_mask[:B, :s_len])
        else:
            cache["mac_mask"][:, 1 : 1 + s_len] = True
        cache["mac_active"].fill_(1.0)

    def get_initial_states(self, batch_size: int, device: torch.device, dtype: Optional[torch.dtype] = None) -> List[Dict[str, Any]]:
        if dtype is None:
            dtype = self.emb.weight.dtype
        states = []
        for i in range(self.n_layer):
            states.append({
                'att': {
                    'shift': torch.zeros((batch_size, 1, self.n_embd), device=device, dtype=dtype),
                    'att': torch.zeros((batch_size, self.n_embd // self.head_size, self.head_size, self.head_size), device=device, dtype=dtype)
                },
                'ffn': {
                    'shift': torch.zeros((batch_size, 1, self.n_embd), device=device, dtype=dtype)
                }
            })
        return states

    def forward(
        self,
        idx: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        states: Optional[List[Dict[str, Any]]] = None,
        targets: Optional[torch.Tensor] = None,
        return_layer_hiddens: bool = True,
        symbolic_contour: Optional[Any] = None,
        compute_logits: bool = True,
        last_token_only: bool = False,
        tok_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], List[Dict[str, Any]], Optional[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        # Быстрый путь CUDA Graph для пошагового инференса (произвольный батч B, T=1)
        if (
            self.use_cuda_graph
            and idx is not None
            and inputs_embeds is None
            and idx.ndim == 2
            and idx.shape[1] == 1
            and states is not None
            and targets is None
            and not self.training
            and not torch.is_grad_enabled()
            and idx.is_cuda
            and compute_logits
        ):
            if symbolic_contour is None:
                return self._forward_one_cuda_graph(idx, states, return_layer_hiddens)
            elif self.n_layer >= 4:
                mb_obj = getattr(symbolic_contour, "__self__", None)
                if (
                    mb_obj is not None
                    and hasattr(mb_obj, "symbolic")
                    and hasattr(mb_obj.symbolic, "rosa")
                    and hasattr(mb_obj.symbolic, "engram")
                    and hasattr(mb_obj.symbolic.engram, "step_t1_cpu_read")
                ):
                    return self._forward_one_cuda_graph_unified(idx, states, mb_obj, return_layer_hiddens, tok_cpu=tok_cpu)
                return self._forward_one_cuda_graph_split(idx, states, symbolic_contour, return_layer_hiddens, tok_cpu=tok_cpu)

        return self._forward_eager(
            idx, inputs_embeds, states, targets, return_layer_hiddens, symbolic_contour,
            compute_logits=compute_logits, last_token_only=last_token_only, tok_cpu=tok_cpu,
        )

    def _forward_one_cuda_graph(
        self,
        idx: torch.Tensor,
        states: List[Dict[str, Any]],
        return_layer_hiddens: bool = True
    ):
        B = int(idx.shape[0])
        att_dtype = states[0]['att']['att'].dtype
        device = idx.device
        use_mac = bool((self._active_mac_z is not None or self._active_mac_kv is not None) and len(self.mac_readouts) > 0)
        use_ptr = bool(self._active_ptr_ctx is not None and self.pointer_head is not None)
        cache_key = (B, device, att_dtype, use_mac, use_ptr)
        cache = self._cg_cache.get(cache_key) if isinstance(self._cg_cache, dict) else None

        if cache is None:
            cg_idx = torch.zeros((B, 1), dtype=torch.long, device=device)
            cg_states = [
                {
                    'att': {
                        'shift': states[l]['att']['shift'].to(dtype=self.head.weight.dtype).clone(),
                        'att': states[l]['att']['att'].clone(),
                    },
                    'ffn': {
                        'shift': states[l]['ffn']['shift'].to(dtype=self.head.weight.dtype).clone(),
                    },
                }
                for l in range(self.n_layer)
            ]
            cg_logits = torch.empty((B, 1, self.vocab_size), dtype=self.head.weight.dtype, device=device)
            cg_hiddens = [
                torch.empty((B, self.n_embd), dtype=self.head.weight.dtype, device=device)
                for _ in range(self.n_layer)
            ]

            cg_mac_kv, cg_mac_mask, cg_mac_active = self._alloc_cg_mac_bufs(B, device) if use_mac else ({}, None, None)
            cg_ptr_ctx, cg_ptr_active, cg_prev1, cg_prev2 = self._alloc_cg_ptr_bufs(B, device) if use_ptr else (None, None, None, None)
            saved_mac = (
                self._active_mac_z, self._active_mac_mask, self._active_mac_kv, self._active_mac_kv_has_null, self._active_mac_scale,
                self._active_ptr_ctx, self._active_ptr_scale, self._cg_prev1_ref, self._cg_prev2_ref,
            )
            self._active_mac_z = None
            self._active_mac_mask = cg_mac_mask
            self._active_mac_kv = cg_mac_kv if cg_mac_kv else None
            self._active_mac_kv_has_null = bool(cg_mac_kv)
            self._active_mac_scale = cg_mac_active
            self._active_ptr_ctx = cg_ptr_ctx
            self._active_ptr_scale = cg_ptr_active
            self._cg_prev1_ref = cg_prev1
            self._cg_prev2_ref = cg_prev2
            for l in range(self.n_layer):
                self.blocks[l].att._inplace_wkv = True
            try:
                s = torch.cuda.Stream(device=device)
                s.wait_stream(torch.cuda.current_stream(device=device))
                with torch.cuda.stream(s), torch.amp.autocast("cuda", enabled=False):
                    for _ in range(3):
                        out_logits, next_st, _, _, out_hiddens = self._forward_eager(
                            cg_idx, None, cg_states, None, return_layer_hiddens=True
                        )
                        for l in range(self.n_layer):
                            cg_states[l]['att']['shift'].copy_(next_st[l]['att']['shift'])
                            if next_st[l]['att']['att'].data_ptr() != cg_states[l]['att']['att'].data_ptr():
                                cg_states[l]['att']['att'].copy_(next_st[l]['att']['att'])
                            cg_states[l]['ffn']['shift'].copy_(next_st[l]['ffn']['shift'])
                        cg_logits.copy_(out_logits)
                        for l in range(self.n_layer):
                            cg_hiddens[l].copy_(out_hiddens[l])

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        out_logits, next_st, _, _, out_hiddens = self._forward_eager(
                            cg_idx, None, cg_states, None, return_layer_hiddens=True
                        )
                        for l in range(self.n_layer):
                            cg_states[l]['att']['shift'].copy_(next_st[l]['att']['shift'])
                            if next_st[l]['att']['att'].data_ptr() != cg_states[l]['att']['att'].data_ptr():
                                cg_states[l]['att']['att'].copy_(next_st[l]['att']['att'])
                            cg_states[l]['ffn']['shift'].copy_(next_st[l]['ffn']['shift'])
                        cg_logits.copy_(out_logits)
                        for l in range(self.n_layer):
                            cg_hiddens[l].copy_(out_hiddens[l])
            finally:
                (
                    self._active_mac_z, self._active_mac_mask, self._active_mac_kv, self._active_mac_kv_has_null, self._active_mac_scale,
                    self._active_ptr_ctx, self._active_ptr_scale, self._cg_prev1_ref, self._cg_prev2_ref,
                ) = saved_mac
                for l in range(self.n_layer):
                    self.blocks[l].att._inplace_wkv = False

            torch.cuda.current_stream(device=device).wait_stream(s)
            for l in range(self.n_layer):
                cg_states[l]['att']['shift'].copy_(states[l]['att']['shift'])
                cg_states[l]['att']['att'].copy_(states[l]['att']['att'])
                cg_states[l]['ffn']['shift'].copy_(states[l]['ffn']['shift'])
            cache = {
                'device': device,
                'att_dtype': att_dtype,
                'graph': g,
                'idx': cg_idx,
                'states': cg_states,
                'logits': cg_logits,
                'hiddens': cg_hiddens,
                'mac_kv': cg_mac_kv,
                'mac_mask': cg_mac_mask,
                'mac_active': cg_mac_active,
                'mac_ver': -1,
                'ptr_ctx': cg_ptr_ctx,
                'ptr_active': cg_ptr_active,
                'prev1': cg_prev1,
                'prev2': cg_prev2,
                'ptr_ver': -1,
                'tail_ver': -1,
            }
            if not isinstance(self._cg_cache, dict):
                self._cg_cache = {}
            self._cg_cache[cache_key] = cache

        cg_states = cache['states']
        if states[0]['att']['att'].data_ptr() != cg_states[0]['att']['att'].data_ptr():
            for l in range(self.n_layer):
                cg_states[l]['att']['shift'].copy_(states[l]['att']['shift'])
                cg_states[l]['att']['att'].copy_(states[l]['att']['att'])
                cg_states[l]['ffn']['shift'].copy_(states[l]['ffn']['shift'])

        self._sync_mac_to_cg(cache, B)
        self._sync_ptr_to_cg(cache, B)
        cache['idx'].copy_(idx.clamp(0, self.vocab_size - 1))
        cache['graph'].replay()
        return cache['logits'], cg_states, None, None, (cache['hiddens'] if return_layer_hiddens else [])

    @torch.no_grad()
    def forward_spec_verify(
        self,
        idx: torch.Tensor,
        states: List[Dict[str, Any]],
        memory_bus: Optional[Any] = None,
        tok_cpu: Optional[torch.Tensor] = None,
    ):
        """
        Параллельная верификация T_spec токенов (B=1) в 1 статическом CUDA Graph с сохранением
        точных промежуточных состояний S_l, att.shift и ffn.shift для каждого t=0..T_spec-1.
        """
        B, T = int(idx.shape[0]), int(idx.shape[1])
        assert B == 1 and T >= 2, "forward_spec_verify поддерживает B=1, T>=2"
        att_dtype = states[0]['att']['att'].dtype
        device = idx.device
        sym = getattr(memory_bus, "symbolic", None) if memory_bus is not None else None
        use_rosa = bool(sym is not None and getattr(sym, "enable_rosa", False))
        use_engram = bool(sym is not None and getattr(sym, "enable_engram", False))
        use_mac = bool((self._active_mac_z is not None or self._active_mac_kv is not None) and len(self.mac_readouts) > 0)
        use_ptr = bool(self._active_ptr_ctx is not None and self.pointer_head is not None)
        cache_key = (B, T, device, att_dtype, use_mac, use_ptr, use_rosa, use_engram)
        cache = self._cg_spec_cache.get(cache_key) if isinstance(self._cg_spec_cache, dict) else None

        if cache is None:
            H = self.n_embd // self.head_size
            cg_idx = torch.zeros((B, T), dtype=torch.long, device=device)
            cg_init_states = [
                {
                    'att': {
                        'shift': torch.zeros_like(states[l]['att']['shift'], dtype=self.head.weight.dtype),
                        'att': torch.zeros_like(states[l]['att']['att']),
                    },
                    'ffn': {
                        'shift': torch.zeros_like(states[l]['ffn']['shift'], dtype=self.head.weight.dtype),
                    },
                }
                for l in range(self.n_layer)
            ]
            cg_saved_att_s = [
                torch.empty((T, B, H, self.head_size, self.head_size), dtype=torch.float32, device=device)
                for _ in range(self.n_layer)
            ]
            cg_saved_att_sh = [
                torch.empty((B, T, self.n_embd), dtype=self.head.weight.dtype, device=device)
                for _ in range(self.n_layer)
            ]
            cg_saved_ffn_sh = [
                torch.empty((B, T, self.n_embd), dtype=self.head.weight.dtype, device=device)
                for _ in range(self.n_layer)
            ]
            cg_logits = torch.empty((B, T, self.vocab_size), dtype=self.head.weight.dtype, device=device)
            cg_hiddens = [
                torch.empty((B, T, self.n_embd), dtype=self.head.weight.dtype, device=device)
                for _ in range(self.n_layer)
            ]
            cg_mac_kv, cg_mac_mask, cg_mac_active = self._alloc_cg_mac_bufs(B, device) if use_mac else ({}, None, None)
            cg_ptr_ctx, cg_ptr_active, cg_prev1, cg_prev2 = self._alloc_cg_ptr_bufs(B, device) if use_ptr else (None, None, None, None)
            ds_msh_m = getattr(self, "ds_msh", None)
            cg_calm_cue = (
                torch.zeros((B, T, ds_msh_m.d_cue), dtype=ds_msh_m.cue_proj.weight.dtype, device=device)
                if ds_msh_m is not None else None
            )
            cg_rosa_pred = torch.zeros((B, T), dtype=torch.int64, device=device) if use_rosa else None
            cg_rosa_len  = torch.zeros((B, T), dtype=torch.float32, device=device) if use_rosa else None
            cg_rosa_occ  = torch.zeros((B, T), dtype=torch.float32, device=device) if use_rosa else None
            cg_eng_ret   = torch.zeros((B, T, sym.engram.engram_dim), dtype=sym.engram.table.dtype, device=device) if use_engram else None
            cg_eng_hit   = torch.zeros((B, T), dtype=torch.float32, device=device) if use_engram else None
            cg_eng_wvec  = torch.empty((B, T, sym.engram.engram_dim), dtype=sym.engram.table.dtype, device=device) if use_engram else None

            def _run_spec():
                x = self.emb(cg_idx)
                v_first = None
                for l in range(self.n_layer):
                    cue_l = cg_calm_cue if (ds_msh_m is not None and l in ds_msh_m.calm_layers) else None
                    x, v_first, _ = self.blocks[l](x, cg_idx, v_first, state=cg_init_states[l], ds_msh=ds_msh_m, calm_cue=cue_l)
                    if l == 1 and ds_msh_m is not None and cg_calm_cue is not None:
                        cg_calm_cue.copy_(ds_msh_m.extract_layer1_cue(x))
                    if l == 2:
                        if use_rosa:
                            x = sym.rosa.apply_gpu_from_bufs(x, cg_rosa_pred, cg_rosa_len, cg_rosa_occ)
                        if use_engram:
                            x, wvec = sym.engram.apply_gpu_from_bufs(x, cg_idx, cg_eng_ret, cg_eng_hit)
                            cg_eng_wvec.copy_(wvec)
                    if cg_mac_kv and (str(l) in self.mac_readouts):
                        x_mac = self.mac_readouts[str(l)](x, precomputed_kv=cg_mac_kv[str(l)], mem_mask=cg_mac_mask, kv_has_null=True)
                        x = x + cg_mac_active.to(dtype=x.dtype) * (x_mac - x)
                    cg_hiddens[l].copy_(x)
                x_out_s = self.ln_out(x)
                lg_s = self.head(x_out_s)
                if self.pointer_head is not None and cg_ptr_ctx is not None:
                    ext_p = torch.cat([cg_prev2, cg_prev1, cg_idx], dim=1)
                    p1_s = ext_p[:, 1:-1]
                    p2_s = ext_p[:, :-2]
                    lg_s = self.pointer_head(
                        x_out_s, lg_s, cg_idx, p1_s, p2_s, self.emb,
                        cg_ptr_ctx, active_scale=cg_ptr_active,
                    )
                cg_logits.copy_(lg_s)

            for l in range(self.n_layer):
                self.blocks[l].att._spec_out_states_buf = cg_saved_att_s[l]
                self.blocks[l]._spec_att_sh_buf = cg_saved_att_sh[l]
                self.blocks[l]._spec_ffn_sh_buf = cg_saved_ffn_sh[l]
            try:
                s = torch.cuda.Stream(device=device)
                s.wait_stream(torch.cuda.current_stream(device=device))
                with torch.cuda.stream(s), torch.amp.autocast("cuda", enabled=False):
                    for _ in range(3):
                        _run_spec()
                    g_spec = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_spec):
                        _run_spec()
                torch.cuda.current_stream(device=device).wait_stream(s)
            finally:
                for l in range(self.n_layer):
                    self.blocks[l].att._spec_out_states_buf = None
                    self.blocks[l]._spec_att_sh_buf = None
                    self.blocks[l]._spec_ffn_sh_buf = None

            cache = {
                'g_spec': g_spec, 'idx': cg_idx, 'init_states': cg_init_states,
                'saved_att_s': cg_saved_att_s, 'saved_att_sh': cg_saved_att_sh, 'saved_ffn_sh': cg_saved_ffn_sh,
                'calm_cue': cg_calm_cue, 'logits': cg_logits, 'hiddens': cg_hiddens,
                'mac_kv': cg_mac_kv, 'mac_mask': cg_mac_mask, 'mac_active': cg_mac_active, 'mac_ver': -1,
                'ptr_ctx': cg_ptr_ctx, 'ptr_active': cg_ptr_active, 'prev1': cg_prev1, 'prev2': cg_prev2,
                'ptr_ver': -1, 'tail_ver': -1,
                'rosa_pred': cg_rosa_pred, 'rosa_len': cg_rosa_len, 'rosa_occ': cg_rosa_occ,
                'eng_ret': cg_eng_ret, 'eng_hit': cg_eng_hit, 'eng_wvec': cg_eng_wvec,
            }
            if not isinstance(self._cg_spec_cache, dict):
                self._cg_spec_cache = {}
            self._cg_spec_cache[cache_key] = cache

        # Копируем стартовое состояние S_0 в статический вход графа
        init_st = cache['init_states']
        for l in range(self.n_layer):
            init_st[l]['att']['shift'].copy_(states[l]['att']['shift'])
            init_st[l]['att']['att'].copy_(states[l]['att']['att'])
            init_st[l]['ffn']['shift'].copy_(states[l]['ffn']['shift'])

        self._sync_mac_to_cg(cache, B)
        self._sync_ptr_to_cg(cache, B)
        cache['idx'].copy_(idx.clamp(0, self.vocab_size - 1))

        if tok_cpu is None and (use_rosa or use_engram):
            tok_cpu = idx.detach().to("cpu", dtype=torch.int64)

        rosa_base_len = -1
        if use_rosa:
            rosa_base_len = sym.rosa.get_slot_token_len(0)
            p_cpu, l_cpu, o_cpu, _ = sym.rosa.query_and_update_cpu(idx, chunk_tag=memory_bus.chunk_counter, tok_cpu=tok_cpu)
            cache['rosa_pred'].copy_(p_cpu, non_blocking=True)
            cache['rosa_len'].copy_(l_cpu, non_blocking=True)
            cache['rosa_occ'].copy_(o_cpu, non_blocking=True)

        eng_ctx = None
        if use_engram:
            ret_cpu, hit_cpu, eng_ctx = sym.engram.step_spec_cpu_read(tok_cpu)
            cache['eng_ret'].copy_(ret_cpu, non_blocking=True)
            cache['eng_hit'].copy_(hit_cpu, non_blocking=True)

        cache['g_spec'].replay()

        spec_ctx = {
            "T": T,
            "use_rosa": use_rosa,
            "rosa_base_len": rosa_base_len,
            "use_engram": use_engram,
            "eng_ctx": eng_ctx,
            "eng_wvec": cache['eng_wvec'],
        }
        return cache['logits'], cache['saved_att_s'], cache['saved_att_sh'], cache['saved_ffn_sh'], cache['hiddens'], spec_ctx

    @torch.no_grad()
    def commit_spec_verify(
        self,
        states: List[Dict[str, Any]],
        saved_att_s: List[torch.Tensor],
        saved_att_sh: List[torch.Tensor],
        saved_ffn_sh: List[torch.Tensor],
        spec_ctx: Dict[str, Any],
        n_accepted: int,
        accepted_toks: List[int],
        memory_bus: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Фиксирует ровно n_accepted токенов (1..T_spec) в states, ROSA, Engram и Pointer tail."""
        pos = max(0, min(int(spec_ctx["T"]) - 1, int(n_accepted) - 1))
        for l in range(self.n_layer):
            states[l]['att']['shift'].copy_(saved_att_sh[l][:, pos : pos + 1, :])
            states[l]['att']['att'].copy_(saved_att_s[l][pos])
            states[l]['ffn']['shift'].copy_(saved_ffn_sh[l][:, pos : pos + 1, :])

        # Обновляем хвост PointerCopyHead (_last_tail_toks) для точного паритета с T=1
        dev = states[0]['att']['att'].device
        if self._last_tail_toks is None or self._last_tail_toks.shape[0] != 1:
            prev_list = [-1, -1]
        else:
            prev_list = self._last_tail_toks[0].tolist()
        tail2 = (prev_list + list(accepted_toks))[-2:]
        self._last_tail_toks = torch.tensor([tail2], dtype=torch.long, device=dev)
        self._tail_toks_version += 1

        sym = getattr(memory_bus, "symbolic", None) if memory_bus is not None else None
        if sym is not None:
            if spec_ctx.get("use_rosa") and (pos + 1) < int(spec_ctx["T"]):
                sym.rosa.trim_slot_to_len(0, int(spec_ctx["rosa_base_len"]) + (pos + 1))
            if spec_ctx.get("use_engram") and spec_ctx.get("eng_ctx") is not None:
                sym.engram.commit_spec_writes(spec_ctx["eng_ctx"], pos + 1, spec_ctx["eng_wvec"])
        return states

    def _forward_one_cuda_graph_unified(
        self,
        idx: torch.Tensor,
        states: List[Dict[str, Any]],
        memory_bus: Any,
        return_layer_hiddens: bool = True,
        tok_cpu: Optional[torch.Tensor] = None,
    ):
        """
        Единый 24-слойный CUDA Graph для T=1 с ROSA + Engram + MAC + Pointer:
          CPU pre-step (ROSA lookup + Engram C++ Bloom/read) -> non_blocking H2D ->
          1x g_unified.replay() (0..2 -> ROSA/Engram GPU -> 3..23 -> MAC -> head -> Sparse Pointer) ->
          enqueue Engram write (flush каждые 16 шагов в C++).
        """
        B = int(idx.shape[0])
        att_dtype = states[0]['att']['att'].dtype
        device = idx.device
        sym = memory_bus.symbolic
        use_rosa = bool(getattr(sym, "enable_rosa", False))
        use_engram = bool(getattr(sym, "enable_engram", False))
        use_mac = bool((self._active_mac_z is not None or self._active_mac_kv is not None) and len(self.mac_readouts) > 0)
        use_ptr = bool(self._active_ptr_ctx is not None and self.pointer_head is not None)
        cache_key = (B, device, att_dtype, use_mac, use_ptr, use_rosa, use_engram)
        cache = self._cg_unified_cache.get(cache_key) if isinstance(self._cg_unified_cache, dict) else None

        if cache is None:
            cg_idx = torch.zeros((B, 1), dtype=torch.long, device=device)
            cg_states = [
                {
                    'att': {
                        'shift': torch.zeros_like(states[l]['att']['shift'], dtype=self.head.weight.dtype),
                        'att': torch.zeros_like(states[l]['att']['att']),
                    },
                    'ffn': {
                        'shift': torch.zeros_like(states[l]['ffn']['shift'], dtype=self.head.weight.dtype),
                    },
                }
                for l in range(self.n_layer)
            ]
            cg_logits = torch.empty((B, 1, self.vocab_size), dtype=self.head.weight.dtype, device=device)
            cg_hiddens = [
                torch.empty((B, self.n_embd), dtype=self.head.weight.dtype, device=device)
                for _ in range(self.n_layer)
            ]
            cg_mac_kv, cg_mac_mask, cg_mac_active = self._alloc_cg_mac_bufs(B, device) if use_mac else ({}, None, None)
            cg_ptr_ctx, cg_ptr_active, cg_prev1, cg_prev2 = self._alloc_cg_ptr_bufs(B, device) if use_ptr else (None, None, None, None)
            ds_msh_m = getattr(self, "ds_msh", None)
            cg_calm_cue = (
                torch.zeros((B, 1, ds_msh_m.d_cue), dtype=ds_msh_m.cue_proj.weight.dtype, device=device)
                if ds_msh_m is not None else None
            )

            cg_rosa_pred = torch.zeros((B, 1), dtype=torch.int64, device=device) if use_rosa else None
            cg_rosa_len  = torch.zeros((B, 1), dtype=torch.float32, device=device) if use_rosa else None
            cg_rosa_occ  = torch.zeros((B, 1), dtype=torch.float32, device=device) if use_rosa else None
            cg_eng_ret   = torch.zeros((B, 1, sym.engram.engram_dim), dtype=sym.engram.table.dtype, device=device) if use_engram else None
            cg_eng_hit   = torch.zeros((B, 1), dtype=torch.float32, device=device) if use_engram else None
            cg_eng_wvec  = torch.empty((B, 1, sym.engram.engram_dim), dtype=sym.engram.table.dtype, device=device) if use_engram else None

            def _run_unified():
                x = self.emb(cg_idx)
                v_first = None
                for l in range(self.n_layer):
                    cue_l = cg_calm_cue if (ds_msh_m is not None and l in ds_msh_m.calm_layers) else None
                    x, v_first, nst = self.blocks[l](x, cg_idx, v_first, state=cg_states[l], ds_msh=ds_msh_m, calm_cue=cue_l)
                    cg_states[l]['att']['shift'].copy_(nst['att']['shift'])
                    if nst['att']['att'].data_ptr() != cg_states[l]['att']['att'].data_ptr():
                        cg_states[l]['att']['att'].copy_(nst['att']['att'])
                    cg_states[l]['ffn']['shift'].copy_(nst['ffn']['shift'])
                    if l == 1 and ds_msh_m is not None and cg_calm_cue is not None:
                        cg_calm_cue.copy_(ds_msh_m.extract_layer1_cue(x))
                    if l == 2:
                        if use_rosa:
                            x = sym.rosa.apply_gpu_from_bufs(x, cg_rosa_pred, cg_rosa_len, cg_rosa_occ)
                        if use_engram:
                            x, wvec = sym.engram.apply_gpu_from_bufs(x, cg_idx, cg_eng_ret, cg_eng_hit)
                            cg_eng_wvec.copy_(wvec)
                    if cg_mac_kv and (str(l) in self.mac_readouts):
                        x_mac = self.mac_readouts[str(l)](x, precomputed_kv=cg_mac_kv[str(l)], mem_mask=cg_mac_mask, kv_has_null=True)
                        x = x + cg_mac_active.to(dtype=x.dtype) * (x_mac - x)
                    cg_hiddens[l].copy_(x[:, -1, :])
                x_out_u = self.ln_out(x)
                lg_u = self.head(x_out_u)
                if self.pointer_head is not None and cg_ptr_ctx is not None:
                    lg_u = self.pointer_head(
                        x_out_u, lg_u, cg_idx, cg_prev1, cg_prev2, self.emb,
                        cg_ptr_ctx, active_scale=cg_ptr_active,
                    )
                    cg_prev2.copy_(cg_prev1)
                    cg_prev1.copy_(cg_idx)
                cg_logits.copy_(lg_u)

            for l in range(self.n_layer):
                self.blocks[l].att._inplace_wkv = True
            try:
                s = torch.cuda.Stream(device=device)
                s.wait_stream(torch.cuda.current_stream(device=device))
                with torch.cuda.stream(s), torch.amp.autocast("cuda", enabled=False):
                    for _ in range(3):
                        _run_unified()
                    g_unified = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_unified):
                        _run_unified()
                torch.cuda.current_stream(device=device).wait_stream(s)
            finally:
                for l in range(self.n_layer):
                    self.blocks[l].att._inplace_wkv = False

            for l in range(self.n_layer):
                cg_states[l]['att']['shift'].copy_(states[l]['att']['shift'])
                cg_states[l]['att']['att'].copy_(states[l]['att']['att'])
                cg_states[l]['ffn']['shift'].copy_(states[l]['ffn']['shift'])

            cache = {
                'device': device, 'att_dtype': att_dtype, 'g_unified': g_unified,
                'idx': cg_idx, 'states': cg_states, 'calm_cue': cg_calm_cue,
                'logits': cg_logits, 'hiddens': cg_hiddens,
                'mac_kv': cg_mac_kv, 'mac_mask': cg_mac_mask, 'mac_active': cg_mac_active, 'mac_ver': -1,
                'ptr_ctx': cg_ptr_ctx, 'ptr_active': cg_ptr_active, 'prev1': cg_prev1, 'prev2': cg_prev2,
                'ptr_ver': -1, 'tail_ver': -1,
                'rosa_pred': cg_rosa_pred, 'rosa_len': cg_rosa_len, 'rosa_occ': cg_rosa_occ,
                'eng_ret': cg_eng_ret, 'eng_hit': cg_eng_hit, 'eng_wvec': cg_eng_wvec,
            }
            if not isinstance(self._cg_unified_cache, dict):
                self._cg_unified_cache = {}
            self._cg_unified_cache[cache_key] = cache

        cg_states = cache['states']
        if states[0]['att']['att'].data_ptr() != cg_states[0]['att']['att'].data_ptr():
            for l in range(self.n_layer):
                cg_states[l]['att']['shift'].copy_(states[l]['att']['shift'])
                cg_states[l]['att']['att'].copy_(states[l]['att']['att'])
                cg_states[l]['ffn']['shift'].copy_(states[l]['ffn']['shift'])

        self._sync_mac_to_cg(cache, B)
        self._sync_ptr_to_cg(cache, B)
        cache['idx'].copy_(idx.clamp(0, self.vocab_size - 1))

        if tok_cpu is None and (use_rosa or use_engram):
            tok_cpu = idx.detach().to("cpu", dtype=torch.int64)

        do_prof = bool(getattr(sym, "enable_profile", False))
        if do_prof:
            import time as _tm
            sym.prof_calls += 1

        if use_rosa:
            t_r0 = _tm.perf_counter() if do_prof else 0.0
            p_cpu, l_cpu, o_cpu, _ = sym.rosa.query_and_update_cpu(idx, chunk_tag=memory_bus.chunk_counter, tok_cpu=tok_cpu)
            cache['rosa_pred'].copy_(p_cpu, non_blocking=True)
            cache['rosa_len'].copy_(l_cpu, non_blocking=True)
            cache['rosa_occ'].copy_(o_cpu, non_blocking=True)
            if do_prof:
                sym.prof_rosa_sec += _tm.perf_counter() - t_r0

        eng_pending = None
        if use_engram:
            t_e0 = _tm.perf_counter() if do_prof else 0.0
            ret_cpu, hit_cpu, sp_cpu, bp_cpu, vt0_cpu = sym.engram.step_t1_cpu_read(tok_cpu, use_cuda=True)
            cache['eng_ret'].copy_(ret_cpu, non_blocking=True)
            cache['eng_hit'].copy_(hit_cpu, non_blocking=True)
            eng_pending = (sp_cpu, bp_cpu, vt0_cpu)
            if do_prof:
                sym.prof_engram_sec += _tm.perf_counter() - t_e0

        cache['g_unified'].replay()

        if use_ptr:
            if self._last_tail_toks is None or self._last_tail_toks.shape[0] != B:
                self._last_tail_toks = torch.cat([cache['prev2'], cache['prev1']], dim=1)
            else:
                self._last_tail_toks[:, 0:1].copy_(cache['prev2'])
                self._last_tail_toks[:, 1:2].copy_(cache['prev1'])
            self._tail_toks_version += 1
            cache['tail_ver'] = self._tail_toks_version

        if use_engram and eng_pending is not None:
            t_e1 = _tm.perf_counter() if do_prof else 0.0
            sym.engram.step_t1_enqueue_write(eng_pending[0], eng_pending[1], eng_pending[2], cache['eng_wvec'])
            if do_prof:
                sym.prof_engram_sec += _tm.perf_counter() - t_e1

        return cache['logits'], cg_states, None, None, (cache['hiddens'] if return_layer_hiddens else [])

    def _forward_one_cuda_graph_split(
        self,
        idx: torch.Tensor,
        states: List[Dict[str, Any]],
        symbolic_contour: Any,
        return_layer_hiddens: bool = True,
        tok_cpu: Optional[torch.Tensor] = None,
    ):
        """
        Полный двухсегментный CUDA Graph для пошагового инференса (произвольный B, T=1):
          g_early: emb + слои 0..2 -> symbolic_contour -> g_deep: слои 3..23 + head.
        """
        B = int(idx.shape[0])
        att_dtype = states[0]['att']['att'].dtype
        device = idx.device
        use_mac = bool((self._active_mac_z is not None or self._active_mac_kv is not None) and len(self.mac_readouts) > 0)
        use_ptr = bool(self._active_ptr_ctx is not None and self.pointer_head is not None)
        cache_key = (B, device, att_dtype, use_mac, use_ptr)
        cache = self._cg_split_cache.get(cache_key) if isinstance(self._cg_split_cache, dict) else None

        if cache is None:
            cg_idx = torch.zeros((B, 1), dtype=torch.long, device=device)
            cg_states = [
                {
                    'att': {
                        'shift': torch.zeros_like(states[l]['att']['shift'], dtype=self.head.weight.dtype),
                        'att': torch.zeros_like(states[l]['att']['att']),
                    },
                    'ffn': {
                        'shift': torch.zeros_like(states[l]['ffn']['shift'], dtype=self.head.weight.dtype),
                    },
                }
                for l in range(self.n_layer)
            ]
            cg_x_early = torch.empty((B, 1, self.n_embd), dtype=self.head.weight.dtype, device=device)
            cg_x_mid = torch.empty((B, 1, self.n_embd), dtype=self.head.weight.dtype, device=device)
            cg_v_first = torch.empty((B, 1, self.n_embd), dtype=self.head.weight.dtype, device=device)
            cg_logits = torch.empty((B, 1, self.vocab_size), dtype=self.head.weight.dtype, device=device)
            cg_hiddens = [
                torch.empty((B, self.n_embd), dtype=self.head.weight.dtype, device=device)
                for _ in range(self.n_layer)
            ]

            cg_mac_kv, cg_mac_mask, cg_mac_active = self._alloc_cg_mac_bufs(B, device)
            cg_ptr_ctx, cg_ptr_active, cg_prev1, cg_prev2 = self._alloc_cg_ptr_bufs(B, device)
            ds_msh_m = getattr(self, "ds_msh", None)
            cg_calm_cue = (
                torch.zeros((B, 1, ds_msh_m.d_cue), dtype=ds_msh_m.cue_proj.weight.dtype, device=device)
                if ds_msh_m is not None else None
            )

            def _run_early():
                x = self.emb(cg_idx)
                v_first = None
                for l in range(3):
                    cue_l = cg_calm_cue if (ds_msh_m is not None and l in ds_msh_m.calm_layers) else None
                    x, v_first, nst = self.blocks[l](x, cg_idx, v_first, state=cg_states[l], ds_msh=ds_msh_m, calm_cue=cue_l)
                    cg_states[l]['att']['shift'].copy_(nst['att']['shift'])
                    if nst['att']['att'].data_ptr() != cg_states[l]['att']['att'].data_ptr():
                        cg_states[l]['att']['att'].copy_(nst['att']['att'])
                    cg_states[l]['ffn']['shift'].copy_(nst['ffn']['shift'])
                    if l == 1 and ds_msh_m is not None and cg_calm_cue is not None:
                        cg_calm_cue.copy_(ds_msh_m.extract_layer1_cue(x))
                    cg_hiddens[l].copy_(x[:, -1, :])
                cg_x_early.copy_(x)
                cg_v_first.copy_(v_first)

            def _run_deep():
                x = cg_x_mid
                v_first = cg_v_first
                for l in range(3, self.n_layer):
                    cue_l = cg_calm_cue if (ds_msh_m is not None and l in ds_msh_m.calm_layers) else None
                    x, v_first, nst = self.blocks[l](x, cg_idx, v_first, state=cg_states[l], ds_msh=ds_msh_m, calm_cue=cue_l)
                    cg_states[l]['att']['shift'].copy_(nst['att']['shift'])
                    if nst['att']['att'].data_ptr() != cg_states[l]['att']['att'].data_ptr():
                        cg_states[l]['att']['att'].copy_(nst['att']['att'])
                    cg_states[l]['ffn']['shift'].copy_(nst['ffn']['shift'])
                    if cg_mac_kv and (str(l) in self.mac_readouts):
                        x_mac = self.mac_readouts[str(l)](x, precomputed_kv=cg_mac_kv[str(l)], mem_mask=cg_mac_mask, kv_has_null=True)
                        x = x + cg_mac_active.to(dtype=x.dtype) * (x_mac - x)
                    cg_hiddens[l].copy_(x[:, -1, :])
                x_out_d = self.ln_out(x)
                lg_d = self.head(x_out_d)
                if self.pointer_head is not None and cg_ptr_ctx is not None:
                    lg_d = self.pointer_head(
                        x_out_d, lg_d, cg_idx, cg_prev1, cg_prev2, self.emb,
                        cg_ptr_ctx, active_scale=cg_ptr_active,
                    )
                    cg_prev2.copy_(cg_prev1)
                    cg_prev1.copy_(cg_idx)
                cg_logits.copy_(lg_d)

            for l in range(self.n_layer):
                self.blocks[l].att._inplace_wkv = True
            try:
                s = torch.cuda.Stream(device=device)
                s.wait_stream(torch.cuda.current_stream(device=device))
                with torch.cuda.stream(s), torch.amp.autocast("cuda", enabled=False):
                    for _ in range(3):
                        _run_early()
                        cg_x_mid.copy_(cg_x_early)
                        _run_deep()
                    g_early = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_early):
                        _run_early()
                    g_deep = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_deep):
                        _run_deep()
                torch.cuda.current_stream(device=device).wait_stream(s)
            finally:
                for l in range(self.n_layer):
                    self.blocks[l].att._inplace_wkv = False

            for l in range(self.n_layer):
                cg_states[l]['att']['shift'].copy_(states[l]['att']['shift'])
                cg_states[l]['att']['att'].copy_(states[l]['att']['att'])
                cg_states[l]['ffn']['shift'].copy_(states[l]['ffn']['shift'])
            cache = {
                'device': device,
                'att_dtype': att_dtype,
                'g_early': g_early,
                'g_deep': g_deep,
                'idx': cg_idx,
                'states': cg_states,
                'x_early': cg_x_early,
                'x_mid': cg_x_mid,
                'v_first': cg_v_first,
                'calm_cue': cg_calm_cue,
                'logits': cg_logits,
                'hiddens': cg_hiddens,
                'mac_kv': cg_mac_kv,
                'mac_mask': cg_mac_mask,
                'mac_active': cg_mac_active,
                'mac_ver': -1,
                'ptr_ctx': cg_ptr_ctx,
                'ptr_active': cg_ptr_active,
                'prev1': cg_prev1,
                'prev2': cg_prev2,
                'ptr_ver': -1,
                'tail_ver': -1,
            }
            if not isinstance(self._cg_split_cache, dict):
                self._cg_split_cache = {}
            self._cg_split_cache[cache_key] = cache

        cg_states = cache['states']
        if states[0]['att']['att'].data_ptr() != cg_states[0]['att']['att'].data_ptr():
            for l in range(self.n_layer):
                cg_states[l]['att']['shift'].copy_(states[l]['att']['shift'])
                cg_states[l]['att']['att'].copy_(states[l]['att']['att'])
                cg_states[l]['ffn']['shift'].copy_(states[l]['ffn']['shift'])

        self._sync_mac_to_cg(cache, B)
        self._sync_ptr_to_cg(cache, B)
        cache['idx'].copy_(idx.clamp(0, self.vocab_size - 1))
        cache['g_early'].replay()
        try:
            x_sym = symbolic_contour(cache['x_early'], cache['idx'], tok_cpu=tok_cpu)
        except TypeError:
            x_sym = symbolic_contour(cache['x_early'], cache['idx'])
        cache['x_mid'].copy_(x_sym)
        cache['hiddens'][2].copy_(cache['x_mid'][:, -1, :])
        cache['g_deep'].replay()
        return cache['logits'], cg_states, None, None, (cache['hiddens'] if return_layer_hiddens else [])

    def _forward_eager(
        self,
        idx: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        states: Optional[List[Dict[str, Any]]] = None,
        targets: Optional[torch.Tensor] = None,
        return_layer_hiddens: bool = True,
        symbolic_contour: Optional[Any] = None,
        compute_logits: bool = True,
        last_token_only: bool = False,
        tok_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], List[Dict[str, Any]], Optional[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        raw_idx = idx if inputs_embeds is None else None
        if inputs_embeds is not None:
            x = inputs_embeds
            B, T, _ = x.shape
            dummy_idx = torch.zeros((B, T), dtype=torch.long, device=x.device)
            idx = dummy_idx
        else:
            B, T = idx.shape
            idx = idx.clamp(0, self.vocab_size - 1)
            x = self.emb(idx)

        if states is None:
            states = [None] * self.n_layer

        next_states = []
        layer_hiddens = []
        chunk_means = []
        token_hiddens = []
        collect_means = bool(getattr(self, "_collect_chunk_means", False))
        capture_tok = bool(getattr(self, "_capture_token_hiddens", False)) and (T > 1)
        capture_layers = set(getattr(self, "_capture_token_layers", (2, 8, 15, 22)))
        v_first = None
        calm_cue = None
        ds_msh_mod = getattr(self, "ds_msh", None)
        mac_mods = getattr(self, "mac_readouts", None)
        mac_z = getattr(self, "_active_mac_z", None)
        mac_mask = getattr(self, "_active_mac_mask", None)
        mac_kv = getattr(self, "_active_mac_kv", None)
        mac_scale = getattr(self, "_active_mac_scale", None)
        ckpt_stride = max(1, int(getattr(self, "ckpt_stride", 1)))
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        for i, block in enumerate(self.blocks):
            st_i = states[i]
            if use_ckpt and (i % ckpt_stride == 0):
                a_shift = st_i['att']['shift'] if st_i is not None else None
                a_state = st_i['att']['att'] if st_i is not None else None
                f_shift = st_i['ffn']['shift'] if st_i is not None else None
                cue_i = calm_cue if (ds_msh_mod is not None and i in ds_msh_mod.calm_layers) else None
                needs_grad = (
                    x.requires_grad
                    or (v_first is not None and v_first.requires_grad)
                    or (a_state is not None and a_state.requires_grad)
                    or (cue_i is not None and cue_i.requires_grad)
                )
                if needs_grad:
                    def _ckpt_block(x_in, idx_in, v_in, as_in, ast_in, fs_in, cue_in, blk=block, dm=ds_msh_mod):
                        st_arg = {'att': {'shift': as_in, 'att': ast_in}, 'ffn': {'shift': fs_in}} if as_in is not None else None
                        ox, ov, nst = blk(x_in, idx_in, v_in, state=st_arg, ds_msh=dm, calm_cue=cue_in)
                        return ox, ov, nst['att']['shift'], nst['att']['att'], nst['ffn']['shift']

                    x, v_first, n_as, n_ast, n_fs = cp.checkpoint(
                        _ckpt_block, x, idx, v_first, a_shift, a_state, f_shift, cue_i, use_reentrant=False
                    )
                    next_state = {'att': {'shift': n_as, 'att': n_ast}, 'ffn': {'shift': n_fs}}
                else:
                    x, v_first, next_state = block(x, idx, v_first, state=st_i, ds_msh=ds_msh_mod, calm_cue=cue_i)
            else:
                cue_i = calm_cue if (ds_msh_mod is not None and i in ds_msh_mod.calm_layers) else None
                x, v_first, next_state = block(x, idx, v_first, state=st_i, ds_msh=ds_msh_mod, calm_cue=cue_i)

            next_states.append(next_state)
            if i == 1 and ds_msh_mod is not None:
                calm_cue = ds_msh_mod.extract_layer1_cue(x)
            if i == 2 and symbolic_contour is not None and raw_idx is not None:
                try:
                    x = symbolic_contour(x, raw_idx, tok_cpu=tok_cpu)
                except TypeError:
                    x = symbolic_contour(x, raw_idx)
            if mac_mods is not None and (str(i) in mac_mods) and (mac_z is not None or mac_kv is not None):
                kv_i = mac_kv.get(str(i)) if mac_kv is not None else None
                x_mac = mac_mods[str(i)](x, z_mem=mac_z, precomputed_kv=kv_i, mem_mask=mac_mask, kv_has_null=bool(kv_i is not None and getattr(self, "_active_mac_kv_has_null", False)))
                if mac_scale is not None:
                    x = x + mac_scale.to(dtype=x.dtype) * (x_mac - x)
                else:
                    x = x_mac
            if getattr(self, "_gate_layer_idx", None) == i:
                self._last_gate_hidden = x
            if capture_tok and (i in capture_layers):
                token_hiddens.append(x)
            if return_layer_hiddens:
                # Извлекаем скрытое состояние последнего токена чанка h_l^(c) in R^[B, 2048]
                layer_hiddens.append(x[:, -1, :])
                if collect_means:
                    chunk_means.append(x.mean(dim=1))

        if collect_means:
            self._last_chunk_means = chunk_means
        if capture_tok:
            self._last_token_hiddens = token_hiddens
        x_out = self.ln_out(x)
        if targets is not None:
            logits = self.head(x_out)
        elif compute_logits:
            logits = self.head(x_out[:, -1:, :]) if last_token_only else self.head(x_out)
        else:
            logits = None

        ph = getattr(self, "pointer_head", None)
        in_cg = (self._cg_prev1_ref is not None)
        if raw_idx is not None:
            if in_cg:
                p1_toks = self._cg_prev1_ref
                p2_toks = self._cg_prev2_ref
            else:
                prev_tail = self._last_tail_toks
                if prev_tail is None or prev_tail.shape[0] != B or prev_tail.device != raw_idx.device:
                    prev_tail = torch.full((B, 2), -1, dtype=torch.long, device=raw_idx.device)
                ext_toks = torch.cat([prev_tail, raw_idx], dim=1)
                p1_toks = ext_toks[:, 1:-1]
                p2_toks = ext_toks[:, :-2]
                self._last_tail_toks = ext_toks[:, -2:].detach().clone()
                self._tail_toks_version += 1

            if logits is not None and ph is not None:
                if self._active_ptr_ctx is not None:
                    if last_token_only and targets is None:
                        logits = ph(
                            x_out[:, -1:, :], logits, raw_idx[:, -1:], p1_toks[:, -1:], p2_toks[:, -1:],
                            self.emb, self._active_ptr_ctx, active_scale=self._active_ptr_scale,
                        )
                    else:
                        logits = ph(
                            x_out, logits, raw_idx, p1_toks, p2_toks,
                            self.emb, self._active_ptr_ctx, active_scale=self._active_ptr_scale,
                        )
                elif ph.is_recording_traces():
                    ph.record_empty_trace()
            if in_cg:
                self._cg_prev2_ref.copy_(self._cg_prev1_ref)
                self._cg_prev1_ref.copy_(raw_idx)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, next_states, loss, x_out, layer_hiddens


# =============================================================================
# 8. ВНЕШНИЙ БАНК ЗНАНИЙ (IFM/K2-Horizon-0.9B)
# =============================================================================

class K2HorizonDenseDecoder(nn.Module):
    """
    Автономная реализация архитектуры IFM/K2-Horizon-0.9B для инференса и прямого прохода
    при отсутствии предварительно загруженных весов Hugging Face.
    Параметры:
      - 28 слоев, D_llm = 1536, FFN = 5120 (SwiGLU)
      - 32 Q-головы, 8 KV-голов (GQA 4:1), head_dim = 64
      - YaRN RoPE
    """
    def __init__(
        self,
        vocab_size: int = 64256,
        d_llm: int = 1536,
        n_layer: int = 28,
        n_q_heads: int = 32,
        n_kv_heads: int = 8,
        head_dim: int = 64,
        dim_ffn: int = 5120
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_llm = d_llm
        self.n_layer = n_layer
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim

        self.embed_tokens = nn.Embedding(vocab_size, d_llm)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'q_proj': nn.Linear(d_llm, n_q_heads * head_dim, bias=False),
                'k_proj': nn.Linear(d_llm, n_kv_heads * head_dim, bias=False),
                'v_proj': nn.Linear(d_llm, n_kv_heads * head_dim, bias=False),
                'o_proj': nn.Linear(n_q_heads * head_dim, d_llm, bias=False),
                'gate_proj': nn.Linear(d_llm, dim_ffn, bias=False),
                'up_proj': nn.Linear(d_llm, dim_ffn, bias=False),
                'down_proj': nn.Linear(dim_ffn, d_llm, bias=False),
                'input_layernorm': nn.RMSNorm(d_llm),
                'post_attention_layernorm': nn.RMSNorm(d_llm)
            })
            for _ in range(n_layer)
        ])
        self.norm = nn.RMSNorm(d_llm)
        self.lm_head = nn.Linear(d_llm, vocab_size, bias=False)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        selected_layers: Tuple[int, ...] = (9, 14, 20, 27)
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        B, K, _ = inputs_embeds.shape
        hidden = inputs_embeds
        extracted_states = {}

        for l_idx, layer in enumerate(self.layers):
            # Внимание (SDPA / GQA)
            h_norm = layer['input_layernorm'](hidden)
            q = layer['q_proj'](h_norm).view(B, K, self.n_q_heads, self.head_dim).transpose(1, 2)
            k = layer['k_proj'](h_norm).view(B, K, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = layer['v_proj'](h_norm).view(B, K, self.n_kv_heads, self.head_dim).transpose(1, 2)

            # GQA repeat
            if self.n_kv_heads < self.n_q_heads:
                repeat_factor = self.n_q_heads // self.n_kv_heads
                k = k.repeat_interleave(repeat_factor, dim=1)
                v = v.repeat_interleave(repeat_factor, dim=1)

            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            attn_out = attn_out.transpose(1, 2).reshape(B, K, -1)
            hidden = hidden + layer['o_proj'](attn_out)

            # SwiGLU FFN
            h_post = layer['post_attention_layernorm'](hidden)
            gate = F.silu(layer['gate_proj'](h_post))
            up = layer['up_proj'](h_post)
            hidden = hidden + layer['down_proj'](gate * up)

            if l_idx in selected_layers:
                extracted_states[l_idx] = hidden

        logits = self.lm_head(self.norm(hidden))
        return logits, extracted_states


class K2HorizonKnowledgeBank(nn.Module):
    """
    Обертка над банком знаний IFM/K2-Horizon-0.9B.
    Ключевые свойства:
      - Заморожена по весам (requires_grad = False)
      - Открыта для градиентного потока через inputs_embeds (torch.enable_grad)
      - Извлечение скрытых состояний слоев {9, 14, 20, 27}
      - Однократный прямой проход на чанк (без авторегрессии)
      - Явные position_ids = (0, 1, ..., K-1) для совместимости с YaRN RoPE
    """
    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        device: str = 'cuda',
        selected_layers: Tuple[int, ...] = (9, 14, 20, 27)
    ):
        super().__init__()
        self.selected_layers = selected_layers
        self.hf_model = None
        self.device = device

        loaded_hf = False
        if model_name_or_path is not None:
            # Сначала пробуем загрузить через локальный класс K2HorizonForCausalLM
            try:
                from configuration_k2_horizon import K2HorizonConfig
                from modeling_k2_horizon import K2HorizonForCausalLM
                if os.path.exists(model_name_or_path):
                    print(f"[KnowledgeBank] Загрузка локальных весов K2-Horizon: {model_name_or_path}")
                    self.hf_model = K2HorizonForCausalLM.from_pretrained(model_name_or_path, dtype=torch.bfloat16)
                else:
                    try:
                        from transformers import AutoModelForCausalLM
                        print(f"[KnowledgeBank] Загрузка чекпоинта из Hub: {model_name_or_path}")
                        self.hf_model = AutoModelForCausalLM.from_pretrained(
                            model_name_or_path,
                            trust_remote_code=True,
                            dtype=torch.bfloat16,
                            attn_implementation="sdpa"
                        )
                    except Exception as hub_err:
                        # Fallback на локальную инициализацию архитектуры K2HorizonForCausalLM
                        print(f"[KnowledgeBank] Hub недоступен ({hub_err}). Инициализация нативной архитектуры K2HorizonForCausalLM...")
                        cfg = K2HorizonConfig()
                        self.hf_model = K2HorizonForCausalLM(cfg)
                self.hf_model.to(device)
                loaded_hf = True
                print("[KnowledgeBank] Архитектура K2-Horizon успешно инициализирована.")
            except Exception as e:
                warnings.warn(f"[KnowledgeBank] Fallback на K2HorizonDenseDecoder: {e}")

        if not loaded_hf:
            self.native_decoder = K2HorizonDenseDecoder()
        else:
            self.native_decoder = None

        # Замораживаем все веса банка знаний
        self.freeze_weights()

    def freeze_weights(self):
        """Замораживает все веса модели банка знаний."""
        for p in self.parameters():
            p.requires_grad = False

    def get_embed_tokens_norm(self) -> float:
        """
        Возвращает эмпирическую норму матрицы эмбеддингов K2-Horizon для калибровки Perceiver:
          scale_target = mean(sqrt(mean(embed_tokens.weight^2, dim=-1)))
        """
        if self.hf_model is not None and hasattr(self.hf_model, "get_input_embeddings"):
            emb = self.hf_model.get_input_embeddings().weight.detach().float()
            return float(torch.sqrt(torch.mean(emb ** 2, dim=-1)).mean().item())
        elif self.native_decoder is not None:
            emb = self.native_decoder.embed_tokens.weight.detach().float()
            return float(torch.sqrt(torch.mean(emb ** 2, dim=-1)).mean().item())
        return 0.023738

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Прямой проход банка знаний на непрерывном софт-промпте E^(c).
        Args:
            inputs_embeds: софт-промпт [B, K=8, D_llm=1536]
            position_ids: индексы позиций (по умолчанию 0..K-1)
        Returns:
            o_bank: конкатенированные скрытые состояния слоев {9, 14, 20, 27} [B, 32, 1536]
            logits: логиты последнего слоя банка [B, K, vocab_size]
        """
        B, K, _ = inputs_embeds.shape
        if position_ids is None:
            position_ids = torch.arange(K, device=inputs_embeds.device, dtype=torch.long).unsqueeze(0).expand(B, -1)

        orig_device = inputs_embeds.device
        if self.hf_model is not None:
            # Автоматическая синхронизация устройств при оффлоаде K2-Horizon на CPU (проверяем слои, а не embed_tokens/lm_head)
            ref_mod = self.hf_model.model.layers if hasattr(self.hf_model, "model") and hasattr(self.hf_model.model, "layers") else self.hf_model
            ref_param = next(ref_mod.parameters())
            target_device = ref_param.device
            target_dtype = ref_param.dtype
            inputs_device = inputs_embeds.to(device=target_device, dtype=target_dtype)
            pos_device = position_ids.to(device=target_device)

            if hasattr(self.hf_model, "model"):
                outputs = self.hf_model.model(
                    inputs_embeds=inputs_device,
                    position_ids=pos_device,
                    output_hidden_states=True,
                    return_dict=True,
                )
                hidden_states = outputs.hidden_states
                selected_states = [
                    hidden_states[l + 1].to(device=orig_device, dtype=inputs_embeds.dtype)
                    for l in self.selected_layers
                ]
                o_bank = torch.cat(selected_states, dim=1)
                return o_bank, None

            outputs = self.hf_model(
                inputs_embeds=inputs_device,
                position_ids=pos_device,
                output_hidden_states=True,
                return_dict=True
            )
            # Извлекаем состояния выбранных слоев (0..28) и возвращаем на устройство запроса
            hidden_states = outputs.hidden_states
            selected_states = [hidden_states[l + 1].to(device=orig_device, dtype=inputs_embeds.dtype) for l in self.selected_layers]
            # Конкатенируем по оси токенов: [B, 4 * K = 32, 1536]
            o_bank = torch.cat(selected_states, dim=1)
            logits = outputs.logits.to(device=orig_device, dtype=inputs_embeds.dtype)
            return o_bank, logits
        else:
            # Нативный декодер
            logits, extracted = self.native_decoder(inputs_embeds, position_ids, self.selected_layers)
            selected_states = [extracted[l] for l in self.selected_layers]
            o_bank = torch.cat(selected_states, dim=1)
            return o_bank, logits


# =============================================================================
# 9. ГИБРИДНАЯ МОДЕЛЬ RWKV-7 (1.5B) + K2-HORIZON (0.9B) С АДАПТЕРАМИ (39.06M)
# =============================================================================

class HybridRWKV7KnowledgeBank(nn.Module):
    """
    Полная гибридная рекуррентно-трансформерная система:
      - Рекуррентное ядро: RWKV-7 1.5B (24 слоя, H=32, d_h=64, D=2048)
      - Внешний банк знаний: K2-Horizon 0.9B (28 слоев, D_llm=1536)
      - Адаптеры (39.06M параметров):
          1. DynamicMemoryProbes (~1.11M)
          2. FactorizedQueryProjection (~25.20M)
          3. PerceiverSoftPromptAggregator (~9.55M)
          4. KnowledgeBankCrossAttention (~2.62M)
          5. LowRankStateReinjection (~0.58M)
    """
    def __init__(
        self,
        rwkv_model: Optional[RWKV7aLM] = None,
        knowledge_bank: Optional[K2HorizonKnowledgeBank] = None,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        hidden_size: int = 2048,
        d_llm: int = 1536,
        d_attn: int = 512,
        k_tokens: int = 8,
        n_probes: int = 8,
        rank: int = 4,
        enable_memory_bus: bool = False,
        enable_arith_module: bool = False,
        arith_group_size: int = 4,
        arith_d_latent: int = 128,
        arith_d_attn: int = 256,
        arith_gate_threshold: float = 0.5,
        enable_ukb_v2: bool = False,
        ukb_m_slots: int = 8,
        ukb_k_soft: int = 16,
        ukb_k_resp: int = 8,
        ukb_sane_a: float = 3.0,
        ukb_z_groups: int = 8,
        probe_head_groups: int = 4,
        enable_kalmanet: bool = False,
        enable_virtual_wkv: bool = False,
        enable_mac_readout: bool = True,
        enable_ds_msh: bool = True,
        enable_vcro: bool = True,
        enable_pointer_copy: bool = True,
        vcro_top_k: int = 2,
        mac_layers: Tuple[int, ...] = (15, 22),
        k_virt: int = 16,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.d_llm = d_llm
        self.d_attn = d_attn
        self.k_tokens = k_tokens
        self.n_probes = n_probes
        self.rank = rank
        self.enable_memory_bus = enable_memory_bus

        # 1. Рекуррентное ядро RWKV-7
        self.rwkv = rwkv_model if rwkv_model is not None else RWKV7aLM(
            vocab_size=65536, n_embd=hidden_size, n_layer=n_layer, head_size=head_dim
        )

        # 2. Внешний банк знаний K2-Horizon
        self.knowledge_bank = knowledge_bank if knowledge_bank is not None else K2HorizonKnowledgeBank()

        # 3. Адаптеры интерфейса
        init_scale = self.knowledge_bank.get_embed_tokens_norm()
        self.memory_probes = DynamicMemoryProbes(
            n_layer=n_layer, n_heads=n_heads, head_dim=head_dim, n_probes=n_probes,
            hidden_size=hidden_size, n_head_groups=probe_head_groups,
        )
        self.query_proj = FactorizedQueryProjection(
            n_layer=n_layer, n_heads=n_heads, head_dim=head_dim, n_probes=n_probes,
            d_attn=d_attn, z_groups=(ukb_z_groups if enable_ukb_v2 else 1),
        )
        self.perceiver = PerceiverSoftPromptAggregator(
            n_layer=n_layer, n_probes=n_probes, in_dim=hidden_size, d_proj=d_attn,
            k_tokens=k_tokens, d_llm=d_llm, init_scale=init_scale
        )
        self.cross_attn = KnowledgeBankCrossAttention(
            d_llm=d_llm, d_attn=d_attn, num_heads=8
        )
        self.state_reinjection = LowRankStateReinjection(
            n_layer=n_layer, n_heads=n_heads, head_dim=head_dim, d_attn=d_attn, rank=rank
        )
        if enable_memory_bus:
            from src.memory.memory_bus import MultiContourMemoryBus
            from src.memory.semantic_contour import DEFAULT_SEMANTIC_LAYERS
            mem_layers = DEFAULT_SEMANTIC_LAYERS if n_layer >= 24 else tuple(range(n_layer))
            self.memory_bus = MultiContourMemoryBus(
                vocab_size=self.rwkv.vocab_size,
                hidden_size=hidden_size,
                d_attn=d_attn,
                target_layers=mem_layers,
                enable_kalmanet=enable_kalmanet,
                enable_vcro=enable_vcro,
                vcro_top_k=vcro_top_k,
            )
            self.memory_bus.set_frozen_embed(self.rwkv.emb)
        else:
            self.memory_bus = None

        self.enable_arith_module = enable_arith_module
        self.arith_gate_threshold = arith_gate_threshold
        from legacy.arith_module import ArithmeticStateModule
        arith_reinj = LowRankStateReinjection(
            n_layer=n_layer,
            n_heads=n_heads,
            head_dim=head_dim,
            d_attn=arith_d_attn,
            rank=rank,
            use_h_context=True,
            hidden_size=hidden_size,
            use_state_rms=True,
        )
        arith_n_probes = 12
        self.arith_module = ArithmeticStateModule(
            reinjection=arith_reinj,
            n_layer=n_layer,
            n_heads=n_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
            n_probes=arith_n_probes,
            group_size=arith_group_size,
            d_latent=arith_d_latent,
            d_attn=arith_d_attn,
        )
        self.arith_module.arith_probes = DynamicMemoryProbes(
            n_layer=n_layer,
            n_heads=n_heads,
            head_dim=head_dim,
            n_probes=arith_n_probes,
            hidden_size=hidden_size,
        )

        self.enable_ukb_v2 = bool(enable_ukb_v2)
        self.enable_virtual_wkv = bool(enable_virtual_wkv)
        self.enable_mac_readout = bool(enable_mac_readout)
        self.enable_ds_msh = bool(enable_ds_msh)
        if self.enable_mac_readout:
            from src.memory.mac_readout import MACResidualReadout
            n_mac_h = 12 if (d_attn % 12 == 0) else 8
            for ml in mac_layers:
                if 0 <= int(ml) < n_layer:
                    self.rwkv.mac_readouts[str(int(ml))] = MACResidualReadout(
                        hidden_size=hidden_size, d_bus=d_attn, num_heads=n_mac_h
                    )
        if self.enable_ds_msh:
            from src.memory.ds_msh_calm import DSMSHCalmModule
            self.rwkv.ds_msh = DSMSHCalmModule(
                n_layer=n_layer, n_heads=n_heads, head_dim=head_dim, hidden_size=hidden_size
            )
        self.enable_pointer_copy = bool(enable_pointer_copy and enable_vcro)
        if self.enable_pointer_copy:
            from src.memory.pointer_copy import PointerCopyHead
            self.rwkv.pointer_head = PointerCopyHead(
                hidden_size=hidden_size, d_bus=d_attn, d_ptr=512, n_heads=8
            )
        if self.enable_ukb_v2:
            from src.knowledge_bus import UniversalKnowledgeBus, K2HorizonPlugin
            self.rwkv._collect_chunk_means = True
            self.rwkv._capture_token_hiddens = (self.enable_virtual_wkv or self.enable_mac_readout)
            self.ukb = UniversalKnowledgeBus(
                memory_probes=self.memory_probes,
                query_proj=self.query_proj,
                n_layer=n_layer,
                n_heads=n_heads,
                head_dim=head_dim,
                hidden_size=hidden_size,
                d_bus=d_attn,
                m_slots=ukb_m_slots,
                k_resp=ukb_k_resp,
                rank=rank,
                sane_a=ukb_sane_a,
                z_groups=ukb_z_groups,
                enable_virtual_wkv=self.enable_virtual_wkv,
                enable_mac_readout=self.enable_mac_readout,
                k_virt=k_virt,
            )
            k2_plugin = K2HorizonPlugin(
                knowledge_bank=self.knowledge_bank,
                d_bus=d_attn,
                m_slots=ukb_m_slots,
                k_soft=ukb_k_soft,
                k_resp=ukb_k_resp,
                d_llm=d_llm,
                init_scale=init_scale,
            )
            self.ukb.register_plugin(k2_plugin)
        else:
            self.ukb = None

    def apply_arithmetic_step(
        self,
        current_states: List[Dict[str, Any]],
        layer_hiddens: List[torch.Tensor],
        step_targets: Optional[Dict[str, torch.Tensor]] = None,
        override_trigger_mask: Optional[torch.Tensor] = None,
        recent_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[List[Dict[str, Any]], List[torch.Tensor], Optional[torch.Tensor]]:
        from legacy.arith_module import OP_NOP
        orig_dtype = current_states[0]['att']['att'].dtype
        probes_mod = getattr(self.arith_module, "arith_probes", self.memory_probes)
        probe_dtype = probes_mod.p_base.dtype

        states_stack_raw = torch.stack([s['att']['att'] for s in current_states], dim=1)
        states_base_det = states_stack_raw.detach()
        hiddens_det = [h.detach() for h in layer_hiddens]
        hiddens_stack = torch.stack(hiddens_det, dim=1).to(dtype=probe_dtype)
        r_all = probes_mod.forward_all_layers(states_base_det.to(dtype=probe_dtype), hiddens_stack)

        gate_logits = self.arith_module.predict_gate(hiddens_det)
        gate_probs = torch.sigmoid(gate_logits.float())

        if override_trigger_mask is not None:
            trigger_mask = override_trigger_mask.to(dtype=torch.float32, device=gate_logits.device)
        elif self.training:
            hard = (gate_probs > self.arith_gate_threshold).float()
            trigger_mask = hard - gate_probs.detach() + gate_probs
        else:
            trigger_mask = (gate_probs > self.arith_gate_threshold).float()

        _, deltas_stack, extracted = self.arith_module(
            r_all,
            states_base_det,
            trigger_mask=trigger_mask,
            teacher_targets=step_targets if self.training else None,
            layer_hiddens_stack=hiddens_stack,
            recent_embeds=recent_embeds,
        )
        # Сохраняем градиент states_stack_raw (для LoRA в Фазе 3), не строя лишний граф в Фазе 2
        updated_stack = states_stack_raw + deltas_stack.to(dtype=orig_dtype)
        with torch.no_grad():
            d_f = deltas_stack.detach().float()
            s_f = states_base_det.float()
            self._last_arith_delta_norm = float(d_f.norm().item())
            if self.training and step_targets is not None:
                active_b = (step_targets["gate"].to(d_f.device) > 0.5) & (step_targets["op"].to(d_f.device) != OP_NOP)
            else:
                active_b = (trigger_mask > 0.5)
            if active_b.any():
                d_act = d_f[active_b]
                s_act = s_f[active_b]
                rel = d_act.flatten(1).norm(dim=1) / (s_act.flatten(1).norm(dim=1) + 1e-6)
                self._last_arith_rel_delta = float(rel.mean().item())
                if d_act.shape[0] >= 2:
                    flat_n = F.normalize(d_act.flatten(1), dim=-1)
                    sim_mat = flat_n @ flat_n.T
                    n_act = flat_n.shape[0]
                    off_diag = (sim_mat.sum() - n_act) / (n_act * (n_act - 1))
                    self._last_arith_cos_sim = float(off_diag.item())
                else:
                    self._last_arith_cos_sim = 0.0
            else:
                self._last_arith_rel_delta = 0.0
                self._last_arith_cos_sim = 0.0
        self._last_arith_gate_logits = gate_logits
        self._last_arith_extracted = extracted
        self._last_arith_trigger_mask = trigger_mask.detach()

        arith_loss = None
        if step_targets is not None:
            arith_loss = self.arith_module.compute_loss(
                extracted=extracted,
                target_a=step_targets["a"],
                target_b=step_targets["b"],
                target_op=step_targets["op"],
                gate_logits=gate_logits,
                target_gate=step_targets["gate"],
            )

        next_states = [
            {
                'att': {'shift': current_states[l]['att']['shift'], 'att': updated_stack[:, l]},
                'ffn': {'shift': current_states[l]['ffn']['shift']},
            }
            for l in range(self.n_layer)
        ]
        delta_list = [deltas_stack[:, l] for l in range(self.n_layer)]
        return next_states, delta_list, arith_loss

    def forward_chunk_with_triggers(
            self,
            chunk_idx: torch.Tensor,
            states: List[Dict[str, Any]],
            sym_hook: Optional[Any],
            trigger_events: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
            rwkv_frozen: bool = False,
            prev_tail_ids: Optional[torch.Tensor] = None,
            return_x_out: bool = False,
            compute_logits: bool = True,
        ):
        """
        Разбивает чанк [B, C] по позициям триггеров из trigger_events.
        В каждой такой позиции запускает state_gate и при срабатывании обновляет S_l.
        """
        C = chunk_idx.shape[1]
        if not trigger_events or not self.enable_arith_module:
            logits_c, states, _, x_out_c, layer_hiddens = self.rwkv(
                idx=chunk_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook,
                compute_logits=compute_logits,
            )
            if return_x_out:
                return logits_c, x_out_c, states, layer_hiddens, [], []
            return logits_c, states, layer_hiddens, [], []

        split_points = sorted(p for p in trigger_events.keys() if 0 <= p < C)
        if not split_points:
            logits_c, states, _, x_out_c, layer_hiddens = self.rwkv(
                idx=chunk_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook,
                compute_logits=compute_logits,
            )
            if return_x_out:
                return logits_c, x_out_c, states, layer_hiddens, [], []
            return logits_c, states, layer_hiddens, [], []

        logits_parts = []
        x_out_parts = []
        arith_deltas = []
        arith_losses = []
        last_hiddens = []
        start = 0

        for pos in split_points:
            sub_idx = chunk_idx[:, start : pos + 1]
            no_grad_sub = rwkv_frozen and (not states[0]['att']['att'].requires_grad)
            if no_grad_sub:
                with torch.no_grad():
                    logits_sub, states, _, x_out_sub, last_hiddens = self.rwkv(
                        idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook,
                        compute_logits=compute_logits,
                    )
            else:
                logits_sub, states, _, x_out_sub, last_hiddens = self.rwkv(
                    idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook,
                    compute_logits=compute_logits,
                )
            if compute_logits:
                logits_parts.append(logits_sub)
            if return_x_out:
                x_out_parts.append(x_out_sub)

            # Окно последних W=32 токенов до pos включительно (из замороженных rwkv.emb)
            win_len = getattr(self.arith_module, "win_len", 32)
            with torch.no_grad():
                if pos + 1 >= win_len:
                    win_ids = chunk_idx[:, pos + 1 - win_len : pos + 1]
                elif prev_tail_ids is not None:
                    need_prev = win_len - (pos + 1)
                    win_ids = torch.cat([prev_tail_ids[:, -need_prev:], chunk_idx[:, : pos + 1]], dim=1)
                else:
                    win_ids = chunk_idx[:, : pos + 1]
                recent_embeds = self.rwkv.emb(win_ids).detach()

            pre_s_list = [s['att']['att'].detach() for s in states]
            states, d_list, l_arith = self.apply_arithmetic_step(
                states, last_hiddens, step_targets=trigger_events[pos], recent_embeds=recent_embeds
            )
            arith_deltas.append((d_list, pre_s_list))
            if l_arith is not None:
                arith_losses.append(l_arith)
            start = pos + 1

        if start < C:
            sub_idx = chunk_idx[:, start:C]
            logits_sub, states, _, x_out_sub, last_hiddens = self.rwkv(
                idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook,
                compute_logits=compute_logits,
            )
            if compute_logits:
                logits_parts.append(logits_sub)
            if return_x_out:
                x_out_parts.append(x_out_sub)

        cat_logits = torch.cat(logits_parts, dim=1) if compute_logits else None
        if return_x_out:
            cat_x = torch.cat(x_out_parts, dim=1)
            return cat_logits, cat_x, states, last_hiddens, arith_deltas, arith_losses
        return cat_logits, states, last_hiddens, arith_deltas, arith_losses

    def count_adapter_parameters(self) -> Dict[str, int]:
        """Возвращает точный подсчет обучаемых параметров адаптеров."""
        counts = {
            'memory_probes': sum(p.numel() for p in self.memory_probes.parameters() if p.requires_grad),
            'query_proj': sum(p.numel() for p in self.query_proj.parameters() if p.requires_grad),
            'perceiver': sum(p.numel() for p in self.perceiver.parameters() if p.requires_grad),
            'cross_attn': sum(p.numel() for p in self.cross_attn.parameters() if p.requires_grad),
            'state_reinjection': sum(p.numel() for p in self.state_reinjection.parameters() if p.requires_grad)
        }
        if self.memory_bus is not None:
            counts['memory_bus'] = sum(p.numel() for p in self.memory_bus.parameters() if p.requires_grad)
        counts['total_adapters'] = sum(counts.values())
        return counts

    def forward_chunk_knowledge(
        self,
        current_states: List[Dict[str, Any]],
        layer_hiddens: List[torch.Tensor],
        modality_dropout: float = 0.0,
        disable_knowledge_bank: bool = False,
        shuffle_bank: bool = False,
        last_entropy: float = 0.0,
        disable_memory_bus: bool = False,
        q_valid_mask: Optional[torch.Tensor] = None,
        query_tok_cpu: Optional[torch.Tensor] = None,
        chunk_tok_cpu: Optional[torch.Tensor] = None,
        skip_vcro_append: bool = False,
        write_only: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[torch.Tensor]]:
        """
        Блочное извлечение знаний из K2-Horizon и инжекция в матрицы состояний RWKV-7:
          1. Считывание представлений R_l через обучаемые пробные ключи P_l и скрытые состояния h_l
          2. Проекция запросов Q = Stack(q_1..q_24)
          3. Сжатие в софт-промпт E^(c) через Perceiver Resampler
          4. 1 прямой проход через K2-Horizon -> выходы 4 слоев O^(c)
          5. Cross-Attention -> векторы знаний Z = Stack(z_1..z_24)
          6. Низкоранговая факторизация Delta S_l и гейтированное обновление состояния
        """
        B = layer_hiddens[0].shape[0]
        use_memory = (self.memory_bus is not None) and (not disable_memory_bus)

        if getattr(self, "ukb", None) is not None:
            chunk_means = getattr(self.rwkv, "_last_chunk_means", None)
            if chunk_means is not None and (len(chunk_means) != len(layer_hiddens) or chunk_means[0].shape[0] != B):
                chunk_means = None
            tok_h = getattr(self.rwkv, "_last_token_hiddens", None)
            self.rwkv._last_token_hiddens = None
            if tok_h is not None and (len(tok_h) == 0 or tok_h[0].shape[0] != B):
                tok_h = None
            out_st, d_list = self.ukb.forward_chunk(
                current_states=current_states,
                layer_hiddens=layer_hiddens,
                chunk_means=chunk_means,
                disable_plugins=disable_knowledge_bank,
                shuffle_bank=shuffle_bank,
                modality_dropout=modality_dropout,
                last_entropy=last_entropy,
                memory_bus=self.memory_bus,
                disable_memory_bus=disable_memory_bus,
                token_hiddens=tok_h,
                rwkv_blocks=self.rwkv.blocks,
                q_valid_mask=q_valid_mask,
                query_tok_cpu=query_tok_cpu,
                chunk_tok_cpu=chunk_tok_cpu,
                skip_vcro_append=skip_vcro_append,
                write_only=write_only,
            )
            if getattr(self, "enable_mac_readout", False) and (not write_only):
                mc = getattr(self.ukb, "last_mac_context", None)
                if mc is not None:
                    self.rwkv.set_mac_context(mc[0], mc[1], precompute_kv=(not self.training))
                else:
                    self.rwkv.set_mac_context(None, None)
            if getattr(self, "enable_pointer_copy", False) and (not write_only):
                pr = getattr(self.ukb, "last_ptr_raw", None)
                if pr is not None:
                    self.rwkv.set_pointer_context(pr[0], pr[1], pr[2])
                else:
                    self.rwkv.set_pointer_context(None, None, None)
            return out_st, d_list

        # Контрольный бейзлайн (Ablation: Delta S = 0, когда выключены и банк, и шина памяти)
        if disable_knowledge_bank and not use_memory:
            delta_states = [torch.zeros_like(s['att']['att']) for s in current_states]
            return current_states, delta_states

        # Шаг 1: Векторизованное чтение из матриц состояния всех 24 слоев
        orig_state_dtype = current_states[0]['att']['att'].dtype
        adapter_dtype = self.memory_probes.p_base.dtype
        states_stack_orig = torch.stack([s['att']['att'] for s in current_states], dim=1)  # [B, 24, 32, 64, 64]
        states_stack = states_stack_orig.to(dtype=adapter_dtype)
        hiddens_stack = torch.stack(layer_hiddens, dim=1).to(dtype=adapter_dtype)           # [B, 24, 2048]
        r_all_layers = self.memory_probes.forward_all_layers(states_stack, hiddens_stack)

        # Шаг 2: Формирование послойных запросов Q in R^[B, 24, 512]
        q = self.query_proj(r_all_layers)

        # Шаг 3-4: Агрегация в софт-промпт и вызов K2-Horizon (если не отключён)
        if disable_knowledge_bank:
            o_bank = torch.zeros(
                (B, 4 * self.k_tokens, self.d_llm),
                device=q.device,
                dtype=q.dtype,
            )
        else:
            e = self.perceiver(r_all_layers)
            o_bank, _ = self.knowledge_bank(inputs_embeds=e)

            # Контроль перемешивания знаний между примерами батча (Shuffle-Bank Test)
            if shuffle_bank and B > 1:
                perm = torch.randperm(B)
                o_bank = o_bank[perm]

        # Шаг 5: Multi-Head Cross-Attention -> Z in R^[B, 24, 512]
        if use_memory:
            session_kv = self.memory_bus.build_session_kv_and_update(
                r_all_layers, q, last_entropy=last_entropy
            )
            z = self.cross_attn(
                q,
                o_bank,
                session_kv=session_kv,
                source_type_embed=self.memory_bus.source_type_embed,
                coverage_penalty=self.memory_bus.coverage,
            )
        else:
            z = self.cross_attn(q, o_bank)

        # Шаг 6: Векторизованная низкоранговая реинжекция сразу по всем 24 слоям
        apply_dropout = self.training and (random.random() < modality_dropout)
        if apply_dropout:
            updated_stack = states_stack
            deltas_stack = torch.zeros_like(states_stack)
        else:
            updated_stack, deltas_stack = self.state_reinjection.forward_all_layers(z, states_stack)

        updated_states = []
        delta_states = []
        updated_stack_out = updated_stack.to(dtype=orig_state_dtype)
        for l in range(self.n_layer):
            next_state_l = {
                'att': {
                    'shift': current_states[l]['att']['shift'],
                    'att': updated_stack_out[:, l]
                },
                'ffn': current_states[l]['ffn']
            }
            updated_states.append(next_state_l)
            delta_states.append(deltas_stack[:, l])

        return updated_states, delta_states

    def forward_tbptt(
        self,
        token_chunks: List[torch.Tensor],
        initial_states: Optional[List[Dict[str, Any]]] = None,
        modality_dropout: float = 0.0,
        disable_knowledge_bank: bool = False,
        shuffle_bank: bool = False,
        reset_memory_bus: bool = True,
        disable_memory_bus: bool = False,
        reset_mask: Optional[List[bool]] = None,
        symbolic_only: bool = False,
        chunk_trigger_events: Optional[List[Optional[Dict[int, Dict[str, torch.Tensor]]]]] = None,
        return_arith_losses: bool = False,
        detach_chunk_boundary: bool = False,
        q_valid_masks: Optional[List[Optional[torch.Tensor]]] = None,
        query_toks_cpu: Optional[List[Optional[torch.Tensor]]] = None,
        force_read_boundary: Optional[int] = None,
        skip_vcro_append_from: Optional[int] = None,
    ):
        """
        Почанковая эволюция окна TBPTT (Truncated Backpropagation Through Time).
        Внутри чанка C=128 сохраняется 100% параллелизм RWKV-7.
        На границе чанка c вызывается банк знаний и обновляется состояние перед чанком c+1.

        При detach_chunk_boundary=True (режим train_arith):
        - внутри forward_chunk_with_triggers префикс до первого триггера идёт под no_grad;
        - на границе между чанками вызов K2-Horizon + memory_bus оборачивается в no_grad и отвязывается
          (.detach()), чтобы не строить дорогой граф автограда через замороженный банк знаний 0.9B.
        """
        device = token_chunks[0].device
        B = token_chunks[0].shape[0]
        use_memory = (self.memory_bus is not None) and (not disable_memory_bus)

        # 1. Сброс буферов шины памяти на границах новых эпизодов
        if use_memory:
            if reset_mask is not None:
                self.memory_bus.reset_slots(reset_mask)
            elif reset_memory_bus:
                self.memory_bus.reset_session()
                self.rwkv.clear_mac_context()
        if reset_memory_bus:
            self.rwkv.clear_mac_context()

        # 2. Инициализация или перенос рекуррентных состояний RWKV-7
        if initial_states is None:
            states = self.rwkv.get_initial_states(B, device)
        else:
            states = initial_states

        chunk_logits = []
        all_delta_states = []
        all_current_states = []
        all_arith_losses = []

        sym_hook = self.memory_bus.apply_symbolic_step if use_memory else None
        num_chunks = len(token_chunks)
        rwkv_trainable = any(p.requires_grad for p in self.rwkv.parameters())

        prev_tail_ids = None
        for c_idx, chunk_idx in enumerate(token_chunks):
            trig_ev = (
                chunk_trigger_events[c_idx]
                if chunk_trigger_events is not None and c_idx < len(chunk_trigger_events)
                else None
            )

            # Если чанк 0 стартует с нулей и в нём нет триггеров/символьного обучения/обучаемой LoRA,
            # граф градиентов на этом прогоне не нужен.
            skip_grad_chunk0 = (
                c_idx == 0
                and initial_states is None
                and self.training
                and not symbolic_only
                and not trig_ev
                and not rwkv_trainable
            )
            if skip_grad_chunk0:
                with torch.no_grad():
                    logits_c, states, _, _, layer_hiddens = self.rwkv(
                        idx=chunk_idx,
                        states=states,
                        return_layer_hiddens=True,
                        symbolic_contour=sym_hook,
                    )
            else:
                # Прогон чанка с разбиением по точкам арифметических триггеров.
                # При detach_chunk_boundary=True и замороженном RWKV префикс до первого триггера идёт без графа.
                logits_c, states, layer_hiddens, c_arith_pairs, c_arith_losses = self.forward_chunk_with_triggers(
                    chunk_idx=chunk_idx,
                    states=states,
                    sym_hook=sym_hook,
                    trigger_events=trig_ev,
                    rwkv_frozen=(detach_chunk_boundary and not rwkv_trainable),
                    prev_tail_ids=prev_tail_ids,
                )
                for d_l, s_l in c_arith_pairs:
                    all_delta_states.append(d_l)
                    all_current_states.append(s_l)
                all_arith_losses.extend(c_arith_losses)

            win_len = getattr(self.arith_module, "win_len", 32) if getattr(self, "arith_module", None) is not None else 32
            prev_tail_ids = chunk_idx[:, -win_len:].detach()
            chunk_logits.append(logits_c)

            # 3. Обновление состояния и MAC-контекста на границе чанка (включая force_read_boundary)
            do_boundary = (c_idx <= force_read_boundary) if (force_read_boundary is not None) else (c_idx < num_chunks - 1)
            if do_boundary:
                qv_c = q_valid_masks[c_idx] if (q_valid_masks is not None and c_idx < len(q_valid_masks)) else None
                qt_c = query_toks_cpu[c_idx] if (query_toks_cpu is not None and c_idx < len(query_toks_cpu)) else None
                ct_c = chunk_idx.detach().to("cpu", dtype=torch.int64)
                skip_v_app = (skip_vcro_append_from is not None and c_idx >= skip_vcro_append_from)
                current_s_list = [s['att']['att'] for s in states]
                all_current_states.append(current_s_list)
                last_entropy = 0.0
                if self.memory_bus is not None:
                    with torch.no_grad():
                        probs = F.softmax(logits_c[:, -1, :].float(), dim=-1)
                        last_entropy = float(-(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1).mean().item())

                # Если обучаются только символьный контур или арифметический модуль,
                # замороженный K2-Horizon (0.9B) и адаптеры не должны строить граф автограда.
                if symbolic_only or detach_chunk_boundary:
                    with torch.no_grad():
                        states, delta_states = self.forward_chunk_knowledge(
                            states,
                            layer_hiddens,
                            modality_dropout=modality_dropout,
                            disable_knowledge_bank=disable_knowledge_bank,
                            shuffle_bank=shuffle_bank,
                            last_entropy=last_entropy,
                            disable_memory_bus=disable_memory_bus,
                            q_valid_mask=qv_c,
                            query_tok_cpu=qt_c,
                            chunk_tok_cpu=ct_c,
                            skip_vcro_append=skip_v_app,
                        )
                        states = [
                            {
                                'att': {'shift': s['att']['shift'].detach(), 'att': s['att']['att'].detach()},
                                'ffn': {'shift': s['ffn']['shift'].detach()},
                            }
                            for s in states
                        ]
                else:
                    states, delta_states = self.forward_chunk_knowledge(
                        states,
                        layer_hiddens,
                        modality_dropout=modality_dropout,
                        disable_knowledge_bank=disable_knowledge_bank,
                        shuffle_bank=shuffle_bank,
                        last_entropy=last_entropy,
                        disable_memory_bus=disable_memory_bus,
                        q_valid_mask=qv_c,
                        query_tok_cpu=qt_c,
                        chunk_tok_cpu=ct_c,
                        skip_vcro_append=skip_v_app,
                    )

                all_delta_states.append(delta_states)

        if return_arith_losses:
            return chunk_logits, states, all_delta_states, all_current_states, all_arith_losses
        return chunk_logits, states, all_delta_states, all_current_states


def compute_hybrid_loss(
    chunk_logits: List[torch.Tensor],
    target_chunks: List[torch.Tensor],
    delta_states_list: List[List[torch.Tensor]],
    current_states_list: List[List[torch.Tensor]],
    beta_norm: float = 0.01,
    eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Расчет функции потерь гибридной системы:
      L = L_CE + beta * L_norm
      где L_norm = sum_l ( ||Delta S_l||_F^2 / (||S_l||_F^2 + eps) )
    """
    # 1. Почанковый Cross-Entropy (с защитой от NaN при 100% замаскированных таргетах -100)
    ce_losses = []
    for logits_c, targets_c in zip(chunk_logits, target_chunks):
        flat_t = targets_c.reshape(-1)
        if (flat_t != -100).any():
            loss_c = F.cross_entropy(logits_c.reshape(-1, logits_c.size(-1)), flat_t, ignore_index=-100)
            ce_losses.append(loss_c)
    if len(ce_losses) > 0:
        l_ce = torch.stack(ce_losses).mean()
    else:
        l_ce = chunk_logits[0].sum() * 0.0

    # 2. Регуляризатор нормы низкорангового обновления
    norm_losses = []
    for delta_list, current_list in zip(delta_states_list, current_states_list):
        for delta_s, s in zip(delta_list, current_list):
            delta_norm_sq = torch.sum(delta_s.pow(2))
            s_norm_sq = torch.sum(s.pow(2))
            norm_loss_l = delta_norm_sq / (s_norm_sq + eps)
            norm_losses.append(norm_loss_l)

    if len(norm_losses) > 0:
        l_norm = torch.stack(norm_losses).mean()
    else:
        l_norm = torch.tensor(0.0, device=l_ce.device)

    total_loss = l_ce + beta_norm * l_norm
    return total_loss, l_ce, l_norm



# =============================================================================
# 8. ДИНАМИЧЕСКИЙ ЗАГРУЗЧИК ВЕСОВ
# =============================================================================

def load_and_instantiate_model_v7a(checkpoint_path: str, device: str = 'cuda') -> RWKV7aLM:
    print(f"Inspecting weights from: {checkpoint_path}")
    z = torch.load(checkpoint_path, map_location='cpu')
    
    vocab_size = z['emb.weight'].shape[0]
    n_embd = z['emb.weight'].shape[1]
    
    n_layer = 0
    while f'blocks.{n_layer}.ln1.weight' in z:
        n_layer += 1
        
    H, N = z['blocks.0.att.r_k'].shape
    head_size = N
    
    d_decay = z['blocks.0.att.w1'].shape[1]
    d_aaa = z['blocks.0.att.a1'].shape[1]
    d_mv = z['blocks.0.att.v1'].shape[1]
    d_gate = z['blocks.0.att.g1'].shape[1]
    
    dim_ffn = z['blocks.0.ffn.key.weight'].shape[0]
    
    print(f"Parameters detected: n_layer={n_layer}, n_embd={n_embd}, vocab_size={vocab_size}, head_size={head_size}")
    
    model = RWKV7aLM(
        vocab_size=vocab_size,
        n_embd=n_embd,
        n_layer=n_layer,
        head_size=head_size,
        dim_ffn=dim_ffn,
        d_decay=d_decay,
        d_aaa=d_aaa,
        d_mv=d_mv,
        d_gate=d_gate
    )
    
    z['blocks.0.att.v0'] = z['blocks.0.att.a0']
    z['blocks.0.att.v1'] = z['blocks.0.att.a1']
    z['blocks.0.att.v2'] = z['blocks.0.att.a2']
    
    print("Merging dynamic DE-embeddings (emb.weight @ s_emb_x.weight.t)...")
    emb_weight = z['emb.weight'].float()
    ln0_w = z['blocks.0.ln0.weight'].float()
    ln0_b = z['blocks.0.ln0.bias'].float()
    emb_normalized = F.layer_norm(emb_weight, (n_embd,), weight=ln0_w, bias=ln0_b)
    
    for i in range(n_layer):
        s_emb_base = z[f'blocks.{i}.ffn.s_emb.weight'].float()
        s_emb_x = z[f'blocks.{i}.ffn.s_emb_x.weight'].float()
        
        merged_s_emb = s_emb_base + emb_normalized @ s_emb_x.t()
        z[f'blocks.{i}.ffn.s_emb.weight'] = merged_s_emb
        del z[f'blocks.{i}.ffn.s_emb_x.weight']

    new_state_dict = {}
    for k, v in z.items():
        if v.ndim == 3 and v.shape[0] == 1 and v.shape[1] == 1:
            v = v.squeeze()
        new_state_dict[k] = v.to(dtype=torch.float32)
        
    model.load_state_dict(new_state_dict, strict=True)
    model.to(device)
    
    if RWKV7_MODE == "bf16":
        model.to(dtype=torch.bfloat16)
        
    print("✅ Model loaded.")
    return model


def load_rwkv7_from_safetensors(model: RWKV7aLM, model_dir: str, device: str = 'cpu') -> RWKV7aLM:
    """
    Загружает веса RWKV-7 G1k (например, RWKV7-G1k-1.5B) из набора файлов safetensors.
    """
    import glob
    from safetensors.torch import load_file
    
    sf_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not sf_files:
        raise FileNotFoundError(f"Файлы *.safetensors не найдены в {model_dir}")
        
    print(f"[RWKV-7 Loader] Загрузка весов из {len(sf_files)} файлов safetensors...")
    state_dict = {}
    for sf in sf_files:
        w = load_file(sf, device=device)
        for k, v in w.items():
            new_k = k[6:] if k.startswith("rwkv7.") else k
            state_dict[new_k] = v
            
    model_state = model.state_dict()
    adjusted_state = {}
    for k, v in state_dict.items():
        if k in model_state:
            if v.shape != model_state[k].shape and v.squeeze().shape == model_state[k].shape:
                adjusted_state[k] = v.squeeze()
            else:
                adjusted_state[k] = v
        else:
            adjusted_state[k] = v
            
    missing, unexpected = model.load_state_dict(adjusted_state, strict=True)
    print(f"[RWKV-7 Loader] Успешно загружено 100% весов RWKV-7 (strict=True, missing={len(missing)}, unexpected={len(unexpected)})")
    return model
