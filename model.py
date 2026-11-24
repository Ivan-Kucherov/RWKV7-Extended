import math
import os
import random
import warnings
from typing import Optional, Dict, Tuple, List, Union, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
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
def rwkv7_op(r, w, k, v, a, b, state=None, head_size=None, force_jit: bool = False):
    B, T, C = r.shape
    if head_size is None:
        head_size = HEAD_SIZE
    H = C // head_size
    N = head_size
    
    cuda_op = _load_rwkv7_cuda_for_head_size(head_size, verbose=False)
    # Плиточное CUDA-ядро Ampere имеет размер тайла CHUNK_LEN=16.
    # Его можно использовать только если длина последовательности T кратна 16 (например, при обучении с чанками 128).
    # При T % 16 != 0 (включая инференс токен-за-токеном с T=1) паддинг стирает рекуррентное состояние затуханием,
    # поэтому используется математически точный PyTorch forward.
    use_cuda = (cuda_op is not None and r.is_cuda and RWKV7_MODE == "bf16" and not force_jit and (T % CHUNK_LEN == 0))
    
    if use_cuda:
        orig_dtype = r.dtype
        r, w, k, v, a, b = [t.to(torch.bfloat16) for t in (r, w, k, v, a, b)]
        if state is not None:
            state = state.to(dtype=torch.bfloat16, device=r.device).contiguous()
        
        out, final_state = cuda_op.apply(r, w, k, v, a, b, state)
        return out.to(orig_dtype), final_state.to(orig_dtype)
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
    current_state = torch.zeros(B, H, N, N, dtype=r.dtype, device=r.device) if state is None else state.to(dtype=r.dtype).clone()
    
    W_SCALE = -0.6065306597
    out_list = []
    for t in range(T):
        w_sig = torch.sigmoid(w[:, t])
        decay = torch.exp(W_SCALE * w_sig).unsqueeze(-2)  # [B, H, 1, N]
        
        vk = v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)
        ab = a[:, t].unsqueeze(-1) * b[:, t].unsqueeze(-2)
        
        current_state = current_state * decay + torch.matmul(current_state, ab) + vk
        out_t = torch.matmul(current_state, r[:, t].unsqueeze(-1)).squeeze(-1)
        out_list.append(out_t)
        
    out = torch.stack(out_list, dim=1)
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

    def forward(self, x, v_first, state=None):
        B, T, C = x.shape
        H, N = self.n_head, self.head_size
        
        if state is None:
            last_x = torch.zeros((B, 1, C), dtype=x.dtype, device=x.device)
            init_att = None
        else:
            last_x = state['shift']
            init_att = state['att']
            
        # 1. Временной сдвиг (Prepend Trick) с использованием оптимизированного Mix6 CUDA-ядра
        x_ext = torch.cat([last_x, x], dim=1)
        xr, xw, xk, xv, xa, xg = RWKV7_TMIX_MIX6_BF16_V5_CUDA(
            x_ext, self.x_r, self.x_w, self.x_k, self.x_v, self.x_a, self.x_g
        )
        xr, xw, xk, xv, xa, xg = xr[:, 1:], xw[:, 1:], xk[:, 1:], xv[:, 1:], xa[:, 1:], xg[:, 1:]
        
        r = self.receptance(xr)
        w = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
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
        
        # 4. Быстрый перенос скрытого состояния v (state transfer)
        if self.layer_id == 0:
            v_first = v
        else:
            v12 = (xv @ self.v1) @ self.v2
            v = RWKV7_TMIX_VRES_GATE_BF16_V1_CUDA(v, v_first, self.v0, v12)
            
        # 5. Вычисление основного оператора внимания
        y, final_att = rwkv7_op(r, w, new_k, v, neg_kk, kka, state=init_att, head_size=N)
        
        # 6. Групповая нормировка и рекуррентная коррекция в едином быстром ядре
        if N != 64:
            xg_out = tmix_lnx_rkvres_xg_fallback(y, r, new_k, v, self.r_k, self.ln_x.weight, self.ln_x.bias, g, N)
        else:
            xg_out = RWKV7_TMIX_LNX_RKVRES_XG_BF16_V1_CUDA(y, r, new_k, v, self.r_k, self.ln_x.weight, self.ln_x.bias, g)
        
        next_state = {
            'shift': x[:, -1:, :].clone(),
            'att': final_att
        }
        return self.output(xg_out), v_first, next_state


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

    def forward(self, x, idx, v_first, state=None):
        if self.layer_id == 0:
            x = self.ln0(x)
            
        att_state = state['att'] if state is not None else None
        xx, v_first, next_att_state = self.att(self.ln1(x), v_first, state=att_state)
        x = x + xx
        
        ffn_state = state['ffn'] if state is not None else None
        xx, next_ffn_state = self.ffn(self.ln2(x), idx, state=ffn_state)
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
    Зонды памяти P_l: базовые обучаемые ключи [N=24, M=8, H=32, d_h=64]
    + динамическая поправка от скрытого состояния последнего токена чанка h_l in R^2048.
    Считывание матрицы ассоциативной памяти S_l:
        R_l = einsum('b m h d, b h d k -> b m h k', P_l, S_l)
    Бюджет параметров: ~1.11 млн.
    """
    def __init__(
        self,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        n_probes: int = 8,
        hidden_size: int = 2048,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_probes = n_probes
        self.hidden_size = hidden_size

        # 1. Базовые ключи P_base [24, 8, 32, 64] -> 393 216 параметров
        self.p_base = nn.Parameter(torch.randn(n_layer, n_probes, n_heads, head_dim) * 0.02)

        # 2. Общая нелинейная проекция h_l: 2048 -> 256 -> 524 544 параметров
        self.shared_proj = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.SiLU()
        )

        # 3. Динамическая голова модуляции: 256 -> (n_probes * head_dim = 512) -> 131 584 параметров
        self.delta_proj = nn.Linear(256, n_probes * head_dim)

        # 4. Обучаемые послойные масштабирующие коэффициенты [24, 1, 8, 1, 64] -> 12 288 параметров
        self.layer_scales = nn.Parameter(torch.ones(n_layer, 1, n_probes, 1, head_dim) * 0.1)

    def forward(
        self,
        layer_idx: int,
        state_s: torch.Tensor,
        h_last: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            layer_idx: индекс слоя RWKV-7 (0..23)
            state_s: матрица состояния [B, H=32, d_h=64, d_h=64]
            h_last: вектор скрытого состояния последнего токена чанка [B, hidden_size=2048]
        Returns:
            R_l: считанные представления [B, n_probes=8, hidden_size=2048]
        """
        B = state_s.shape[0]

        # Динамическая поправка: [B, 256] -> [B, 8, 1, 64]
        h_feat = self.shared_proj(h_last)
        delta_p = self.delta_proj(h_feat).view(B, self.n_probes, 1, self.head_dim)
        delta_p = delta_p * self.layer_scales[layer_idx]

        # P_l: [B, 8, 32, 64]
        p_l = self.p_base[layer_idx].unsqueeze(0) + delta_p

        # R_l: einsum('b m h d, b h d k -> b m h k', p_l, state_s) -> [B, 8, 32, 64]
        r_l = torch.einsum('bmhd,bhdk->bmhk', p_l, state_s)

        # Объединяем головы H * d_h = 32 * 64 = 2048 -> [B, 8, 2048]
        return r_l.reshape(B, self.n_probes, self.n_heads * self.head_dim)


class FactorizedQueryProjection(nn.Module):
    """
    Проекция запросов W_q:
    Факторизация по 32 головам:
      - Общий слой над (M * d_h = 8 * 64 = 512 -> 64) [32 768 параметров]
      - Послойная матрица (32 * 64 = 2048 -> 512) для каждого из 24 слоев [25.18 млн параметров]
    Итоговый тензор запросов: Q in R^[B, 24, 512].
    Бюджет параметров: ~25.20 млн.
    """
    def __init__(
        self,
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        n_probes: int = 8,
        d_attn: int = 512
    ):
        super().__init__()
        self.n_layer = n_layer
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_probes = n_probes
        self.d_attn = d_attn

        # Общий слой по головам: 512 -> 64
        self.head_proj = nn.Linear(n_probes * head_dim, head_dim)

        # Послойный линейный слой для каждого из 24 слоев: 2048 -> 512
        self.layer_projs = nn.ModuleList([
            nn.Linear(n_heads * head_dim, d_attn) for _ in range(n_layer)
        ])

    def forward(self, r_all_layers: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            r_all_layers: список из 24 тензоров R_l формы [B, n_probes=8, 2048]
        Returns:
            Q: тензор запросов [B, n_layer=24, d_attn=512]
        """
        B = r_all_layers[0].shape[0]
        q_layers = []

        for l_idx, r_l in enumerate(r_all_layers):
            # r_l: [B, 8, 32, 64] -> переставляем в [B, 32, 8, 64] -> [B, 32, 512]
            r_heads = r_l.view(B, self.n_probes, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
            r_heads = r_heads.reshape(B, self.n_heads, self.n_probes * self.head_dim)

            # Общая проекция голов: [B, 32, 64] -> [B, 2048]
            head_out = self.head_proj(r_heads).reshape(B, self.n_heads * self.head_dim)

            # Послойная проекция: [B, 2048] -> [B, 512]
            q_l = self.layer_projs[l_idx](head_out)
            q_layers.append(q_l)

        # Стек по слоям: [B, 24, 512]
        return torch.stack(q_layers, dim=1)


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

    def forward(self, r_all_layers: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            r_all_layers: список из 24 тензоров R_l формы [B, 8, 2048]
        Returns:
            E: софт-промпт [B, K=8, D_llm=1536]
        """
        B = r_all_layers[0].shape[0]

        # Собираем все 24 слоя: [B, 24, 8, 2048]
        r_stack = torch.stack(r_all_layers, dim=1)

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

    def forward(self, q: torch.Tensor, bank_outputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q: тензор запросов RWKV-7 [B, 24, 512]
            bank_outputs: конкатенированные выходы слоев K2-Horizon [B, 32, 1536]
        Returns:
            Z: извлеченные знания для каждого слоя [B, 24, 512]
        """
        # Проекция банка: [B, 32, 512]
        kv = self.bank_proj(bank_outputs)

        # Cross-Attention
        q_norm = self.ln_q(q)
        kv_norm = self.ln_kv(kv)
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
        rank: int = 4
    ):
        super().__init__()
        self.n_layer = n_layer
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.rank = rank

        # Эмбеддинги слоев [24, 512] и голов [32, 64]
        self.layer_embed = nn.Parameter(torch.randn(n_layer, d_attn) * 0.02)
        self.head_embed = nn.Parameter(torch.randn(n_heads, head_dim) * 0.02)

        # Общий MLP: 576 -> 512 -> 512
        in_dim = d_attn + head_dim
        out_dim = 2 * rank * head_dim  # 2 * 4 * 64 = 512
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim)
        )

        # Обучаемые скалярные гейты alpha_l, строго инициализированные нулем!
        self.alpha = nn.Parameter(torch.zeros(n_layer))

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

        # Общий вектор входа MLP: [B, 32, 576]
        mlp_in = torch.cat([z_cond, head_cond], dim=-1)

        # Выход MLP: [B, 32, 512]
        mlp_out = self.mlp(mlp_in)

        # Разбиваем на u и v: [B, 32, 4, 64] и [B, 32, 4, 64]
        factors = mlp_out.view(B, self.n_heads, 2, self.rank, self.head_dim)
        u = factors[:, :, 0]
        v = factors[:, :, 1]

        # Низкоранговое обновление Delta S: u @ v.T -> [B, 32, 64, 64]
        delta_s = torch.einsum('b h r d, b h r k -> b h d k', u, v)

        # Гейтированное сложение с zero-init: S^(c+1) = S^(c) + tanh(alpha_l) * Delta S_l
        gate = torch.tanh(self.alpha[layer_idx])
        updated_state_s = state_s + gate * delta_s

        return updated_state_s, delta_s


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
        return_layer_hiddens: bool = True
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]], Optional[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        if inputs_embeds is not None:
            x = inputs_embeds
            B, T, _ = x.shape
            dummy_idx = torch.zeros((B, T), dtype=torch.long, device=x.device)
            idx = dummy_idx
        else:
            B, T = idx.shape
            x = self.emb(idx)

        if states is None:
            states = [None] * self.n_layer

        next_states = []
        layer_hiddens = []
        v_first = None

        for i, block in enumerate(self.blocks):
            x, v_first, next_state = block(x, idx, v_first, state=states[i])
            next_states.append(next_state)
            if return_layer_hiddens:
                # Извлекаем скрытое состояние последнего токена чанка h_l^(c) in R^[B, 2048]
                layer_hiddens.append(x[:, -1, :])

        x_out = self.ln_out(x)
        logits = self.head(x_out)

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
            # Автоматическая синхронизация устройств при оффлоаде K2-Horizon на CPU
            target_device = next(self.hf_model.parameters()).device
            target_dtype = next(self.hf_model.parameters()).dtype
            inputs_device = inputs_embeds.to(device=target_device, dtype=target_dtype)
            pos_device = position_ids.to(device=target_device)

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
        rank: int = 4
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

        # 1. Рекуррентное ядро RWKV-7
        self.rwkv = rwkv_model if rwkv_model is not None else RWKV7aLM(
            vocab_size=65536, n_embd=hidden_size, n_layer=n_layer, head_size=head_dim
        )

        # 2. Внешний банк знаний K2-Horizon
        self.knowledge_bank = knowledge_bank if knowledge_bank is not None else K2HorizonKnowledgeBank()

        # 3. Адаптеры интерфейса
        init_scale = self.knowledge_bank.get_embed_tokens_norm()
        self.memory_probes = DynamicMemoryProbes(
            n_layer=n_layer, n_heads=n_heads, head_dim=head_dim, n_probes=n_probes, hidden_size=hidden_size
        )
        self.query_proj = FactorizedQueryProjection(
            n_layer=n_layer, n_heads=n_heads, head_dim=head_dim, n_probes=n_probes, d_attn=d_attn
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

    def count_adapter_parameters(self) -> Dict[str, int]:
        """Возвращает точный подсчет обучаемых параметров адаптеров."""
        counts = {
            'memory_probes': sum(p.numel() for p in self.memory_probes.parameters() if p.requires_grad),
            'query_proj': sum(p.numel() for p in self.query_proj.parameters() if p.requires_grad),
            'perceiver': sum(p.numel() for p in self.perceiver.parameters() if p.requires_grad),
            'cross_attn': sum(p.numel() for p in self.cross_attn.parameters() if p.requires_grad),
            'state_reinjection': sum(p.numel() for p in self.state_reinjection.parameters() if p.requires_grad)
        }
        counts['total_adapters'] = sum(counts.values())
        return counts

    def forward_chunk_knowledge(
        self,
        current_states: List[Dict[str, Any]],
        layer_hiddens: List[torch.Tensor],
        modality_dropout: float = 0.0,
        disable_knowledge_bank: bool = False,
        shuffle_bank: bool = False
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

        # Контрольный бейзлайн (Ablation: Delta S = 0)
        if disable_knowledge_bank:
            delta_states = [torch.zeros_like(s['att']['att']) for s in current_states]
            return current_states, delta_states

        # Шаг 1: Чтение из матриц состояния каждого слоя
        r_all_layers = []
        for l in range(self.n_layer):
            s_l = current_states[l]['att']['att']
            h_l = layer_hiddens[l]
            r_l = self.memory_probes(l, s_l, h_l)
            r_all_layers.append(r_l)

        # Шаг 2: Формирование послойных запросов Q in R^[B, 24, 512]
        q = self.query_proj(r_all_layers)

        # Шаг 3: Агрегация в непрерывный софт-промпт E in R^[B, 8, 1536]
        e = self.perceiver(r_all_layers)

        # Шаг 4: Однопроходный вызов K2-Horizon (замороженная модель, 1 проход на чанк)
        o_bank, _ = self.knowledge_bank(inputs_embeds=e)

        # Контроль перемешивания знаний между примерами батча (Shuffle-Bank Test)
        if shuffle_bank and B > 1:
            perm = torch.randperm(B)
            o_bank = o_bank[perm]

        # Шаг 5: Multi-Head Cross-Attention -> Z in R^[B, 24, 512]
        z = self.cross_attn(q, o_bank)

        # Шаг 6: Низкоранговая реинжекция в состояния слоев RWKV-7
        updated_states = []
        delta_states = []

        # Modality Dropout (с вероятностью p зануляем Delta S)
        apply_dropout = self.training and (random.random() < modality_dropout)

        for l in range(self.n_layer):
            s_l = current_states[l]['att']['att']
            z_l = z[:, l, :]

            if apply_dropout:
                delta_s = torch.zeros_like(s_l)
                updated_s = s_l
            else:
                updated_s, delta_s = self.state_reinjection(l, z_l, s_l)

            # Формируем обновленное состояние для следующего чанка
            next_state_l = {
                'att': {
                    'shift': current_states[l]['att']['shift'],
                    'att': updated_s
                },
                'ffn': current_states[l]['ffn']
            }
            updated_states.append(next_state_l)
            delta_states.append(delta_s)

        return updated_states, delta_states

    def forward_tbptt(
        self,
        token_chunks: List[torch.Tensor],
        initial_states: Optional[List[Dict[str, Any]]] = None,
        modality_dropout: float = 0.0,
        disable_knowledge_bank: bool = False,
        shuffle_bank: bool = False
    ) -> Tuple[List[torch.Tensor], List[Dict[str, Any]], List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        """
        Почанковая эволюция окна TBPTT (Truncated Backpropagation Through Time).
        Внутри чанка C=128 сохраняется 100% параллелизм RWKV-7.
        На границе чанка c вызывается банк знаний и обновляется состояние перед чанком c+1.
        """
        device = token_chunks[0].device
        B = token_chunks[0].shape[0]

        if initial_states is None:
            states = self.rwkv.get_initial_states(B, device)
        else:
            states = initial_states

        chunk_logits = []
        all_delta_states = []
        all_current_states = []

        num_chunks = len(token_chunks)
        for c_idx, chunk_idx in enumerate(token_chunks):
            # Прогон чанка через RWKV-7
            logits_c, states, _, _, layer_hiddens = self.rwkv(
                idx=chunk_idx, states=states, return_layer_hiddens=True
            )
            chunk_logits.append(logits_c)

            # Сохраняем текущие состояния
            current_s_list = [s['att']['att'] for s in states]
            all_current_states.append(current_s_list)

            # Обновление состояния на границе чанка перед следующим чанком
            if c_idx < num_chunks - 1:
                states, delta_states = self.forward_chunk_knowledge(
                    states,
                    layer_hiddens,
                    modality_dropout=modality_dropout,
                    disable_knowledge_bank=disable_knowledge_bank,
                    shuffle_bank=shuffle_bank
                )
                all_delta_states.append(delta_states)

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
    # 1. Почанковый Cross-Entropy (экономит VRAM по сравнению с гигантским тензором)
    ce_losses = []
    for logits_c, targets_c in zip(chunk_logits, target_chunks):
        loss_c = F.cross_entropy(logits_c.view(-1, logits_c.size(-1)), targets_c.view(-1))
        ce_losses.append(loss_c)
    l_ce = torch.stack(ce_losses).mean()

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
