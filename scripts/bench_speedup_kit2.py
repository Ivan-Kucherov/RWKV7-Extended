import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F

from model import (
    load_rwkv7_t1_fused_cuda,
    load_rwkv7_fast_infer_cuda,
    tmix_lnx_rkvres_xg_fallback,
)
from src.memory.symbolic_contour import _get_symbolic_cpu_fast, DynamicSessionEngram
import scripts.bench_speedup_kit1 as kit1


@torch.no_grad()
def verify_native_kernels():
    print("=== [0/2] JIT-компиляция и модульный тест паритета ядер Комплекта 2 ===")
    ok_cu = load_rwkv7_t1_fused_cuda(verbose=True)
    assert ok_cu, "Не удалось скомпилировать rwkv7_t1_fused_lib!"
    ok_fi = load_rwkv7_fast_infer_cuda(verbose=False)
    assert ok_fi, "rwkv7_fast_infer_lib недоступен!"
    cpp_mod = _get_symbolic_cpu_fast()
    assert cpp_mod is not None, "Не удалось скомпилировать symbolic_cpu_fast_lib!"

    torch.manual_seed(0)
    dev = "cuda"
    B, C, H = 6, 2048, 32

    # 1. tmix_shift_mix6_t1
    x = torch.randn(B, 1, C, device=dev, dtype=torch.bfloat16)
    lx = torch.randn(B, 1, C, device=dev, dtype=torch.bfloat16)
    ps = [torch.randn(C, device=dev, dtype=torch.bfloat16) for _ in range(6)]
    outs_cu = torch.ops.rwkv7_t1_fused.tmix_shift_mix6_t1(x, lx, *ps)
    xx = lx - x
    outs_ref = [x + xx * p for p in ps]
    d_m6 = max((a.float() - b.float()).abs().max().item() for a, b in zip(outs_cu, outs_ref))
    print(f"  [OK] tmix_shift_mix6_t1   : max_diff={d_m6:.2e}")
    assert d_m6 < 2e-2

    # 2. cmix_shift_t1 + relu_sq_inplace
    xk = torch.randn(C, device=dev, dtype=torch.bfloat16)
    k_cu = torch.ops.rwkv7_t1_fused.cmix_shift_t1(x, lx, xk)
    k_ref = x + (lx - x) * xk
    assert (k_cu.float() - k_ref.float()).abs().max().item() < 2e-2
    z = torch.randn(B, 1, 8192, device=dev, dtype=torch.bfloat16)
    z_ref = torch.relu(z) ** 2
    torch.ops.rwkv7_t1_fused.relu_sq_inplace(z)
    d_rsq = (z.float() - z_ref.float()).abs().max().item()
    print(f"  [OK] cmix_shift + relu_sq : max_diff={d_rsq:.2e}")
    assert d_rsq < 2e-2

    # 3. wkv7_infer_t1_fast vs rwkv7_fast_infer.forward
    r, w, k, v, a, b_t = [torch.randn(B, 1, C, device=dev, dtype=torch.bfloat16) * 0.3 for _ in range(6)]
    st1 = torch.randn(B, H, 64, 64, device=dev, dtype=torch.float32) * 0.2
    st2 = st1.clone()
    y1 = torch.empty(B, 1, C, device=dev, dtype=torch.bfloat16)
    y2 = torch.empty(B, 1, C, device=dev, dtype=torch.bfloat16)
    torch.ops.rwkv7_fast_infer.forward(st1, r, w, k, v, a, b_t, y1)
    torch.ops.rwkv7_t1_fused.wkv7_infer_t1_fast(st2, r, w, k, v, a, b_t, y2)
    dy = (y1.float() - y2.float()).abs().max().item()
    ds = (st1 - st2).abs().max().item()
    print(f"  [OK] wkv7_infer_t1_fast   : max_diff(y)={dy:.2e}, max_diff(S)={ds:.2e}")
    assert dy < 2e-2 and ds < 1e-5

    # 4. tmix_lnx_rkvres_xg_t1
    rk = torch.randn(H, 64, device=dev, dtype=torch.bfloat16)
    lw = torch.randn(C, device=dev, dtype=torch.bfloat16)
    lb = torch.randn(C, device=dev, dtype=torch.bfloat16)
    g = torch.randn(B, 1, C, device=dev, dtype=torch.bfloat16)
    xg_cu = torch.ops.rwkv7_t1_fused.tmix_lnx_rkvres_xg_t1(y1, r, k, v, rk, lw, lb, g)
    xg_ref = tmix_lnx_rkvres_xg_fallback(y1.float(), r.float(), k.float(), v.float(), rk.float(), lw.float(), lb.float(), g.float(), 64)
    d_lnx = (xg_cu.float() - xg_ref).abs().max().item()
    print(f"  [OK] tmix_lnx_rkvres_xg_t1: max_diff={d_lnx:.2e}")
    assert d_lnx < 5e-2

    # 5. logits_logz_entropy_bf16
    lg = torch.randn(B, 65536, device=dev, dtype=torch.bfloat16) * 4.0
    logz_cu, ent_cu = torch.ops.rwkv7_t1_fused.logits_logz_entropy_bf16(lg)
    lp_ref = F.log_softmax(lg.float(), dim=-1)
    logz_ref = torch.logsumexp(lg.float(), dim=-1)
    ent_ref = -(torch.exp(lp_ref) * lp_ref).sum(dim=-1)
    d_lz = (logz_cu - logz_ref).abs().max().item()
    d_en = (ent_cu - ent_ref).abs().max().item()
    print(f"  [OK] logits_logz_entropy  : max_diff(logZ)={d_lz:.2e}, max_diff(H)={d_en:.2e}")
    assert d_lz < 1e-4 and d_en < 2e-4

    # 6. symbolic_cpu_fast (Engram hash + bloom + read + flush parity)
    eng = DynamicSessionEngram(num_slots=4096, num_heads=4, engram_dim=64, hidden_size=128)
    eng._ensure_batch_slots(2)
    t_seq = torch.tensor([[10, 20, 30, 10, 20, 30], [5, 6, 7, 5, 6, 7]], dtype=torch.int64)
    for t in range(6):
        ret, hit, sp, bp, vt0 = eng.step_t1_cpu_read(t_seq[:, t : t + 1], use_cuda=False)
        wvec = torch.ones((2, 1, 64), dtype=torch.bfloat16) * float(t + 1)
        eng.step_t1_enqueue_write(sp, bp, vt0, wvec)
        eng.flush_pending_writes()
    assert float(hit[0, 0].item()) == 1.0 and float(ret[0, 0, 0].item()) > 0.0, "Engram C++ hit expected on repeated 3-gram!"
    print(f"  [OK] symbolic_cpu_fast    : repeated 3-gram hit={hit[0,0].item():.0f}, val={ret[0,0,0].item():.2f}")


def main():
    verify_native_kernels()
    hybrid, tok = kit1.load_real_model()
    prompts = kit1.load_real_prompts(tok, n=8)
    kit1.check_parity(hybrid, tok, prompts[0])

    print("\n=== [2/2] Бенчмарк декодирования Комплект 2 (Единый CUDA Graph + T1 Fused + C++ Engram) ===")
    kit1.bench_decode(hybrid, tok, prompts, B=1, with_vcro=False, use_grpo_sample=False, label="B=1 Reset (Ptr=OFF)")
    kit1.bench_decode(hybrid, tok, prompts, B=1, with_vcro=True,  use_grpo_sample=False, label="B=1 Persist (Ptr=ON)")
    kit1.bench_decode(hybrid, tok, prompts, B=6, with_vcro=True,  use_grpo_sample=True,  label="B=6 GRPO (Ptr=ON+Sample)")
    kit1.bench_decode(hybrid, tok, prompts, B=8, with_vcro=False, use_grpo_sample=False, label="B=8 Eval (Ptr=OFF)")


if __name__ == "__main__":
    main()