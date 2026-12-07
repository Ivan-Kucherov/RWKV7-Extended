#include <ATen/ATen.h>
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kWarpsPerBlock = 4;

union I4C16 {
    int4 i4;
    int8_t c[16];
};

union U4BF8 {
    uint4 u4;
    __nv_bfloat162 bf2[4];
};

__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int M_BATCH>
__global__ void w8a16_gemv_bf16_kernel(
    const at::BFloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ scales,
    at::BFloat16* __restrict__ y,
    int N,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (n >= N) return;

    const int k_v16 = K >> 4;
    const int4* w_row = reinterpret_cast<const int4*>(w_q + static_cast<int64_t>(n) * K);

    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = 0.0f;
    }

    for (int kv = lane; kv < k_v16; kv += 32) {
        I4C16 wp;
        wp.i4 = w_row[kv];
        float wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            wf[j] = static_cast<float>(wp.c[j]);
        }

        const int x_off_u4 = kv * 2;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K);
            U4BF8 x0, x1;
            x0.u4 = x_row[x_off_u4 + 0];
            x1.u4 = x_row[x_off_u4 + 1];
            float s = acc[m];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(x0.bf2[j]);
                s = fmaf(f0.x, wf[j * 2 + 0], fmaf(f0.y, wf[j * 2 + 1], s));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f1 = __bfloat1622float2(x1.bf2[j]);
                s = fmaf(f1.x, wf[8 + j * 2 + 0], fmaf(f1.y, wf[8 + j * 2 + 1], s));
            }
            acc[m] = s;
        }
    }

    const float sc = scales[n];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float tot = warp_sum_all(acc[m]);
        if (lane == 0) {
            *reinterpret_cast<__nv_bfloat16*>(y + static_cast<int64_t>(m) * N + n) = __float2bfloat16_rn(tot * sc);
        }
    }
}

} // namespace

torch::Tensor w8a16_gemv_bf16_cuda(torch::Tensor x, torch::Tensor w_q, torch::Tensor scales) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w_q.size(0));
    auto y = torch::empty({M, N}, x.options());
    const int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    auto stream = at::cuda::getCurrentCUDAStream();

    const auto* xp = x.data_ptr<at::BFloat16>();
    const auto* wp = w_q.data_ptr<int8_t>();
    const auto* sp = scales.data_ptr<float>();
    auto* yp = y.data_ptr<at::BFloat16>();

    switch (M) {
        case 1: w8a16_gemv_bf16_kernel<1><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(xp, wp, sp, yp, N, K); break;
        case 2: w8a16_gemv_bf16_kernel<2><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(xp, wp, sp, yp, N, K); break;
        case 3: w8a16_gemv_bf16_kernel<3><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(xp, wp, sp, yp, N, K); break;
        case 4: w8a16_gemv_bf16_kernel<4><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(xp, wp, sp, yp, N, K); break;
        case 5: w8a16_gemv_bf16_kernel<5><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(xp, wp, sp, yp, N, K); break;
        case 6: w8a16_gemv_bf16_kernel<6><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(xp, wp, sp, yp, N, K); break;
        case 7: w8a16_gemv_bf16_kernel<7><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(xp, wp, sp, yp, N, K); break;
        case 8: w8a16_gemv_bf16_kernel<8><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(xp, wp, sp, yp, N, K); break;
        default: TORCH_CHECK(false, "w8a16_gemv_bf16 supports 1 <= M <= 8, got M=", M);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
