#include <ATen/ATen.h>
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <vector>

namespace {

constexpr int kHeadSize = 64;
constexpr float kLnXEps = 64e-5f;
constexpr float NEXP_HALF_LOG2_E = -0.8750387749145276f;
constexpr float NLOG2_E          = -1.4426950408889634f;

inline int64_t ceil_div(int64_t n, int64_t d) { return (n + d - 1) / d; }

__device__ __forceinline__ __nv_bfloat162 load_bf16x2(const at::BFloat16* p) {
    return *reinterpret_cast<const __nv_bfloat162*>(p);
}

__device__ __forceinline__ void store_bf16x2(at::BFloat16* p, __nv_bfloat162 v) {
    *reinterpret_cast<__nv_bfloat162*>(p) = v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float sanitize_logit(float x) {
    if (isnan(x)) return -1e4f;
    if (isinf(x)) return (x > 0.0f) ? 1e4f : -1e4f;
    return x;
}

// 1. Fused T=1 shift + mix6 (1 kernel instead of 13 per layer)
__global__ void tmix_shift_mix6_t1_kernel(
    const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ last_x,
    const at::BFloat16* __restrict__ x_r,
    const at::BFloat16* __restrict__ x_w,
    const at::BFloat16* __restrict__ x_k,
    const at::BFloat16* __restrict__ x_v,
    const at::BFloat16* __restrict__ x_a,
    const at::BFloat16* __restrict__ x_g,
    at::BFloat16* __restrict__ out_r,
    at::BFloat16* __restrict__ out_w,
    at::BFloat16* __restrict__ out_k,
    at::BFloat16* __restrict__ out_v,
    at::BFloat16* __restrict__ out_a,
    at::BFloat16* __restrict__ out_g,
    int64_t total_pairs,
    int64_t half_c) {
    int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= total_pairs) return;
    int64_t c = (p % half_c) * 2;
    int64_t idx = p * 2;
    __nv_bfloat162 xn = load_bf16x2(x + idx);
    __nv_bfloat162 xp = load_bf16x2(last_x + idx);
    __nv_bfloat162 xx = __hsub2(xp, xn);
    store_bf16x2(out_r + idx, __hadd2(xn, __hmul2(xx, load_bf16x2(x_r + c))));
    store_bf16x2(out_w + idx, __hadd2(xn, __hmul2(xx, load_bf16x2(x_w + c))));
    store_bf16x2(out_k + idx, __hadd2(xn, __hmul2(xx, load_bf16x2(x_k + c))));
    store_bf16x2(out_v + idx, __hadd2(xn, __hmul2(xx, load_bf16x2(x_v + c))));
    store_bf16x2(out_a + idx, __hadd2(xn, __hmul2(xx, load_bf16x2(x_a + c))));
    store_bf16x2(out_g + idx, __hadd2(xn, __hmul2(xx, load_bf16x2(x_g + c))));
}

// 2. Fused T=1 ChannelMix shift
__global__ void cmix_shift_t1_kernel(
    const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ last_x,
    const at::BFloat16* __restrict__ x_k,
    at::BFloat16* __restrict__ out,
    int64_t total_pairs,
    int64_t half_c) {
    int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= total_pairs) return;
    int64_t c = (p % half_c) * 2;
    int64_t idx = p * 2;
    __nv_bfloat162 xn = load_bf16x2(x + idx);
    __nv_bfloat162 xp = load_bf16x2(last_x + idx);
    store_bf16x2(out + idx, __hadd2(xn, __hmul2(__hsub2(xp, xn), load_bf16x2(x_k + c))));
}

// 3. In-place ReLU^2 for ChannelMix
__global__ void relu_sq_inplace_kernel(at::BFloat16* __restrict__ x, int64_t total_pairs) {
    int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= total_pairs) return;
    int64_t idx = p * 2;
    float2 v = __bfloat1622float2(load_bf16x2(x + idx));
    float a = v.x > 0.0f ? v.x : 0.0f;
    float b = v.y > 0.0f ? v.y : 0.0f;
    store_bf16x2(x + idx, __floats2bfloat162_rn(a * a, b * b));
}

// 4. High-occupancy WKV-7 T=1 kernel: 4 threads/row, float4 coalesced, 0 state smem, 2 blocks/head
__global__ void wkv7_infer_t1_fast_kernel(
    int C, int H,
    float* __restrict__ _state,
    const __nv_bfloat16* __restrict__ _r,
    const __nv_bfloat16* __restrict__ _w,
    const __nv_bfloat16* __restrict__ _k,
    const __nv_bfloat16* __restrict__ _v,
    const __nv_bfloat16* __restrict__ _a,
    const __nv_bfloat16* __restrict__ _b,
    __nv_bfloat16* __restrict__ _y) {
    const int bh  = blockIdx.x;
    const int bbb = bh / H;
    const int h   = bh % H;
    const int tx  = threadIdx.x;  // 0..127 (32 rows x 4 threads/row)

    __shared__ float r_s[64], w_s[64], k_s[64], a_s[64], b_s[64];
    const int64_t head_off = (int64_t)bbb * C + (int64_t)h * 64;

    if (tx < 64) {
        int64_t off = head_off + tx;
        float w_in = __bfloat162float(_w[off]);
        w_s[tx] = exp2f(NEXP_HALF_LOG2_E / (1.0f + exp2f(NLOG2_E * w_in)));
        r_s[tx] = __bfloat162float(_r[off]);
        k_s[tx] = __bfloat162float(_k[off]);
        a_s[tx] = __bfloat162float(_a[off]);
        b_s[tx] = __bfloat162float(_b[off]);
    }
    __syncthreads();

    const int row   = blockIdx.y * 32 + (tx >> 2);
    const int lane4 = tx & 3;
    const float vv  = __bfloat162float(_v[head_off + row]);

    float4* row_v4 = reinterpret_cast<float4*>(_state + (int64_t)bh * 4096 + row * 64);

    float4 sv[4];
    float sa = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int v_idx = c * 4 + lane4;
        float4 s = row_v4[v_idx];
        sv[c] = s;
        int j = v_idx * 4;
        sa = fmaf(a_s[j + 0], s.x, sa);
        sa = fmaf(a_s[j + 1], s.y, sa);
        sa = fmaf(a_s[j + 2], s.z, sa);
        sa = fmaf(a_s[j + 3], s.w, sa);
    }
    sa += __shfl_xor_sync(0xffffffffu, sa, 1);
    sa += __shfl_xor_sync(0xffffffffu, sa, 2);

    float y_val = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int v_idx = c * 4 + lane4;
        int j = v_idx * 4;
        float4 s = sv[c];
        s.x = fmaf(s.x, w_s[j + 0], fmaf(sa, b_s[j + 0], vv * k_s[j + 0]));
        s.y = fmaf(s.y, w_s[j + 1], fmaf(sa, b_s[j + 1], vv * k_s[j + 1]));
        s.z = fmaf(s.z, w_s[j + 2], fmaf(sa, b_s[j + 2], vv * k_s[j + 2]));
        s.w = fmaf(s.w, w_s[j + 3], fmaf(sa, b_s[j + 3], vv * k_s[j + 3]));
        row_v4[v_idx] = s;
        y_val = fmaf(s.x, r_s[j + 0], y_val);
        y_val = fmaf(s.y, r_s[j + 1], y_val);
        y_val = fmaf(s.z, r_s[j + 2], y_val);
        y_val = fmaf(s.w, r_s[j + 3], y_val);
    }
    y_val += __shfl_xor_sync(0xffffffffu, y_val, 1);
    y_val += __shfl_xor_sync(0xffffffffu, y_val, 2);

    if (lane4 == 0) {
        _y[head_off + row] = __float2bfloat16(y_val);
    }
}

// 5. Inference lnx_rkvres_xg: 1 warp (32 threads) per (row, head) -> 0 wasted warps at small B
__global__ void tmix_lnx_rkvres_xg_t1_kernel(
    const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ r,
    const at::BFloat16* __restrict__ k,
    const at::BFloat16* __restrict__ v,
    const at::BFloat16* __restrict__ r_k,
    const at::BFloat16* __restrict__ weight,
    const at::BFloat16* __restrict__ bias,
    const at::BFloat16* __restrict__ g,
    at::BFloat16* __restrict__ xg,
    int64_t ngroups) {
    const int lane = threadIdx.x;  // 0..31
    const int64_t bth = static_cast<int64_t>(blockIdx.x);
    const int64_t h = bth % ngroups;
    const int64_t c = h * kHeadSize + lane * 2;
    const int64_t idx = bth * kHeadSize + lane * 2;

    float2 xv = __bfloat1622float2(load_bf16x2(x + idx));
    float mean_val = warp_sum_all(xv.x + xv.y) * (1.0f / kHeadSize);
    float d0 = xv.x - mean_val;
    float d1 = xv.y - mean_val;
    float var_val = warp_sum_all(d0 * d0 + d1 * d1) * (1.0f / kHeadSize);
    float rstd_val = rsqrtf(var_val + kLnXEps);

    float2 rv = __bfloat1622float2(load_bf16x2(r + idx));
    float2 kv = __bfloat1622float2(load_bf16x2(k + idx));
    float2 rkv = __bfloat1622float2(load_bf16x2(r_k + c));
    float scale_val = warp_sum_all(rv.x * kv.x * rkv.x + rv.y * kv.y * rkv.y);

    float2 vv = __bfloat1622float2(load_bf16x2(v + idx));
    float2 wv = __bfloat1622float2(load_bf16x2(weight + c));
    float2 bv = __bfloat1622float2(load_bf16x2(bias + c));
    float2 gv = __bfloat1622float2(load_bf16x2(g + idx));

    float y0 = (d0 * rstd_val * wv.x + bv.x + scale_val * vv.x) * gv.x;
    float y1 = (d1 * rstd_val * wv.y + bv.y + scale_val * vv.y) * gv.y;
    store_bf16x2(xg + idx, __floats2bfloat162_rn(y0, y1));
}

// 6. 2-pass BF16 LogSumExp + exact Entropy reduction (0 full-vocab FP32 buffers)
constexpr int kRedThreads = 512;
constexpr int kRedWarps   = kRedThreads / 32;

__global__ void logits_logz_entropy_bf16_kernel(
    const at::BFloat16* __restrict__ logits,
    float* __restrict__ out_logz,
    float* __restrict__ out_ent,
    int V) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_buf[kRedWarps];
    __shared__ float s_buf2[kRedWarps];

    const uint4* row8 = reinterpret_cast<const uint4*>(logits + (int64_t)b * V);
    const int v8 = V >> 3;

    float local_max = -1e30f;
    for (int i = tid; i < v8; i += kRedThreads) {
        uint4 pack = row8[i];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pack);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p2[j]);
            local_max = fmaxf(local_max, sanitize_logit(f.x));
            local_max = fmaxf(local_max, sanitize_logit(f.y));
        }
    }
    local_max = warp_max_all(local_max);
    if (lane == 0) s_buf[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < kRedWarps) ? s_buf[lane] : -1e30f;
        wv = warp_max_all(wv);
        if (lane == 0) s_buf[0] = wv;
    }
    __syncthreads();
    const float max_l = s_buf[0];

    float local_se = 0.0f;
    float local_sez = 0.0f;
    for (int i = tid; i < v8; i += kRedThreads) {
        uint4 pack = row8[i];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pack);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p2[j]);
            float d0 = sanitize_logit(f.x) - max_l;
            float d1 = sanitize_logit(f.y) - max_l;
            float e0 = __expf(d0);
            float e1 = __expf(d1);
            local_se += e0 + e1;
            local_sez += e0 * d0 + e1 * d1;
        }
    }
    local_se = warp_sum_all(local_se);
    local_sez = warp_sum_all(local_sez);
    if (lane == 0) {
        s_buf[warp] = local_se;
        s_buf2[warp] = local_sez;
    }
    __syncthreads();
    if (warp == 0) {
        float w1 = (lane < kRedWarps) ? s_buf[lane] : 0.0f;
        float w2 = (lane < kRedWarps) ? s_buf2[lane] : 0.0f;
        w1 = warp_sum_all(w1);
        w2 = warp_sum_all(w2);
        if (lane == 0) {
            float se = fmaxf(w1, 1e-30f);
            float lse = logf(se);
            out_logz[b] = max_l + lse;
            out_ent[b] = lse - w2 / se;
        }
    }
}


// 7. Multi-step WKV-7 speculative verification kernel (saves exact FP32 S_l at every t=0..T-1)
__global__ void wkv7_infer_spec_save_states_kernel(
    int T, int C, int H,
    const float* __restrict__ _init_state,
    const __nv_bfloat16* __restrict__ _r,
    const __nv_bfloat16* __restrict__ _w,
    const __nv_bfloat16* __restrict__ _k,
    const __nv_bfloat16* __restrict__ _v,
    const __nv_bfloat16* __restrict__ _a,
    const __nv_bfloat16* __restrict__ _b,
    __nv_bfloat16* __restrict__ _y,
    float* __restrict__ _out_states) {
    const int bh  = blockIdx.x;
    const int bbb = bh / H;
    const int h   = bh % H;
    const int tx  = threadIdx.x;  // 0..127 (32 rows x 4 threads/row)
    const int BH  = gridDim.x;

    __shared__ float r_s[64], w_s[64], k_s[64], a_s[64], b_s[64];

    const int row   = blockIdx.y * 32 + (tx >> 2);
    const int lane4 = tx & 3;
    const float4* init_row_v4 = reinterpret_cast<const float4*>(_init_state + (int64_t)bh * 4096 + row * 64);

    float4 sv[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        sv[c] = init_row_v4[c * 4 + lane4];
    }

    for (int _t = 0; _t < T; ++_t) {
        const int64_t head_off = ((int64_t)bbb * T + _t) * C + (int64_t)h * 64;
        if (tx < 64) {
            int64_t off = head_off + tx;
            float w_in = __bfloat162float(_w[off]);
            w_s[tx] = exp2f(NEXP_HALF_LOG2_E / (1.0f + exp2f(NLOG2_E * w_in)));
            r_s[tx] = __bfloat162float(_r[off]);
            k_s[tx] = __bfloat162float(_k[off]);
            a_s[tx] = __bfloat162float(_a[off]);
            b_s[tx] = __bfloat162float(_b[off]);
        }
        __syncthreads();

        const float vv = __bfloat162float(_v[head_off + row]);
        float sa = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int j = (c * 4 + lane4) * 4;
            float4 s = sv[c];
            sa = fmaf(a_s[j + 0], s.x, sa);
            sa = fmaf(a_s[j + 1], s.y, sa);
            sa = fmaf(a_s[j + 2], s.z, sa);
            sa = fmaf(a_s[j + 3], s.w, sa);
        }
        sa += __shfl_xor_sync(0xffffffffu, sa, 1);
        sa += __shfl_xor_sync(0xffffffffu, sa, 2);

        float4* dst_row_v4 = reinterpret_cast<float4*>(
            _out_states + ((int64_t)_t * BH + bh) * 4096 + row * 64
        );
        float y_val = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int v_idx = c * 4 + lane4;
            int j = v_idx * 4;
            float4 s = sv[c];
            s.x = fmaf(s.x, w_s[j + 0], fmaf(sa, b_s[j + 0], vv * k_s[j + 0]));
            s.y = fmaf(s.y, w_s[j + 1], fmaf(sa, b_s[j + 1], vv * k_s[j + 1]));
            s.z = fmaf(s.z, w_s[j + 2], fmaf(sa, b_s[j + 2], vv * k_s[j + 2]));
            s.w = fmaf(s.w, w_s[j + 3], fmaf(sa, b_s[j + 3], vv * k_s[j + 3]));
            sv[c] = s;
            dst_row_v4[v_idx] = s;
            y_val = fmaf(s.x, r_s[j + 0], y_val);
            y_val = fmaf(s.y, r_s[j + 1], y_val);
            y_val = fmaf(s.z, r_s[j + 2], y_val);
            y_val = fmaf(s.w, r_s[j + 3], y_val);
        }
        y_val += __shfl_xor_sync(0xffffffffu, y_val, 1);
        y_val += __shfl_xor_sync(0xffffffffu, y_val, 2);
        if (lane4 == 0) {
            _y[head_off + row] = __float2bfloat16(y_val);
        }
        if (_t + 1 < T) __syncthreads();
    }
}

} // namespace

std::vector<torch::Tensor> tmix_shift_mix6_t1_cuda(
    torch::Tensor x, torch::Tensor last_x,
    torch::Tensor x_r, torch::Tensor x_w, torch::Tensor x_k,
    torch::Tensor x_v, torch::Tensor x_a, torch::Tensor x_g) {
    auto out_r = torch::empty_like(x);
    auto out_w = torch::empty_like(x);
    auto out_k = torch::empty_like(x);
    auto out_v = torch::empty_like(x);
    auto out_a = torch::empty_like(x);
    auto out_g = torch::empty_like(x);
    const int64_t half_c = x.size(2) / 2;
    const int64_t total_pairs = x.size(0) * half_c;
    const int threads = 256;
    const int blocks = static_cast<int>(ceil_div(total_pairs, threads));
    auto stream = at::cuda::getCurrentCUDAStream();
    tmix_shift_mix6_t1_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<at::BFloat16>(), last_x.data_ptr<at::BFloat16>(),
        x_r.data_ptr<at::BFloat16>(), x_w.data_ptr<at::BFloat16>(),
        x_k.data_ptr<at::BFloat16>(), x_v.data_ptr<at::BFloat16>(),
        x_a.data_ptr<at::BFloat16>(), x_g.data_ptr<at::BFloat16>(),
        out_r.data_ptr<at::BFloat16>(), out_w.data_ptr<at::BFloat16>(),
        out_k.data_ptr<at::BFloat16>(), out_v.data_ptr<at::BFloat16>(),
        out_a.data_ptr<at::BFloat16>(), out_g.data_ptr<at::BFloat16>(),
        total_pairs, half_c);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_r, out_w, out_k, out_v, out_a, out_g};
}

torch::Tensor cmix_shift_t1_cuda(torch::Tensor x, torch::Tensor last_x, torch::Tensor x_k) {
    auto out = torch::empty_like(x);
    const int64_t half_c = x.size(2) / 2;
    const int64_t total_pairs = x.size(0) * half_c;
    const int threads = 256;
    const int blocks = static_cast<int>(ceil_div(total_pairs, threads));
    auto stream = at::cuda::getCurrentCUDAStream();
    cmix_shift_t1_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<at::BFloat16>(), last_x.data_ptr<at::BFloat16>(),
        x_k.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(),
        total_pairs, half_c);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void relu_sq_inplace_cuda(torch::Tensor x) {
    const int64_t total_pairs = x.numel() / 2;
    const int threads = 256;
    const int blocks = static_cast<int>(ceil_div(total_pairs, threads));
    auto stream = at::cuda::getCurrentCUDAStream();
    relu_sq_inplace_kernel<<<blocks, threads, 0, stream>>>(x.data_ptr<at::BFloat16>(), total_pairs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void wkv7_infer_t1_fast_cuda(
    torch::Tensor state,
    torch::Tensor r, torch::Tensor w, torch::Tensor k,
    torch::Tensor v, torch::Tensor a, torch::Tensor b,
    torch::Tensor y) {
    const int B = static_cast<int>(r.size(0));
    const int C = static_cast<int>(r.size(2));
    const int H = static_cast<int>(state.size(1));
    auto stream = at::cuda::getCurrentCUDAStream();
    wkv7_infer_t1_fast_kernel<<<dim3(B * H, 2), 128, 0, stream>>>(
        C, H,
        state.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(r.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor tmix_lnx_rkvres_xg_t1_cuda(
    torch::Tensor x, torch::Tensor r, torch::Tensor k, torch::Tensor v,
    torch::Tensor r_k, torch::Tensor weight, torch::Tensor bias, torch::Tensor g) {
    auto xg = torch::empty_like(x);
    const int64_t ngroups = x.size(2) / kHeadSize;
    const int64_t total_heads = x.size(0) * x.size(1) * ngroups;
    auto stream = at::cuda::getCurrentCUDAStream();
    tmix_lnx_rkvres_xg_t1_kernel<<<static_cast<unsigned int>(total_heads), 32, 0, stream>>>(
        x.data_ptr<at::BFloat16>(), r.data_ptr<at::BFloat16>(),
        k.data_ptr<at::BFloat16>(), v.data_ptr<at::BFloat16>(),
        r_k.data_ptr<at::BFloat16>(), weight.data_ptr<at::BFloat16>(),
        bias.data_ptr<at::BFloat16>(), g.data_ptr<at::BFloat16>(),
        xg.data_ptr<at::BFloat16>(), ngroups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return xg;
}

std::vector<torch::Tensor> logits_logz_entropy_bf16_cuda(torch::Tensor logits) {
    const int B = static_cast<int>(logits.size(0));
    const int V = static_cast<int>(logits.size(1));
    auto opts = logits.options().dtype(torch::kFloat32);
    auto out_logz = torch::empty({B}, opts);
    auto out_ent  = torch::empty({B}, opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    logits_logz_entropy_bf16_kernel<<<B, kRedThreads, 0, stream>>>(
        logits.data_ptr<at::BFloat16>(),
        out_logz.data_ptr<float>(),
        out_ent.data_ptr<float>(),
        V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_logz, out_ent};
}

void wkv7_infer_spec_save_states_cuda(
    torch::Tensor init_state,
    torch::Tensor r, torch::Tensor w, torch::Tensor k,
    torch::Tensor v, torch::Tensor a, torch::Tensor b,
    torch::Tensor y, torch::Tensor out_states) {
    const int B = static_cast<int>(r.size(0));
    const int T = static_cast<int>(r.size(1));
    const int C = static_cast<int>(r.size(2));
    const int H = static_cast<int>(init_state.size(1));
    auto stream = at::cuda::getCurrentCUDAStream();
    wkv7_infer_spec_save_states_kernel<<<dim3(B * H, 2), 128, 0, stream>>>(
        T, C, H,
        init_state.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(r.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        out_states.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
