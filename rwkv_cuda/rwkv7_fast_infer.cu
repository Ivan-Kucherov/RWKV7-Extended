#define _USE_MATH_DEFINES
#include <math.h>
#include <stdio.h>
#include <assert.h>
#include <float.h>
#include <stdexcept>
#include <string>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <curand_kernel.h>

#ifndef M_LOG2E
#define M_LOG2E 1.44269504088896340736
#endif

#ifndef _N_
#define _N_ 64
#endif

typedef curandStatePhilox4_32_10_t RAND;

constexpr float NEXP_HALF_LOG2_E = -0.8750387749145276f;  // -exp(-0.5) * log2(e)
constexpr float NLOG2_E          = -1.4426950408889634f;  // -log2(e)

// =============================================================================
// 1. FUSED WKV-7 INFERENCE KERNEL (BF16 I/O + IN-PLACE FP32 STATE, ANY B & T)
// =============================================================================

__global__ void kernel_wkv7_infer_bf16_fp32state(
    const int B, const int T, const int C, const int H,
    float* __restrict__ _state,
    const __nv_bfloat16* __restrict__ _r,
    const __nv_bfloat16* __restrict__ _w,
    const __nv_bfloat16* __restrict__ _k,
    const __nv_bfloat16* __restrict__ _v,
    const __nv_bfloat16* __restrict__ _a,
    const __nv_bfloat16* __restrict__ _b,
    __nv_bfloat16* __restrict__ _y
) {
    if (T <= 0) return;

    const int bbb = blockIdx.x / H;
    const int h   = blockIdx.x % H;
    const int i   = threadIdx.x;  // 0..63

    // +1 столбец для исключения bank-конфликтов при построчном чтении
    __shared__ float state_smem[_N_][_N_ + 1];
    __shared__ float r_s[_N_], w_s[_N_], k_s[_N_], a_s[_N_], b_s[_N_];

    float* state_ptr = _state + ((int64_t)bbb * H + h) * (_N_ * _N_);
    float4* state_v4 = reinterpret_cast<float4*>(state_ptr);

    // Коалесцированная загрузка 64x64 fp32 матрицы состояния (1024 float4 / 64 потока = 16 чтений)
    #pragma unroll
    for (int idx = 0; idx < 16; ++idx) {
        int v_idx = idx * _N_ + i;
        float4 vec = state_v4[v_idx];
        int row = v_idx >> 4;
        int col = (v_idx & 15) << 2;
        state_smem[row][col + 0] = vec.x;
        state_smem[row][col + 1] = vec.y;
        state_smem[row][col + 2] = vec.z;
        state_smem[row][col + 3] = vec.w;
    }
    __syncthreads();

    float state_reg[_N_];
    #pragma unroll
    for (int j = 0; j < _N_; ++j) {
        state_reg[j] = state_smem[i][j];
    }

    for (int _t = 0; _t < T; ++_t) {
        const int64_t off = ((int64_t)bbb * T + _t) * C + (int64_t)h * _N_ + i;
        float w_in = __bfloat162float(_w[off]);
        w_s[i] = exp2f(NEXP_HALF_LOG2_E / (1.0f + exp2f(NLOG2_E * w_in)));
        k_s[i] = __bfloat162float(_k[off]);
        a_s[i] = __bfloat162float(_a[off]);
        b_s[i] = __bfloat162float(_b[off]);
        r_s[i] = __bfloat162float(_r[off]);
        float vv = __bfloat162float(_v[off]);
        __syncthreads();

        float sa = 0.0f;
        #pragma unroll
        for (int j = 0; j < _N_; ++j) {
            sa = fmaf(a_s[j], state_reg[j], sa);
        }

        float y_val = 0.0f;
        #pragma unroll
        for (int j = 0; j < _N_; ++j) {
            float s = fmaf(state_reg[j], w_s[j], fmaf(sa, b_s[j], vv * k_s[j]));
            state_reg[j] = s;
            y_val = fmaf(s, r_s[j], y_val);
        }
        _y[off] = __float2bfloat16(y_val);
        if (_t + 1 < T) __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < _N_; ++j) {
        state_smem[i][j] = state_reg[j];
    }
    __syncthreads();

    #pragma unroll
    for (int idx = 0; idx < 16; ++idx) {
        int v_idx = idx * _N_ + i;
        int row = v_idx >> 4;
        int col = (v_idx & 15) << 2;
        float4 vec;
        vec.x = state_smem[row][col + 0];
        vec.y = state_smem[row][col + 1];
        vec.z = state_smem[row][col + 2];
        vec.w = state_smem[row][col + 3];
        state_v4[v_idx] = vec;
    }
}

void cuda_wkv7_infer_bf16_fp32state(
    int B, int T, int C, int H,
    float* state,
    const at::BFloat16* r,
    const at::BFloat16* w,
    const at::BFloat16* k,
    const at::BFloat16* v,
    const at::BFloat16* a,
    const at::BFloat16* b,
    at::BFloat16* y
) {
    assert(H * _N_ == C);
    auto stream = at::cuda::getCurrentCUDAStream();
    kernel_wkv7_infer_bf16_fp32state<<<B * H, _N_, 0, stream>>>(
        B, T, C, H,
        state,
        reinterpret_cast<const __nv_bfloat16*>(r),
        reinterpret_cast<const __nv_bfloat16*>(w),
        reinterpret_cast<const __nv_bfloat16*>(k),
        reinterpret_cast<const __nv_bfloat16*>(v),
        reinterpret_cast<const __nv_bfloat16*>(a),
        reinterpret_cast<const __nv_bfloat16*>(b),
        reinterpret_cast<__nv_bfloat16*>(y)
    );
}

// =============================================================================
// 2. FUSED GPU SAMPLING KERNELS (ПОРТИРОВАНЫ ИЗ ALBATROSS)
// =============================================================================

template <typename T, typename ReduceOp>
__device__ __forceinline__ void warpReduceAll(T& val, ReduceOp op) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val = op(val, __shfl_xor_sync(0xFFFFFFFF, val, offset));
    }
}

template <typename T, typename ReduceOp, int BLOCK_SIZE = 1024, bool monotone_sum = false>
__device__ __forceinline__ void blockReduceAll(T& val, ReduceOp op, T identity, void* buf) {
    T* warpResults = reinterpret_cast<T*>(buf);
    const int lane = threadIdx.x % 32;
    const int warpId = threadIdx.x / 32;
    const int numWarps = (BLOCK_SIZE + 31) / 32;
    warpReduceAll(val, op);
    if (lane == 31) warpResults[warpId] = val;
    __syncthreads();
    T warpVal;
    if constexpr (!monotone_sum) {
        warpVal = (threadIdx.x < numWarps) ? warpResults[threadIdx.x] : identity;
        if (threadIdx.x < 32) warpReduceAll(warpVal, op);
        if (threadIdx.x == 0) warpResults[0] = warpVal;
    } else {
        if (threadIdx.x == 0) {
            warpVal = warpResults[0];
            #pragma unroll
            for (int i = 1; i < numWarps; i++) {
                warpVal += warpResults[i];
            }
            warpResults[0] = warpVal;
        }
    }
    __syncthreads();
    val = warpResults[0];
}

template <typename T>
__device__ __forceinline__ T warpInclusiveScan(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        T n = __shfl_up_sync(0xFFFFFFFF, val, offset);
        if (threadIdx.x % 32 >= offset) {
            val += n;
        }
    }
    return val;
}

template <typename T, int BLOCK_SIZE = 1024>
__device__ __forceinline__ T blockInclusiveScan(T val, void* buf, void* total = nullptr) {
    T* warpSums = reinterpret_cast<T*>(buf);
    const int lane = threadIdx.x % 32;
    const int warpId = threadIdx.x / 32;
    constexpr int numWarps = (BLOCK_SIZE + 31) / 32;
    T val1 = warpInclusiveScan(val);
    if (lane == 31) warpSums[warpId] = val1;
    __syncthreads();
    if (threadIdx.x == 0) {
        T s = warpSums[0];
        #pragma unroll
        for (int i = 1; i < numWarps; i++) {
            s += warpSums[i];
            warpSums[i] = s;
        }
    }
    __syncthreads();
    if (warpId > 0) val1 += warpSums[warpId - 1];
    if (threadIdx.x == BLOCK_SIZE - 1 && total != nullptr) {
        *reinterpret_cast<T*>(total) = val1;
    }
    __syncthreads();
    return val1;
}

template <typename T>
struct SumOp {
    __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
    static constexpr T identity() { return T(0); }
};
template <typename T>
struct MaxOp {
    __device__ __forceinline__ T operator()(T a, T b) const { return max(a, b); }
    static constexpr T identity() { return -INFINITY; }
};
template <typename T>
struct MinOp {
    __device__ __forceinline__ T operator()(T a, T b) const { return min(a, b); }
    static constexpr T identity() { return INFINITY; }
};

__device__ __forceinline__ float sf(float x) {
    float y = isnan(x) ? 0.0f : x;
    return (isinf(y) ? copysignf(FLT_MAX, y) : y);
}

__global__ void setup_rand_kernel(RAND* states, unsigned long long seed) {
    curand_init(seed, blockIdx.x, 0, &states[blockIdx.x]);
}

at::Tensor setup_rand(int64_t seed, int64_t B) {
    at::Tensor state = at::zeros({(long)(B * sizeof(RAND))}, at::TensorOptions().dtype(at::kChar).device(at::kCUDA));
    auto stream = at::cuda::getCurrentCUDAStream();
    setup_rand_kernel<<<((int)B), 1, 0, stream>>>((RAND*)(state.data_ptr()), (unsigned long long)seed);
    return state;
}

#define BLOCKDIM_X_SAMPLE 1024

__global__ void __launch_bounds__(BLOCKDIM_X_SAMPLE, 1) batch_sampling_repetition_temperature_topk_topp_kernel(
    const int B, const int T, const int V,
    const float* __restrict__ logits,
          float* __restrict__ penalties,
          int*   __restrict__ outputs,
          RAND*  __restrict__ states,
          float* __restrict__ probs,
    const float presence_penalty,
    const float repetition_penalty,
    const float penalty_decay,
    const float log2_inv_temp,
    const int   top_k,
    const float top_p,
    const int   min_penalty_token
) {
    const int b = blockIdx.x;
    const int d = blockDim.x;
    const int t = threadIdx.x;
    const int w = t / 32;
    const int l = t % 32;
    __shared__ __align__(256) char reduce_buf[256];
    const int V4 = V / 4;
    float4 l4, p4;

    logits    += (b * T + (T - 1)) * V;
    penalties += b * V;
    outputs   += b;
    states    += b;
    probs     += b * V;

    float maxu = -INFINITY;
    for (int i = t; i < V4; i += d) {
        l4 = ((float4*)logits)[i];
        p4 = ((float4*)penalties)[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float& fl = ((float*)&l4)[j];
            float& fp = ((float*)&p4)[j];
            fl = sf((sf(fl) - fp) * log2_inv_temp);
            maxu = max(maxu, fl);
        }
        ((float4*)probs)[i] = l4;
    }
    blockReduceAll(maxu, MaxOp<float>{}, MaxOp<float>::identity(), reduce_buf);
    __syncthreads();

    float exp_denom = 0.0f;
    for (int i = t; i < V4; i += d) {
        l4 = ((float4*)probs)[i];
        float em = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            em += exp2f(((float*)&l4)[j] - maxu);
        }
        exp_denom += em;
    }
    blockReduceAll(exp_denom, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
    __syncthreads();

    float pmax = -INFINITY;
    float pmin = +INFINITY;
    for (int i = t; i < V4; i += d) {
        l4 = ((float4*)probs)[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float& fr = ((float*)&l4)[j];
            fr = exp2f(fr - maxu) / exp_denom;
            pmax = max(pmax, fr);
            pmin = min(pmin, fr);
        }
        ((float4*)probs)[i] = l4;
    }
    blockReduceAll(pmax, MaxOp<float>{}, MaxOp<float>::identity(), reduce_buf);
    __syncthreads();
    blockReduceAll(pmin, MinOp<float>{}, MinOp<float>::identity(), reduce_buf);
    __syncthreads();

    unsigned left = __float_as_uint(pmin), right = __float_as_uint(pmax) + 1;
    uint4 cnt = {(unsigned)V, 0, 0, 0};
    l4 = {1.0f, 0.0f, 0.0f, 0.0f};
    uint4 pivot;

    while ((cnt.x > (unsigned)top_k || l4.x > top_p) && left < right - 1) {
        pivot.x = left;
        pivot.z = (left + right) / 2;
        pivot.y = (left + pivot.z) / 2;
        pivot.w = (pivot.z + right) / 2;
        l4.y = l4.z = l4.w = 0.0f;
        cnt.y = cnt.z = cnt.w = 0;
        for (int i = t; i < V4; i += d) {
            p4 = ((float4*)probs)[i];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float p = ((float*)&p4)[j];
                if (p >= __uint_as_float(pivot.y)) { cnt.y++; l4.y += p; }
                if (p >= __uint_as_float(pivot.z)) { cnt.z++; l4.z += p; }
                if (p >= __uint_as_float(pivot.w)) { cnt.w++; l4.w += p; }
            }
        }
        blockReduceAll(cnt.y, SumOp<unsigned>{}, SumOp<unsigned>::identity(), reduce_buf);
        __syncthreads();
        blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(l4.y, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
        __syncthreads();
        if (cnt.y < (unsigned)top_k && l4.y < top_p) {
            left = pivot.x; right = pivot.y; continue;
        }
        blockReduceAll(cnt.z, SumOp<unsigned>{}, SumOp<unsigned>::identity(), reduce_buf);
        __syncthreads();
        blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(l4.z, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
        __syncthreads();
        if (cnt.z < (unsigned)top_k && l4.z < top_p) {
            left = pivot.y; right = pivot.z; cnt.x = cnt.y; l4.x = l4.y; continue;
        }
        blockReduceAll(cnt.w, SumOp<unsigned>{}, SumOp<unsigned>::identity(), reduce_buf);
        __syncthreads();
        blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(l4.w, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
        __syncthreads();
        if (cnt.w < (unsigned)top_k && l4.w < top_p) {
            left = pivot.z; right = pivot.w; cnt.x = cnt.z; l4.x = l4.z; continue;
        }
        left = pivot.w; cnt.x = cnt.w; l4.x = l4.w;
    }

    float threshold = __uint_as_float(left);
    float gtp = 0.0f;
    unsigned eqk = 0, gtk = 0;
    __shared__ float sgtp;
    __shared__ unsigned seqk, sgtk;

    for (int i = t; i < V4; i += d) {
        p4 = ((float4*)probs)[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float p = ((float*)&p4)[j];
            if (p == threshold) eqk++;
            if (p > threshold) { gtk++; gtp += p; }
        }
    }
    blockInclusiveScan(gtp, reduce_buf, &sgtp);
    __syncthreads();
    blockInclusiveScan(eqk, reduce_buf, &seqk);
    __syncthreads();
    blockInclusiveScan(gtk, reduce_buf, &sgtk);
    __syncthreads();

    float comp = 1.0f;
    if (seqk > 0) {
        comp = min(sf((top_p - sgtp) / (threshold * seqk)), comp);
        comp = min(sf(float(top_k - (int)sgtk) / seqk), comp);
        comp = max(comp, 0.0f);
    }

    __shared__ float randp, sum_p;
    __shared__ float4 rand4;
    __shared__ int idxt;
    float actual_p = gtp + (threshold * eqk) * comp;
    __syncthreads();
    float cumu_p = blockInclusiveScan(actual_p, reduce_buf, &sum_p);
    __syncthreads();
    if (t == 0) {
        idxt = 0;
        rand4 = curand_uniform4(states);
        randp = sum_p * rand4.x;
    }
    __syncthreads();

    bool u = (randp <= cumu_p);
    if (l == 31) ((unsigned*)reduce_buf)[w] = u;
    __syncthreads();
    bool u_ = __shfl_up_sync(0xffffffff, u, 1);
    if (t == 0) u_ = 0;
    else if (l == 0) u_ = ((unsigned*)reduce_buf)[w - 1];
    __syncthreads();
    if (u != u_) idxt = t;
    __syncthreads();

    int idn = idxt * 4 + (t / 4) * 4 * d + (t % 4);
    float o0 = (idn < V) ? probs[idn] : 0.0f;
    float o = (o0 < threshold) ? 0.0f : (o0 == threshold ? o0 * comp : o0);

    __shared__ float sum_o;
    float cumu_o = blockInclusiveScan(o, reduce_buf, &sum_o);
    __syncthreads();
    float rand_2 = sum_o * rand4.y;
    u = (rand_2 <= cumu_o);
    if (l == 31) ((unsigned*)reduce_buf)[w] = u;
    u_ = __shfl_up_sync(0xffffffff, u, 1);
    __syncthreads();
    if (t == 0) u_ = 0;
    else if (l == 0) u_ = ((unsigned*)reduce_buf)[w - 1];
    __syncthreads();

    __shared__ int out_id;
    if (u != u_) out_id = (idn < V) ? idn : 0;
    __syncthreads();
    idn = out_id;
    if (t == 0) *outputs = idn;

    // Обновление штрафов повторения на GPU (токены < min_penalty_token не штрафуются)
    for (int i = t; i < V4; i += d) {
        p4 = ((float4*)penalties)[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float& p = ((float*)&p4)[j];
            int idp = i * 4 + j;
            if (isfinite(p)) {
                float add_p = (idn == idp && idp >= min_penalty_token) ? (p == 0.0f ? presence_penalty : repetition_penalty) : 0.0f;
                p = fmaf(p, penalty_decay, add_p);
            }
        }
        ((float4*)penalties)[i] = p4;
    }
}

__global__ void __launch_bounds__(BLOCKDIM_X_SAMPLE, 1) batch_sampling_temperature_topk_topp_kernel(
    const int B, const int T, const int V,
    const float* __restrict__ logits,
          int*   __restrict__ outputs,
          RAND*  __restrict__ states,
          float* __restrict__ probs,
    const float log2e_inv_temp,
    const int   top_k,
    const float top_p
) {
    const int b = blockIdx.x;
    const int d = blockDim.x;
    const int t = threadIdx.x;
    const int w = t / 32;
    const int l = t % 32;
    __shared__ __align__(256) char reduce_buf[256];
    const int V4 = V / 4;
    float4 l4, p4;

    logits  += (b * T + (T - 1)) * V;
    outputs += b;
    states  += b;
    probs   += b * V;

    float maxu = -INFINITY;
    for (int i = t; i < V4; i += d) {
        l4 = ((float4*)logits)[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float& fl = ((float*)&l4)[j];
            fl = sf(fl * log2e_inv_temp);
            maxu = max(maxu, fl);
        }
        ((float4*)probs)[i] = l4;
    }
    blockReduceAll(maxu, MaxOp<float>{}, MaxOp<float>::identity(), reduce_buf);
    __syncthreads();

    float exp_denom = 0.0f;
    for (int i = t; i < V4; i += d) {
        l4 = ((float4*)probs)[i];
        float em = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            em += exp2f(((float*)&l4)[j] - maxu);
        }
        exp_denom += em;
    }
    blockReduceAll(exp_denom, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
    __syncthreads();

    float pmax = -INFINITY;
    float pmin = +INFINITY;
    for (int i = t; i < V4; i += d) {
        l4 = ((float4*)probs)[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float& fr = ((float*)&l4)[j];
            fr = exp2f(fr - maxu) / exp_denom;
            pmax = max(pmax, fr);
            pmin = min(pmin, fr);
        }
        ((float4*)probs)[i] = l4;
    }
    blockReduceAll(pmax, MaxOp<float>{}, MaxOp<float>::identity(), reduce_buf);
    __syncthreads();
    blockReduceAll(pmin, MinOp<float>{}, MinOp<float>::identity(), reduce_buf);
    __syncthreads();

    unsigned left = __float_as_uint(pmin), right = __float_as_uint(pmax) + 1;
    uint4 cnt = {(unsigned)V, 0, 0, 0};
    l4 = {1.0f, 0.0f, 0.0f, 0.0f};
    uint4 pivot;

    while ((cnt.x > (unsigned)top_k || l4.x > top_p) && left < right - 1) {
        pivot.x = left;
        pivot.z = (left + right) / 2;
        pivot.y = (left + pivot.z) / 2;
        pivot.w = (pivot.z + right) / 2;
        l4.y = l4.z = l4.w = 0.0f;
        cnt.y = cnt.z = cnt.w = 0;
        for (int i = t; i < V4; i += d) {
            p4 = ((float4*)probs)[i];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float p = ((float*)&p4)[j];
                if (p >= __uint_as_float(pivot.y)) { cnt.y++; l4.y += p; }
                if (p >= __uint_as_float(pivot.z)) { cnt.z++; l4.z += p; }
                if (p >= __uint_as_float(pivot.w)) { cnt.w++; l4.w += p; }
            }
        }
        blockReduceAll(cnt.y, SumOp<unsigned>{}, SumOp<unsigned>::identity(), reduce_buf);
        __syncthreads();
        blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(l4.y, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
        __syncthreads();
        if (cnt.y < (unsigned)top_k && l4.y < top_p) {
            left = pivot.x; right = pivot.y; continue;
        }
        blockReduceAll(cnt.z, SumOp<unsigned>{}, SumOp<unsigned>::identity(), reduce_buf);
        __syncthreads();
        blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(l4.z, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
        __syncthreads();
        if (cnt.z < (unsigned)top_k && l4.z < top_p) {
            left = pivot.y; right = pivot.z; cnt.x = cnt.y; l4.x = l4.y; continue;
        }
        blockReduceAll(cnt.w, SumOp<unsigned>{}, SumOp<unsigned>::identity(), reduce_buf);
        __syncthreads();
        blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(l4.w, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
        __syncthreads();
        if (cnt.w < (unsigned)top_k && l4.w < top_p) {
            left = pivot.z; right = pivot.w; cnt.x = cnt.z; l4.x = l4.z; continue;
        }
        left = pivot.w; cnt.x = cnt.w; l4.x = l4.w;
    }

    float threshold = __uint_as_float(left);
    float gtp = 0.0f;
    unsigned eqk = 0, gtk = 0;
    __shared__ float sgtp;
    __shared__ unsigned seqk, sgtk;

    for (int i = t; i < V4; i += d) {
        p4 = ((float4*)probs)[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float p = ((float*)&p4)[j];
            if (p == threshold) eqk++;
            if (p > threshold) { gtk++; gtp += p; }
        }
    }
    blockInclusiveScan(gtp, reduce_buf, &sgtp);
    __syncthreads();
    blockInclusiveScan(eqk, reduce_buf, &seqk);
    __syncthreads();
    blockInclusiveScan(gtk, reduce_buf, &sgtk);
    __syncthreads();

    float comp = 1.0f;
    if (seqk > 0) {
        comp = min(sf((top_p - sgtp) / (threshold * seqk)), comp);
        comp = min(sf(float(top_k - (int)sgtk) / seqk), comp);
        comp = max(comp, 0.0f);
    }

    __shared__ float randp, sum_p;
    __shared__ float4 rand4;
    __shared__ int idxt;
    float actual_p = gtp + (threshold * eqk) * comp;
    __syncthreads();
    float cumu_p = blockInclusiveScan(actual_p, reduce_buf, &sum_p);
    __syncthreads();
    if (t == 0) {
        idxt = 0;
        rand4 = curand_uniform4(states);
        randp = sum_p * rand4.x;
    }
    __syncthreads();

    bool u = (randp <= cumu_p);
    if (l == 31) ((unsigned*)reduce_buf)[w] = u;
    __syncthreads();
    bool u_ = __shfl_up_sync(0xffffffff, u, 1);
    if (t == 0) u_ = 0;
    else if (l == 0) u_ = ((unsigned*)reduce_buf)[w - 1];
    __syncthreads();
    if (u != u_) idxt = t;
    __syncthreads();

    int idn = idxt * 4 + (t / 4) * 4 * d + (t % 4);
    float o0 = (idn < V) ? probs[idn] : 0.0f;
    float o = (o0 < threshold) ? 0.0f : (o0 == threshold ? o0 * comp : o0);

    __shared__ float sum_o;
    float cumu_o = blockInclusiveScan(o, reduce_buf, &sum_o);
    __syncthreads();
    float rand_2 = sum_o * rand4.y;
    u = (rand_2 <= cumu_o);
    if (l == 31) ((unsigned*)reduce_buf)[w] = u;
    u_ = __shfl_up_sync(0xffffffff, u, 1);
    __syncthreads();
    if (t == 0) u_ = 0;
    else if (l == 0) u_ = ((unsigned*)reduce_buf)[w - 1];
    __syncthreads();

    __shared__ int out_id;
    if (u != u_) out_id = (idn < V) ? idn : 0;
    __syncthreads();
    if (t == 0) *outputs = out_id;
}

at::Tensor batch_sampling_repetition_temperature_topk_topp(
    at::Tensor& logits,
    at::Tensor& penalties,
    at::Tensor& states,
    double presence_penalty,
    double repetition_penalty,
    double penalty_decay,
    double temperature,
    int64_t top_k,
    double top_p,
    int64_t min_penalty_token
) {
    if (logits.dtype() != at::kFloat) {
        throw std::invalid_argument("logits must be float32");
    }
    int V = (int)logits.size(-1);
    int B = (penalties.dim() == 2) ? (int)penalties.size(0) : 1;
    int T = (logits.dim() == 3) ? (int)logits.size(1) : 1;
    if (top_k <= 0 || top_k > V) top_k = V;
    if (top_p < 0 || top_p > 1) top_p = 1.0;
    if (top_p == 0) { top_k = 1; top_p = 1.0; }
    double log2e_inv_temp = M_LOG2E / temperature;

    auto stream = at::cuda::getCurrentCUDAStream();
    auto probs = at::empty({B, V}, at::TensorOptions().dtype(at::kFloat).device(logits.device()));
    auto out = at::empty({B}, at::TensorOptions().dtype(at::kInt).device(logits.device()));

    batch_sampling_repetition_temperature_topk_topp_kernel<<<B, 1024, 0, stream>>>(
        B, T, V,
        (float*)logits.data_ptr(),
        (float*)penalties.data_ptr(),
        (int*)out.data_ptr(),
        (RAND*)states.data_ptr(),
        (float*)probs.data_ptr(),
        (float)presence_penalty,
        (float)repetition_penalty,
        (float)penalty_decay,
        (float)log2e_inv_temp,
        (int)top_k,
        (float)top_p,
        (int)min_penalty_token
    );
    return out;
}

at::Tensor batch_sampling_temperature_topk_topp(
    at::Tensor& logits,
    at::Tensor& states,
    double temperature,
    int64_t top_k,
    double top_p
) {
    if (logits.dtype() != at::kFloat) {
        throw std::invalid_argument("logits must be float32");
    }
    int V = (int)logits.size(-1);
    int B = (logits.dim() >= 2) ? (int)logits.size(0) : 1;
    int T = (logits.dim() == 3) ? (int)logits.size(1) : 1;
    if (top_k <= 0 || top_k > V) top_k = V;
    if (top_p < 0 || top_p > 1) top_p = 1.0;
    if (top_p == 0) { top_k = 1; top_p = 1.0; }
    double log2e_inv_temp = M_LOG2E / temperature;

    auto stream = at::cuda::getCurrentCUDAStream();
    auto probs = at::empty({B, V}, at::TensorOptions().dtype(at::kFloat).device(logits.device()));
    auto out = at::empty({B}, at::TensorOptions().dtype(at::kInt).device(logits.device()));

    batch_sampling_temperature_topk_topp_kernel<<<B, 1024, 0, stream>>>(
        B, T, V,
        (float*)logits.data_ptr(),
        (int*)out.data_ptr(),
        (RAND*)states.data_ptr(),
        (float*)probs.data_ptr(),
        (float)log2e_inv_temp,
        (int)top_k,
        (float)top_p
    );
    return out;
}