#include <torch/extension.h>
#include <ATen/ATen.h>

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
);

torch::Tensor setup_rand(int64_t seed, int64_t B);
torch::Tensor batch_sampling_temperature_topk_topp(
    torch::Tensor& logits, torch::Tensor& states,
    double temperature, int64_t top_k, double top_p
);
torch::Tensor batch_sampling_repetition_temperature_topk_topp(
    torch::Tensor& logits, torch::Tensor& penalties, torch::Tensor& states,
    double presence_penalty, double repetition_penalty, double penalty_decay,
    double temperature, int64_t top_k, double top_p, int64_t min_penalty_token
);

void wkv7_infer_forward(
    torch::Tensor& state,
    const torch::Tensor& r,
    const torch::Tensor& w,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b,
    torch::Tensor& y
) {
    int64_t B = r.size(0);
    int64_t T = r.size(1);
    int64_t C = r.size(2);
    int64_t H = state.size(1);
    cuda_wkv7_infer_bf16_fp32state(
        (int)B, (int)T, (int)C, (int)H,
        state.data_ptr<float>(),
        r.data_ptr<at::BFloat16>(),
        w.data_ptr<at::BFloat16>(),
        k.data_ptr<at::BFloat16>(),
        v.data_ptr<at::BFloat16>(),
        a.data_ptr<at::BFloat16>(),
        b.data_ptr<at::BFloat16>(),
        y.data_ptr<at::BFloat16>()
    );
}

TORCH_LIBRARY(rwkv7_fast_infer, m) {
    m.def("forward", wkv7_infer_forward);
    m.def("setup_rand", setup_rand);
    m.def("batch_sampling_temperature_topk_topp", batch_sampling_temperature_topk_topp);
    m.def("batch_sampling_repetition_temperature_topk_topp", batch_sampling_repetition_temperature_topk_topp);
}