#include <torch/extension.h>

torch::Tensor w8a16_gemv_bf16_cuda(torch::Tensor x, torch::Tensor w_q, torch::Tensor scales);

torch::Tensor w8a16_gemv_bf16(torch::Tensor x, torch::Tensor w_q, torch::Tensor scales) {
    TORCH_CHECK(x.is_cuda() && w_q.is_cuda() && scales.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(x.is_contiguous() && w_q.is_contiguous() && scales.is_contiguous(), "All tensors must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(w_q.scalar_type() == torch::kInt8, "w_q must be int8");
    TORCH_CHECK(scales.scalar_type() == torch::kFloat32, "scales must be float32");
    TORCH_CHECK((x.size(1) % 16) == 0, "K must be divisible by 16");
    return w8a16_gemv_bf16_cuda(x, w_q, scales);
}

TORCH_LIBRARY(rwkv7_w8a16, m) {
    m.def("gemv_bf16", w8a16_gemv_bf16);
}
