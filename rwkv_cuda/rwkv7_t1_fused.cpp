#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> tmix_shift_mix6_t1_cuda(
    torch::Tensor x, torch::Tensor last_x,
    torch::Tensor x_r, torch::Tensor x_w, torch::Tensor x_k,
    torch::Tensor x_v, torch::Tensor x_a, torch::Tensor x_g);
torch::Tensor cmix_shift_t1_cuda(torch::Tensor x, torch::Tensor last_x, torch::Tensor x_k);
void relu_sq_inplace_cuda(torch::Tensor x);
void wkv7_infer_t1_fast_cuda(
    torch::Tensor state,
    torch::Tensor r, torch::Tensor w, torch::Tensor k,
    torch::Tensor v, torch::Tensor a, torch::Tensor b,
    torch::Tensor y);
torch::Tensor tmix_lnx_rkvres_xg_t1_cuda(
    torch::Tensor x, torch::Tensor r, torch::Tensor k, torch::Tensor v,
    torch::Tensor r_k, torch::Tensor weight, torch::Tensor bias, torch::Tensor g);
std::vector<torch::Tensor> logits_logz_entropy_bf16_cuda(torch::Tensor logits);
void wkv7_infer_spec_save_states_cuda(
    torch::Tensor init_state,
    torch::Tensor r, torch::Tensor w, torch::Tensor k,
    torch::Tensor v, torch::Tensor a, torch::Tensor b,
    torch::Tensor y, torch::Tensor out_states);

TORCH_LIBRARY(rwkv7_t1_fused, m) {
    m.def("tmix_shift_mix6_t1", tmix_shift_mix6_t1_cuda);
    m.def("cmix_shift_t1", cmix_shift_t1_cuda);
    m.def("relu_sq_inplace", relu_sq_inplace_cuda);
    m.def("wkv7_infer_t1_fast", wkv7_infer_t1_fast_cuda);
    m.def("tmix_lnx_rkvres_xg_t1", tmix_lnx_rkvres_xg_t1_cuda);
    m.def("logits_logz_entropy_bf16", logits_logz_entropy_bf16_cuda);
    m.def("wkv7_infer_spec_save_states", wkv7_infer_spec_save_states_cuda);
}
