#include <torch/extension.h>

#ifdef _FP32_
    using bf = float;
#else
    #include <cuda_bf16.h>
    using bf = __nv_bfloat16;
#endif

void cuda_forward_v4(int B, int T, int H, bf* r, bf* w, bf* k, bf* v, bf* a, bf* b, bf* y, float* s, float* sa, float* init_state);
void cuda_backward_v4(int B, int T, int H, bf* r, bf* w, bf* k, bf* v, bf* a, bf* b, bf* dy, float* s, float* sa, bf* dr, bf* dw, bf* dk, bf* dv, bf* da, bf* db, float* d_init_state);

void forward_v4(torch::Tensor &r, torch::Tensor &w, torch::Tensor &k, torch::Tensor &v, torch::Tensor &a, torch::Tensor &b, torch::Tensor &y, torch::Tensor &s, torch::Tensor &sa, torch::Tensor &init_state) {
    int B = r.size(0);
    int T = r.size(1);
    int H = r.size(2);
    
    bf* r_ptr = (bf*)r.data_ptr();
    bf* w_ptr = (bf*)w.data_ptr();
    bf* k_ptr = (bf*)k.data_ptr();
    bf* v_ptr = (bf*)v.data_ptr();
    bf* a_ptr = (bf*)a.data_ptr();
    bf* b_ptr = (bf*)b.data_ptr();
    bf* y_ptr = (bf*)y.data_ptr();
    float* s_ptr = s.data_ptr<float>();
    float* sa_ptr = sa.data_ptr<float>();
    float* init_state_ptr = init_state.numel() > 0 ? init_state.data_ptr<float>() : nullptr;

    cuda_forward_v4(B, T, H, r_ptr, w_ptr, k_ptr, v_ptr, a_ptr, b_ptr, y_ptr, s_ptr, sa_ptr, init_state_ptr);
}

void backward_v4(
    torch::Tensor &r, torch::Tensor &w, torch::Tensor &k, torch::Tensor &v, torch::Tensor &a, torch::Tensor &b, torch::Tensor &dy, torch::Tensor &s, torch::Tensor &sa,
    torch::Tensor &dr, torch::Tensor &dw, torch::Tensor &dk, torch::Tensor &dv, torch::Tensor &da, torch::Tensor &db, torch::Tensor &d_init_state
) {
    int B = r.size(0);
    int T = r.size(1);
    int H = r.size(2);

    bf* r_ptr = (bf*)r.data_ptr();
    bf* w_ptr = (bf*)w.data_ptr();
    bf* k_ptr = (bf*)k.data_ptr();
    bf* v_ptr = (bf*)v.data_ptr();
    bf* a_ptr = (bf*)a.data_ptr();
    bf* b_ptr = (bf*)b.data_ptr();
    bf* dy_ptr = (bf*)dy.data_ptr();
    float* s_ptr = s.data_ptr<float>();
    float* sa_ptr = sa.data_ptr<float>();
    
    bf* dr_ptr = (bf*)dr.data_ptr();
    bf* dw_ptr = (bf*)dw.data_ptr();
    bf* dk_ptr = (bf*)dk.data_ptr();
    bf* dv_ptr = (bf*)dv.data_ptr();
    bf* da_ptr = (bf*)da.data_ptr();
    bf* db_ptr = (bf*)db.data_ptr();
    float* d_init_state_ptr = d_init_state.numel() > 0 ? d_init_state.data_ptr<float>() : nullptr;

    cuda_backward_v4(B, T, H, r_ptr, w_ptr, k_ptr, v_ptr, a_ptr, b_ptr, dy_ptr, s_ptr, sa_ptr, dr_ptr, dw_ptr, dk_ptr, dv_ptr, da_ptr, db_ptr, d_init_state_ptr);
}

TORCH_LIBRARY(rwkv7_clampw_v4, m) {
    m.def("forward", &forward_v4);
    m.def("backward", &backward_v4);
}