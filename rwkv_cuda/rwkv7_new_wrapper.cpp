#include <torch/extension.h>

#ifdef _FP32_
    using bf = float;
#else
    #include <cuda_bf16.h>
    using bf = __nv_bfloat16;
#endif

void cuda_forward_v3(int B, int T, int H, bf* r, bf* w, bf* k, bf* v, bf* a, bf* b, bf* y, bf* s, bf* sa, bf* init_state, bf* s_final);
void cuda_backward_v3(int B, int T, int H, bf* r, bf* w, bf* k, bf* v, bf* a, bf* b, bf* dy, bf* s, bf* sa, bf* dr, bf* dw, bf* dk, bf* dv, bf* da, bf* db, bf* d_init_state, bf* d_state_final);

void forward(
    torch::Tensor &r, torch::Tensor &w, torch::Tensor &k,
    torch::Tensor &v, torch::Tensor &a, torch::Tensor &b,
    torch::Tensor &y, torch::Tensor &s, torch::Tensor &sa,
    torch::Tensor &init_state, torch::Tensor &s_final
) {
    int B = r.sizes()[0], T = r.sizes()[1], H = r.sizes()[2];
    bf* init_state_ptr = init_state.defined() && init_state.numel() > 0 ? (bf*)init_state.data_ptr() : nullptr;
    bf* s_final_ptr = s_final.defined() && s_final.numel() > 0 ? (bf*)s_final.data_ptr() : nullptr;
    
    cuda_forward_v3(B, T, H,
        (bf*)r.data_ptr(), (bf*)w.data_ptr(), (bf*)k.data_ptr(),
        (bf*)v.data_ptr(), (bf*)a.data_ptr(), (bf*)b.data_ptr(),
        (bf*)y.data_ptr(),
        (bf*)s.data_ptr(), (bf*)sa.data_ptr(),
        init_state_ptr, s_final_ptr
    );
}

void backward(
    torch::Tensor &r, torch::Tensor &w, torch::Tensor &k,
    torch::Tensor &v, torch::Tensor &a, torch::Tensor &b,
    torch::Tensor &dy, torch::Tensor &s, torch::Tensor &sa,
    torch::Tensor &dr, torch::Tensor &dw, torch::Tensor &dk,
    torch::Tensor &dv, torch::Tensor &da, torch::Tensor &db,
    torch::Tensor &d_init_state, torch::Tensor &d_state_final
) {
    int B = r.sizes()[0], T = r.sizes()[1], H = r.sizes()[2];
    bf* d_init_state_ptr = d_init_state.defined() && d_init_state.numel() > 0 ? (bf*)d_init_state.data_ptr() : nullptr;
    bf* d_state_final_ptr = d_state_final.defined() && d_state_final.numel() > 0 ? (bf*)d_state_final.data_ptr() : nullptr;
    
    cuda_backward_v3(B, T, H,
        (bf*)r.data_ptr(), (bf*)w.data_ptr(), (bf*)k.data_ptr(),
        (bf*)v.data_ptr(), (bf*)a.data_ptr(), (bf*)b.data_ptr(),
        (bf*)dy.data_ptr(),
        (bf*)s.data_ptr(), (bf*)sa.data_ptr(),
        (bf*)dr.data_ptr(), (bf*)dw.data_ptr(), (bf*)dk.data_ptr(),
        (bf*)dv.data_ptr(), (bf*)da.data_ptr(), (bf*)db.data_ptr(),
        d_init_state_ptr, d_state_final_ptr
    );
}

TORCH_LIBRARY(rwkv7_new, m) {
    m.def("forward", forward);
    m.def("backward", backward);
}