#include <torch/extension.h>

#ifdef _FP32_
    using bf = float;
#else
    #include <cuda_bf16.h>
    using bf = __nv_bfloat16;
#endif

void cuda_forward_v3_32(int B, int T, int H, bf*r, bf*w, bf*k, bf*v, bf*a, bf*b, bf*y, float*s, float*sa,float*init_state);

void forward(
    torch::Tensor &r, torch::Tensor &w, torch::Tensor &k,
    torch::Tensor &v, torch::Tensor &a, torch::Tensor &b,
    torch::Tensor &y, torch::Tensor &s, torch::Tensor &sa,
    torch::Tensor &init_state   // <-- новый тензор [B, H, N, N]
) {
    int B = r.sizes()[0], T = r.sizes()[1], H = r.sizes()[2];
    float* init_state_ptr = init_state.defined() ? (float*)init_state.data_ptr() : nullptr;
    cuda_forward_v3_32(B, T, H,
        (bf*)r.data_ptr(), (bf*)w.data_ptr(), (bf*)k.data_ptr(),
        (bf*)v.data_ptr(), (bf*)a.data_ptr(), (bf*)b.data_ptr(),
        (bf*)y.data_ptr(),
        (float*)s.data_ptr(), (float*)sa.data_ptr(),
        init_state_ptr   // <-- передаём
    );
}

void cuda_backward_v3_32(int B, int T, int H, bf*r, bf*w, bf*k, bf*v, bf*a, bf*b, bf*dy, float*s, float*sa, bf*dr, bf*dw, bf*dk, bf*dv, bf*da, bf*db,float*d_init_state_);

void backward(torch::Tensor &r, torch::Tensor &w, torch::Tensor &k, torch::Tensor &v, torch::Tensor &a, torch::Tensor &b, torch::Tensor &dy,
        torch::Tensor &s, torch::Tensor &sa, torch::Tensor &dr, torch::Tensor &dw, torch::Tensor &dk, torch::Tensor &dv, torch::Tensor &da, torch::Tensor &db,torch::Tensor &d_init_state_) {
    int B = r.sizes()[0], T = r.sizes()[1], H = r.sizes()[2];
    float* d_init_state_ptr = d_init_state_.defined() ? (float*)d_init_state_.data_ptr() : nullptr;
    cuda_backward_v3_32(B, T, H, (bf*)r.data_ptr(), (bf*)w.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)a.data_ptr(), (bf*)b.data_ptr(), (bf*)dy.data_ptr(), 
            (float*)s.data_ptr(), (float*)sa.data_ptr(), (bf*)dr.data_ptr(), (bf*)dw.data_ptr(), (bf*)dk.data_ptr(), (bf*)dv.data_ptr(), (bf*)da.data_ptr(), (bf*)db.data_ptr(),
            d_init_state_ptr);
}

TORCH_LIBRARY(rwkv7_clampw_v3_h32, m) {
    m.def("forward", forward);
    m.def("backward", backward);
}
