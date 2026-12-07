#include <torch/extension.h>
#include <cstdint>
#include <vector>
#include <cstring>

static inline int64_t hash_mod(uint64_t bh, int64_t salt, int shift, int64_t mod_val) {
    int64_t prod = static_cast<int64_t>(bh * static_cast<uint64_t>(salt));
    int64_t s = prod >> shift;
    uint64_t abs_s = (s < 0) ? (0ULL - static_cast<uint64_t>(s)) : static_cast<uint64_t>(s);
    return static_cast<int64_t>(abs_s % static_cast<uint64_t>(mod_val));
}

bool engram_t1_read(
    torch::Tensor tok_cpu,
    torch::Tensor prev_toks,
    torch::Tensor last_slots,
    torch::Tensor last_bloom,
    torch::Tensor has_last,
    const std::vector<torch::Tensor>& tables,
    const std::vector<torch::Tensor>& blooms,
    torch::Tensor hash_salts,
    torch::Tensor bloom_salts,
    torch::Tensor out_ret,
    torch::Tensor out_hit,
    torch::Tensor out_slots_prev,
    torch::Tensor out_bloom_prev,
    torch::Tensor out_valid_t0,
    int64_t num_slots,
    int64_t bloom_bits) {
    const int64_t B = tok_cpu.size(0);
    const int64_t H = last_slots.size(1);
    const int64_t D = out_ret.size(2);

    const int64_t* tok_p   = tok_cpu.data_ptr<int64_t>();
    int64_t* prev_p        = prev_toks.data_ptr<int64_t>();
    int64_t* lslot_p       = last_slots.data_ptr<int64_t>();
    int64_t* lbloom_p      = last_bloom.data_ptr<int64_t>();
    bool* hlast_p          = has_last.data_ptr<bool>();
    const int64_t* hsalt_p = hash_salts.data_ptr<int64_t>();
    const int64_t* bsalt_p = bloom_salts.data_ptr<int64_t>();

    at::BFloat16* ret_p    = out_ret.data_ptr<at::BFloat16>();
    float* hit_p           = out_hit.data_ptr<float>();
    int64_t* sprev_p       = out_slots_prev.data_ptr<int64_t>();
    int64_t* bprev_p       = out_bloom_prev.data_ptr<int64_t>();
    bool* vt0_p            = out_valid_t0.data_ptr<bool>();

    const float inv_h = 1.0f / static_cast<float>(H);
    bool any_hit = false;
    std::vector<float> acc(D);
    int64_t cur_slots[16];
    int64_t cur_bloom[4];

    for (int64_t b = 0; b < B; ++b) {
        const int64_t t_cur   = tok_p[b];
        const int64_t t_prev2 = prev_p[b * 2 + 0];
        const int64_t t_prev1 = prev_p[b * 2 + 1];
        prev_p[b * 2 + 0] = t_prev1;
        prev_p[b * 2 + 1] = t_cur;

        const uint64_t bh = (static_cast<uint64_t>(t_prev2) * 1000003ULL)
                          ^ (static_cast<uint64_t>(t_prev1) * 65537ULL)
                          ^ static_cast<uint64_t>(t_cur);

        for (int64_t h = 0; h < H; ++h) {
            cur_slots[h] = hash_mod(bh, hsalt_p[h], 16, num_slots);
        }
        bool hit = true;
        const uint8_t* bl = blooms[b].data_ptr<uint8_t>();
        for (int k = 0; k < 4; ++k) {
            int64_t bi = hash_mod(bh, bsalt_p[k], 11, bloom_bits);
            cur_bloom[k] = bi;
            if ((bl[bi >> 3] & static_cast<uint8_t>(1u << (bi & 7))) == 0) {
                hit = false;
            }
        }

        at::BFloat16* dst = ret_p + b * D;
        if (hit) {
            any_hit = true;
            hit_p[b] = 1.0f;
            const at::BFloat16* tbl = tables[b].data_ptr<at::BFloat16>();
            std::memset(acc.data(), 0, static_cast<size_t>(D) * sizeof(float));
            for (int64_t h = 0; h < H; ++h) {
                const at::BFloat16* row = tbl + cur_slots[h] * D;
                for (int64_t d = 0; d < D; ++d) {
                    acc[d] += static_cast<float>(row[d]);
                }
            }
            for (int64_t d = 0; d < D; ++d) {
                dst[d] = at::BFloat16(acc[d] * inv_h);
            }
        } else {
            hit_p[b] = 0.0f;
            std::memset(dst, 0, static_cast<size_t>(D) * sizeof(at::BFloat16));
        }

        // Shift slots_prev / bloom_prev / valid_t0
        vt0_p[b] = hlast_p[b];
        hlast_p[b] = true;
        for (int64_t h = 0; h < H; ++h) {
            sprev_p[b * H + h] = lslot_p[b * H + h];
            lslot_p[b * H + h] = cur_slots[h];
        }
        for (int k = 0; k < 4; ++k) {
            bprev_p[b * 4 + k] = lbloom_p[b * 4 + k];
            lbloom_p[b * 4 + k] = cur_bloom[k];
        }
    }
    return any_hit;
}

void engram_t1_flush(
    const std::vector<torch::Tensor>& tables,
    const std::vector<torch::Tensor>& blooms,
    torch::Tensor all_slots,
    torch::Tensor all_bloom,
    torch::Tensor all_w) {
    const int64_t B = all_slots.size(0);
    const int64_t S = all_slots.size(1);
    const int64_t H = all_slots.size(2);
    const int64_t D = all_w.size(2);

    const int64_t* sl_p = all_slots.data_ptr<int64_t>();
    const int64_t* bl_p = all_bloom.data_ptr<int64_t>();
    const at::BFloat16* w_p = all_w.data_ptr<at::BFloat16>();

    for (int64_t b = 0; b < B; ++b) {
        at::BFloat16* tbl = tables[b].data_ptr<at::BFloat16>();
        uint8_t* bloom = blooms[b].data_ptr<uint8_t>();
        for (int64_t t = 0; t < S; ++t) {
            const at::BFloat16* wv = w_p + (b * S + t) * D;
            const int64_t* sh = sl_p + (b * S + t) * H;
            for (int64_t h = 0; h < H; ++h) {
                at::BFloat16* row = tbl + sh[h] * D;
                for (int64_t d = 0; d < D; ++d) {
                    row[d] = at::BFloat16(0.5f * static_cast<float>(row[d]) + 0.5f * static_cast<float>(wv[d]));
                }
            }
            const int64_t* fb = bl_p + (b * S + t) * 4;
            for (int k = 0; k < 4; ++k) {
                int64_t bi = fb[k];
                bloom[bi >> 3] |= static_cast<uint8_t>(1u << (bi & 7));
            }
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("engram_t1_read", &engram_t1_read, "Fast C++17 Engram T=1 hash/bloom/read");
    m.def("engram_t1_flush", &engram_t1_flush, "Fast C++17 Engram T=1 batch flush");
}
