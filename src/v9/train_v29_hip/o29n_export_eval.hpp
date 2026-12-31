#pragma once
// ============================================================================
// Aoi-64 O29N Standalone Native C++ / RDNA4 (gfx1201) HIP Trainer
// Bit-Exact O29N Exporter (63,888 B, 1,793 FP16 scales), Native `.o29pt`
// Checkpoint I/O, LSQ-NF4 Scale Initializer, Full Metric Evaluator
// (`val_d18`, `val500_softq`, `val_d20_800`, `comp`, `INIT_cv`, D4 check),
// and Exact 2-Bucket 5-Fam `OLS5` Ridge Solver (`emp=10..26`, 24 floats)!
//
// Zero Python / Zero PyTorch / Zero CUDA runtime dependency!
// Exact 1:1 bit-for-bit match with `train_v29_int4_export.py` & `model_spec_v29.hpp`.
// ============================================================================

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "o29n_train_common.hpp"
#include "o29n_train_data.hpp"

namespace o29n_train {

// ============================================================================
// 1. Exact IEEE-754 Round-Half-to-Even & QLoRA NF4 Quantization Primitives
// ============================================================================
static constexpr float NF4_MIDS_F16[15] = {
    0.5f * (NF4_LUT_F16[ 0] + NF4_LUT_F16[ 1]),
    0.5f * (NF4_LUT_F16[ 1] + NF4_LUT_F16[ 2]),
    0.5f * (NF4_LUT_F16[ 2] + NF4_LUT_F16[ 3]),
    0.5f * (NF4_LUT_F16[ 3] + NF4_LUT_F16[ 4]),
    0.5f * (NF4_LUT_F16[ 4] + NF4_LUT_F16[ 5]),
    0.5f * (NF4_LUT_F16[ 5] + NF4_LUT_F16[ 6]),
    0.5f * (NF4_LUT_F16[ 6] + NF4_LUT_F16[ 7]),
    0.5f * (NF4_LUT_F16[ 7] + NF4_LUT_F16[ 8]),
    0.5f * (NF4_LUT_F16[ 8] + NF4_LUT_F16[ 9]),
    0.5f * (NF4_LUT_F16[ 9] + NF4_LUT_F16[10]),
    0.5f * (NF4_LUT_F16[10] + NF4_LUT_F16[11]),
    0.5f * (NF4_LUT_F16[11] + NF4_LUT_F16[12]),
    0.5f * (NF4_LUT_F16[12] + NF4_LUT_F16[13]),
    0.5f * (NF4_LUT_F16[13] + NF4_LUT_F16[14]),
    0.5f * (NF4_LUT_F16[14] + NF4_LUT_F16[15]),
};

// IEEE-754 FE_TONEAREST round-half-to-even (exact match to PyTorch `torch.round`!)
inline float round_even_f32(float x) {
    return std::nearbyintf(x);
}

// Exact match to `(wn.unsqueeze(-1) > mids_f16).sum(dim=-1)` in [0..15]
inline uint8_t nf4_quantize_idx(float wn) {
    uint8_t idx = 0;
    for (int k = 0; k < 15; ++k) {
        idx += (uint8_t)(wn > NF4_MIDS_F16[k]);
    }
    return idx;
}

// Compute 4-step alternating MSE-optimal per-row NF4 scale s* for 2D [R, K] weights
inline void compute_nf4_opt_scale_rows(const float* w, int R, int K, float* out_s, int n_opt_steps = 4) {
    for (int r = 0; r < R; ++r) {
        const float* row = w + (size_t)r * (size_t)K;
        float s = 1e-7f;
        for (int k = 0; k < K; ++k) {
            float a = std::fabs(row[k]);
            if (a > s) s = a;
        }
        for (int it = 0; it < n_opt_steps; ++it) {
            float inv_s = 1.0f / std::max(s, 1e-7f);
            float num = 0.0f;
            float den = 0.0f;
            for (int k = 0; k < K; ++k) {
                float q = NF4_LUT_F16[nf4_quantize_idx(row[k] * inv_s)];
                num += row[k] * q;
                den += q * q;
            }
            s = std::max(num / std::max(den, 1e-12f), 1e-7f);
        }
        out_s[r] = s;
    }
}

// Compute exact 24-step binary-search P95(|w|) NF4 scale for sparse heavy-tailed pattern deltas (#714)
inline void compute_nf4_p95_scale_rows(const float* w, int R, int K, float* out_s) {
    const float target = std::ceil(0.95f * (float)K);
    for (int r = 0; r < R; ++r) {
        const float* row = w + (size_t)r * (size_t)K;
        float amax = 1e-7f;
        for (int k = 0; k < K; ++k) {
            float a = std::fabs(row[k]);
            if (a > amax) amax = a;
        }
        float lo = 0.0f, hi = amax;
        for (int it = 0; it < 24; ++it) {
            float mid = 0.5f * (lo + hi);
            int cnt = 0;
            for (int k = 0; k < K; ++k) {
                if (std::fabs(row[k]) <= mid) ++cnt;
            }
            if ((float)cnt >= target) hi = mid;
            else                      lo = mid;
        }
        out_s[r] = std::max(hi, 1e-7f);
    }
}

// Initialize blocks[0..4].{pw1_nf4_scale, pw2_nf4_scale} (4-step MSE s*) + pat_{c24,d7}_delta (P95!)
inline void init_lsq_nf4_scales_host(float* params_fp32, int n_opt_steps = 4) {
    for (int b = 0; b < 5; ++b) {
        const auto& d_pw1 = K_LAYOUT.desc[blk_pid(b, 5)];
        const auto& d_sc1 = K_LAYOUT.desc[blk_pid(b, 9)];
        compute_nf4_opt_scale_rows(params_fp32 + d_pw1.offset, d_pw1.d0, d_pw1.d1,
                                   params_fp32 + d_sc1.offset, n_opt_steps);

        const auto& d_pw2 = K_LAYOUT.desc[blk_pid(b, 7)];
        const auto& d_sc2 = K_LAYOUT.desc[blk_pid(b, 10)];
        compute_nf4_opt_scale_rows(params_fp32 + d_pw2.offset, d_pw2.d0, d_pw2.d1,
                                   params_fp32 + d_sc2.offset, n_opt_steps);
    }
#ifdef O29P_MODE
    {
        const auto& d_c24 = K_LAYOUT.desc[P_PAT_C24_DELTA];
        const auto& s_c24 = K_LAYOUT.desc[P_PAT_C24_DELTA_SC];
        compute_nf4_p95_scale_rows(params_fp32 + d_c24.offset, d_c24.d0, d_c24.d1,
                                   params_fp32 + s_c24.offset);

        const auto& d_d7 = K_LAYOUT.desc[P_PAT_D7_DELTA];
        const auto& s_d7 = K_LAYOUT.desc[P_PAT_D7_DELTA_SC];
        compute_nf4_p95_scale_rows(params_fp32 + d_d7.offset, d_d7.d0, d_d7.d1,
                                   params_fp32 + s_d7.offset);
    }
#endif
}

// ============================================================================
// 2. Bit-Exact `O29N` (`63,888 B`, `arch=20`, `magic="O29N"`) Binary Exporter
//    Matches `export_v29b_q4_bin(..., nf4=True, lsq_nf4=True)` &
//    `othello_v9::Aoi64V29NLayout` 100% byte-for-byte!
// ============================================================================
namespace detail {

inline void quantize_rows_int8(
    const float* src,
    int          n_rows,
    int          row_len,
    int8_t*      dst_q,
    uint16_t*    dst_sc
) {
    for (int r = 0; r < n_rows; ++r) {
        const float* row = src + (size_t)r * (size_t)row_len;
        float amax = 1e-6f;
        for (int k = 0; k < row_len; ++k) {
            float a = std::fabs(row[k]);
            if (a > amax) amax = a;
        }
        uint16_t sc_u16 = othello_v9::v28_f32_to_fp16_host(amax / 127.0f);
        float sc = std::max(othello_v9::v28_fp16_to_f32_host(sc_u16), 1e-7f);
        dst_sc[r] = sc_u16;
        int8_t* qrow = dst_q + (size_t)r * (size_t)row_len;
        for (int k = 0; k < row_len; ++k) {
            float qf = round_even_f32(row[k] / sc);
            if (qf < -127.0f) qf = -127.0f;
            if (qf >  127.0f) qf =  127.0f;
            qrow[k] = (int8_t)((int)qf);
        }
    }
}

inline void quantize_dw_orbit_int8(
    const float* src,
    int          n_rows,
    int          n_cols,
    int8_t*      dst_q,
    uint16_t*    dst_sc
) {
    for (int col = 0; col < n_cols; ++col) {
        float amax = 1e-6f;
        for (int r = 0; r < n_rows; ++r) {
            float a = std::fabs(src[(size_t)r * (size_t)n_cols + (size_t)col]);
            if (a > amax) amax = a;
        }
        uint16_t sc_u16 = othello_v9::v28_f32_to_fp16_host(amax / 127.0f);
        float sc = std::max(othello_v9::v28_fp16_to_f32_host(sc_u16), 1e-7f);
        dst_sc[col] = sc_u16;
        for (int r = 0; r < n_rows; ++r) {
            size_t idx = (size_t)r * (size_t)n_cols + (size_t)col;
            float qf = round_even_f32(src[idx] / sc);
            if (qf < -127.0f) qf = -127.0f;
            if (qf >  127.0f) qf =  127.0f;
            dst_q[idx] = (int8_t)((int)qf);
        }
    }
}

inline void quantize_rows_lsq_nf4_seq(
    const float* src,
    const float* nf4_scale, // [R] learnable LSQ-NF4 scale vector (or nullptr -> 4-step s*)
    int          R,
    int          K,
    uint8_t*     dst_packed, // [R * (K / 2)]
    uint16_t*    dst_sc      // [R]
) {
    assert((K % 2) == 0);
    std::vector<float> tmp_s;
    const float* s_ptr = nf4_scale;
    if (!s_ptr) {
        tmp_s.resize((size_t)R);
        compute_nf4_opt_scale_rows(src, R, K, tmp_s.data(), 4);
        s_ptr = tmp_s.data();
    }
    const int half_k = K / 2;
    for (int r = 0; r < R; ++r) {
        float s_raw = std::max(std::fabs(s_ptr[r]), 1e-6f);
        uint16_t sc_u16 = othello_v9::v28_f32_to_fp16_host(s_raw);
        float sc = std::max(othello_v9::v28_fp16_to_f32_host(sc_u16), 1e-6f);
        dst_sc[r] = sc_u16;
        const float* row = src + (size_t)r * (size_t)K;
        uint8_t* pk = dst_packed + (size_t)r * (size_t)half_k;
        for (int k = 0; k < half_k; ++k) {
            uint8_t u0 = nf4_quantize_idx(row[2 * k + 0] / sc);
            uint8_t u1 = nf4_quantize_idx(row[2 * k + 1] / sc);
            pk[k] = (uint8_t)((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
        }
    }
}

inline bool write_file_atomic(const char* path, const void* data, size_t nbytes) {
    if (!path || !path[0]) return true;
    std::string tmp = std::string(path) + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "[write_file_atomic] ERROR: cannot open %s\n", tmp.c_str());
        return false;
    }
    size_t written = std::fwrite(data, 1, nbytes, f);
    bool ok = (written == nbytes) && (std::fflush(f) == 0);
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    if (std::rename(tmp.c_str(), path) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

} // namespace detail

inline bool export_o29n_bin(
    const float*          params_fp32,
    const char*           out_path,
    std::vector<uint8_t>* out_blob = nullptr,
    bool                  use_stored_lsq_scales = true
) {
#ifdef O29P_MODE
    using L = othello_v9::Aoi64V29PLayout;
#else
    using L = othello_v9::Aoi64V29NLayout;
#endif
    std::vector<uint8_t> blob((size_t)L::TOTAL_BYTES, 0u);

    // 1. Pack 64 B Header
    othello_v9::Aoi64V29Header hdr {};
    hdr.magic       = L::MAGIC;
    hdr.version     = othello_v9::VER_AOI64_V29;
    hdr.c_dim       = (uint16_t)L::C;
    hdr.pw_h        = (uint16_t)L::PW_H;
    hdr.n_ticks     = (uint16_t)L::N_TICKS;
    hdr.n_pat_ph    = (uint16_t)L::N_PAT_PH;
    hdr.val_h       = (uint16_t)L::VAL_H;
    hdr.pol_h       = (uint16_t)L::POL_H;
    hdr.n_se        = (uint16_t)L::N_SE;
    hdr.total_bytes = (uint32_t)L::TOTAL_BYTES;
    hdr.n_scales    = (uint32_t)L::N_SCALES;
    hdr.off_scales  = (uint32_t)L::OFF_SCALES;
    hdr.off_weights = (uint32_t)L::OFF_WEIGHTS;
    std::memcpy(blob.data(), &hdr, sizeof(hdr));

    uint16_t* sc_ptr = reinterpret_cast<uint16_t*>(blob.data() + L::OFF_SCALES);
    int sc_cur = 0;
    int w_cur  = L::OFF_WEIGHTS;

    auto emit_tensor = [&](int pid, bool align8_pre, bool align8_post) {
        const auto& d = K_LAYOUT.desc[pid];
        if (align8_pre) w_cur = othello_v9::v28_align8(w_cur);
        const float* src = params_fp32 + d.offset;

        if (d.quant == QuantKind::LSQ_NF4) {
            const float* s_ptr = nullptr;
            if (use_stored_lsq_scales && d.paired_sc >= 0) {
                s_ptr = params_fp32 + K_LAYOUT.desc[d.paired_sc].offset;
            }
            int R = d.d0, K = d.d1;
            detail::quantize_rows_lsq_nf4_seq(src, s_ptr, R, K, blob.data() + w_cur, sc_ptr + sc_cur);
            w_cur  += (R * K) / 2;
            sc_cur += R;
        } else if (d.quant == QuantKind::Q8_ROW) {
            int n_rows  = (d.ndim == 3) ? (d.d0 * d.d1) : d.d0;
            int row_len = (d.ndim == 3) ? d.d2 : d.d1;
            detail::quantize_rows_int8(src, n_rows, row_len,
                                       reinterpret_cast<int8_t*>(blob.data() + w_cur), sc_ptr + sc_cur);
            w_cur  += n_rows * row_len;
            sc_cur += n_rows;
        } else if (d.quant == QuantKind::Q8_DW_ORBIT) {
            detail::quantize_dw_orbit_int8(src, d.d0, d.d1,
                                           reinterpret_cast<int8_t*>(blob.data() + w_cur), sc_ptr + sc_cur);
            w_cur  += d.numel;
            sc_cur += d.d1;
        } else {
            assert(d.quant == QuantKind::Q8_1D);
            detail::quantize_rows_int8(src, 1, d.numel,
                                       reinterpret_cast<int8_t*>(blob.data() + w_cur), sc_ptr + sc_cur);
            w_cur  += d.numel;
            sc_cur += 1;
        }
        if (align8_post) w_cur = othello_v9::v28_align8(w_cur);
    };

    // Exact canonical order (matching Aoi64V29NLayout / Aoi64V29PLayout 1:1!)
    emit_tensor(P_PAT_C24,    false, false);
    emit_tensor(P_PAT_EDGE,   false, false);
    emit_tensor(P_PAT_ROW2,   false, false);
    emit_tensor(P_PAT_D8,     false, false);
    emit_tensor(P_PAT_D7,     false, false);
#ifdef O29P_MODE
    emit_tensor(P_PAT_C24_DELTA, false, false);
    emit_tensor(P_PAT_D7_DELTA,  false, false);
    emit_tensor(P_PAT_FILM,      false, false);
#endif
    emit_tensor(P_STEM_W,     true,  false);
    emit_tensor(P_STEM_PAT_G, false, false);
    emit_tensor(P_STEM_POS_B, false, false);
    emit_tensor(P_STEM_PH_W,  false, false);
    emit_tensor(P_STEM_Q_G,   false, false);
    emit_tensor(P_GLOB_W,     true,  false);
    emit_tensor(P_TICK_RMS_G, false, false);
    emit_tensor(P_TICK_G,     false, false);
    emit_tensor(P_TICK_B,     false, false);
    emit_tensor(P_MID_POS_B,  false, false);

    for (int b = 0; b < N_TICKS; ++b) {
        emit_tensor(blk_pid(b, 0), true,  false); // dw_w
        emit_tensor(blk_pid(b, 1), false, false); // ax_w
        emit_tensor(blk_pid(b, 2), false, false); // dw_b
        emit_tensor(blk_pid(b, 3), false, false); // ph_w
        emit_tensor(blk_pid(b, 4), false, false); // film_g
        emit_tensor(blk_pid(b, 5), true,  false); // pw1_w (NF4 for b<5, INT8 for b==5)
        emit_tensor(blk_pid(b, 6), false, false); // pw1_b
        emit_tensor(blk_pid(b, 7), true,  false); // pw2_w (NF4 for b<5, INT8 for b==5)
        emit_tensor(blk_pid(b, 8), false, true);  // pw2_b + align8
    }

    // SE0..SE5 interleaved (W1[s], W2[s]) — matches get_o29b_entries & Aoi64V29NLayout!
    for (int s = 0; s < N_SE; ++s) {
        emit_tensor(P_SE0_W1 + s, false, false);
        emit_tensor(P_SE0_W2 + s, false, false);
    }

    emit_tensor(P_FINAL_RMS_G, false, false);
    emit_tensor(P_POL_W1,      true,  false);
    emit_tensor(P_POL_POS_B1,  false, false);
    emit_tensor(P_POL_PH_W1,   false, false);
    emit_tensor(P_POL_FILM_G1, false, false);
    emit_tensor(P_POL_XM_W1,   false, false);
    emit_tensor(P_POL_CTX_W2,  true,  false);
    emit_tensor(P_POL_W2,      false, false);
    emit_tensor(P_POL_B2,      false, false);

    emit_tensor(P_VAL_SKIP,    false, false);
    emit_tensor(P_VAL_W1,      false, false);
    emit_tensor(P_VAL_B1,      false, false);
    emit_tensor(P_VAL_FILM_G,  false, false);
    emit_tensor(P_VAL_PH_B,    false, false);
    emit_tensor(P_VAL_W2,      false, false);
    emit_tensor(P_VAL_B2,      false, false);
    emit_tensor(P_WIN_W2,      false, false);
    emit_tensor(P_WIN_B2,      false, false);
    emit_tensor(P_F0_LO,       false, false);
    emit_tensor(P_F0_HI,       false, false);

    // Strip aux_eg_* and aux_qw_* automatically (+0 B deployed!)
#ifdef O29P_MODE
    const bool valid_blob = othello_v9::validate_v29p_blob(blob.data(), blob.size());
#else
    const bool valid_blob = othello_v9::validate_v29n_blob(blob.data(), blob.size());
#endif
    if (sc_cur != L::N_SCALES || w_cur != L::RAW_BYTES ||
        othello_v9::v28_align16(w_cur) != L::TOTAL_BYTES || !valid_blob) {
        std::fprintf(stderr, "[export_o29n_bin] ERROR: layout mismatch sc=%d/%d raw=%d/%d\n",
                     sc_cur, L::N_SCALES, w_cur, L::RAW_BYTES);
        return false;
    }

    if (out_path && out_path[0]) {
        if (!detail::write_file_atomic(out_path, blob.data(), blob.size())) return false;
    }
    if (out_blob) {
        *out_blob = std::move(blob);
    }
    return true;
}

// ============================================================================
// 3. Native `.o29pt` FP32 Checkpoint Save / Load (`O29NCkptHeader` = 64 B)
// ============================================================================
inline bool save_o29n_ckpt(
    const char*  path,
    const float* params_fp32,
    const float* ema_fp32,
    int          epoch,
    int          gstep,
    int          has_nf4_scales = 1
) {
    O29NCkptHeader hdr {};
    hdr.magic          = MAGIC_O29N_CKPT;
    hdr.version        = 1;
    hdr.n_tensors      = N_TENSORS;
    hdr.total_floats   = TOTAL_PARAM_FLOATS;
    hdr.epoch          = epoch;
    hdr.gstep          = gstep;
    hdr.has_ema        = (ema_fp32 != nullptr) ? 1 : 0;
    hdr.has_nf4_scales = has_nf4_scales;

    size_t n_floats = (size_t)TOTAL_PARAM_FLOATS * (ema_fp32 ? 2ULL : 1ULL);
    std::vector<uint8_t> buf(sizeof(hdr) + n_floats * sizeof(float));
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    std::memcpy(buf.data() + sizeof(hdr), params_fp32, (size_t)TOTAL_PARAM_FLOATS * sizeof(float));
    if (ema_fp32) {
        std::memcpy(buf.data() + sizeof(hdr) + (size_t)TOTAL_PARAM_FLOATS * sizeof(float),
                    ema_fp32, (size_t)TOTAL_PARAM_FLOATS * sizeof(float));
    }
    return detail::write_file_atomic(path, buf.data(), buf.size());
}

inline bool load_o29n_ckpt(
    const char*     path,
    float*          params_fp32,
    float*          ema_fp32 = nullptr,
    O29NCkptHeader* out_hdr  = nullptr
) {
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "[load_o29n_ckpt] ERROR: cannot open %s\n", path);
        return false;
    }
    O29NCkptHeader hdr {};
    if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        std::fclose(f);
        return false;
    }
    if (hdr.magic != MAGIC_O29N_CKPT || hdr.version != 1 ||
        hdr.n_tensors != N_TENSORS || hdr.total_floats != TOTAL_PARAM_FLOATS) {
        std::fprintf(stderr, "[load_o29n_ckpt] ERROR: bad header in %s (magic=0x%08X n=%d tot=%d)\n",
                     path, hdr.magic, hdr.n_tensors, hdr.total_floats);
        std::fclose(f);
        return false;
    }
    if (std::fread(params_fp32, sizeof(float), (size_t)TOTAL_PARAM_FLOATS, f) != (size_t)TOTAL_PARAM_FLOATS) {
        std::fclose(f);
        return false;
    }
    if (ema_fp32) {
        if (hdr.has_ema) {
            if (std::fread(ema_fp32, sizeof(float), (size_t)TOTAL_PARAM_FLOATS, f) != (size_t)TOTAL_PARAM_FLOATS) {
                std::fclose(f);
                return false;
            }
        } else {
            std::memcpy(ema_fp32, params_fp32, (size_t)TOTAL_PARAM_FLOATS * sizeof(float));
        }
    }
    std::fclose(f);
    if (out_hdr) *out_hdr = hdr;
    return true;
}

// ============================================================================
// 4. Exact Validation Metric Evaluator (`val_d18`, `val500_softq`, `val_d20_800`,
//    `comp`, `INIT_cv`, and 8-Way D4 Equivariance Gate!)
//    Works with BOTH GPU-evaluated predictions AND CPU `cpu_eval_dual_v29n`!
// ============================================================================
struct O29NEvalMetrics {
    // val_d18 (7,136 recs)
    double all_r    = 0.0;
    double mid_r    = 0.0;
    double la_r     = 0.0;
    double mae23    = 0.0;
    double cl27_mae = 0.0;
    double cl27_sgn = 0.0;
    double mae_s22  = 0.0;
    double sv_s22   = 0.0;
    double win23    = 0.0;
    double bce23    = 0.0;
    double ce23     = 0.0;
    double t1_23    = 0.0;
    double win      = 0.0;
    double t1       = 0.0;

    // val500_softq (500 recs)
    double t1r      = 0.0;
    double exp_reg  = 0.0;
    double opt      = 0.0;
    double kl13     = 0.0;

    // Composite selection metric
    double comp     = 0.0;

    // val500_800_l20_softq (optional TRUE 8.0.0 L20 Soft-Q ruler)
    bool   has_sq800  = false;
    double sq800_t1r  = 0.0;
    double sq800_exp  = 0.0;
    double sq800_opt  = 0.0;
    double sq800_kl13 = 0.0;

    // val_d20_800 (2,000 recs, optional)
    bool   has_v800 = false;
    double rmse800  = 0.0;
    double mae800   = 0.0;
    double win800   = 0.0;
    double t1_800   = 0.0;

    // Opening anchor calibration (INIT_BLACK, INIT_WHITE)
    double init_cv_b = 0.0;
    double init_cv_w = 0.0;

    void print_line(const char* prefix = "O29N") const {
        std::printf(
            "  [%s] MID=%.3f LA=%.3f MAE23=%.3f Cl27=%.3f(%.1f%%) 19-22=%.3f(%.1f%%) | "
            "Win23=%.2f%% BCE23=%.4f CE23=%.3f T1=%.2f%% T1_23=%.2f%% | "
            "SQ: Opt=%.1f%% T1R=%.3f Exp=%.3f KL1.3=%.3f",
            prefix, mid_r, la_r, mae23, cl27_mae, cl27_sgn, mae_s22, sv_s22,
            win23, bce23, ce23, t1, t1_23, opt, t1r, exp_reg, kl13
        );
        if (has_sq800) {
            std::printf(" | SQ800: Opt=%.1f%% T1R=%.3f Exp=%.3f KL1.3=%.3f",
                        sq800_opt, sq800_t1r, sq800_exp, sq800_kl13);
        }
        if (has_v800) {
            std::printf(" | V800=%.3f/%.3f/%.1f%%/%.1f%%", rmse800, mae800, win800, t1_800);
        }
        std::printf(" | init=%+.3f/%+.3fd | c=%.4f\n", init_cv_b, init_cv_w, comp);
    }
};

namespace detail {

inline double bce_with_logits(double logit, double target) {
    // Numerically stable: max(x, 0) - x*y + log(1 + exp(-|x|))
    double ax = std::fabs(logit);
    return (logit > 0.0 ? logit : 0.0) - logit * target + std::log1p(std::exp(-ax));
}

inline int masked_argmax_and_ce(const float* pol64, uint64_t leg_bb, int target_mv, double& out_ce) {
    double max_l = -1e30;
    int best_sq = 0;
    for (int sq = 0; sq < 64; ++sq) {
        double v = ((leg_bb >> sq) & 1ULL) ? (double)pol64[sq] : -1e9;
        if (v > max_l) {
            max_l = v;
            best_sq = sq;
        }
    }
    double sum_exp = 0.0;
    for (int sq = 0; sq < 64; ++sq) {
        double v = ((leg_bb >> sq) & 1ULL) ? (double)pol64[sq] : -1e9;
        sum_exp += std::exp(v - max_l);
    }
    double log_z = max_l + std::log(sum_exp);
    double tv = ((leg_bb >> target_mv) & 1ULL) ? (double)pol64[target_mv] : -1e9;
    out_ce = log_z - tv;
    return best_sq;
}

} // namespace detail

// Compute exact `val_d18` metrics from pre-evaluated predictions `(pv, wl, pol[N*64])`
inline void score_val_d18_preds(
    const ValBoardSet& va18,
    const float*       pv,
    const float*       wl,
    const float*       pol,
    O29NEvalMetrics&   m
) {
    const size_t N = va18.size();
    double sq_all = 0.0, sq_mid = 0.0, sq_la = 0.0;
    size_t n_mid = 0, n_la = 0;

    double mae23_s = 0.0, cl27_mae_s = 0.0, s22_mae_s = 0.0;
    double bce23_s = 0.0, ce23_s = 0.0;
    size_t n23 = 0, n23_nz = 0, w23_ok = 0, t1_23_ok = 0;
    size_t n_all_nz = 0, w_all_ok = 0, t1_all_ok = 0;
    size_t n_cl27 = 0, n_cl27_nz = 0, w_cl27_ok = 0;
    size_t n_s22 = 0, n_s22_nz = 0, w_s22_ok = 0;

    for (size_t i = 0; i < N; ++i) {
        double p  = (double)pv[i];
        double w  = (double)wl[i];
        double y  = (double)va18.value[i];
        double em = (double)va18.empties[i];
        int    mv = va18.move[i];
        uint64_t leg = othello_v9::swar_v25_detail::legal_moves(va18.P[i], va18.O[i]);

        double diff = p - y;
        double adiff = std::fabs(diff);
        double ce = 0.0;
        int pred_mv = detail::masked_argmax_and_ce(pol + i * 64ULL, leg, mv, ce);
        bool mv_ok = (pred_mv == mv);
        bool nz    = (y != 0.0);
        bool w_ok  = nz && ((w > 0.0) == (y > 0.0));

        sq_all += diff * diff;
        if (nz) { n_all_nz++; if (w_ok) w_all_ok++; }
        if (mv_ok) t1_all_ok++;

        if (em >= 23.0) {
            n23++;
            mae23_s += adiff;
            ce23_s  += ce;
            if (mv_ok) t1_23_ok++;
            if (nz) {
                n23_nz++;
                if (w_ok) w23_ok++;
                bce23_s += detail::bce_with_logits(w, (y > 0.0) ? 1.0 : 0.0);
            }
        }
        if (em >= 23.0 && em <= 46.0) { n_mid++; sq_mid += diff * diff; }
        if (em >= 15.0 && em <= 32.0) { n_la++;  sq_la  += diff * diff; }
        if (em >= 27.0 && std::fabs(y) <= 6.0) {
            n_cl27++;
            cl27_mae_s += adiff;
            if (nz) { n_cl27_nz++; if (w_ok) w_cl27_ok++; }
        }
        if (em >= 19.0 && em <= 22.0) {
            n_s22++;
            s22_mae_s += adiff;
            if (nz) { n_s22_nz++; if (w_ok) w_s22_ok++; }
        }
    }

    m.all_r    = std::sqrt(sq_all / std::max<size_t>(1, N));
    m.mid_r    = std::sqrt(sq_mid / std::max<size_t>(1, n_mid));
    m.la_r     = std::sqrt(sq_la  / std::max<size_t>(1, n_la));
    m.mae23    = mae23_s / std::max<size_t>(1, n23);
    m.cl27_mae = cl27_mae_s / std::max<size_t>(1, n_cl27);
    m.cl27_sgn = 100.0 * (double)w_cl27_ok / std::max<size_t>(1, n_cl27_nz);
    m.mae_s22  = s22_mae_s / std::max<size_t>(1, n_s22);
    m.sv_s22   = 100.0 * (double)w_s22_ok / std::max<size_t>(1, n_s22_nz);
    m.win23    = 100.0 * (double)w23_ok / std::max<size_t>(1, n23_nz);
    m.bce23    = bce23_s / std::max<size_t>(1, n23_nz);
    m.ce23     = ce23_s / std::max<size_t>(1, n23);
    m.t1_23    = 100.0 * (double)t1_23_ok / std::max<size_t>(1, n23);
    m.win      = 100.0 * (double)w_all_ok / std::max<size_t>(1, n_all_nz);
    m.t1       = 100.0 * (double)t1_all_ok / std::max<size_t>(1, N);
}

// Compute exact Soft-Q regret/opt/KL1.3 metrics on any 84B SOFTQ_STRUCT validation set
namespace detail {

inline void score_softq_val_set(
    const ValBoardSet& va_sq,
    const float*       pol,
    double&            out_t1r,
    double&            out_opt,
    double&            out_exp,
    double&            out_kl13
) {
    const size_t N = va_sq.size();
    double t1r_s = 0.0, opt_s = 0.0, exp_s = 0.0, kl13_s = 0.0;

    for (size_t i = 0; i < N; ++i) {
        uint64_t leg = othello_v9::swar_v25_detail::legal_moves(va_sq.P[i], va_sq.O[i]);
        const float* pl = pol + i * 64ULL;
        const float* qv = va_sq.q_all.data() + i * 64ULL;

        bool q_valid[64];
        double q_max = -1e9;
        for (int sq = 0; sq < 64; ++sq) {
            bool is_leg = ((leg >> sq) & 1ULL) != 0;
            q_valid[sq] = is_leg && (qv[sq] > -100.0f);
            if (q_valid[sq] && (double)qv[sq] > q_max) q_max = (double)qv[sq];
        }

        // Masked logits at T=1.0 and T=1.3
        double max_l1 = -1e30, max_l13 = -1e30;
        int top1_sq = 0;
        double l1[64], l13[64];
        for (int sq = 0; sq < 64; ++sq) {
            bool is_leg = ((leg >> sq) & 1ULL) != 0;
            l1[sq]  = is_leg ? (double)pl[sq] : -1e9;
            l13[sq] = is_leg ? ((double)pl[sq] / 1.3) : -1e9;
            if (l1[sq] > max_l1) { max_l1 = l1[sq]; top1_sq = sq; }
            if (l13[sq] > max_l13) max_l13 = l13[sq];
        }
        double z1 = 0.0, z13 = 0.0;
        for (int sq = 0; sq < 64; ++sq) {
            z1  += std::exp(l1[sq]  - max_l1);
            z13 += std::exp(l13[sq] - max_l13);
        }
        double log_z13 = max_l13 + std::log(z13);

        // Reference softmax p_ref = softmax(adv / 2.0) over q_valid
        double max_a = -1e30, a_sc[64];
        for (int sq = 0; sq < 64; ++sq) {
            a_sc[sq] = q_valid[sq] ? ((double)qv[sq] - q_max) * 0.5 : -1e9;
            if (a_sc[sq] > max_a) max_a = a_sc[sq];
        }
        double za = 0.0;
        for (int sq = 0; sq < 64; ++sq) za += std::exp(a_sc[sq] - max_a);

        double top1_reg = q_valid[top1_sq] ? (q_max - (double)qv[top1_sq]) : 0.0;
        t1r_s += top1_reg;
        if (top1_reg <= 1e-4) opt_s += 100.0;

        double board_exp = 0.0, board_kl = 0.0;
        for (int sq = 0; sq < 64; ++sq) {
            double reg = q_valid[sq] ? (q_max - (double)qv[sq]) : 0.0;
            double ps  = std::exp(l1[sq] - max_l1) / z1;
            board_exp += ps * reg;
            if (q_valid[sq]) {
                double pref = std::exp(a_sc[sq] - max_a) / za;
                double log_ps13 = l13[sq] - log_z13;
                board_kl += pref * (std::log(std::max(pref, 1e-8)) - log_ps13);
            }
        }
        exp_s  += board_exp;
        kl13_s += board_kl;
    }

    out_t1r  = t1r_s  / std::max<size_t>(1, N);
    out_opt  = opt_s  / std::max<size_t>(1, N);
    out_exp  = exp_s  / std::max<size_t>(1, N);
    out_kl13 = kl13_s / std::max<size_t>(1, N);
}

} // namespace detail

// Compute exact `val500_softq` metrics + composite `comp` from pre-evaluated policy logits
inline void score_val500_preds(
    const ValBoardSet& va500,
    const float*       pol,
    O29NEvalMetrics&   m
) {
    detail::score_softq_val_set(va500, pol, m.t1r, m.opt, m.exp_reg, m.kl13);
    m.comp = 0.40 * m.mid_r + 0.30 * m.la_r + 0.25 * m.cl27_mae + 0.18 * m.exp_reg + 1.20 * m.bce23;
}

// Compute exact TRUE 8.0.0 L20 Soft-Q ruler (`val500_800_l20_softq.bin`) metrics
inline void score_val_sq800_preds(
    const ValBoardSet& va_sq800,
    const float*       pol,
    O29NEvalMetrics&   m
) {
    detail::score_softq_val_set(va_sq800, pol, m.sq800_t1r, m.sq800_opt, m.sq800_exp, m.sq800_kl13);
    m.has_sq800 = true;
}

// Compute exact `val_d20_800` metrics from pre-evaluated predictions
inline void score_val800_preds(
    const ValBoardSet& va800,
    const float*       pv,
    const float*       wl,
    const float*       pol,
    O29NEvalMetrics&   m
) {
    if (va800.empty()) { m.has_v800 = false; return; }
    const size_t N = va800.size();
    double sq_s = 0.0, mae_s = 0.0;
    size_t n_nz = 0, w_ok = 0, t1_ok = 0;
    for (size_t i = 0; i < N; ++i) {
        double d = (double)pv[i] - (double)va800.value[i];
        sq_s  += d * d;
        mae_s += std::fabs(d);
        if (va800.value[i] != 0.0f) {
            n_nz++;
            if ((wl[i] > 0.0f) == (va800.value[i] > 0.0f)) w_ok++;
        }
        uint64_t leg = othello_v9::swar_v25_detail::legal_moves(va800.P[i], va800.O[i]);
        double dummy_ce = 0.0;
        int pm = detail::masked_argmax_and_ce(pol + i * 64ULL, leg, va800.move[i], dummy_ce);
        if (pm == va800.move[i]) t1_ok++;
    }
    m.has_v800 = true;
    m.rmse800  = std::sqrt(sq_s / (double)N);
    m.mae800   = mae_s / (double)N;
    m.win800   = 100.0 * (double)w_ok / std::max<size_t>(1, n_nz);
    m.t1_800   = 100.0 * (double)t1_ok / (double)N;
}

inline void cpu_eval_active_blob(const uint8_t* blob, uint64_t P, uint64_t O, float& v, float& w, float* p) {
#ifdef O29P_MODE
    othello_v9::cpu_eval_dual_v29p(blob, P, O, v, w, p);
#else
    othello_v9::cpu_eval_dual_v29n(blob, P, O, v, w, p);
#endif
}

// Evaluate an exported `O29N`/`O29P` blob strictly on 1T CPU using `cpu_eval_dual_v29{n,p}`
inline O29NEvalMetrics eval_exported_o29n_cpu(
    const uint8_t*     blob,
    const ValBoardSet& va18,
    const ValBoardSet& va500,
    const ValBoardSet* va800 = nullptr
) {
    O29NEvalMetrics m{};
    auto run_set = [&](const ValBoardSet& ds, std::vector<float>& pv, std::vector<float>& wl, std::vector<float>& pol) {
        size_t N = ds.size();
        pv.resize(N); wl.resize(N); pol.resize(N * 64ULL);
        for (size_t i = 0; i < N; ++i) {
            cpu_eval_active_blob(blob, ds.P[i], ds.O[i], pv[i], wl[i], pol.data() + i * 64ULL);
        }
    };

    std::vector<float> pv, wl, pol;
    run_set(va18, pv, wl, pol);
    score_val_d18_preds(va18, pv.data(), wl.data(), pol.data(), m);

    run_set(va500, pv, wl, pol);
    score_val500_preds(va500, pol.data(), m);

    if (va800 && !va800->empty()) {
        run_set(*va800, pv, wl, pol);
        score_val800_preds(*va800, pv.data(), wl.data(), pol.data(), m);
    }

    static constexpr uint64_t INIT_BLACK_BB = (1ULL << 28) | (1ULL << 35);
    static constexpr uint64_t INIT_WHITE_BB = (1ULL << 27) | (1ULL << 36);
    float vb = 0.0f, wb = 0.0f, vw = 0.0f, ww = 0.0f;
    cpu_eval_active_blob(blob, INIT_BLACK_BB, INIT_WHITE_BB, vb, wb, nullptr);
    cpu_eval_active_blob(blob, INIT_WHITE_BB, INIT_BLACK_BB, vw, ww, nullptr);
    m.init_cv_b = (double)vb;
    m.init_cv_w = (double)vw;
    return m;
}

// D4 bitboard & square transforms matching `apply_d4_bb_np` 1:1!
inline int apply_d4_sq(int sq, int sym) {
    int r = sq >> 3, c = sq & 7;
    if (sym & 4) std::swap(r, c);
    if (sym & 2) r = 7 - r;
    if (sym & 1) c = 7 - c;
    return r * 8 + c;
}

inline uint64_t apply_d4_bb(uint64_t bb, int sym) {
    uint64_t out = 0ULL;
    while (bb) {
        int sq = __builtin_ctzll(bb);
        bb &= bb - 1ULL;
        out |= (1ULL << apply_d4_sq(sq, sym));
    }
    return out;
}

// Verify 8-way D4 equivariance on exported `O29N` blob
inline bool check_d4_equivariance_o29n_blob(
    const uint8_t*     blob,
    const ValBoardSet& va18,
    int                n_boards,
    float&             out_dv,
    float&             out_dw,
    float&             out_dp
) {
    out_dv = 0.0f; out_dw = 0.0f; out_dp = 0.0f;
    int nb = std::min<int>(n_boards, (int)va18.size());
    for (int i = 0; i < nb; ++i) {
        float v0 = 0.0f, w0 = 0.0f, p0[64];
        cpu_eval_active_blob(blob, va18.P[(size_t)i], va18.O[(size_t)i], v0, w0, p0);
        for (int sym = 1; sym < 8; ++sym) {
            uint64_t Ps = apply_d4_bb(va18.P[(size_t)i], sym);
            uint64_t Os = apply_d4_bb(va18.O[(size_t)i], sym);
            float vs = 0.0f, ws = 0.0f, ps[64];
            cpu_eval_active_blob(blob, Ps, Os, vs, ws, ps);
            out_dv = std::max(out_dv, std::fabs(v0 - vs));
            out_dw = std::max(out_dw, std::fabs(w0 - ws));
            for (int sq = 0; sq < 64; ++sq) {
                int dst = apply_d4_sq(sq, sym);
                out_dp = std::max(out_dp, std::fabs(p0[sq] - ps[dst]));
            }
        }
    }
    return (out_dv < 1e-3f) && (out_dw < 1e-3f) && (out_dp < 1e-3f);
}

// ============================================================================
// 5. Exact 2-Bucket 5-Fam `OLS5` Ridge Solver (`emp=10..max_emp`, 24 floats!)
//    Matches `fit_ols_v28_full(..., max_emp=26)` 1:1 on quantized blob patterns!
// ============================================================================
struct OLS5Result {
    std::array<double, 24> w{};
    double r_all = 0.0;
    double r_18  = 0.0;
    double r_22  = 0.0;
    size_t n_tr  = 0;

    void print(const char* tag_lo = "OLS5_LO", const char* tag_hi = "OLS5_HI") const {
        std::printf("  2-Bucket 5-Fam OLS (n=%zu): ALL=%.4f (18..21:%.3f, 22..26:%.3f)\n",
                    n_tr, r_all, r_18, r_22);
        std::printf("[%s] ", tag_lo);
        for (int i = 0; i < 12; ++i) std::printf("%s%.5f", i ? "," : "", w[(size_t)i]);
        std::printf("\n[%s] ", tag_hi);
        for (int i = 0; i < 12; ++i) std::printf("%s%.5f", i ? "," : "", w[(size_t)(12 + i)]);
        std::printf("\n");
    }
};

namespace detail {

// Compute exact 12-dim [ps[5], eg7[7]] from exported `O29N` blob's quantized INT8 pattern tables
inline void compute_eg12_from_blob(const uint8_t* blob, uint64_t P, uint64_t O, double eg12[12]) {
#ifdef O29P_MODE
    using L = othello_v9::Aoi64V29PLayout;
#else
    using L = othello_v9::Aoi64V29NLayout;
#endif
    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(blob + L::OFF_SCALES);
    const int8_t*   wb     = reinterpret_cast<const int8_t*>(blob);

    int empties = 64 - othello_v9::swar_v25_detail::popcnt64(P | O);
    static constexpr int FAM_OFF[5] = {L::OFF_PAT_C24, L::OFF_PAT_EDGE, L::OFF_PAT_ROW2, L::OFF_PAT_D8, L::OFF_PAT_D7};
    static constexpr int FAM_SC[5]  = {L::SC_PAT_C24,  L::SC_PAT_EDGE,  L::SC_PAT_ROW2,  L::SC_PAT_D8,  L::SC_PAT_D7};
    float fsc[5];
    for (int f = 0; f < 5; ++f) fsc[f] = othello_v9::v28_fp16_to_f32_host(sc_u16[FAM_SC[f]]);
#ifdef O29P_MODE
    const float phase  = (float)empties * (1.0f / 60.0f);
    const float phase2 = phase * phase;
    const float dt_ph  = std::max(0.0f, std::min(1.0f, ((float)empties - 14.0f) * (1.0f / 34.0f))) - 0.5f;
    const float sc_c24d = othello_v9::v28_fp16_to_f32_host(sc_u16[L::SC_PAT_C24_DELTA]);
    const float sc_d7d  = othello_v9::v28_fp16_to_f32_host(sc_u16[L::SC_PAT_D7_DELTA]);
    const float sc_pf   = othello_v9::v28_fp16_to_f32_host(sc_u16[L::SC_PAT_FILM]);
    float pat_film_mul[5];
    for (int f = 0; f < 5; ++f) {
        pat_film_mul[f] = 1.0f + phase * ((float)wb[L::OFF_PAT_FILM + f] * sc_pf)
                               + phase2 * ((float)wb[L::OFF_PAT_FILM + 5 + f] * sc_pf);
    }
#endif

    double ps[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    for (int inst = 0; inst < 22; ++inst) {
        int len = (inst >= 18) ? 7 : 8;
        uint32_t pk = 0u;
        for (int i = 0; i < len; ++i) {
            int sq = (int)othello_v9::P5_SQS[inst][i];
            uint32_t tr = ((P >> sq) & 1ULL) ? 1u : (((O >> sq) & 1ULL) ? 2u : 0u);
            pk |= (tr << (i * 2));
        }
        int fam = (inst < 8) ? 0 : ((inst < 12) ? 1 : ((inst < 16) ? 2 : ((inst < 18) ? 3 : 4)));
        othello_v9::CanonPat cp = (fam == 0) ? othello_v9::canon_nosym_swap_8_packed(pk)
                                : ((fam < 4) ? othello_v9::canon_pal_swap_8_packed(pk)
                                             : othello_v9::canon_pal_swap_7_packed(pk));
        if (cp.sign != 0) {
            float v = (float)wb[FAM_OFF[fam] + cp.idx] * fsc[fam] * (float)cp.sign;
#ifdef O29P_MODE
            if (fam == 0)      v += dt_ph * othello_v9::v29_unpack_nf4_elem(blob + L::OFF_PAT_C24_DELTA, cp.idx) * sc_c24d * (float)cp.sign;
            else if (fam == 4) v += dt_ph * othello_v9::v29_unpack_nf4_elem(blob + L::OFF_PAT_D7_DELTA,  cp.idx) * sc_d7d  * (float)cp.sign;
            v *= pat_film_mul[fam];
#endif
            ps[fam] += (double)v;
        }
    }

    uint64_t empty    = ~(P | O);
    uint64_t legal_p  = othello_v9::swar_v25_detail::legal_moves(P, O);
    uint64_t legal_o  = othello_v9::swar_v25_detail::legal_moves(O, P);
    uint64_t front_p  = othello_v4::frontier_discs(P, empty);
    uint64_t front_o  = othello_v4::frontier_discs(O, empty);
    uint64_t stable_p = othello_v4::edge_stable_discs(P);
    uint64_t stable_o = othello_v4::edge_stable_discs(O);
    constexpr uint64_t CORNER_MASK = 0x8100000000000081ULL;

    for (int f = 0; f < 5; ++f) eg12[f] = ps[f];
    eg12[ 5] = (double)(othello_v9::swar_v25_detail::popcnt64(P) - othello_v9::swar_v25_detail::popcnt64(O));
    eg12[ 6] = (double)(othello_v9::swar_v25_detail::popcnt64(legal_p) - othello_v9::swar_v25_detail::popcnt64(legal_o));
    eg12[ 7] = (double)(othello_v9::swar_v25_detail::popcnt64(stable_p) - othello_v9::swar_v25_detail::popcnt64(stable_o));
    eg12[ 8] = (double)(othello_v9::swar_v25_detail::popcnt64(front_p) - othello_v9::swar_v25_detail::popcnt64(front_o));
    eg12[ 9] = (double)(othello_v9::swar_v25_detail::popcnt64(P & CORNER_MASK) - othello_v9::swar_v25_detail::popcnt64(O & CORNER_MASK));
    eg12[10] = (empties & 1) ? 1.0 : -1.0;
    eg12[11] = 1.0;
}

inline bool solve_linear_24(double A[24][24], double b[24], double x[24]) {
    double M[24][25];
    for (int i = 0; i < 24; ++i) {
        for (int j = 0; j < 24; ++j) M[i][j] = A[i][j];
        M[i][24] = b[i];
    }
    for (int col = 0; col < 24; ++col) {
        int piv = col;
        double best = std::fabs(M[col][col]);
        for (int r = col + 1; r < 24; ++r) {
            double v = std::fabs(M[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-14) return false;
        if (piv != col) {
            for (int j = col; j < 25; ++j) std::swap(M[col][j], M[piv][j]);
        }
        double inv_d = 1.0 / M[col][col];
        for (int j = col; j < 25; ++j) M[col][j] *= inv_d;
        for (int r = 0; r < 24; ++r) {
            if (r == col) continue;
            double f = M[r][col];
            if (f == 0.0) continue;
            for (int j = col; j < 25; ++j) M[r][j] -= f * M[col][j];
        }
    }
    for (int i = 0; i < 24; ++i) x[i] = M[i][24];
    return true;
}

} // namespace detail

inline OLS5Result fit_ols5_o29n(
    const uint8_t*       blob,
    const V6TrainCorpus& tr,
    const ValBoardSet&   va18,
    int                  max_emp = 26,
    double               ridge   = 1e-3
) {
    OLS5Result res{};
    double ATA[24][24] = {{0.0}};
    double ATy[24]     = {0.0};
    double span = (double)(max_emp - 10);

    for (size_t i = 0; i < tr.size(); ++i) {
        const auto& r = tr.rec(i);
        if (r.empties < 10 || (int)r.empties > max_emp) continue;
        if ((r.flags & BF_EG_OK) == 0) continue;

        double eg12[12];
        detail::compute_eg12_from_blob(blob, r.P, r.O, eg12);
        double t = std::max(0.0, std::min(1.0, ((double)r.empties - 10.0) / span));
        double w0 = 1.0 - t, w1 = t;
        double phi[24];
        for (int k = 0; k < 12; ++k) {
            phi[k]      = w0 * eg12[k];
            phi[12 + k] = w1 * eg12[k];
        }
        double y = (double)r.value;
        for (int a = 0; a < 24; ++a) {
            ATy[a] += phi[a] * y;
            for (int b = a; b < 24; ++b) {
                ATA[a][b] += phi[a] * phi[b];
            }
        }
        res.n_tr++;
    }
    for (int a = 0; a < 24; ++a) {
        ATA[a][a] += ridge;
        for (int b = 0; b < a; ++b) ATA[a][b] = ATA[b][a];
    }

    double w_sol[24] = {0.0};
    if (detail::solve_linear_24(ATA, ATy, w_sol)) {
        for (int i = 0; i < 24; ++i) res.w[(size_t)i] = w_sol[i];
    }

    double sq_all = 0.0, sq_18 = 0.0, sq_22 = 0.0;
    size_t n_all = 0, n_18 = 0, n_22 = 0;
    for (size_t i = 0; i < va18.size(); ++i) {
        int em = (int)va18.empties[i];
        if (em < 10 || em > max_emp) continue;
        double eg12[12];
        detail::compute_eg12_from_blob(blob, va18.P[i], va18.O[i], eg12);
        double t = std::max(0.0, std::min(1.0, ((double)em - 10.0) / span));
        double pred = 0.0;
        for (int k = 0; k < 12; ++k) {
            pred += ((1.0 - t) * res.w[(size_t)k] + t * res.w[(size_t)(12 + k)]) * eg12[k];
        }
        double err = pred - (double)va18.value[i];
        sq_all += err * err;
        n_all++;
        if (em >= 18 && em <= 21) { sq_18 += err * err; n_18++; }
        if (em >= 22 && em <= 26) { sq_22 += err * err; n_22++; }
    }
    res.r_all = std::sqrt(sq_all / std::max<size_t>(1, n_all));
    res.r_18  = std::sqrt(sq_18  / std::max<size_t>(1, n_18));
    res.r_22  = std::sqrt(sq_22  / std::max<size_t>(1, n_22));
    return res;
}

} // namespace o29n_train
