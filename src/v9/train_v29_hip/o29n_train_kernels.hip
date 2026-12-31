#pragma once
// ============================================================================
// Aoi-64 O29N Standalone Native C++ / RDNA4 (gfx1201) HIP Trainer
// Forward + Backward + Quantization + Loss Kernels (100% Native HIP/LDS/WMMA!)
//
// ZERO Python / ZERO PyTorch / ZERO CUDA / ZERO rocBLAS!
// Exact 1:1 match with `Aoi64V30Mixed(48, 96, [4,4,4,4,4,8], n_se=6,
//   nf4=True, lsq_nf4=True, aux_qw=True, aux_b3=False)` & `o29n_train_common.hpp`.
//
// Features:
//  - On-GPU 8-way D4 augmentation + SWAR-16 + glob24 + eg7 + 22-inst 5-Fam LUTs
//  - Native RDNA4 gfx1201 BF16 16x16x16 WMMA (`wmma_f32_16x16x16_bf16_w32_gfx12`)
//    with ZERO [B,64,96] HBM traffic (fused recomputing PW1+HSwish+PW2 fwd/bwd!)
//  - Exact per-row INT8 STE & learnable LSQ-NF4 STE (forward + backward)
//  - Symmetric 4-axis spatial mixing (DW3x3 + Row/Col + Global + Main/Anti-Diag)
//    in 21 KB LDS (O(1) per-square sums, 0 VGPR spills, 100% FP32 exact)
//  - Template-parameterized on ActT in {__bf16, float} for both blazing RDNA4
//    training AND exact FP32 algebraic grad-parity verification!
// ============================================================================

#include "o29n_train_common.hpp"
#include "../eval_lds_v28.hip"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <type_traits>

namespace o29n_train {

using bf16_t = __bf16;
using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8  = float  __attribute__((ext_vector_type(8)));

#ifndef O29N_HIP_CHK
#define O29N_HIP_CHK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        std::fprintf(stderr, "[O29N HIP ERR] %d (%s) at %s:%d\n", \
                     (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)
#endif

// ============================================================================
// Device Constants & Math Helpers
// ============================================================================
__constant__ uint8_t c_o29n_orbit64[64] = {
    0,1,2,3,3,2,1,0,
    1,4,5,6,6,5,4,1,
    2,5,7,8,8,7,5,2,
    3,6,8,9,9,8,6,3,
    3,6,8,9,9,8,6,3,
    2,5,7,8,8,7,5,2,
    1,4,5,6,6,5,4,1,
    0,1,2,3,3,2,1,0
};

__constant__ uint8_t c_o29n_edge64[64] = {
    1,1,1,1,1,1,1,1,
    1,0,0,0,0,0,0,1,
    1,0,0,0,0,0,0,1,
    1,0,0,0,0,0,0,1,
    1,0,0,0,0,0,0,1,
    1,0,0,0,0,0,0,1,
    1,0,0,0,0,0,0,1,
    1,1,1,1,1,1,1,1
};

__constant__ float c_o29n_nf4_lut[16] = {
    -1.0f,
    -0.6962890625f,
    -0.52490234375f,
    -0.39501953125f,
    -0.284423828125f,
    -0.184814453125f,
    -0.091064453125f,
     0.0f,
     0.07958984375f,
     0.160888671875f,
     0.24609375f,
     0.337890625f,
     0.440673828125f,
     0.5625f,
     0.72314453125f,
     1.0f
};

__constant__ float c_o29n_nf4_mids[15] = {
    0.5f * (-1.0f           + -0.6962890625f),
    0.5f * (-0.6962890625f  + -0.52490234375f),
    0.5f * (-0.52490234375f + -0.39501953125f),
    0.5f * (-0.39501953125f + -0.284423828125f),
    0.5f * (-0.284423828125f + -0.184814453125f),
    0.5f * (-0.184814453125f + -0.091064453125f),
    0.5f * (-0.091064453125f +  0.0f),
    0.5f * ( 0.0f           +  0.07958984375f),
    0.5f * ( 0.07958984375f +  0.160888671875f),
    0.5f * ( 0.160888671875f + 0.24609375f),
    0.5f * ( 0.24609375f    +  0.337890625f),
    0.5f * ( 0.337890625f   +  0.440673828125f),
    0.5f * ( 0.440673828125f + 0.5625f),
    0.5f * ( 0.5625f        +  0.72314453125f),
    0.5f * ( 0.72314453125f +  1.0f)
};

// Device copy of tensor quantization metadata (populated once on init)
struct DevTensorMeta {
    int offset;
    int numel;
    int n_rows;
    int row_len;
    int quant;      // QuantKind
    int paired_sc_off; // float offset of paired LSQ-NF4 scale, or -1
};
__constant__ DevTensorMeta c_o29n_tmeta[N_TENSORS];

// LSQ-NF4 matrix descriptors (10 for O29N, 12 for O29P: +pat_c24_delta, +pat_d7_delta)
struct DevLsqNf4Meta {
    int w_off;
    int sc_off;
    int R;
    int K;
};
__constant__ DevLsqNf4Meta c_o29n_lsq_meta[N_LSQ_MATS];

template <typename T>
__device__ __forceinline__ T to_act(float x) {
    if constexpr (std::is_same_v<T, bf16_t>) return (bf16_t)x;
    else return x;
}

template <typename T>
__device__ __forceinline__ float from_act(T x) {
    if constexpr (std::is_same_v<T, bf16_t>) return (float)x;
    else return x;
}

__device__ __forceinline__ float o29n_hswish(float z) {
    if (z <= -3.0f) return 0.0f;
    if (z >=  3.0f) return z;
    return z * (z + 3.0f) * (1.0f / 6.0f);
}

__device__ __forceinline__ float o29n_dhswish(float z) {
    if (z <= -3.0f) return 0.0f;
    if (z >=  3.0f) return 1.0f;
    return fmaf(z, 1.0f / 3.0f, 0.5f);
}

__device__ __forceinline__ float o29n_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

__device__ __forceinline__ void o29n_smooth_l1(float pred, float tgt, float beta, float& loss, float& grad) {
    float d  = pred - tgt;
    float ad = fabsf(d);
    if (ad < beta) {
        loss = 0.5f * d * d / beta;
        grad = d / beta;
    } else {
        loss = ad - 0.5f * beta;
        grad = (d > 0.0f) ? 1.0f : -1.0f;
    }
}

__device__ __forceinline__ void o29n_bce_logits(float x, float y, float& loss, float& grad) {
    float m  = fmaxf(x, 0.0f);
    float ex = expf(-fabsf(x));
    loss = m - x * y + log1pf(ex);
    float sig = (x >= 0.0f) ? (1.0f / (1.0f + ex)) : (ex / (1.0f + ex));
    grad = sig - y;
}

__device__ __forceinline__ uint64_t o29n_d4_bb(uint64_t x, int sym) {
    if (sym & 4) {
        uint64_t t;
        t = (x ^ (x >> 7))  & 0x00AA00AA00AA00AAULL; x ^= t ^ (t << 7);
        t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL; x ^= t ^ (t << 14);
        t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL; x ^= t ^ (t << 28);
    }
    if (sym & 2) x = __builtin_bswap64(x);
    if (sym & 1) {
        x = ((x & 0x5555555555555555ULL) << 1) | ((x >> 1) & 0x5555555555555555ULL);
        x = ((x & 0x3333333333333333ULL) << 2) | ((x >> 2) & 0x3333333333333333ULL);
        x = ((x & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL);
    }
    return x;
}

__device__ __forceinline__ int o29n_d4_fwd_sq(int sym, int sq) {
    int r = sq >> 3, c = sq & 7;
    if (sym & 4) { int t = r; r = c; c = t; }
    if (sym & 2) r = 7 - r;
    if (sym & 1) c = 7 - c;
    return (r << 3) | c;
}

__device__ __forceinline__ int o29n_d4_inv_sq(int sym, int sq) {
    int r = sq >> 3, c = sq & 7;
    if (sym & 1) c = 7 - c;
    if (sym & 2) r = 7 - r;
    if (sym & 4) { int t = r; r = c; c = t; }
    return (r << 3) | c;
}

__device__ __forceinline__ void o29n_phase_buckets_6(float e, float pb6[6]) {
    pb6[0] = (e >= 52.0f) ? 1.0f : ((e >= 42.0f) ? (e - 42.0f) * 0.1f : 0.0f);
    pb6[1] = (e >= 42.0f && e < 52.0f) ? (52.0f - e) * 0.1f
           : ((e >= 34.0f && e < 42.0f) ? (e - 34.0f) * 0.125f : 0.0f);
    pb6[2] = (e >= 34.0f && e < 42.0f) ? (42.0f - e) * 0.125f
           : ((e >= 27.0f && e < 34.0f) ? (e - 27.0f) * (1.0f / 7.0f) : 0.0f);
    pb6[3] = (e >= 27.0f && e < 34.0f) ? (34.0f - e) * (1.0f / 7.0f)
           : ((e >= 20.0f && e < 27.0f) ? (e - 20.0f) * (1.0f / 7.0f) : 0.0f);
    pb6[4] = (e >= 20.0f && e < 27.0f) ? (27.0f - e) * (1.0f / 7.0f)
           : ((e >= 13.0f && e < 20.0f) ? (e - 13.0f) * (1.0f / 7.0f) : 0.0f);
    pb6[5] = (e < 13.0f) ? 1.0f
           : ((e >= 13.0f && e < 20.0f) ? (20.0f - e) * (1.0f / 7.0f) : 0.0f);
}

__device__ __forceinline__ int o29n_nf4_nearest(float wn) {
    int idx = 0;
    #pragma unroll
    for (int j = 0; j < 15; ++j) idx += (wn > c_o29n_nf4_mids[j]) ? 1 : 0;
    return idx;
}

__device__ __forceinline__ float o29n_wave32_sum(float v) {
    return othello_v5::wave32_sum_dpp(v);
}

__device__ __forceinline__ float o29n_wave32_max(float v) {
    v = othello_v5::stripe16_max(v);
    return fmaxf(v, othello_v5::swap16_f32(v));
}

// ============================================================================
// Per-Board Precomputed Context (produced by k_o29n_prep_batch)
// ============================================================================
struct alignas(16) BoardCacheO29N {
    uint64_t legal_p;
    int32_t  move_aug;
    uint32_t flags;
    float    empties;
    float    ph;
    float    ph2;
    float    pat_tot;
    float    glob24[24];
    float    eg7[7];
    float    pb6[6];
    float    ps[5];
    float    q24_sum[4];
    float    q24_max[4];
    float    c24_mm[4];    // [c24s_max, c24s_min, c24m_max, c24m_min]
    float    g_ctx[6];     // tanh(glob_w @ aux32)
    float    pv[22];       // pattern instance values (signed, post-delta & post-pat_film)
#ifdef O29P_MODE
    float    pv_raw[22];   // pattern instance values pre-pat_film (for exact pat_film backward!)
    float    pat_sc[5];    // 1 + ph*pat_film[0,f] + ph2*pat_film[1,f]
    float    dt_ph;        // clamp((emp - 14)/34, 0, 1) - 0.5
#endif
    int16_t  pat_idx[22];
    int8_t   pat_sgn[22];
    int8_t   _pad[2];
    float    t_pol_aug[64];
    float    q_soft_aug[64];
};

// Per-Board Head Saved Activations (for exact backward without recompute)
struct alignas(16) HeadCacheO29N {
    float xm[C];
    float xem[C];
    float xmx[C];
    float s_pol[2];
    float pw2_eff[POL_H];
    float pb2_eff;
    float vpre_raw[VAL_H]; // linear(vin, val_w1, val_b1)
    float vpre_film[VAL_H];
    float vh[VAL_H];
    float val_tanh_in;     // f0/64 + vv_delta
    float val_tanh_out;    // tanh(val_tanh_in)
};

// ============================================================================
// Kernel 1: Pre-Step Parameter Quantization (Q8_ROW, Q8_1D, LSQ_NF4, FP32)
// Grid = N_TENSORS (117), Block = 256
// ============================================================================
__global__ void k_o29n_quantize_params(
    const float* __restrict__ W,
    float* __restrict__ W_qat,
    bf16_t* __restrict__ W_bf16,
    int do_qat,
    float* __restrict__ d_loss_denoms, // [4]
    float* __restrict__ d_loss_acc     // [8]
) {
    const int tid = blockIdx.x;
    const int tx  = threadIdx.x;
    if (tid == 0) {
        if (tx < 4 && d_loss_denoms) d_loss_denoms[tx] = 0.0f;
        if (tx < 8 && d_loss_acc)    d_loss_acc[tx]    = 0.0f;
    }
    if (tid >= N_TENSORS) return;

    const DevTensorMeta tm = c_o29n_tmeta[tid];
    const float* src = W + tm.offset;
    float* dst_f     = W_qat + tm.offset;
    bf16_t* dst_b    = W_bf16 + tm.offset;

    if (!do_qat || tm.quant == (int)QuantKind::FP32_ONLY) {
        for (int i = tx; i < tm.numel; i += blockDim.x) {
            float v = src[i];
            dst_f[i] = v;
            dst_b[i] = (bf16_t)v;
        }
        return;
    }

    if (tm.quant == (int)QuantKind::Q8_1D || (tm.quant == (int)QuantKind::Q8_ROW && tm.n_rows == 1)) {
        // 1D or single-row (including pat_* [1, L]): whole-WG reduction
        float mx = 0.0f;
        for (int i = tx; i < tm.numel; i += blockDim.x) mx = fmaxf(mx, fabsf(src[i]));
        mx = o29n_wave32_max(mx);
        __shared__ float s_mx[8];
        if ((tx & 31) == 0) s_mx[tx >> 5] = mx;
        __syncthreads();
        if (tx == 0) {
            float m = 0.0f;
            for (unsigned w = 0; w < (blockDim.x >> 5); ++w) m = fmaxf(m, s_mx[w]);
            m = fmaxf(m, 1e-6f);
            float sc = (float)(_Float16)(m * (1.0f / 127.0f));
            s_mx[0] = fmaxf(sc, 1e-7f);
        }
        __syncthreads();
        const float sc = s_mx[0];
        const float inv_sc = 1.0f / sc;
        for (int i = tx; i < tm.numel; i += blockDim.x) {
            float q = fminf(127.0f, fmaxf(-127.0f, nearbyintf(src[i] * inv_sc))) * sc;
            dst_f[i] = q;
            dst_b[i] = (bf16_t)q;
        }
        return;
    }

    if (tm.quant == (int)QuantKind::Q8_ROW) {
        // Multi-row Q8_ROW: 1 thread per row (or 1 wave per row if row_len >= 32)
        const int R = tm.n_rows;
        const int K = tm.row_len;
        const int n_waves = blockDim.x >> 5;
        const int wid = tx >> 5;
        const int lane = tx & 31;
        for (int r = wid; r < R; r += n_waves) {
            float mx = 0.0f;
            for (int k = lane; k < K; k += 32) mx = fmaxf(mx, fabsf(src[r * K + k]));
            mx = o29n_wave32_max(mx);
            mx = fmaxf(mx, 1e-6f);
            float sc = fmaxf((float)(_Float16)(mx * (1.0f / 127.0f)), 1e-7f);
            float inv_sc = 1.0f / sc;
            for (int k = lane; k < K; k += 32) {
                float q = fminf(127.0f, fmaxf(-127.0f, nearbyintf(src[r * K + k] * inv_sc))) * sc;
                dst_f[r * K + k] = q;
                dst_b[r * K + k] = (bf16_t)q;
            }
        }
        return;
    }

    if (tm.quant == (int)QuantKind::Q8_DW_ORBIT) {
        // D4-exact 3-orbit per-column INT8 STE for DW_W [C, 3] (3 FP16 scales)
        const int R = tm.n_rows;
        const int K = tm.row_len; // == 3
        __shared__ float s_csc[3];
        if (tx < K) {
            float mx = 0.0f;
            for (int r = 0; r < R; ++r) mx = fmaxf(mx, fabsf(src[r * K + tx]));
            mx = fmaxf(mx, 1e-6f);
            s_csc[tx] = fmaxf((float)(_Float16)(mx * (1.0f / 127.0f)), 1e-7f);
        }
        __syncthreads();
        for (int i = tx; i < tm.numel; i += blockDim.x) {
            int col = i % K;
            float sc = s_csc[col];
            float q = fminf(127.0f, fmaxf(-127.0f, nearbyintf(src[i] / sc))) * sc;
            dst_f[i] = q;
            dst_b[i] = (bf16_t)q;
        }
        return;
    }

    if (tm.quant == (int)QuantKind::LSQ_NF4) {
        const float* sc_p = W + tm.paired_sc_off;
        const int R = tm.n_rows;
        const int K = tm.row_len;
        for (int i = tx; i < R * K; i += blockDim.x) {
            int r = i / K;
            float s_raw = fmaxf(fabsf(sc_p[r]), 1e-6f);
            float sc = fmaxf((float)(_Float16)s_raw, 1e-6f);
            float wn = src[i] / sc;
            int idx = o29n_nf4_nearest(wn);
            float q = c_o29n_nf4_lut[idx] * sc;
            dst_f[i] = q;
            dst_b[i] = (bf16_t)q;
        }
    }
}

// ============================================================================
// Kernel 2: Post-Backward LSQ-NF4 STE Gradient Transform
// Grid = 10 (5 blocks x {pw1, pw2}), Block = 256
// ============================================================================
__global__ void k_o29n_lsq_nf4_ste_bwd(
    const float* __restrict__ W,
    float* __restrict__ G,
    int do_qat
) {
    const int m_id = blockIdx.x;
    if (m_id >= N_LSQ_MATS) return;
    const DevLsqNf4Meta lm = c_o29n_lsq_meta[m_id];
    const int tx = threadIdx.x;
    if (!do_qat) {
        for (int r = tx; r < lm.R; r += blockDim.x) G[lm.sc_off + r] = 0.0f;
        return;
    }

    const int n_waves = blockDim.x >> 5;
    const int wid = tx >> 5;
    const int lane = tx & 31;
    const float g_scale = rsqrtf((float)lm.K * 15.0f);

    for (int r = wid; r < lm.R; r += n_waves) {
        float sp = W[lm.sc_off + r];
        float abs_sp = fabsf(sp);
        float s_raw = fmaxf(abs_sp, 1e-6f);
        float sc = fmaxf((float)(_Float16)s_raw, 1e-6f);
        float inv_sc = 1.0f / sc;
        float ds_raw_dsp = (abs_sp >= 1e-6f) ? ((sp >= 0.0f) ? 1.0f : -1.0f) : 0.0f;

        float g_sc_sum = 0.0f;
        for (int k = lane; k < lm.K; k += 32) {
            int idx_w = lm.w_off + r * lm.K + k;
            float wf = W[idx_w];
            float go = G[idx_w];
            float wn = wf * inv_sc;
            int qidx = o29n_nf4_nearest(wn);
            float q_lut = c_o29n_nf4_lut[qidx];
            bool in_rng = (fabsf(wn) <= 1.0f);
            G[idx_w] = in_rng ? go : 0.0f;
            float dqf_dsc = in_rng ? (q_lut - wn) : q_lut;
            g_sc_sum = fmaf(go, dqf_dsc, g_sc_sum);
        }
        g_sc_sum = o29n_wave32_sum(g_sc_sum);
        if (lane == 0) {
            G[lm.sc_off + r] = g_sc_sum * g_scale * ds_raw_dsp;
        }
    }
}

// ============================================================================
// Kernel 3: On-GPU D4 + SWAR-16 + glob24 + eg7 + 22-Inst Patterns + g_ctx
// 1 Wave32 per board, WG = 256 (8 boards/WG)
// ============================================================================
template <typename ActT>
__global__ void k_o29n_prep_batch(
    const uint64_t* __restrict__ P_in,
    const uint64_t* __restrict__ O_in,
    const uint8_t*  __restrict__ sym_in,
    const uint8_t*  __restrict__ flags_in,
    const int32_t*  __restrict__ move_in,
    const float*    __restrict__ t_pol_in,
    const float*    __restrict__ q_soft_in,
    const float*    __restrict__ W_qat,
    int B_main, int B_sq, int B_tot,
    ActT*           __restrict__ pl16_out,  // [B_tot, 64, 16]
    BoardCacheO29N* __restrict__ bcache,    // [B_tot]
    float*          __restrict__ loss_denoms // [4]: eg_main, eg_sq, qf_main, sq_sq
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.x * (blockDim.x >> 5) + wid;
    if (b >= B_tot) return;

    const int sym = (int)(sym_in[b] & 7u);
    const uint64_t P = o29n_d4_bb(P_in[b], sym);
    const uint64_t O = o29n_d4_bb(O_in[b], sym);
    const uint32_t flg = (uint32_t)flags_in[b];

    using namespace othello_v9;
    using namespace othello_v9::swar_v25_detail;

    SwarV25BoardCtx sctx = swar_v25_precompute_board(P, O);
    const uint64_t odd_mask = empty_odd_parity_mask(sctx.empty);

    // 1D edge stability for glob24[14..15] & eg7[2] (exact parity with prep_gpu_v4 / eval_lds_v29!)
    const uint64_t stable_p_1d = othello_v4::edge_stable_discs(P);
    const uint64_t stable_o_1d = othello_v4::edge_stable_discs(O);

    const int p_cnt   = swar_v25_detail::popcnt64(P);
    const int o_cnt   = swar_v25_detail::popcnt64(O);
    const int empties = 64 - p_cnt - o_cnt;
    const float ph    = (float)empties * (1.0f / 60.0f);
    const float ph2   = ph * ph;

    // 1. 22-Instance 5-Family Pattern Lookup (1 lane per instance 0..21)
    float pv_l = 0.0f;
    int16_t pidx_l = 0;
    int8_t  psgn_l = 0;
#ifdef O29P_MODE
    const float dt_ph = fminf(1.0f, fmaxf(0.0f, ((float)empties - 14.0f) * (1.0f / 34.0f))) - 0.5f;
    const float* pf_w = W_qat + K_LAYOUT.desc[P_PAT_FILM].offset;
    float pat_sc_arr[5];
    #pragma unroll
    for (int f = 0; f < 5; ++f) pat_sc_arr[f] = 1.0f + ph * pf_w[f] + ph2 * pf_w[5 + f];
#endif
    if (lane < 22) {
        uint32_t pk = 0u;
        int len = (lane >= 18) ? 7 : 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < len) {
                int sq = (int)othello_v9::P5_SQS[lane][i];
                uint32_t tr = ((P >> sq) & 1ULL) ? 1u : (((O >> sq) & 1ULL) ? 2u : 0u);
                pk |= (tr << (i * 2));
            }
        }
        int fam = (lane < 8) ? 0 : ((lane < 12) ? 1 : ((lane < 16) ? 2 : ((lane < 18) ? 3 : 4)));
        othello_v9::CanonPat cp = (fam == 0) ? othello_v9::canon_nosym_swap_8_packed(pk)
                                : ((fam < 4) ? othello_v9::canon_pal_swap_8_packed(pk)
                                             : othello_v9::canon_pal_swap_7_packed(pk));
        pidx_l = (int16_t)cp.idx;
        psgn_l = (int8_t)cp.sign;
        float pv_raw_l = 0.0f;
        if (cp.sign != 0) {
            int base_off = (fam == 0) ? K_LAYOUT.desc[P_PAT_C24].offset
                         : ((fam == 1) ? K_LAYOUT.desc[P_PAT_EDGE].offset
                         : ((fam == 2) ? K_LAYOUT.desc[P_PAT_ROW2].offset
                         : ((fam == 3) ? K_LAYOUT.desc[P_PAT_D8].offset
                                       : K_LAYOUT.desc[P_PAT_D7].offset)));
            float v_base = W_qat[base_off + cp.idx];
#ifdef O29P_MODE
            if (fam == 0)      v_base += dt_ph * W_qat[K_LAYOUT.desc[P_PAT_C24_DELTA].offset + cp.idx];
            else if (fam == 4) v_base += dt_ph * W_qat[K_LAYOUT.desc[P_PAT_D7_DELTA].offset  + cp.idx];
#endif
            pv_raw_l = v_base * (float)cp.sign;
        }
#ifdef O29P_MODE
        pv_l = pv_raw_l * pat_sc_arr[fam];
        bcache[b].pv_raw[lane] = pv_raw_l;
#else
        pv_l = pv_raw_l;
#endif
        bcache[b].pat_idx[lane] = pidx_l;
        bcache[b].pat_sgn[lane] = psgn_l;
        bcache[b].pv[lane]      = pv_l;
    }

    auto rl = [](float x, int s) -> float { return othello_v5::readlane_f32(x, s); };
    float h0 = rl(pv_l, 0), v0 = rl(pv_l, 4);
    float h1 = rl(pv_l, 1), v1 = rl(pv_l, 5);
    float h2 = rl(pv_l, 2), v2 = rl(pv_l, 6);
    float h3 = rl(pv_l, 3), v3 = rl(pv_l, 7);

    float qs0 = h0 + v0, qs1 = h1 + v1, qs2 = h2 + v2, qs3 = h3 + v3;
    float qm0 = fmaxf(h0, v0), qm1 = fmaxf(h1, v1), qm2 = fmaxf(h2, v2), qm3 = fmaxf(h3, v3);

    float ps0 = qs0 + qs1 + qs2 + qs3;
    float ps1 = rl(pv_l, 8)  + rl(pv_l, 9)  + rl(pv_l, 10) + rl(pv_l, 11);
    float ps2 = rl(pv_l, 12) + rl(pv_l, 13) + rl(pv_l, 14) + rl(pv_l, 15);
    float ps3 = rl(pv_l, 16) + rl(pv_l, 17);
    float ps4 = rl(pv_l, 18) + rl(pv_l, 19) + rl(pv_l, 20) + rl(pv_l, 21);
    float pat_tot = ps0 + ps1 + ps2 + ps3 + ps4;

    float c24s_max = fmaxf(fmaxf(qs0, qs1), fmaxf(qs2, qs3));
    float c24s_min = fminf(fminf(qs0, qs1), fminf(qs2, qs3));
    float c24m_max = fmaxf(fmaxf(qm0, qm1), fmaxf(qm2, qm3));
    float c24m_min = fminf(fminf(qm0, qm1), fminf(qm2, qm3));

    // 2. glob24 + aux32 -> g_ctx[6] = tanh(glob_w @ aux32)
    float gl24_l = othello_v5::compute_glob_lane_v5(
        lane, P, O, sctx.legal_p, sctx.legal_o, sctx.front_p, sctx.front_o, stable_p_1d, stable_o_1d);
    if (lane < 24) bcache[b].glob24[lane] = gl24_l;

    float aux_l = gl24_l;
    if (lane == 24)      aux_l = ps0;
    else if (lane == 25) aux_l = ps1;
    else if (lane == 26) aux_l = ps2;
    else if (lane == 27) aux_l = ps3;
    else if (lane == 28) aux_l = ps4;
    else if (lane == 29) aux_l = c24s_max;
    else if (lane == 30) aux_l = c24s_min;
    else if (lane == 31) aux_l = ph2;

    const float* gw = W_qat + K_LAYOUT.desc[P_GLOB_W].offset;
    #pragma unroll
    for (int g = 0; g < G_CTX; ++g) {
        float dot = o29n_wave32_sum(aux_l * gw[g * 32 + lane]);
        if (lane == 0) bcache[b].g_ctx[g] = tanhf(dot);
    }

    if (lane == 0) {
        BoardCacheO29N& bc = bcache[b];
        bc.legal_p  = sctx.legal_p;
        int raw_mv  = move_in[b];
        bc.move_aug = (raw_mv >= 0 && raw_mv < 64) ? o29n_d4_fwd_sq(sym, raw_mv) : 0;
        bc.flags    = flg;
        bc.empties  = (float)empties;
        bc.ph       = ph;
        bc.ph2      = ph2;
        bc.pat_tot  = pat_tot;
#ifdef O29P_MODE
        bc.dt_ph = dt_ph;
        for (int f = 0; f < 5; ++f) bc.pat_sc[f] = pat_sc_arr[f];
#endif
        bc.ps[0] = ps0; bc.ps[1] = ps1; bc.ps[2] = ps2; bc.ps[3] = ps3; bc.ps[4] = ps4;
        bc.q24_sum[0] = qs0; bc.q24_sum[1] = qs1; bc.q24_sum[2] = qs2; bc.q24_sum[3] = qs3;
        bc.q24_max[0] = qm0; bc.q24_max[1] = qm1; bc.q24_max[2] = qm2; bc.q24_max[3] = qm3;
        bc.c24_mm[0] = c24s_max; bc.c24_mm[1] = c24s_min;
        bc.c24_mm[2] = c24m_max; bc.c24_mm[3] = c24m_min;

        // eg7: [dd, md, st_1d, frd, cor, par, 1.0]
        bc.eg7[0] = (float)(p_cnt - o_cnt);
        bc.eg7[1] = (float)(swar_v25_detail::popcnt64(sctx.legal_p) - swar_v25_detail::popcnt64(sctx.legal_o));
        bc.eg7[2] = (float)(swar_v25_detail::popcnt64(stable_p_1d) - swar_v25_detail::popcnt64(stable_o_1d));
        bc.eg7[3] = (float)(swar_v25_detail::popcnt64(sctx.front_p) - swar_v25_detail::popcnt64(sctx.front_o));
        bc.eg7[4] = (float)(swar_v25_detail::popcnt64(P & CORNERS_BB) - swar_v25_detail::popcnt64(O & CORNERS_BB));
        bc.eg7[5] = ((empties & 1) == 1) ? 1.0f : -1.0f;
        bc.eg7[6] = 1.0f;

        o29n_phase_buckets_6((float)empties, bc.pb6);

        if (loss_denoms) {
            if (b < B_main && empties >= 10 && empties <= 26 && (flg & BF_EG_OK)) {
                atomicAdd(&loss_denoms[0], 1.0f);
            } else if (b >= B_main && b < B_main + B_sq && empties >= 10 && empties <= 26) {
                atomicAdd(&loss_denoms[1], 1.0f);
            }
        }
    }

    // 3. Per-square SWAR-16 + D4-augmented t_pol & q_soft (2 passes x 32 squares)
    const float* tp_src = t_pol_in  + (size_t)b * 64;
    const float* qs_src = q_soft_in + (size_t)b * 64;
    ActT* dst_pl        = pl16_out  + (size_t)b * 64 * 16;

    int qv_local = 0;
    const bool main_has_sq = (b < B_main) && ((flg & (BF_IS_D10_SQ | BF_IS_D9_SQ)) != 0u);
    const bool is_sq_row   = (b >= B_main && b < B_main + B_sq);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int sq = p * 32 + lane;
        int src_sq = (sym == 0) ? sq : o29n_d4_inv_sq(sym, sq);
        float tpv = tp_src[src_sq];
        float qsv = qs_src[src_sq];
        bcache[b].t_pol_aug[sq]  = tpv;
        bcache[b].q_soft_aug[sq] = qsv;

        bool is_leg = ((sctx.legal_p >> sq) & 1ULL) != 0ULL;
        if (is_leg && qsv > -100.0f && (main_has_sq || is_sq_row)) qv_local += 1;

        float f16[16];
        swar_v25_square_feats(sctx, sq, f16, true, odd_mask);
        ActT* d = dst_pl + sq * 16;
        #pragma unroll
        for (int c = 0; c < 16; ++c) d[c] = to_act<ActT>(f16[c]);
    }

    float qv_sum = o29n_wave32_sum((float)qv_local);
    if (lane == 0 && loss_denoms && qv_sum > 0.0f) {
        if (main_has_sq)     atomicAdd(&loss_denoms[2], qv_sum);
        else if (is_sq_row)  atomicAdd(&loss_denoms[3], qv_sum);
    }
}

// ============================================================================
// Kernel 4: Fused Stem Forward (16 -> 48 + pat_g + q14/q15 + pos_b + ph_w + hswish)
// WG = 256 (8 waves, 1 wave = 16 rows)
// ============================================================================
template <typename ActT>
__global__ void k_o29n_stem_fwd(
    const ActT*           __restrict__ pl16,
    const float*          __restrict__ W_qat,
    const bf16_t*         __restrict__ W_bf16,
    const BoardCacheO29N* __restrict__ bcache,
    int B,
    ActT*                 __restrict__ stem_pre,
    float*                __restrict__ x0
) {
    __shared__ ActT  s_w[C * C_IN];
    __shared__ float s_spg[C];
    __shared__ float s_spb[ORBITS * C];
    __shared__ float s_sph[2 * C];
    __shared__ float s_sqg[2 * C];

    for (int i = threadIdx.x; i < C * C_IN; i += blockDim.x) {
        if constexpr (std::is_same_v<ActT, bf16_t>) s_w[i] = W_bf16[K_LAYOUT.desc[P_STEM_W].offset + i];
        else                                        s_w[i] = W_qat[K_LAYOUT.desc[P_STEM_W].offset + i];
    }
    for (int i = threadIdx.x; i < C;          i += blockDim.x) s_spg[i] = W_qat[K_LAYOUT.desc[P_STEM_PAT_G].offset + i];
    for (int i = threadIdx.x; i < ORBITS * C; i += blockDim.x) s_spb[i] = W_qat[K_LAYOUT.desc[P_STEM_POS_B].offset + i];
    for (int i = threadIdx.x; i < 2 * C;      i += blockDim.x) s_sph[i] = W_qat[K_LAYOUT.desc[P_STEM_PH_W].offset + i];
    for (int i = threadIdx.x; i < 2 * C;      i += blockDim.x) s_sqg[i] = W_qat[K_LAYOUT.desc[P_STEM_Q_G].offset + i];
    __syncthreads();

    const int wave_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int row0    = wave_id * 16;
    if (row0 >= B * 64) return;

    const int lane  = threadIdx.x & 31;
    const int l16   = lane & 15;
    const int half  = lane >> 4;
    const int khalf = half * 8;

    const int row = row0 + l16;
    const int b   = row >> 6;
    const int sq  = row & 63;
    const int orb = (int)c_o29n_orbit64[sq];
    const int q   = ((sq >> 3) >= 4 ? 2 : 0) + ((sq & 7) >= 4 ? 1 : 0);

    const BoardCacheO29N& bc = bcache[b];
    const float ptot = bc.pat_tot;
    const float ph   = bc.ph;
    const float ph2  = bc.ph2;
    const float q14  = bc.q24_sum[q];
    const float q15  = bc.q24_max[q];

    if constexpr (std::is_same_v<ActT, bf16_t>) {
        bf16x8 xv = *reinterpret_cast<const bf16x8*>(pl16 + (size_t)row * C_IN + khalf);
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            int c0 = ck * 16;
            bf16x8 wv = *reinterpret_cast<const bf16x8*>(s_w + (c0 + l16) * C_IN + khalf);
            f32x8 acc = {0,0,0,0,0,0,0,0};
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wv, xv, acc);
            bf16x8 spv;
            float* x0_row = x0 + (size_t)row * C + c0 + khalf;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int ch = c0 + khalf + i;
                float z = acc[i]
                        + ptot * s_spg[ch]
                        + q14  * s_sqg[ch] + q15 * s_sqg[C + ch]
                        + s_spb[orb * C + ch]
                        + ph   * s_sph[ch] + ph2 * s_sph[C + ch];
                spv[i]    = (bf16_t)z;
                x0_row[i] = o29n_hswish(z);
            }
            *reinterpret_cast<bf16x8*>(stem_pre + (size_t)row * C + c0 + khalf) = spv;
        }
    } else {
        const float* xr = pl16 + (size_t)row * C_IN;
        float* sp_dst   = stem_pre + (size_t)row * C;
        float* x0_dst   = x0       + (size_t)row * C;
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            int c0 = ck * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int ch = c0 + khalf + i;
                const float* wr = s_w + ch * C_IN;
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < C_IN; ++k) s = fmaf(wr[k], xr[k], s);
                float z = s
                        + ptot * s_spg[ch]
                        + q14  * s_sqg[ch] + q15 * s_sqg[C + ch]
                        + s_spb[orb * C + ch]
                        + ph   * s_sph[ch] + ph2 * s_sph[C + ch];
                sp_dst[ch] = z;
                x0_dst[ch] = o29n_hswish(z);
            }
        }
    }
}

// ============================================================================
// Kernel 5: Fused Block Spatial Forward (RMSNorm + DW3x3 + Row/Col/Global/Diag + FiLM + HSwish)
// 1 WG = 192 threads = 1 board (64 squares x 3 ch-chunks of 16), 21.6 KB LDS, 0 spills!
// ============================================================================
template <typename ActT>
__global__ void k_o29n_spatial_fwd(
    const float*          __restrict__ x_in,
    const float*          __restrict__ W_qat,
    const BoardCacheO29N* __restrict__ bcache,
    int tick,
    int B,
    ActT*                 __restrict__ u_out,     // [B, 64, 48] post-hswish
    ActT*                 __restrict__ pre_out,   // [B, 64, 48] pre-hswish (pre*gamma+beta)
    float*                __restrict__ inv_out    // [B, 64] rms inv
) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int tx = threadIdx.x; // 0..191
    const int sq = tx & 63;     // 0..63
    const int ck = tx >> 6;     // 0..2
    const int r  = sq >> 3;
    const int c8 = sq & 7;
    const int c0 = ck * 16;

    __shared__ float s_xn[64 * C];
    __shared__ float s_sqsum[64 * 3];
    __shared__ float s_row[8 * C];
    __shared__ float s_col[8 * C];
    __shared__ float s_md[15 * C];
    __shared__ float s_ad[15 * C];
    __shared__ float s_gm[C];

    const int off_rms   = K_LAYOUT.desc[P_TICK_RMS_G].offset + tick * C;
    const int off_tg    = K_LAYOUT.desc[P_TICK_G].offset     + tick * C;
    const int off_tb    = K_LAYOUT.desc[P_TICK_B].offset     + tick * C;
    const int off_dw_w  = K_LAYOUT.desc[blk_pid(tick, 0)].offset;
    const int off_ax_w  = K_LAYOUT.desc[blk_pid(tick, 1)].offset;
    const int off_dw_b  = K_LAYOUT.desc[blk_pid(tick, 2)].offset;
    const int off_ph_w  = K_LAYOUT.desc[blk_pid(tick, 3)].offset;
    const int off_film  = K_LAYOUT.desc[blk_pid(tick, 4)].offset;

    // 1. Load x[b, sq, c0..c0+15] (FP32 residual stream!) and compute per-square sum of squares
    const float* xr = x_in + ((size_t)b * 64 + sq) * C + c0;
    float xv[16];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = xr[i];
        xv[i] = v;
        ss = fmaf(v, v, ss);
    }
    s_sqsum[sq * 3 + ck] = ss;
    __syncthreads();

    float tot_ss = s_sqsum[sq * 3 + 0] + s_sqsum[sq * 3 + 1] + s_sqsum[sq * 3 + 2];
    float inv = rsqrtf(tot_ss * (1.0f / (float)C) + 1e-5f);
    if (ck == 0) inv_out[(size_t)b * 64 + sq] = inv;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int ch = c0 + i;
        s_xn[sq * C + ch] = xv[i] * inv * W_qat[off_rms + ch];
    }
    __syncthreads();

    // 2. Precompute Row, Col, Global, Main-Diag (r-c+7), Anti-Diag (r+c) sums in LDS (192 threads -> exact parallel!)
    //    48 channels: threads 0..47 do rows/cols/gm, threads 48..191 help with diagonals!
    if (tx < C) {
        int ch = tx;
        float gm = 0.0f;
        for (int rr = 0; rr < 8; ++rr) {
            float rs = 0.0f, cs = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                rs += s_xn[(rr * 8 + kk) * C + ch];
                cs += s_xn[(kk * 8 + rr) * C + ch];
            }
            s_row[rr * C + ch] = rs * 0.125f;
            s_col[rr * C + ch] = cs * 0.125f;
            gm += rs;
        }
        s_gm[ch] = gm * (1.0f / 64.0f);
    } else if (tx < 48 + 15 * 4) {
        // Wait: even simpler! 15 diagonals x 48 ch = 720 work items; spread across all 192 threads!
    }
    for (int idx = tx; idx < 15 * C; idx += 192) {
        int d  = idx / C; // 0..14
        int ch = idx - d * C;
        // Main diag: r - c = d - 7  => r = c + (d - 7)
        int diff = d - 7;
        int c_lo = (diff < 0) ? -diff : 0;
        int c_hi = (diff > 0) ? (7 - diff) : 7;
        float ms = 0.0f;
        for (int cc = c_lo; cc <= c_hi; ++cc) ms += s_xn[((cc + diff) * 8 + cc) * C + ch];
        s_md[d * C + ch] = ms * 0.125f;

        // Anti diag: r + c = d  => r = d - c
        int ac_lo = (d > 7) ? (d - 7) : 0;
        int ac_hi = (d < 7) ? d : 7;
        float as = 0.0f;
        for (int cc = ac_lo; cc <= ac_hi; ++cc) as += s_xn[((d - cc) * 8 + cc) * C + ch];
        s_ad[d * C + ch] = as * 0.125f;
    }
    __syncthreads();

    // 3. Evaluate exact 4-axis spatial stencil + FiLM + HardSwish for (sq, c0..c0+15)
    const float ph  = bcache[b].ph;
    const float ph2 = bcache[b].ph2;
    const int md_id = r - c8 + 7;
    const int ad_id = r + c8;

    ActT* u_dst   = u_out   + ((size_t)b * 64 + sq) * C + c0;
    ActT* pre_dst = pre_out + ((size_t)b * 64 + sq) * C + c0;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int ch = c0 + i;
        float cen = s_xn[sq * C + ch];
        float ort = 0.0f;
        if (r > 0)  ort += s_xn[(sq - 8) * C + ch];
        if (r < 7)  ort += s_xn[(sq + 8) * C + ch];
        if (c8 > 0) ort += s_xn[(sq - 1) * C + ch];
        if (c8 < 7) ort += s_xn[(sq + 1) * C + ch];

        float dg4 = 0.0f;
        if (r > 0 && c8 > 0) dg4 += s_xn[(sq - 9) * C + ch];
        if (r > 0 && c8 < 7) dg4 += s_xn[(sq - 7) * C + ch];
        if (r < 7 && c8 > 0) dg4 += s_xn[(sq + 7) * C + ch];
        if (r < 7 && c8 < 7) dg4 += s_xn[(sq + 9) * C + ch];

        float d_ax = s_md[md_id * C + ch] + s_ad[ad_id * C + ch];
        float rc_s = s_row[r * C + ch] + s_col[c8 * C + ch];
        float gm_v = s_gm[ch];

        float dw0 = W_qat[off_dw_w + ch * 3 + 0];
        float dw1 = W_qat[off_dw_w + ch * 3 + 1];
        float dw2 = W_qat[off_dw_w + ch * 3 + 2];
        float ax0 = W_qat[off_ax_w + 0 * C + ch];
        float ax1 = W_qat[off_ax_w + 1 * C + ch];
        float ax2 = W_qat[off_ax_w + 2 * C + ch];

        float pre = cen * dw0 + ort * dw1 + dg4 * dw2
                  + rc_s * ax0 + gm_v * ax1 + d_ax * ax2
                  + W_qat[off_dw_b + ch];

        float gamma = 1.0f + ph * W_qat[off_film + ch] + ph2 * W_qat[off_film + C + ch] + W_qat[off_tg + ch];
        float beta  = ph * W_qat[off_ph_w + ch] + ph2 * W_qat[off_ph_w + C + ch] + W_qat[off_tb + ch];
        float z     = fmaf(pre, gamma, beta);
        pre_dst[i]  = to_act<ActT>(z);
        u_dst[i]    = to_act<ActT>(o29n_hswish(z));
    }
}

// ============================================================================
// Kernel 6: Fused PW1 (48->96) + HSwish + PW2 (96->48) Forward (ZERO [B,64,96] HBM!)
// Native RDNA4 gfx1201 BF16 16x16x16 WMMA, WG = 256 (8 waves, 64 rows/wave)
// ============================================================================
template <typename ActT>
__global__ void k_o29n_pw1_pw2_fwd(
    const ActT*   __restrict__ u,
    const float*  __restrict__ W_qat,
    const bf16_t* __restrict__ W_bf16,
    int tick,
    int M,        // B * 64
    ActT*         __restrict__ y_pw_out // [M, 48] (pre-SE!)
) {
    __shared__ ActT  s_w1[PW_H * C];
    __shared__ float s_b1[PW_H];
    __shared__ ActT  s_w2[C * PW_H]; // already [48, 96] row-major!
    __shared__ float s_b2[C];

    const int off_w1 = K_LAYOUT.desc[blk_pid(tick, 5)].offset;
    const int off_b1 = K_LAYOUT.desc[blk_pid(tick, 6)].offset;
    const int off_w2 = K_LAYOUT.desc[blk_pid(tick, 7)].offset;
    const int off_b2 = K_LAYOUT.desc[blk_pid(tick, 8)].offset;

    for (int i = threadIdx.x; i < PW_H * C; i += blockDim.x) {
        if constexpr (std::is_same_v<ActT, bf16_t>) {
            s_w1[i] = W_bf16[off_w1 + i];
            s_w2[i] = W_bf16[off_w2 + i];
        } else {
            s_w1[i] = W_qat[off_w1 + i];
            s_w2[i] = W_qat[off_w2 + i];
        }
    }
    for (int i = threadIdx.x; i < PW_H; i += blockDim.x) s_b1[i] = W_qat[off_b1 + i];
    for (int i = threadIdx.x; i < C;    i += blockDim.x) s_b2[i] = W_qat[off_b2 + i];
    __syncthreads();

    const int wave_id   = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int base_row0 = wave_id * 64;
    const int lane      = threadIdx.x & 31;
    const int l16       = lane & 15;
    const int half      = lane >> 4;
    const int khalf     = half * 8;

    for (int rep = 0; rep < 4; ++rep) {
        const int row0 = base_row0 + rep * 16;
        if (row0 >= M) break;
        const int row = row0 + l16;

        if constexpr (std::is_same_v<ActT, bf16_t>) {
            bf16x8 uv[CK];
            f32x8  cv[CK];
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                uv[ck] = *reinterpret_cast<const bf16x8*>(u + (size_t)row * C + ck * 16 + khalf);
                cv[ck] = {0,0,0,0,0,0,0,0};
            }
            #pragma unroll
            for (int nt = 0; nt < PW_TILES; ++nt) {
                int n0 = nt * 16;
                f32x8 acc = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck) {
                    bf16x8 w1v = *reinterpret_cast<const bf16x8*>(s_w1 + (n0 + l16) * C + ck * 16 + khalf);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w1v, uv[ck], acc);
                }
                bf16x8 hv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) hv[i] = (bf16_t)o29n_hswish(acc[i] + s_b1[n0 + khalf + i]);
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck) {
                    bf16x8 w2v = *reinterpret_cast<const bf16x8*>(s_w2 + (ck * 16 + l16) * PW_H + n0 + khalf);
                    cv[ck] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w2v, hv, cv[ck]);
                }
            }
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                int c0 = ck * 16;
                bf16x8 yv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) yv[i] = (bf16_t)(cv[ck][i] + s_b2[c0 + khalf + i]);
                *reinterpret_cast<bf16x8*>(y_pw_out + (size_t)row * C + c0 + khalf) = yv;
            }
        } else {
            const float* ur = u + (size_t)row * C;
            float* yo       = y_pw_out + (size_t)row * C;
            float s[CK][8];
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck)
                #pragma unroll
                for (int i = 0; i < 8; ++i) s[ck][i] = s_b2[ck * 16 + khalf + i];
            for (int m = 0; m < PW_H; ++m) {
                const float* w1r = s_w1 + m * C;
                float z = s_b1[m];
                #pragma unroll
                for (int k = 0; k < C; ++k) z = fmaf(w1r[k], ur[k], z);
                float hv = o29n_hswish(z);
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        s[ck][i] = fmaf(s_w2[(ck * 16 + khalf + i) * PW_H + m], hv, s[ck][i]);
            }
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck)
                #pragma unroll
                for (int i = 0; i < 8; ++i) yo[ck * 16 + khalf + i] = s[ck][i];
        }
    }
}

// ============================================================================
// Kernel 7: Fused Post-PW2 SE (56->4->48) + Residual + Optional MidPosB (tick==2)
// 1 WG = 64 threads = 1 board (sq = 0..63), ~1 KB LDS
// ============================================================================
template <typename ActT>
__global__ void k_o29n_se_res_fwd(
    const float*          __restrict__ x_in,
    const ActT*           __restrict__ y_pw,
    const float*          __restrict__ W_qat,
    const BoardCacheO29N* __restrict__ bcache,
    int tick,
    int B,
    float*                __restrict__ x_out,
    float*                __restrict__ se_sh_pre, // [B, 4]
    float*                __restrict__ se_gate    // [B, 48]
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int sq = threadIdx.x; // 0..63

    __shared__ float s_ym[C];
    __shared__ float s_sh[SE_R];
    __shared__ float s_gate[C];
    __shared__ float s_in[SE_IN];

    // 1. Reduce ym[c] = mean_sq(y_pw[b, sq, c])
    //    48 channels -> threads 0..47 each sum over 64 squares (coalesced across threads? Better: 64 threads sum 1 sq each into warp/lds or thread c sums 64 sqs!)
    //    Even faster & coalesced: load y_pw[sq, c] into regs? 48 regs per thread -> 64 threads reduce across 2 waves!
    const ActT* yr = y_pw + ((size_t)b * 64 + sq) * C;
    const int wid  = sq >> 5;
    const int lane = sq & 31;
    __shared__ float s_wsum[2][C];
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float ws = o29n_wave32_sum(from_act(yr[c]));
        if (lane == 0) s_wsum[wid][c] = ws;
    }
    __syncthreads();

    if (sq < C) {
        float ym = (s_wsum[0][sq] + s_wsum[1][sq]) * (1.0f / 64.0f);
        s_ym[sq] = ym;
        s_in[sq] = ym;
    } else if (sq < SE_IN) {
        int k = sq - C;
        s_in[sq] = (k == 0) ? bcache[b].ph : ((k == 1) ? bcache[b].ph2 : bcache[b].g_ctx[k - 2]);
    }
    __syncthreads();

    // 2. SE1 (56 -> 4) + HSwish
    const float* se1 = W_qat + K_LAYOUT.desc[P_SE0_W1 + tick].offset;
    const float* se2 = W_qat + K_LAYOUT.desc[P_SE0_W2 + tick].offset;
    if (sq < SE_R) {
        float s = 0.0f;
        const float* r1 = se1 + sq * SE_IN;
        for (int k = 0; k < SE_IN; ++k) s = fmaf(r1[k], s_in[k], s);
        se_sh_pre[(size_t)b * SE_R + sq] = s;
        s_sh[sq] = o29n_hswish(s);
    }
    __syncthreads();

    // 3. SE2 (4 -> 48) + Sigmoid
    if (sq < C) {
        const float* r2 = se2 + sq * SE_R;
        float z = r2[0] * s_sh[0] + r2[1] * s_sh[1] + r2[2] * s_sh[2] + r2[3] * s_sh[3];
        float g = o29n_sigmoid(z);
        s_gate[sq] = g;
        se_gate[(size_t)b * C + sq] = g;
    }
    __syncthreads();

    // 4. x_out = x_in + y_pw * (2*gate) [+ mid_pos_b if tick == MID_TICK] (strict FP32 residual stream!)
    const float* xr = x_in  + ((size_t)b * 64 + sq) * C;
    float* xo       = x_out + ((size_t)b * 64 + sq) * C;
    const bool add_mid = (tick == MID_TICK);
    const int orb = (int)c_o29n_orbit64[sq];
    const float ph = bcache[b].ph;
    const float* mpb0 = W_qat + K_LAYOUT.desc[P_MID_POS_B].offset + orb * C;
    const float* mpb1 = W_qat + K_LAYOUT.desc[P_MID_POS_B].offset + (ORBITS + orb) * C;

    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float v = xr[c] + from_act(yr[c]) * (2.0f * s_gate[c]);
        if (add_mid) v += mpb0[c] + ph * mpb1[c];
        xo[c] = v;
    }
}

// ============================================================================
// Kernel 8: Final RMSNorm + Pooling (xm/xem/xmx) + Value/Win/f0/AuxEG + PolCtx Forward
// 1 WG = 64 threads = 1 board (sq = 0..63), strict FP32 residual & value head!
// ============================================================================
__global__ void k_o29n_final_rms_val_fwd(
    const float*          __restrict__ x_last,
    const float*          __restrict__ W_qat,
    const BoardCacheO29N* __restrict__ bcache,
    int B,
    float*                __restrict__ xf_out,     // [B, 64, 48] (FP32!)
    float*                __restrict__ finv_out,   // [B, 64]
    HeadCacheO29N*        __restrict__ hcache,     // [B]
    float*                __restrict__ out_val,    // [B]
    float*                __restrict__ out_win,    // [B]
    float*                __restrict__ out_aux_eg  // [B]
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int sq   = threadIdx.x; // 0..63
    const int wid  = sq >> 5;
    const int lane = sq & 31;

    const float* frg = W_qat + K_LAYOUT.desc[P_FINAL_RMS_G].offset;
    const float* xr  = x_last + ((size_t)b * 64 + sq) * C;
    float* xo        = xf_out + ((size_t)b * 64 + sq) * C;

    float ss = 0.0f;
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float v = xr[c];
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(ss * (1.0f / (float)C) + 1e-5f);
    finv_out[(size_t)b * 64 + sq] = inv;

    const float is_edge = (float)c_o29n_edge64[sq];
    __shared__ float s_wsum[2][C];
    __shared__ float s_wesum[2][C];
    __shared__ float s_wmax[2][C];
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float f = xr[c] * inv * frg[c];
        xo[c]   = f;
        float ws = o29n_wave32_sum(f);
        float we = o29n_wave32_sum(f * is_edge);
        float wm = o29n_wave32_max(f);
        if (lane == 0) {
            s_wsum[wid][c]  = ws;
            s_wesum[wid][c] = we;
            s_wmax[wid][c]  = wm;
        }
    }
    __syncthreads();

    __shared__ float s_vin[VAL_IN];
    __shared__ float s_vh[VAL_H];
    __shared__ float s_spol[8]; // [s_pol[2], g_ctx[6]]

    const BoardCacheO29N& bc = bcache[b];
    if (sq < C) {
        float xm  = (s_wsum[0][sq]  + s_wsum[1][sq])  * (1.0f / 64.0f);
        float xem = (s_wesum[0][sq] + s_wesum[1][sq]) * (1.0f / 28.0f);
        float xmx = fmaxf(s_wmax[0][sq], s_wmax[1][sq]);
        hcache[b].xm[sq]  = xm;
        hcache[b].xem[sq] = xem;
        hcache[b].xmx[sq] = xmx;
        s_vin[sq]         = xm;
        s_vin[C + sq]     = xem;
        s_vin[2 * C + sq] = xmx;
    } else {
        int k = sq - C; // 0..15
        if (k < 16) {
            // Fill gl33 = [glob24(24), ps(5), c24_mm(4)] using lanes 48..63 (2 items each)
            int j0 = k, j1 = k + 16;
            auto get_gl33 = [&](int j) -> float {
                if (j < 24) return bc.glob24[j];
                if (j < 29) return bc.ps[j - 24];
                return bc.c24_mm[j - 29];
            };
            s_vin[3 * C + j0] = get_gl33(j0);
            if (j1 < 33) s_vin[3 * C + j1] = get_gl33(j1);
        }
    }
    if (sq == 63) s_vin[3 * C + 32] = bc.c24_mm[3];
    __syncthreads();

    // Policy context: s_pol[2] = tanh(pol_xm_w1 @ xm), pw2_eff[32], pb2_eff
    if (sq < 2) {
        const float* xmw = W_qat + K_LAYOUT.desc[P_POL_XM_W1].offset + sq * C;
        float s = 0.0f;
        for (int c = 0; c < C; ++c) s = fmaf(xmw[c], s_vin[c], s);
        float t = tanhf(s);
        hcache[b].s_pol[sq] = t;
        s_spol[sq] = t;
    } else if (sq < 8) {
        s_spol[sq] = bc.g_ctx[sq - 2];
    }
    __syncthreads();

    if (sq < POL_H) {
        const float* pw2  = W_qat + K_LAYOUT.desc[P_POL_W2].offset;
        const float* ctxw = W_qat + K_LAYOUT.desc[P_POL_CTX_W2].offset + sq * 8;
        float v = 0.0f;
        #pragma unroll
        for (int p = 0; p < POL_PB; ++p) v = fmaf(bc.pb6[p], pw2[p * POL_H + sq], v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v = fmaf(ctxw[k], s_spol[k], v);
        hcache[b].pw2_eff[sq] = v;
    }
    if (sq == 0) {
        const float* pb2 = W_qat + K_LAYOUT.desc[P_POL_B2].offset;
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < POL_PB; ++p) s = fmaf(bc.pb6[p], pb2[p], s);
        hcache[b].pb2_eff = s;
    }

    // Value Head Layer 1 (VAL_IN=177 -> VAL_H=32) + Phase FiLM + HSwish
    if (sq < VAL_H) {
        const float* vw1  = W_qat + K_LAYOUT.desc[P_VAL_W1].offset + sq * VAL_IN;
        const float* vb1  = W_qat + K_LAYOUT.desc[P_VAL_B1].offset;
        const float* vfg  = W_qat + K_LAYOUT.desc[P_VAL_FILM_G].offset;
        const float* vpb  = W_qat + K_LAYOUT.desc[P_VAL_PH_B].offset;
        float pre = vb1[sq];
        for (int k = 0; k < VAL_IN; ++k) pre = fmaf(vw1[k], s_vin[k], pre);
        hcache[b].vpre_raw[sq] = pre;
        float g = 1.0f + bc.ph * vfg[sq] + bc.ph2 * vfg[VAL_H + sq];
        float bf = bc.ph * vpb[sq] + bc.ph2 * vpb[VAL_H + sq];
        float vf = fmaf(pre, g, bf);
        hcache[b].vpre_film[sq] = vf;
        float h = o29n_hswish(vf);
        hcache[b].vh[sq] = h;
        s_vh[sq] = h;
    }
    __syncthreads();

    // Value + Win + f0 + AuxEG output (single thread sq == 0)
    if (sq == 0) {
        const float* vw2  = W_qat + K_LAYOUT.desc[P_VAL_W2].offset;
        const float* vb2  = W_qat + K_LAYOUT.desc[P_VAL_B2].offset;
        const float* vsk  = W_qat + K_LAYOUT.desc[P_VAL_SKIP].offset;
        const float* ww2  = W_qat + K_LAYOUT.desc[P_WIN_W2].offset;
        const float* wb2  = W_qat + K_LAYOUT.desc[P_WIN_B2].offset;
        const float* f0lo = W_qat + K_LAYOUT.desc[P_F0_LO].offset;
        const float* f0hi = W_qat + K_LAYOUT.desc[P_F0_HI].offset;
        const float* aelo = W_qat + K_LAYOUT.desc[P_AUX_EG_LO].offset;
        const float* aehi = W_qat + K_LAYOUT.desc[P_AUX_EG_HI].offset;

        float vv_delta = 0.0f;
        float win_out  = 0.0f;
        for (int p = 0; p < N_PB; ++p) {
            float w = bc.pb6[p];
            if (w == 0.0f) continue;
            float vb = vb2[p];
            float wb = wb2[p];
            const float* vr = vw2 + p * VAL_H;
            const float* wr = ww2 + p * VAL_H;
            for (int h = 0; h < VAL_H; ++h) {
                vb = fmaf(vr[h], s_vh[h], vb);
                wb = fmaf(wr[h], s_vh[h], wb);
            }
            const float* sr = vsk + p * PAT_FAMS;
            for (int f = 0; f < PAT_FAMS; ++f) vb = fmaf(sr[f], bc.ps[f], vb);
            vv_delta = fmaf(vb, w, vv_delta);
            win_out  = fmaf(wb, w, win_out);
        }

        float eg12[12];
        for (int f = 0; f < 5; ++f) eg12[f] = bc.ps[f];
        for (int f = 0; f < 7; ++f) eg12[5 + f] = bc.eg7[f];

        float t_f0 = fminf(1.0f, fmaxf(0.0f, (bc.empties - 14.0f) * (1.0f / 28.0f)));
        float f0 = 0.0f;
        for (int k = 0; k < 12; ++k) f0 = fmaf(eg12[k], fmaf(t_f0, f0hi[k] - f0lo[k], f0lo[k]), f0);

        float tin  = f0 * (1.0f / 64.0f) + vv_delta;
        float tout = tanhf(tin);
        hcache[b].val_tanh_in  = tin;
        hcache[b].val_tanh_out = tout;
        out_val[b] = 64.0f * tout;
        out_win[b] = win_out;

        float t_eg = fminf(1.0f, fmaxf(0.0f, (bc.empties - 10.0f) * (1.0f / 16.0f)));
        float aeg = 0.0f;
        for (int k = 0; k < 12; ++k) aeg = fmaf(eg12[k], fmaf(t_eg, aehi[k] - aelo[k], aelo[k]), aeg);
        out_aux_eg[b] = aeg;
    }
}

// ============================================================================
// Kernel 9: Policy Head + AuxQW Head Forward (WMMA BF16 / FP32)
// WG = 256 (8 waves, 1 wave = 16 rows)
// ============================================================================
template <typename ActT>
__global__ void k_o29n_pol_auxqw_fwd(
    const float*          __restrict__ xf,
    const float*          __restrict__ W_qat,
    const bf16_t*         __restrict__ W_bf16,
    const BoardCacheO29N* __restrict__ bcache,
    const HeadCacheO29N*  __restrict__ hcache,
    int B,
    int use_aux_qw,
    ActT*                 __restrict__ pol_p1_out,   // [B*64, 32] (pre-FiLM linear)
    ActT*                 __restrict__ pol_pre_out,  // [B*64, 32] (pre-hswish)
    float*                __restrict__ out_pol,      // [B, 64]
    ActT*                 __restrict__ aux_pre_out,  // [B*64, 32]
    float*                __restrict__ out_q_sq,     // [B, 64]
    float*                __restrict__ out_w_sq      // [B, 64]
) {
    __shared__ ActT  s_pw1[POL_H * C];
    __shared__ float s_pfg[2 * POL_H];
    __shared__ float s_pph[2 * POL_H];
    __shared__ float s_ppb[2 * ORBITS * POL_H];
    __shared__ ActT  s_aw1[AUX_QW_H * C];
    __shared__ float s_ab1[AUX_QW_H];
    __shared__ float s_aw2[2 * AUX_QW_H];
    __shared__ float s_ab2[2];

    for (int i = threadIdx.x; i < POL_H * C; i += blockDim.x) {
        if constexpr (std::is_same_v<ActT, bf16_t>) s_pw1[i] = W_bf16[K_LAYOUT.desc[P_POL_W1].offset + i];
        else                                        s_pw1[i] = W_qat[K_LAYOUT.desc[P_POL_W1].offset + i];
    }
    for (int i = threadIdx.x; i < 2 * POL_H;          i += blockDim.x) s_pfg[i] = W_qat[K_LAYOUT.desc[P_POL_FILM_G1].offset + i];
    for (int i = threadIdx.x; i < 2 * POL_H;          i += blockDim.x) s_pph[i] = W_qat[K_LAYOUT.desc[P_POL_PH_W1].offset + i];
    for (int i = threadIdx.x; i < 2 * ORBITS * POL_H; i += blockDim.x) s_ppb[i] = W_qat[K_LAYOUT.desc[P_POL_POS_B1].offset + i];
    if (use_aux_qw) {
        for (int i = threadIdx.x; i < AUX_QW_H * C; i += blockDim.x) {
            if constexpr (std::is_same_v<ActT, bf16_t>) s_aw1[i] = W_bf16[K_LAYOUT.desc[P_AUX_QW_FC1_W].offset + i];
            else                                        s_aw1[i] = W_qat[K_LAYOUT.desc[P_AUX_QW_FC1_W].offset + i];
        }
        for (int i = threadIdx.x; i < AUX_QW_H;     i += blockDim.x) s_ab1[i] = W_qat[K_LAYOUT.desc[P_AUX_QW_FC1_B].offset + i];
        for (int i = threadIdx.x; i < 2 * AUX_QW_H; i += blockDim.x) s_aw2[i] = W_qat[K_LAYOUT.desc[P_AUX_QW_FC2_W].offset + i];
        if (threadIdx.x < 2) s_ab2[threadIdx.x] = W_qat[K_LAYOUT.desc[P_AUX_QW_FC2_B].offset + threadIdx.x];
    }
    __syncthreads();

    const int wave_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int row0    = wave_id * 16;
    if (row0 >= B * 64) return;

    const int lane  = threadIdx.x & 31;
    const int l16   = lane & 15;
    const int half  = lane >> 4;
    const int khalf = half * 8;
    const int row   = row0 + l16;
    const int b     = row >> 6;
    const int sq    = row & 63;
    const int orb   = (int)c_o29n_orbit64[sq];

    const BoardCacheO29N& bc = bcache[b];
    const HeadCacheO29N&  hc = hcache[b];
    const float ph  = bc.ph;
    const float ph2 = bc.ph2;
    const float w_early = bc.pb6[0] + bc.pb6[1] + bc.pb6[2];
    const float w_late  = bc.pb6[3] + bc.pb6[4] + bc.pb6[5];

    if constexpr (std::is_same_v<ActT, bf16_t>) {
        bf16x8 xv[CK];
        const float* xfr = xf + (size_t)row * C;
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) xv[ck][i] = (bf16_t)xfr[ck * 16 + khalf + i];
        }

        float pol_part = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int n0 = nt * 16;
            f32x8 acc = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                bf16x8 wv = *reinterpret_cast<const bf16x8*>(s_pw1 + (n0 + l16) * C + ck * 16 + khalf);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wv, xv[ck], acc);
            }
            bf16x8 p1v, zpre;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int h = n0 + khalf + i;
                float p1 = acc[i];
                float gp = 1.0f + ph * s_pfg[h] + ph2 * s_pfg[POL_H + h];
                float bp = ph * s_pph[h] + ph2 * s_pph[POL_H + h]
                         + w_early * s_ppb[orb * POL_H + h]
                         + w_late  * s_ppb[(ORBITS + orb) * POL_H + h];
                float z  = fmaf(p1, gp, bp);
                p1v[i]   = (bf16_t)p1;
                zpre[i]  = (bf16_t)z;
                pol_part = fmaf(o29n_hswish(z), hc.pw2_eff[h], pol_part);
            }
            *reinterpret_cast<bf16x8*>(pol_p1_out  + (size_t)row * POL_H + n0 + khalf) = p1v;
            *reinterpret_cast<bf16x8*>(pol_pre_out + (size_t)row * POL_H + n0 + khalf) = zpre;
        }
        float pol_other = othello_v5::swap16_f32(pol_part);
        if (half == 0) out_pol[row] = pol_part + pol_other + hc.pb2_eff;

        if (use_aux_qw) {
            float q_part = 0.0f, w_part = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int n0 = nt * 16;
                f32x8 acc = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck) {
                    bf16x8 wv = *reinterpret_cast<const bf16x8*>(s_aw1 + (n0 + l16) * C + ck * 16 + khalf);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wv, xv[ck], acc);
                }
                bf16x8 apv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int h = n0 + khalf + i;
                    float z = acc[i] + s_ab1[h];
                    apv[i] = (bf16_t)z;
                    float ah = o29n_hswish(z);
                    q_part = fmaf(ah, s_aw2[h], q_part);
                    w_part = fmaf(ah, s_aw2[AUX_QW_H + h], w_part);
                }
                *reinterpret_cast<bf16x8*>(aux_pre_out + (size_t)row * AUX_QW_H + n0 + khalf) = apv;
            }
            float q_other = othello_v5::swap16_f32(q_part);
            float w_other = othello_v5::swap16_f32(w_part);
            if (half == 0) {
                out_q_sq[row] = q_part + q_other + s_ab2[0];
                out_w_sq[row] = w_part + w_other + s_ab2[1];
            }
        }
    } else {
        const float* xr = xf + (size_t)row * C;
        float pol_part = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int n0 = nt * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int h = n0 + khalf + i;
                const float* wr = s_pw1 + h * C;
                float p1 = 0.0f;
                for (int k = 0; k < C; ++k) p1 = fmaf(wr[k], xr[k], p1);
                float gp = 1.0f + ph * s_pfg[h] + ph2 * s_pfg[POL_H + h];
                float bp = ph * s_pph[h] + ph2 * s_pph[POL_H + h]
                         + w_early * s_ppb[orb * POL_H + h]
                         + w_late  * s_ppb[(ORBITS + orb) * POL_H + h];
                float z  = fmaf(p1, gp, bp);
                pol_p1_out[(size_t)row * POL_H + h]  = p1;
                pol_pre_out[(size_t)row * POL_H + h] = z;
                pol_part = fmaf(o29n_hswish(z), hc.pw2_eff[h], pol_part);
            }
        }
        float pol_other = othello_v5::swap16_f32(pol_part);
        if (half == 0) out_pol[row] = pol_part + pol_other + hc.pb2_eff;

        if (use_aux_qw) {
            float q_part = 0.0f, w_part = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int n0 = nt * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int h = n0 + khalf + i;
                    const float* wr = s_aw1 + h * C;
                    float z = s_ab1[h];
                    for (int k = 0; k < C; ++k) z = fmaf(wr[k], xr[k], z);
                    aux_pre_out[(size_t)row * AUX_QW_H + h] = z;
                    float ah = o29n_hswish(z);
                    q_part = fmaf(ah, s_aw2[h], q_part);
                    w_part = fmaf(ah, s_aw2[AUX_QW_H + h], w_part);
                }
            }
            float q_other = othello_v5::swap16_f32(q_part);
            float w_other = othello_v5::swap16_f32(w_part);
            if (half == 0) {
                out_q_sq[row] = q_part + q_other + s_ab2[0];
                out_w_sq[row] = w_part + w_other + s_ab2[1];
            }
        }
    }
}

// ============================================================================
// Kernel 10: Exact Combined O29N Loss + Head Gradients (Main + SoftQ + OpenAnc + AuxQW)
// 1 Wave32 per board (each lane handles 2 squares: sq0=lane, sq1=lane+32), WG=256
// ============================================================================
__global__ void k_o29n_loss_bwd(
    const BoardCacheO29N* __restrict__ bcache,
    const float* __restrict__ y_val,
    const float* __restrict__ w_val,
    const float* __restrict__ w_pol,
    const float* __restrict__ w_eg,
    const float* __restrict__ t_val,
    const float* __restrict__ t_val_w,
    const float* __restrict__ t_win,
    const float* __restrict__ pred_v,
    const float* __restrict__ pred_w,
    const float* __restrict__ pred_pol,
    const float* __restrict__ pred_eg,
    const float* __restrict__ pred_q_sq,
    const float* __restrict__ pred_w_sq,
    const float* __restrict__ loss_denoms, // [4]: eg_main, eg_sq, qf_main, sq_sq
    int B_main, int B_sq, int B_anc,
    O29NLossConfig cfg,
    float* __restrict__ d_val,
    float* __restrict__ d_win,
    float* __restrict__ d_pol,
    float* __restrict__ d_eg,
    float* __restrict__ d_q_sq,
    float* __restrict__ d_w_sq,
    float* __restrict__ loss_acc // [8]: 0=total
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.x * (blockDim.x >> 5) + wid;
    const int B_tot = B_main + B_sq + B_anc;
    if (b >= B_tot) return;

    const BoardCacheO29N& bc = bcache[b];
    const float pv = pred_v[b];
    const float wl = pred_w[b];
    const float pe = pred_eg[b];
    const float yv = y_val[b];

    float sample_loss = 0.0f;
    float dv = 0.0f, dw = 0.0f, de = 0.0f;

    const int sq0 = lane;
    const int sq1 = lane + 32;
    const bool leg0 = ((bc.legal_p >> sq0) & 1ULL) != 0ULL;
    const bool leg1 = ((bc.legal_p >> sq1) & 1ULL) != 0ULL;
    const float pl0 = pred_pol[(size_t)b * 64 + sq0];
    const float pl1 = pred_pol[(size_t)b * 64 + sq1];

    float dp0 = 0.0f, dp1 = 0.0f;
    float dq0 = 0.0f, dq1 = 0.0f;
    float dwq0 = 0.0f, dwq1 = 0.0f;

    if (b < B_main) {
        const float inv_Bp = 1.0f / (float)B_main;
        const float wv = w_val[b];
        const float wp = w_pol[b];
        const float we = w_eg[b];

        // Scalar value/win/eg losses
        float lv, gv;
        o29n_smooth_l1(pv, yv, 1.5f, lv, gv);
        sample_loss += lv * wv * inv_Bp;
        dv += gv * wv * inv_Bp;

        float yw = (yv > 0.0f) ? 1.0f : ((yv < 0.0f) ? 0.0f : 0.5f);
        float lw, gw;
        o29n_bce_logits(wl, yw, lw, gw);
        sample_loss += 1.20f * lw * wv * inv_Bp;
        dw += 1.20f * gw * wv * inv_Bp;

        float lcons, gcons;
        o29n_bce_logits(wl, o29n_sigmoid(pv * 0.25f), lcons, gcons);
        sample_loss += 0.08f * lcons * wv * inv_Bp;
        dw += 0.08f * gcons * wv * inv_Bp;

        float lkv, gkv;
        o29n_smooth_l1(pv, t_val[b], 2.0f, lkv, gkv);
        float kwv = wv * (t_val_w[b] * cfg.kd_val_mult) * inv_Bp;
        sample_loss += lkv * kwv;
        dv += gkv * kwv;

        float lkw, gkw;
        o29n_bce_logits(wl, o29n_sigmoid(t_win[b]), lkw, gkw);
        float kww = wv * cfg.kd_win_w * inv_Bp;
        sample_loss += lkw * kww;
        dw += gkw * kww;

        if (bc.empties >= 10.0f && bc.empties <= 26.0f && (bc.flags & BF_EG_OK)) {
            float leg_l, geg;
            o29n_smooth_l1(pe, yv, 2.0f, leg_l, geg);
            float scale_eg = 0.18f * we / (loss_denoms[0] + 1e-6f);
            sample_loss += leg_l * scale_eg;
            de = geg * scale_eg;
        }

        // Policy losses over 64 squares (2 sq/lane in Wave32)
        const float invT = 1.0f / cfg.T_kl;
        const float T2   = cfg.T_kl * cfg.T_kl;

        float m_s1 = o29n_wave32_max(fmaxf(leg0 ? pl0 : -1e9f, leg1 ? pl1 : -1e9f));
        float e_s1_0 = leg0 ? expf(pl0 - m_s1) : 0.0f;
        float e_s1_1 = leg1 ? expf(pl1 - m_s1) : 0.0f;
        float z_s1   = o29n_wave32_sum(e_s1_0 + e_s1_1);
        float p_s1_0 = (z_s1 > 0.0f) ? (e_s1_0 / z_s1) : 0.0f;
        float p_s1_1 = (z_s1 > 0.0f) ? (e_s1_1 / z_s1) : 0.0f;
        float logz_s1 = logf(fmaxf(z_s1, 1e-30f));
        float lp_s1_0 = leg0 ? (pl0 - m_s1 - logz_s1) : 0.0f;
        float lp_s1_1 = leg1 ? (pl1 - m_s1 - logz_s1) : 0.0f;

        float m_st = m_s1 * invT;
        float e_st_0 = leg0 ? expf(pl0 * invT - m_st) : 0.0f;
        float e_st_1 = leg1 ? expf(pl1 * invT - m_st) : 0.0f;
        float z_st   = o29n_wave32_sum(e_st_0 + e_st_1);
        float p_st_0 = (z_st > 0.0f) ? (e_st_0 / z_st) : 0.0f;
        float p_st_1 = (z_st > 0.0f) ? (e_st_1 / z_st) : 0.0f;
        float logz_st = logf(fmaxf(z_st, 1e-30f));
        float lp_st_0 = leg0 ? (pl0 * invT - m_st - logz_st) : 0.0f;
        float lp_st_1 = leg1 ? (pl1 * invT - m_st - logz_st) : 0.0f;

        float tp0 = bc.t_pol_aug[sq0], tp1 = bc.t_pol_aug[sq1];
        float m_t = o29n_wave32_max(fmaxf(leg0 ? tp0 * invT : -1e9f, leg1 ? tp1 * invT : -1e9f));
        float e_t_0 = leg0 ? expf(tp0 * invT - m_t) : 0.0f;
        float e_t_1 = leg1 ? expf(tp1 * invT - m_t) : 0.0f;
        float z_t   = o29n_wave32_sum(e_t_0 + e_t_1);
        float p_t_0 = (z_t > 0.0f) ? (e_t_0 / z_t) : 0.0f;
        float p_t_1 = (z_t > 0.0f) ? (e_t_1 / z_t) : 0.0f;

        float kl_kd_l = (leg0 ? p_t_0 * (logf(fmaxf(p_t_0, 1e-8f)) - lp_st_0) : 0.0f)
                      + (leg1 ? p_t_1 * (logf(fmaxf(p_t_1, 1e-8f)) - lp_st_1) : 0.0f);
        float kl_kd   = o29n_wave32_sum(kl_kd_l) * T2;
        float d_klkd0 = leg0 ? cfg.T_kl * (p_st_0 - p_t_0) : 0.0f;
        float d_klkd1 = leg1 ? cfg.T_kl * (p_st_1 - p_t_1) : 0.0f;

        const bool is_d10 = (bc.flags & BF_IS_D10_SQ) != 0u;
        const bool is_d9  = (bc.flags & BF_IS_D9_SQ)  != 0u;
        const bool has_sq = is_d10 || is_d9;
        float qs0 = bc.q_soft_aug[sq0], qs1 = bc.q_soft_aug[sq1];
        bool qv0 = leg0 && (qs0 > -100.0f) && has_sq;
        bool qv1 = leg1 && (qs1 > -100.0f) && has_sq;
        float qcnt = o29n_wave32_sum((qv0 ? 1.0f : 0.0f) + (qv1 ? 1.0f : 0.0f));

        float kl_sq18 = 0.0f, kl_sq20 = 0.0f, reg_loss = 0.0f;
        float d_kl18_0 = 0.0f, d_kl18_1 = 0.0f;
        float d_kl20_0 = 0.0f, d_kl20_1 = 0.0f;
        float d_reg0 = 0.0f, d_reg1 = 0.0f;

        if (qcnt > 0.0f) {
            float qmax = o29n_wave32_max(fmaxf(qv0 ? qs0 : -1e9f, qv1 ? qs1 : -1e9f));
            float adv0 = qv0 ? (qs0 - qmax) : 0.0f;
            float adv1 = qv1 ? (qs1 - qmax) : 0.0f;

            // tau=1.8
            float e18_0 = qv0 ? expf(adv0 / 1.8f) : 0.0f;
            float e18_1 = qv1 ? expf(adv1 / 1.8f) : 0.0f;
            float z18   = o29n_wave32_sum(e18_0 + e18_1);
            float p18_0 = e18_0 / z18;
            float p18_1 = e18_1 / z18;
            kl_sq18 = o29n_wave32_sum(
                (qv0 ? p18_0 * (logf(fmaxf(p18_0, 1e-8f)) - lp_s1_0) : 0.0f)
              + (qv1 ? p18_1 * (logf(fmaxf(p18_1, 1e-8f)) - lp_s1_1) : 0.0f));
            d_kl18_0 = leg0 ? (p_s1_0 - (qv0 ? p18_0 : 0.0f)) : 0.0f;
            d_kl18_1 = leg1 ? (p_s1_1 - (qv1 ? p18_1 : 0.0f)) : 0.0f;

            // tau=2.0
            float e20_0 = qv0 ? expf(adv0 * 0.5f) : 0.0f;
            float e20_1 = qv1 ? expf(adv1 * 0.5f) : 0.0f;
            float z20   = o29n_wave32_sum(e20_0 + e20_1);
            float p20_0 = e20_0 / z20;
            float p20_1 = e20_1 / z20;
            kl_sq20 = o29n_wave32_sum(
                (qv0 ? p20_0 * (logf(fmaxf(p20_0, 1e-8f)) - lp_s1_0) : 0.0f)
              + (qv1 ? p20_1 * (logf(fmaxf(p20_1, 1e-8f)) - lp_s1_1) : 0.0f));
            d_kl20_0 = leg0 ? (p_s1_0 - (qv0 ? p20_0 : 0.0f)) : 0.0f;
            d_kl20_1 = leg1 ? (p_s1_1 - (qv1 ? p20_1 : 0.0f)) : 0.0f;

            // Regret loss
            bool opt0 = qv0 && (adv0 >= -1e-4f);
            bool opt1 = qv1 && (adv1 >= -1e-4f);
            float n_opt = fmaxf(o29n_wave32_sum((opt0 ? 1.0f : 0.0f) + (opt1 ? 1.0f : 0.0f)), 1.0f);
            float pol_opt = o29n_wave32_sum((opt0 ? pl0 : 0.0f) + (opt1 ? pl1 : 0.0f)) / n_opt;

            float lr0 = 0.0f, gr0 = 0.0f, lr1 = 0.0f, gr1 = 0.0f;
            if (qv0) o29n_smooth_l1(pl0 - pol_opt, fminf(0.0f, fmaxf(-16.0f, adv0)) * 0.5f, 1.0f, lr0, gr0);
            if (qv1) o29n_smooth_l1(pl1 - pol_opt, fminf(0.0f, fmaxf(-16.0f, adv1)) * 0.5f, 1.0f, lr1, gr1);
            reg_loss = o29n_wave32_sum(lr0 + lr1) / qcnt;
            float gr_sum = o29n_wave32_sum(gr0 + gr1) / qcnt;
            d_reg0 = (qv0 ? (gr0 / qcnt) : 0.0f) - (opt0 ? (gr_sum / n_opt) : 0.0f);
            d_reg1 = (qv1 ? (gr1 / qcnt) : 0.0f) - (opt1 ? (gr_sum / n_opt) : 0.0f);
        }

        // CE raw
        float ce_raw = o29n_wave32_sum(((sq0 == bc.move_aug) ? -lp_s1_0 : 0.0f)
                                     + ((sq1 == bc.move_aug) ? -lp_s1_1 : 0.0f));
        float d_ce0 = leg0 ? (p_s1_0 - ((sq0 == bc.move_aug) ? 1.0f : 0.0f)) : 0.0f;
        float d_ce1 = leg1 ? (p_s1_1 - ((sq1 == bc.move_aug) ? 1.0f : 0.0f)) : 0.0f;

        float f_d10  = is_d10 ? 1.0f : 0.0f;
        float f_d9   = is_d9  ? 1.0f : 0.0f;
        float f_non  = fmaxf(0.0f, 1.0f - f_d10 - f_d9);
        float f_deep = (bc.flags & BF_IS_DEEP) ? 1.0f : 0.0f;

        float pol_per_b = f_d10 * (0.65f * kl_sq18 + 0.25f * reg_loss + 0.95f * kl_kd)
                        + f_d9  * (0.15f * kl_sq20 + 1.05f * kl_kd)
                        + f_non * (1.05f * kl_kd)
                        + f_deep * (0.30f * ce_raw);
        float w_p = cfg.pol_v9_mult * wp * inv_Bp;
        sample_loss += w_p * pol_per_b;

        dp0 = w_p * (f_d10 * (0.65f * d_kl18_0 + 0.25f * d_reg0 + 0.95f * d_klkd0)
                   + f_d9  * (0.15f * d_kl20_0 + 1.05f * d_klkd0)
                   + f_non * (1.05f * d_klkd0)
                   + f_deep * (0.30f * d_ce0));
        dp1 = w_p * (f_d10 * (0.65f * d_kl18_1 + 0.25f * d_reg1 + 0.95f * d_klkd1)
                   + f_d9  * (0.15f * d_kl20_1 + 1.05f * d_klkd1)
                   + f_non * (1.05f * d_klkd1)
                   + f_deep * (0.30f * d_ce1));

        // AuxQW main batch
        if (cfg.use_aux_qw && cfg.w_aux_qw > 0.0f) {
            float qf_cnt = fmaxf(loss_denoms[2], 1.0f);
            float aq_sc = cfg.w_aux_qw * (0.20f / qf_cnt);
            float aw_sc = cfg.w_aux_qw * (0.50f / qf_cnt);
            float aux_l = 0.0f;
            if (qv0) {
                float lq, gq, lwq, gwq;
                o29n_smooth_l1(pred_q_sq[(size_t)b * 64 + sq0], qs0, 2.0f, lq, gq);
                float ywq = (qs0 > 0.0f) ? 1.0f : ((qs0 < 0.0f) ? 0.0f : 0.5f);
                o29n_bce_logits(pred_w_sq[(size_t)b * 64 + sq0], ywq, lwq, gwq);
                aux_l += aq_sc * lq + aw_sc * lwq;
                dq0  = aq_sc * gq;
                dwq0 = aw_sc * gwq;
            }
            if (qv1) {
                float lq, gq, lwq, gwq;
                o29n_smooth_l1(pred_q_sq[(size_t)b * 64 + sq1], qs1, 2.0f, lq, gq);
                float ywq = (qs1 > 0.0f) ? 1.0f : ((qs1 < 0.0f) ? 0.0f : 0.5f);
                o29n_bce_logits(pred_w_sq[(size_t)b * 64 + sq1], ywq, lwq, gwq);
                aux_l += aq_sc * lq + aw_sc * lwq;
                dq1  = aq_sc * gq;
                dwq1 = aw_sc * gwq;
            }
            sample_loss += o29n_wave32_sum(aux_l);
        }
    } else if (b < B_main + B_sq) {
        if (B_sq > 0 && cfg.w_sq > 0.0f) {
            const float sc_b = cfg.w_sq / (float)B_sq;
            float lv, gv;
            o29n_smooth_l1(pv, yv, 1.5f, lv, gv);
            sample_loss += sc_b * lv;
            dv = sc_b * gv;

            float yw = (yv > 0.0f) ? 1.0f : ((yv < 0.0f) ? 0.0f : 0.5f);
            float lw, gw, lc, gc;
            o29n_bce_logits(wl, yw, lw, gw);
            o29n_bce_logits(wl, o29n_sigmoid(pv * 0.25f), lc, gc);
            sample_loss += sc_b * (1.20f * lw + 0.08f * lc);
            dw = sc_b * (1.20f * gw + 0.08f * gc);

            if (bc.empties >= 10.0f && bc.empties <= 26.0f) {
                float leg_l, geg;
                o29n_smooth_l1(pe, yv, 2.0f, leg_l, geg);
                float sc_eg = cfg.w_sq * 0.18f / (loss_denoms[1] + 1e-6f);
                sample_loss += sc_eg * leg_l;
                de = sc_eg * geg;
            }

            float qs0 = bc.q_soft_aug[sq0], qs1 = bc.q_soft_aug[sq1];
            bool qv0 = leg0 && (qs0 > -100.0f);
            bool qv1 = leg1 && (qs1 > -100.0f);
            float qcnt = o29n_wave32_sum((qv0 ? 1.0f : 0.0f) + (qv1 ? 1.0f : 0.0f));
            if (qcnt > 0.0f) {
                float m_s1 = o29n_wave32_max(fmaxf(leg0 ? pl0 : -1e9f, leg1 ? pl1 : -1e9f));
                float e_s1_0 = leg0 ? expf(pl0 - m_s1) : 0.0f;
                float e_s1_1 = leg1 ? expf(pl1 - m_s1) : 0.0f;
                float z_s1   = o29n_wave32_sum(e_s1_0 + e_s1_1);
                float p_s1_0 = e_s1_0 / z_s1;
                float p_s1_1 = e_s1_1 / z_s1;
                float logz_s1 = logf(fmaxf(z_s1, 1e-30f));
                float lp_s1_0 = leg0 ? (pl0 - m_s1 - logz_s1) : 0.0f;
                float lp_s1_1 = leg1 ? (pl1 - m_s1 - logz_s1) : 0.0f;

                float qmax = o29n_wave32_max(fmaxf(qv0 ? qs0 : -1e9f, qv1 ? qs1 : -1e9f));
                float adv0 = qv0 ? (qs0 - qmax) : 0.0f;
                float adv1 = qv1 ? (qs1 - qmax) : 0.0f;

                float e20_0 = qv0 ? expf(adv0 * 0.5f) : 0.0f;
                float e20_1 = qv1 ? expf(adv1 * 0.5f) : 0.0f;
                float z20   = o29n_wave32_sum(e20_0 + e20_1);
                float p20_0 = e20_0 / z20;
                float p20_1 = e20_1 / z20;
                float skl = o29n_wave32_sum(
                    (qv0 ? p20_0 * (logf(fmaxf(p20_0, 1e-8f)) - lp_s1_0) : 0.0f)
                  + (qv1 ? p20_1 * (logf(fmaxf(p20_1, 1e-8f)) - lp_s1_1) : 0.0f));
                float d_kl0 = leg0 ? (p_s1_0 - (qv0 ? p20_0 : 0.0f)) : 0.0f;
                float d_kl1 = leg1 ? (p_s1_1 - (qv1 ? p20_1 : 0.0f)) : 0.0f;

                bool opt0 = qv0 && (adv0 >= -1e-4f);
                bool opt1 = qv1 && (adv1 >= -1e-4f);
                float n_opt = fmaxf(o29n_wave32_sum((opt0 ? 1.0f : 0.0f) + (opt1 ? 1.0f : 0.0f)), 1.0f);
                float pol_opt = o29n_wave32_sum((opt0 ? pl0 : 0.0f) + (opt1 ? pl1 : 0.0f)) / n_opt;
                float lr0 = 0.0f, gr0 = 0.0f, lr1 = 0.0f, gr1 = 0.0f;
                if (qv0) o29n_smooth_l1(pl0 - pol_opt, fminf(0.0f, fmaxf(-16.0f, adv0)) * 0.5f, 1.0f, lr0, gr0);
                if (qv1) o29n_smooth_l1(pl1 - pol_opt, fminf(0.0f, fmaxf(-16.0f, adv1)) * 0.5f, 1.0f, lr1, gr1);
                float sreg = o29n_wave32_sum(lr0 + lr1) / qcnt;
                float gr_sum = o29n_wave32_sum(gr0 + gr1) / qcnt;
                float d_r0 = (qv0 ? (gr0 / qcnt) : 0.0f) - (opt0 ? (gr_sum / n_opt) : 0.0f);
                float d_r1 = (qv1 ? (gr1 / qcnt) : 0.0f) - (opt1 ? (gr_sum / n_opt) : 0.0f);

                sample_loss += sc_b * (1.10f * skl + 0.35f * sreg);
                dp0 = sc_b * (1.10f * d_kl0 + 0.35f * d_r0);
                dp1 = sc_b * (1.10f * d_kl1 + 0.35f * d_r1);
            }

            // AuxQW SoftQ batch
            if (cfg.use_aux_qw && cfg.w_aux_qw > 0.0f) {
                float sq_cnt = fmaxf(loss_denoms[3], 1.0f);
                float aq_sc = cfg.w_aux_qw * cfg.w_sq * (0.20f / sq_cnt);
                float aw_sc = cfg.w_aux_qw * cfg.w_sq * (0.50f / sq_cnt);
                float aux_l = 0.0f;
                if (qv0) {
                    float lq, gq, lwq, gwq;
                    o29n_smooth_l1(pred_q_sq[(size_t)b * 64 + sq0], qs0, 2.0f, lq, gq);
                    float ywq = (qs0 > 0.0f) ? 1.0f : ((qs0 < 0.0f) ? 0.0f : 0.5f);
                    o29n_bce_logits(pred_w_sq[(size_t)b * 64 + sq0], ywq, lwq, gwq);
                    aux_l += aq_sc * lq + aw_sc * lwq;
                    dq0  = aq_sc * gq;
                    dwq0 = aw_sc * gwq;
                }
                if (qv1) {
                    float lq, gq, lwq, gwq;
                    o29n_smooth_l1(pred_q_sq[(size_t)b * 64 + sq1], qs1, 2.0f, lq, gq);
                    float ywq = (qs1 > 0.0f) ? 1.0f : ((qs1 < 0.0f) ? 0.0f : 0.5f);
                    o29n_bce_logits(pred_w_sq[(size_t)b * 64 + sq1], ywq, lwq, gwq);
                    aux_l += aq_sc * lq + aw_sc * lwq;
                    dq1  = aq_sc * gq;
                    dwq1 = aw_sc * gwq;
                }
                sample_loss += o29n_wave32_sum(aux_l);
            }
        }
    } else {
        // OpenAnchor batch
        if (B_anc > 0 && cfg.open_anchor_w > 0.0f) {
            const float sc_a = cfg.open_anchor_w / (float)B_anc;
            float lv, gv, lw, gw;
            o29n_smooth_l1(pv, 0.0f, 0.5f, lv, gv);
            o29n_bce_logits(wl, 0.5f, lw, gw);
            sample_loss += sc_a * (lv + 1.20f * lw);
            dv = sc_a * gv;
            dw = sc_a * 1.20f * gw;
        }
    }

    if (lane == 0) {
        d_val[b] = dv;
        d_win[b] = dw;
        d_eg[b]  = de;
        if (loss_acc) atomicAdd(&loss_acc[0], sample_loss);
    }
    d_pol[(size_t)b * 64 + sq0]  = dp0;
    d_pol[(size_t)b * 64 + sq1]  = dp1;
    if (d_q_sq) {
        d_q_sq[(size_t)b * 64 + sq0] = dq0;
        d_q_sq[(size_t)b * 64 + sq1] = dq1;
        d_w_sq[(size_t)b * 64 + sq0] = dwq0;
        d_w_sq[(size_t)b * 64 + sq1] = dwq1;
    }
}

// ============================================================================
// Kernel 11: Policy + AuxQW Head Pre-GEMM Backward (computes d_p1[M,32], d_a_pre[M,32],
//   d_pw2_eff[B,32], d_pb2_eff[B], and accumulates pol_{pos_b1,ph_w1,film_g1}, aux_qw_{fc1_b,fc2_w,fc2_b})
// 1 WG = 64 threads = 1 board (sq = 0..63)
// ============================================================================
template <typename ActT>
__global__ void k_o29n_pol_auxqw_bwd_prep(
    const ActT*           __restrict__ pol_p1,
    const ActT*           __restrict__ pol_pre,
    const ActT*           __restrict__ aux_pre,
    const float*          __restrict__ W_qat,
    const BoardCacheO29N* __restrict__ bcache,
    const HeadCacheO29N*  __restrict__ hcache,
    const float*          __restrict__ d_pol,
    const float*          __restrict__ d_q_sq,
    const float*          __restrict__ d_w_sq,
    int B,
    int use_aux_qw,
    ActT*                 __restrict__ d_pol_p1,   // [B*64, 32]
    ActT*                 __restrict__ d_aux_pre,  // [B*64, 32]
    float*                __restrict__ d_pw2_eff,  // [B, 32]
    float*                __restrict__ d_pb2_eff,  // [B]
    float*                __restrict__ G
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int sq   = threadIdx.x; // 0..63
    const int wid  = sq >> 5;
    const int lane = sq & 31;
    const int orb  = (int)c_o29n_orbit64[sq];

    const BoardCacheO29N& bc = bcache[b];
    const HeadCacheO29N&  hc = hcache[b];
    const float ph  = bc.ph;
    const float ph2 = bc.ph2;
    const float w_early = bc.pb6[0] + bc.pb6[1] + bc.pb6[2];
    const float w_late  = bc.pb6[3] + bc.pb6[4] + bc.pb6[5];
    const float dp = d_pol[(size_t)b * 64 + sq];

    // d_pb2_eff[b] = sum_sq dp
    __shared__ float s_dp_w[2];
    float dp_ws = o29n_wave32_sum(dp);
    if (lane == 0) s_dp_w[wid] = dp_ws;
    __syncthreads();
    if (sq == 0) d_pb2_eff[b] = s_dp_w[0] + s_dp_w[1];

    const float* pfg = W_qat + K_LAYOUT.desc[P_POL_FILM_G1].offset;
    const ActT* p1_r  = pol_p1  + ((size_t)b * 64 + sq) * POL_H;
    const ActT* pre_r = pol_pre + ((size_t)b * 64 + sq) * POL_H;
    ActT* dp1_w       = d_pol_p1 + ((size_t)b * 64 + sq) * POL_H;

    __shared__ float s_dpw2[2][POL_H];
    __shared__ float s_dfg0[2][POL_H];
    __shared__ float s_dfg1[2][POL_H];
    __shared__ float s_dph0[2][POL_H];
    __shared__ float s_dph1[2][POL_H];
    __shared__ float s_dorb[ORBITS][POL_H];

    for (int i = sq; i < ORBITS * POL_H; i += 64) s_dorb[i / POL_H][i % POL_H] = 0.0f;
    __syncthreads();

    #pragma unroll 4
    for (int h = 0; h < POL_H; ++h) {
        float p1  = from_act(p1_r[h]);
        float z   = from_act(pre_r[h]);
        float phd = o29n_hswish(z);
        float dz  = dp * hc.pw2_eff[h] * o29n_dhswish(z);
        float gp  = 1.0f + ph * pfg[h] + ph2 * pfg[POL_H + h];
        dp1_w[h]  = to_act<ActT>(dz * gp);

        float w_pw2 = o29n_wave32_sum(dp * phd);
        float w_fg0 = o29n_wave32_sum(dz * p1 * ph);
        float w_fg1 = o29n_wave32_sum(dz * p1 * ph2);
        float w_ph0 = o29n_wave32_sum(dz * ph);
        float w_ph1 = o29n_wave32_sum(dz * ph2);
        if (lane == 0) {
            s_dpw2[wid][h] = w_pw2;
            s_dfg0[wid][h] = w_fg0;
            s_dfg1[wid][h] = w_fg1;
            s_dph0[wid][h] = w_ph0;
            s_dph1[wid][h] = w_ph1;
        }
        atomicAdd(&s_dorb[orb][h], dz);
    }
    __syncthreads();

    if (sq < POL_H) {
        d_pw2_eff[(size_t)b * POL_H + sq] = s_dpw2[0][sq] + s_dpw2[1][sq];
        atomicAdd(&G[K_LAYOUT.desc[P_POL_FILM_G1].offset + sq],         s_dfg0[0][sq] + s_dfg0[1][sq]);
        atomicAdd(&G[K_LAYOUT.desc[P_POL_FILM_G1].offset + POL_H + sq], s_dfg1[0][sq] + s_dfg1[1][sq]);
        atomicAdd(&G[K_LAYOUT.desc[P_POL_PH_W1].offset + sq],           s_dph0[0][sq] + s_dph0[1][sq]);
        atomicAdd(&G[K_LAYOUT.desc[P_POL_PH_W1].offset + POL_H + sq],   s_dph1[0][sq] + s_dph1[1][sq]);
    }
    for (int i = sq; i < ORBITS * POL_H; i += 64) {
        int o = i / POL_H, h = i % POL_H;
        float v = s_dorb[o][h];
        if (w_early != 0.0f) atomicAdd(&G[K_LAYOUT.desc[P_POL_POS_B1].offset + o * POL_H + h], v * w_early);
        if (w_late  != 0.0f) atomicAdd(&G[K_LAYOUT.desc[P_POL_POS_B1].offset + (ORBITS + o) * POL_H + h], v * w_late);
    }

    __syncthreads();
    if (use_aux_qw) {
        const float dqs = d_q_sq[(size_t)b * 64 + sq];
        const float dws = d_w_sq[(size_t)b * 64 + sq];
        const float* aw2 = W_qat + K_LAYOUT.desc[P_AUX_QW_FC2_W].offset;
        const ActT* apr  = aux_pre   + ((size_t)b * 64 + sq) * AUX_QW_H;
        ActT* dapw       = d_aux_pre + ((size_t)b * 64 + sq) * AUX_QW_H;

        float dq_s = o29n_wave32_sum(dqs);
        float dw_s = o29n_wave32_sum(dws);
        if (lane == 0) {
            s_dp_w[wid] = dq_s;
            s_dfg0[wid][0] = dw_s;
        }
        #pragma unroll 4
        for (int h = 0; h < AUX_QW_H; ++h) {
            float z  = from_act(apr[h]);
            float ah = o29n_hswish(z);
            float dh = dqs * aw2[h] + dws * aw2[AUX_QW_H + h];
            float dz = dh * o29n_dhswish(z);
            dapw[h]  = to_act<ActT>(dz);

            float g_w2_0 = o29n_wave32_sum(dqs * ah);
            float g_w2_1 = o29n_wave32_sum(dws * ah);
            float g_b1   = o29n_wave32_sum(dz);
            if (lane == 0) {
                s_dpw2[wid][h] = g_w2_0;
                s_dph0[wid][h] = g_w2_1;
                s_dph1[wid][h] = g_b1;
            }
        }
        __syncthreads();
        if (sq == 0) {
            atomicAdd(&G[K_LAYOUT.desc[P_AUX_QW_FC2_B].offset + 0], s_dp_w[0] + s_dp_w[1]);
            atomicAdd(&G[K_LAYOUT.desc[P_AUX_QW_FC2_B].offset + 1], s_dfg0[0][0] + s_dfg0[1][0]);
        }
        if (sq < AUX_QW_H) {
            atomicAdd(&G[K_LAYOUT.desc[P_AUX_QW_FC2_W].offset + sq],            s_dpw2[0][sq] + s_dpw2[1][sq]);
            atomicAdd(&G[K_LAYOUT.desc[P_AUX_QW_FC2_W].offset + AUX_QW_H + sq], s_dph0[0][sq] + s_dph0[1][sq]);
            atomicAdd(&G[K_LAYOUT.desc[P_AUX_QW_FC1_B].offset + sq],            s_dph1[0][sq] + s_dph1[1][sq]);
        }
    }
}

// ============================================================================
// Kernel 12: Generic WMMA dX = dY[M, K_DIM] @ W[K_DIM, N_DIM] (for pol_w1 & aux_qw_fc1!)
// Supports ACCUMULATE_DST=false (overwrite) or true (add into dst)!
// ============================================================================
template <typename ActT, int K_DIM, int N_DIM, bool ACCUMULATE_DST>
__global__ void k_o29n_linear_bwd_dx(
    const ActT*   __restrict__ dY,     // [M, K_DIM]
    const float*  __restrict__ W_qat,  // W is [K_DIM, N_DIM] row-major
    const bf16_t* __restrict__ W_bf16,
    int w_off,
    int M,
    float*        __restrict__ dX      // [M, N_DIM] (FP32!)
) {
    // Store W^T as [N_DIM, K_DIM] in LDS so dX = dY @ (W^T)^T!
    __shared__ ActT s_wt[N_DIM * K_DIM];
    for (int i = threadIdx.x; i < K_DIM * N_DIM; i += blockDim.x) {
        int k = i / N_DIM;
        int n = i - k * N_DIM;
        if constexpr (std::is_same_v<ActT, bf16_t>) s_wt[n * K_DIM + k] = W_bf16[w_off + i];
        else                                        s_wt[n * K_DIM + k] = W_qat[w_off + i];
    }
    __syncthreads();

    const int wave_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int row0    = wave_id * 16;
    if (row0 >= M) return;

    const int lane  = threadIdx.x & 31;
    const int l16   = lane & 15;
    const int half  = lane >> 4;
    const int khalf = half * 8;
    const int row   = row0 + l16;
    constexpr int KT = K_DIM / 16;
    constexpr int NT = N_DIM / 16;

    if constexpr (std::is_same_v<ActT, bf16_t>) {
        bf16x8 yv[KT];
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) yv[kt] = *reinterpret_cast<const bf16x8*>(dY + (size_t)row * K_DIM + kt * 16 + khalf);
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int n0 = nt * 16;
            f32x8 acc = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                bf16x8 wv = *reinterpret_cast<const bf16x8*>(s_wt + (n0 + l16) * K_DIM + kt * 16 + khalf);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wv, yv[kt], acc);
            }
            float* dx_row = dX + (size_t)row * N_DIM + n0 + khalf;
            if constexpr (ACCUMULATE_DST) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) dx_row[i] += acc[i];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) dx_row[i] = acc[i];
            }
        }
    } else {
        const float* yr = dY + (size_t)row * K_DIM;
        float* xr       = dX + (size_t)row * N_DIM;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int n0 = nt * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int n = n0 + khalf + i;
                const float* wr = s_wt + n * K_DIM;
                float s = 0.0f;
                for (int k = 0; k < K_DIM; ++k) s = fmaf(wr[k], yr[k], s);
                if constexpr (ACCUMULATE_DST) xr[n] += s;
                else                          xr[n]  = s;
            }
        }
    }
}

// ============================================================================
// Kernel 13: Generic WMMA dW[R_DIM, C_DIM] += A[M, R_DIM]^T @ B[M, C_DIM]
// Used for pol_w1 (32x48), aux_qw_fc1 (32x48), stem_w (48x16)!
// WG = 128 (4 waves), each wave owns a tile of (r16, c16) or loops over tiles!
// ============================================================================
template <typename ActA, typename ActB, int R_DIM, int C_DIM>
__global__ void k_o29n_linear_bwd_dw(
    const ActA* __restrict__ A, // [M, R_DIM]
    const ActB* __restrict__ B, // [M, C_DIM]
    int M,
    float*      __restrict__ G_dst // [R_DIM, C_DIM]
) {
    constexpr int RT = R_DIM / 16;
    constexpr int CT = C_DIM / 16;
    constexpr int N_TILES = RT * CT;

    const int tile_id = blockIdx.y; // 0 .. RT*CT - 1
    const int rt = tile_id / CT;
    const int ct = tile_id - rt * CT;
    const int r0 = rt * 16;
    const int c0 = ct * 16;

    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int khalf = half * 8;

    const int n_chunks = M / 16;
    const int c_start  = (n_chunks * blockIdx.x) / gridDim.x;
    const int c_end    = (n_chunks * (blockIdx.x + 1)) / gridDim.x;

    f32x8 acc = {0,0,0,0,0,0,0,0};
    if constexpr (std::is_same_v<ActA, bf16_t>) {
        for (int ch = c_start + wid; ch < c_end; ch += (blockDim.x >> 5)) {
            int row_base = ch * 16;
            bf16x8 av, bv;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                av[k] = A[(size_t)(row_base + khalf + k) * R_DIM + r0 + l16];
                bv[k] = (bf16_t)B[(size_t)(row_base + khalf + k) * C_DIM + c0 + l16];
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc);
        }
    } else {
        for (int ch = c_start + wid; ch < c_end; ch += (blockDim.x >> 5)) {
            int row_base = ch * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int rr = r0 + khalf + i;
                int cc = c0 + l16;
                float s = acc[i];
                for (int k = 0; k < 16; ++k) s = fmaf(from_act(A[(size_t)(row_base + k) * R_DIM + rr]),
                                                      from_act(B[(size_t)(row_base + k) * C_DIM + cc]), s);
                acc[i] = s;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        atomicAdd(&G_dst[(r0 + khalf + i) * C_DIM + (c0 + l16)], acc[i]);
    }
    (void)N_TILES;
}

// ============================================================================
// Kernel 14: Value/Win/f0/AuxEG/PolCtx + Pooling + Final RMSNorm Backward
// 1 WG = 64 threads = 1 board (sq = 0..63), strict FP32 residual & value head!
// ============================================================================
__global__ void k_o29n_val_final_rms_bwd(
    const float*          __restrict__ x_last,
    const float*          __restrict__ xf,
    const float*          __restrict__ finv,
    const float*          __restrict__ W_qat,
    const BoardCacheO29N* __restrict__ bcache,
    const HeadCacheO29N*  __restrict__ hcache,
    const float*          __restrict__ d_val,
    const float*          __restrict__ d_win,
    const float*          __restrict__ d_eg,
    const float*          __restrict__ d_pw2_eff,
    const float*          __restrict__ d_pb2_eff,
    const float*          __restrict__ d_xf_pol_aux, // [B, 64, 48] (FP32!)
    int B,
    float*                __restrict__ d_x_cur,      // [B, 64, 48] (FP32 output to blk5!)
    float*                __restrict__ d_g_ctx,      // [B, 6] (overwrites!)
    float*                __restrict__ d_ps,         // [B, 5] (overwrites!)
    float*                __restrict__ d_c24_mm,     // [B, 4] (overwrites!)
    float*                __restrict__ G
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int sq = threadIdx.x; // 0..63

    const BoardCacheO29N& bc = bcache[b];
    const HeadCacheO29N&  hc = hcache[b];

    __shared__ float s_dvpre[VAL_H];
    __shared__ float s_dvin[VAL_IN];
    __shared__ float s_dspol[2];
    __shared__ float s_dgctx[G_CTX];
    __shared__ float s_dps[PAT_FAMS];
    __shared__ float s_dxm[C];
    __shared__ float s_dxem[C];
    __shared__ float s_dxmx[C];
    __shared__ float s_xmx_cnt[2][C];

    if (sq < PAT_FAMS) s_dps[sq] = 0.0f;
    if (sq < G_CTX)    s_dgctx[sq] = 0.0f;
    if (sq < 2)        s_dspol[sq] = 0.0f;
    __syncthreads();

    // 1. Value + Win + f0 + AuxEG backward (thread 0 for tiny scalar reductions, threads 0..31 for VAL_H)
    const float dv_tot = d_val[b];
    const float dw_tot = d_win[b];
    const float de_tot = d_eg[b];
    const float dtanh  = dv_tot * 64.0f * (1.0f - hc.val_tanh_out * hc.val_tanh_out);
    const float d_f0   = dtanh * (1.0f / 64.0f);
    const float d_vv   = dtanh;

    if (sq == 0) {
        float eg12[12];
        for (int f = 0; f < 5; ++f) eg12[f] = bc.ps[f];
        for (int f = 0; f < 7; ++f) eg12[5 + f] = bc.eg7[f];

        float t_f0 = fminf(1.0f, fmaxf(0.0f, (bc.empties - 14.0f) * (1.0f / 28.0f)));
        const float* f0lo = W_qat + K_LAYOUT.desc[P_F0_LO].offset;
        const float* f0hi = W_qat + K_LAYOUT.desc[P_F0_HI].offset;
        for (int k = 0; k < 12; ++k) {
            atomicAdd(&G[K_LAYOUT.desc[P_F0_LO].offset + k], d_f0 * (1.0f - t_f0) * eg12[k]);
            atomicAdd(&G[K_LAYOUT.desc[P_F0_HI].offset + k], d_f0 * t_f0 * eg12[k]);
            if (k < 5) s_dps[k] += d_f0 * fmaf(t_f0, f0hi[k] - f0lo[k], f0lo[k]);
        }

        float t_eg = fminf(1.0f, fmaxf(0.0f, (bc.empties - 10.0f) * (1.0f / 16.0f)));
        const float* aelo = W_qat + K_LAYOUT.desc[P_AUX_EG_LO].offset;
        const float* aehi = W_qat + K_LAYOUT.desc[P_AUX_EG_HI].offset;
        if (de_tot != 0.0f) {
            for (int k = 0; k < 12; ++k) {
                atomicAdd(&G[K_LAYOUT.desc[P_AUX_EG_LO].offset + k], de_tot * (1.0f - t_eg) * eg12[k]);
                atomicAdd(&G[K_LAYOUT.desc[P_AUX_EG_HI].offset + k], de_tot * t_eg * eg12[k]);
                if (k < 5) s_dps[k] += de_tot * fmaf(t_eg, aehi[k] - aelo[k], aelo[k]);
            }
        }

        // val_b2, win_b2, val_skip, pol_b2
        const float* vsk = W_qat + K_LAYOUT.desc[P_VAL_SKIP].offset;
        float dpb2 = d_pb2_eff[b];
        for (int p = 0; p < N_PB; ++p) {
            float w = bc.pb6[p];
            if (w == 0.0f) continue;
            atomicAdd(&G[K_LAYOUT.desc[P_VAL_B2].offset + p], d_vv * w);
            atomicAdd(&G[K_LAYOUT.desc[P_WIN_B2].offset + p], dw_tot * w);
            atomicAdd(&G[K_LAYOUT.desc[P_POL_B2].offset + p], dpb2 * w);
            for (int f = 0; f < PAT_FAMS; ++f) {
                atomicAdd(&G[K_LAYOUT.desc[P_VAL_SKIP].offset + p * PAT_FAMS + f], d_vv * w * bc.ps[f]);
                s_dps[f] += d_vv * w * vsk[p * PAT_FAMS + f];
            }
        }
    }

    // val_w2, win_w2, val_film_g, val_ph_b, val_b1 -> s_dvpre[32]
    if (sq < VAL_H) {
        const float* vw2 = W_qat + K_LAYOUT.desc[P_VAL_W2].offset;
        const float* ww2 = W_qat + K_LAYOUT.desc[P_WIN_W2].offset;
        float dvh = 0.0f;
        float vh = hc.vh[sq];
        for (int p = 0; p < N_PB; ++p) {
            float w = bc.pb6[p];
            if (w == 0.0f) continue;
            atomicAdd(&G[K_LAYOUT.desc[P_VAL_W2].offset + p * VAL_H + sq], d_vv * w * vh);
            atomicAdd(&G[K_LAYOUT.desc[P_WIN_W2].offset + p * VAL_H + sq], dw_tot * w * vh);
            dvh = fmaf(d_vv * w, vw2[p * VAL_H + sq], dvh);
            dvh = fmaf(dw_tot * w, ww2[p * VAL_H + sq], dvh);
        }
        float dvf = dvh * o29n_dhswish(hc.vpre_film[sq]);
        const float* vfg = W_qat + K_LAYOUT.desc[P_VAL_FILM_G].offset;
        float g = 1.0f + bc.ph * vfg[sq] + bc.ph2 * vfg[VAL_H + sq];
        float dvpre = dvf * g;
        s_dvpre[sq] = dvpre;
        atomicAdd(&G[K_LAYOUT.desc[P_VAL_FILM_G].offset + sq],         dvf * hc.vpre_raw[sq] * bc.ph);
        atomicAdd(&G[K_LAYOUT.desc[P_VAL_FILM_G].offset + VAL_H + sq], dvf * hc.vpre_raw[sq] * bc.ph2);
        atomicAdd(&G[K_LAYOUT.desc[P_VAL_PH_B].offset + sq],           dvf * bc.ph);
        atomicAdd(&G[K_LAYOUT.desc[P_VAL_PH_B].offset + VAL_H + sq],   dvf * bc.ph2);
        atomicAdd(&G[K_LAYOUT.desc[P_VAL_B1].offset + sq],             dvpre);

        // pol_w2 & pol_ctx_w2 backward (POL_H == VAL_H == 32!)
        float dpw = d_pw2_eff[(size_t)b * POL_H + sq];
        for (int p = 0; p < POL_PB; ++p) {
            if (bc.pb6[p] != 0.0f) atomicAdd(&G[K_LAYOUT.desc[P_POL_W2].offset + p * POL_H + sq], dpw * bc.pb6[p]);
        }
        const float* ctxw = W_qat + K_LAYOUT.desc[P_POL_CTX_W2].offset + sq * 8;
        float sp8[8] = {hc.s_pol[0], hc.s_pol[1], bc.g_ctx[0], bc.g_ctx[1], bc.g_ctx[2], bc.g_ctx[3], bc.g_ctx[4], bc.g_ctx[5]};
        for (int k = 0; k < 8; ++k) {
            atomicAdd(&G[K_LAYOUT.desc[P_POL_CTX_W2].offset + sq * 8 + k], dpw * sp8[k]);
            if (k < 2) atomicAdd(&s_dspol[k], dpw * ctxw[k]);
            else       atomicAdd(&s_dgctx[k - 2], dpw * ctxw[k]);
        }
    }
    __syncthreads();

    // 2. val_w1 backward (d_val_w1[32, 177] & s_dvin[177])
    for (int k = sq; k < VAL_IN; k += 64) {
        float vin_k;
        if (k < C)             vin_k = hc.xm[k];
        else if (k < 2 * C)    vin_k = hc.xem[k - C];
        else if (k < 3 * C)    vin_k = hc.xmx[k - 2 * C];
        else {
            int j = k - 3 * C;
            if (j < 24)      vin_k = bc.glob24[j];
            else if (j < 29) vin_k = bc.ps[j - 24];
            else             vin_k = bc.c24_mm[j - 29];
        }
        float acc = 0.0f;
        const float* vw1 = W_qat + K_LAYOUT.desc[P_VAL_W1].offset;
        for (int h = 0; h < VAL_H; ++h) {
            float dvp = s_dvpre[h];
            atomicAdd(&G[K_LAYOUT.desc[P_VAL_W1].offset + h * VAL_IN + k], dvp * vin_k);
            acc = fmaf(dvp, vw1[h * VAL_IN + k], acc);
        }
        s_dvin[k] = acc;
    }
    __syncthreads();

    // 3. pol_xm_w1 backward + collect d_xm, d_xem, d_xmx, d_ps, d_c24_mm, d_g_ctx
    if (sq < C) {
        float dt0 = s_dspol[0] * (1.0f - hc.s_pol[0] * hc.s_pol[0]);
        float dt1 = s_dspol[1] * (1.0f - hc.s_pol[1] * hc.s_pol[1]);
        const float* xmw = W_qat + K_LAYOUT.desc[P_POL_XM_W1].offset;
        atomicAdd(&G[K_LAYOUT.desc[P_POL_XM_W1].offset + sq],     dt0 * hc.xm[sq]);
        atomicAdd(&G[K_LAYOUT.desc[P_POL_XM_W1].offset + C + sq], dt1 * hc.xm[sq]);
        s_dxm[sq]  = s_dvin[sq] + dt0 * xmw[sq] + dt1 * xmw[C + sq];
        s_dxem[sq] = s_dvin[C + sq];
        s_dxmx[sq] = s_dvin[2 * C + sq];
    }
    if (sq < PAT_FAMS) d_ps[(size_t)b * PAT_FAMS + sq] = s_dps[sq] + s_dvin[3 * C + 24 + sq];
    if (sq < 4)        d_c24_mm[(size_t)b * 4 + sq]    = s_dvin[3 * C + 29 + sq];
    if (sq < G_CTX)    d_g_ctx[(size_t)b * G_CTX + sq] = s_dgctx[sq];
    __syncthreads();

    // 4. Exact tie-splitting count for xmx = xf.amax(dim=1) + scatter into d_xf + Final RMSNorm bwd!
    const float* xfr  = xf           + ((size_t)b * 64 + sq) * C;
    const float* xlr  = x_last       + ((size_t)b * 64 + sq) * C;
    const float* dxfp = d_xf_pol_aux + ((size_t)b * 64 + sq) * C;
    float* dx_out     = d_x_cur      + ((size_t)b * 64 + sq) * C;

    const int wid  = sq >> 5;
    const int lane = sq & 31;
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float eq = (xfr[c] == hc.xmx[c]) ? 1.0f : 0.0f;
        float ws = o29n_wave32_sum(eq);
        if (lane == 0) s_xmx_cnt[wid][c] = ws;
    }
    __syncthreads();

    const float is_edge = (float)c_o29n_edge64[sq];
    const float inv = finv[(size_t)b * 64 + sq];
    const float* frg = W_qat + K_LAYOUT.desc[P_FINAL_RMS_G].offset;

    float dot_gx = 0.0f;
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float cnt = fmaxf(s_xmx_cnt[0][c] + s_xmx_cnt[1][c], 1.0f);
        float dmx = (xfr[c] == hc.xmx[c]) ? (s_dxmx[c] / cnt) : 0.0f;
        float dxf = dxfp[c] + s_dxm[c] * (1.0f / 64.0f) + s_dxem[c] * (is_edge * (1.0f / 28.0f)) + dmx;
        dot_gx = fmaf(dxf * frg[c], xlr[c], dot_gx);
    }

    const float coeff = inv * inv * inv * (1.0f / (float)C) * dot_gx;
    __shared__ float s_dfrg[2][C];
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float cnt = fmaxf(s_xmx_cnt[0][c] + s_xmx_cnt[1][c], 1.0f);
        float dmx = (xfr[c] == hc.xmx[c]) ? (s_dxmx[c] / cnt) : 0.0f;
        float dxf = dxfp[c] + s_dxm[c] * (1.0f / 64.0f) + s_dxem[c] * (is_edge * (1.0f / 28.0f)) + dmx;
        float xl  = xlr[c];
        dx_out[c] = dxf * frg[c] * inv - xl * coeff;
        float gw  = o29n_wave32_sum(dxf * xl * inv);
        if (lane == 0) s_dfrg[wid][c] = gw;
    }
    __syncthreads();
    if (sq < C) atomicAdd(&G[K_LAYOUT.desc[P_FINAL_RMS_G].offset + sq], s_dfrg[0][sq] + s_dfrg[1][sq]);
}

// ============================================================================
// Kernel 15: SE + Residual + Optional MidPosB Backward
// 1 WG = 64 threads = 1 board (sq = 0..63)
// ============================================================================
template <typename ActT>
__global__ void k_o29n_se_res_bwd(
    const ActT*           __restrict__ y_pw,
    const float*          __restrict__ se_sh_pre,
    const float*          __restrict__ se_gate,
    const float*          __restrict__ W_qat,
    const BoardCacheO29N* __restrict__ bcache,
    const float*          __restrict__ d_x_cur,
    int tick,
    int B,
    ActT*                 __restrict__ d_y_pw,
    float*                __restrict__ d_g_ctx,
    float*                __restrict__ G
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int sq   = threadIdx.x; // 0..63
    const int wid  = sq >> 5;
    const int lane = sq & 31;
    const int orb  = (int)c_o29n_orbit64[sq];
    const BoardCacheO29N& bc = bcache[b];

    const ActT*  yr  = y_pw    + ((size_t)b * 64 + sq) * C;
    const float* dxr = d_x_cur + ((size_t)b * 64 + sq) * C;
    ActT*        dyw = d_y_pw  + ((size_t)b * 64 + sq) * C;

    __shared__ float s_wsum_y[2][C];
    __shared__ float s_wsum_dg[2][C];
    __shared__ float s_dorb[ORBITS][C];

    if (tick == MID_TICK) {
        for (int i = sq; i < ORBITS * C; i += 64) s_dorb[i / C][i % C] = 0.0f;
        __syncthreads();
    }

    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float y = from_act(yr[c]);
        float d = dxr[c];
        float wy = o29n_wave32_sum(y);
        float wg = o29n_wave32_sum(d * y);
        if (lane == 0) {
            s_wsum_y[wid][c]  = wy;
            s_wsum_dg[wid][c] = wg;
        }
        if (tick == MID_TICK) atomicAdd(&s_dorb[orb][c], d);
    }
    __syncthreads();

    if (tick == MID_TICK) {
        for (int i = sq; i < ORBITS * C; i += 64) {
            int o = i / C, c = i % C;
            float v = s_dorb[o][c];
            atomicAdd(&G[K_LAYOUT.desc[P_MID_POS_B].offset + o * C + c], v);
            atomicAdd(&G[K_LAYOUT.desc[P_MID_POS_B].offset + (ORBITS + o) * C + c], v * bc.ph);
        }
    }

    __shared__ float s_in[SE_IN];
    __shared__ float s_sh[SE_R];
    __shared__ float s_dsh_pre[SE_R];
    __shared__ float s_dz2[C];
    __shared__ float s_gate[C];
    __shared__ float s_dym[C];

    if (sq < C) {
        s_in[sq] = (s_wsum_y[0][sq] + s_wsum_y[1][sq]) * (1.0f / 64.0f);
        float g  = se_gate[(size_t)b * C + sq];
        s_gate[sq] = g;
        float d_gate = 2.0f * (s_wsum_dg[0][sq] + s_wsum_dg[1][sq]);
        s_dz2[sq] = d_gate * g * (1.0f - g);
    } else if (sq < SE_IN) {
        int k = sq - C;
        s_in[sq] = (k == 0) ? bc.ph : ((k == 1) ? bc.ph2 : bc.g_ctx[k - 2]);
    }
    if (sq < SE_R) {
        s_sh[sq] = o29n_hswish(se_sh_pre[(size_t)b * SE_R + sq]);
    }
    __syncthreads();

    const int off_se1 = K_LAYOUT.desc[P_SE0_W1 + tick].offset;
    const int off_se2 = K_LAYOUT.desc[P_SE0_W2 + tick].offset;

    if (sq < C) {
        float dz2 = s_dz2[sq];
        #pragma unroll
        for (int r = 0; r < SE_R; ++r) atomicAdd(&G[off_se2 + sq * SE_R + r], dz2 * s_sh[r]);
    }
    if (sq < SE_R) {
        float dsh = 0.0f;
        for (int c = 0; c < C; ++c) dsh = fmaf(s_dz2[c], W_qat[off_se2 + c * SE_R + sq], dsh);
        s_dsh_pre[sq] = dsh * o29n_dhswish(se_sh_pre[(size_t)b * SE_R + sq]);
    }
    __syncthreads();

    if (sq < SE_IN) {
        float din = 0.0f;
        float in_v = s_in[sq];
        #pragma unroll
        for (int r = 0; r < SE_R; ++r) {
            float dsp = s_dsh_pre[r];
            atomicAdd(&G[off_se1 + r * SE_IN + sq], dsp * in_v);
            din = fmaf(dsp, W_qat[off_se1 + r * SE_IN + sq], din);
        }
        if (sq < C) s_dym[sq] = din * (1.0f / 64.0f);
        else if (sq >= C + 2) d_g_ctx[(size_t)b * G_CTX + (sq - C - 2)] += din;
    }
    __syncthreads();

    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        dyw[c] = to_act<ActT>(dxr[c] * (2.0f * s_gate[c]) + s_dym[c]);
    }
}

// ============================================================================
// Kernel 16a: Fused Recomputing PW1+HSwish+PW2 Backward for BF16 WMMA (C=48, PW_H=96!)
// ZERO [B,64,96] HBM traffic, 38.3 KB LDS, 4 waves/WG (128 thr), 0 VGPR spills!
// ============================================================================
__global__ void k_o29n_pw1_pw2_bwd_bf16(
    const bf16_t* __restrict__ u,
    const bf16_t* __restrict__ dy_pw,
    const float*  __restrict__ W_qat,
    const bf16_t* __restrict__ W_bf16,
    int tick,
    int M,
    bf16_t*       __restrict__ d_du,
    float*        __restrict__ G
) {
    __shared__ bf16_t s_w1[PW_H * C];
    __shared__ float  s_b1[PW_H];
    __shared__ bf16_t s_w2t[PW_H * C]; // transpose of pw2_w[C, PW_H] -> [PW_H, C]
    __shared__ bf16_t s_w1t[C * PW_H]; // transpose of pw1_w[PW_H, C] -> [C, PW_H]
    __shared__ union {
        struct {
            bf16_t u[32 * C];
            bf16_t dy[32 * C];
        } in;
        float du_f32[32 * C]; // Exact 6,144 B reuse (0 extra LDS!) for FP32 half_wg reduction!
    } s_io;
    __shared__ bf16_t s_h16[2][32 * 16];
    __shared__ bf16_t s_dhp16[2][32 * 16];

    const int off_w1 = K_LAYOUT.desc[blk_pid(tick, 5)].offset;
    const int off_b1 = K_LAYOUT.desc[blk_pid(tick, 6)].offset;
    const int off_w2 = K_LAYOUT.desc[blk_pid(tick, 7)].offset;
    const int off_b2 = K_LAYOUT.desc[blk_pid(tick, 8)].offset;

    for (int i = threadIdx.x; i < PW_H * C; i += blockDim.x) {
        bf16_t w1v = W_bf16[off_w1 + i];
        s_w1[i] = w1v;
        int m1 = i / C, c1 = i - m1 * C;
        s_w1t[c1 * PW_H + m1] = w1v;

        // pw2_w is [C, PW_H]: element i = c2 * PW_H + m2
        bf16_t w2v = W_bf16[off_w2 + i];
        int c2 = i / PW_H, m2 = i - c2 * PW_H;
        s_w2t[m2 * C + c2] = w2v;
    }
    for (int i = threadIdx.x; i < PW_H; i += blockDim.x) s_b1[i] = W_qat[off_b1 + i];
    __syncthreads();

    const int wave_in_wg = threadIdx.x >> 5; // 0..3
    const int half_wg    = wave_in_wg >> 1;  // 0 (nt=0,1,2) or 1 (nt=3,4,5)
    const int w2         = wave_in_wg & 1;   // 0 or 1 (2 x 16 = 32 rows; dW: 0=pw2_w, 1=pw1_w)
    const int lane       = threadIdx.x & 31;
    const int l16        = lane & 15;
    const int half       = lane >> 4;
    const int khalf      = half * 8;

    const int n_tiles32 = M / 32;
    const int t_start   = (n_tiles32 * blockIdx.x) / gridDim.x;
    const int t_end     = (n_tiles32 * (blockIdx.x + 1)) / gridDim.x;

    f32x8 acc_w[3][CK];
    #pragma unroll
    for (int s = 0; s < 3; ++s)
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) acc_w[s][ck] = {0,0,0,0,0,0,0,0};

    float b2_acc = 0.0f;
    float b1_acc[3] = {0.0f, 0.0f, 0.0f};
    const int tid   = threadIdx.x;
    const int b2_c  = (tid < 96) ? (tid % C) : 0;
    const int b2_k0 = (tid < 96) ? ((tid / C) * 16) : 0;
    const int b1_c  = tid & 15;
    const int b1_k0 = ((tid >> 4) & 3) * 8;

    for (int t = t_start; t < t_end; ++t) {
        const int row0 = t * 32 + w2 * 16;
        const int row  = row0 + l16;
        const int lrow = w2 * 16 + l16;

        bf16x8 uv[CK], yv[CK];
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            uv[ck] = *reinterpret_cast<const bf16x8*>(u     + (size_t)row * C + ck * 16 + khalf);
            yv[ck] = *reinterpret_cast<const bf16x8*>(dy_pw + (size_t)row * C + ck * 16 + khalf);
        }
        if (half_wg == 0) {
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                *reinterpret_cast<bf16x8*>(&s_io.in.u[lrow * C + ck * 16 + khalf])  = uv[ck];
                *reinterpret_cast<bf16x8*>(&s_io.in.dy[lrow * C + ck * 16 + khalf]) = yv[ck];
            }
        }
        f32x8 duv[CK] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};

        #pragma unroll
        for (int stg = 0; stg < 3; ++stg) {
            int nt = half_wg * 3 + stg;
            int n0 = nt * 16;
            f32x8 z_acc = {0,0,0,0,0,0,0,0}, d_acc = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                bf16x8 w1v = *reinterpret_cast<const bf16x8*>(s_w1  + (n0 + l16) * C + ck * 16 + khalf);
                bf16x8 w2v = *reinterpret_cast<const bf16x8*>(s_w2t + (n0 + l16) * C + ck * 16 + khalf);
                z_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w1v, uv[ck], z_acc);
                d_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w2v, yv[ck], d_acc);
            }
            bf16x8 hv, dhp;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float z = z_acc[i] + s_b1[n0 + khalf + i];
                hv[i]   = (bf16_t)o29n_hswish(z);
                dhp[i]  = (bf16_t)(d_acc[i] * o29n_dhswish(z));
            }
            *reinterpret_cast<bf16x8*>(&s_h16[half_wg][lrow * 16 + khalf])   = hv;
            *reinterpret_cast<bf16x8*>(&s_dhp16[half_wg][lrow * 16 + khalf]) = dhp;

            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                bf16x8 w1tv = *reinterpret_cast<const bf16x8*>(s_w1t + (ck * 16 + l16) * PW_H + n0 + khalf);
                duv[ck] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w1tv, dhp, duv[ck]);
            }

            __syncthreads();
            if (stg == 0 && tid < 96) {
                for (int k = 0; k < 16; ++k) b2_acc += (float)s_io.in.dy[(b2_k0 + k) * C + b2_c];
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) b1_acc[stg] += (float)s_dhp16[half_wg][(b1_k0 + k) * 16 + b1_c];

            const bf16_t* A_lds = (w2 == 0) ? s_h16[half_wg] : s_dhp16[half_wg];
            const bf16_t* B_lds = (w2 == 0) ? s_io.in.dy     : s_io.in.u;
            #pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                int k_base = sub * 16;
                bf16x8 av;
                #pragma unroll
                for (int k = 0; k < 8; ++k) av[k] = A_lds[(k_base + khalf + k) * 16 + l16];
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck) {
                    bf16x8 bv;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) bv[k] = B_lds[(k_base + khalf + k) * C + ck * 16 + l16];
                    acc_w[stg][ck] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc_w[stg][ck]);
                }
            }
            __syncthreads();
        }
        if (half_wg == 1) {
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                float* dst_f = &s_io.du_f32[lrow * C + ck * 16 + khalf];
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst_f[i] = duv[ck][i];
            }
        }
        __syncthreads();
        if (half_wg == 0) {
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                const float* src_f = &s_io.du_f32[lrow * C + ck * 16 + khalf];
                bf16x8 ov;
                #pragma unroll
                for (int i = 0; i < 8; ++i) ov[i] = (bf16_t)(duv[ck][i] + src_f[i]);
                *reinterpret_cast<bf16x8*>(d_du + (size_t)row * C + ck * 16 + khalf) = ov;
            }
        }
        __syncthreads();
    }

    // Write gradients:
    //   w2 == 0 -> pw2_w[C, PW_H]: acc_w[stg][ck][i] has m = nt*16+khalf+i, c = ck*16+l16!
    //   w2 == 1 -> pw1_w[PW_H, C]: acc_w[stg][ck][i] has m = nt*16+khalf+i, c = ck*16+l16!
    #pragma unroll
    for (int stg = 0; stg < 3; ++stg) {
        int nt = half_wg * 3 + stg;
        int m0 = nt * 16;
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            int cc = ck * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int mm = m0 + khalf + i;
                if (w2 == 0) atomicAdd(&G[off_w2 + cc * PW_H + mm], acc_w[stg][ck][i]);
                else         atomicAdd(&G[off_w1 + mm * C + cc],    acc_w[stg][ck][i]);
            }
        }
        atomicAdd(&G[off_b1 + m0 + b1_c], b1_acc[stg]);
    }
    if (tid < 96) atomicAdd(&G[off_b2 + b2_c], b2_acc);
}

// ============================================================================
// Kernel 16b: Exact FP32 PW1+HSwish+PW2 Backward (for --fp32 unit parity check)
// 1 thread per row for du + parallel reductions for dW/db (zero LDS pressure!)
// ============================================================================
__global__ void k_o29n_pw1_pw2_bwd_fp32_act(
    const float* __restrict__ u,
    const float* __restrict__ dy_pw,
    const float* __restrict__ W_qat,
    int tick,
    int M,
    float*       __restrict__ h_buf,   // [M, PW_H]
    float*       __restrict__ dhp_buf, // [M, PW_H]
    float*       __restrict__ d_du     // [M, C]
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    const float* w1 = W_qat + K_LAYOUT.desc[blk_pid(tick, 5)].offset;
    const float* b1 = W_qat + K_LAYOUT.desc[blk_pid(tick, 6)].offset;
    const float* w2 = W_qat + K_LAYOUT.desc[blk_pid(tick, 7)].offset;

    const float* ur  = u     + (size_t)row * C;
    const float* dyr = dy_pw + (size_t)row * C;
    float* hr        = h_buf   + (size_t)row * PW_H;
    float* dhpr      = dhp_buf + (size_t)row * PW_H;
    float* dur       = d_du    + (size_t)row * C;

    float du_loc[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) du_loc[c] = 0.0f;

    for (int m = 0; m < PW_H; ++m) {
        const float* w1r = w1 + m * C;
        float z = b1[m];
        float d = 0.0f;
        for (int c = 0; c < C; ++c) {
            z = fmaf(w1r[c], ur[c], z);
            d = fmaf(w2[c * PW_H + m], dyr[c], d);
        }
        float hv  = o29n_hswish(z);
        float dhp = d * o29n_dhswish(z);
        hr[m]   = hv;
        dhpr[m] = dhp;
        for (int c = 0; c < C; ++c) du_loc[c] = fmaf(w1r[c], dhp, du_loc[c]);
    }
    for (int c = 0; c < C; ++c) dur[c] = du_loc[c];
}

__global__ void k_o29n_pw1_pw2_bwd_fp32_bias(
    const float* __restrict__ dy_pw,
    const float* __restrict__ dhp_buf,
    int tick,
    int M,
    float*       __restrict__ G
) {
    const int off_b1 = K_LAYOUT.desc[blk_pid(tick, 6)].offset;
    const int off_b2 = K_LAYOUT.desc[blk_pid(tick, 8)].offset;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < PW_H) {
        float s = 0.0f;
        for (int r = 0; r < M; ++r) s += dhp_buf[(size_t)r * PW_H + tid];
        G[off_b1 + tid] += s;
    } else if (tid < PW_H + C) {
        int c = tid - PW_H;
        float s = 0.0f;
        for (int r = 0; r < M; ++r) s += dy_pw[(size_t)r * C + c];
        G[off_b2 + c] += s;
    }
}

// ============================================================================
// Kernel 17: Fused Block Spatial + FiLM + RMSNorm Backward (SYMMETRIC STENCIL!)
// 1 WG = 192 threads = 1 board (sq=0..63 x ck=0..2), 21.6 KB LDS, 0 spills!
// ============================================================================
template <typename ActT>
__global__ void k_o29n_spatial_bwd(
    const float*          __restrict__ x_in,
    const ActT*           __restrict__ pre_in,   // pre-hswish (pre*gamma+beta)
    const float*          __restrict__ inv_in,   // [B, 64]
    const ActT*           __restrict__ d_u_in,   // [B, 64, 48] from PW1
    const float*          __restrict__ d_x_skip, // [B, 64, 48] residual branch (FP32!)
    const float*          __restrict__ W_qat,
    const BoardCacheO29N* __restrict__ bcache,
    int tick,
    int B,
    float*                __restrict__ d_x_prev, // [B, 64, 48] FP32 output to prev block
    float*                __restrict__ G
) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int tx = threadIdx.x; // 0..191
    const int sq = tx & 63;
    const int ck = tx >> 6;
    const int r  = sq >> 3;
    const int c8 = sq & 7;
    const int c0 = ck * 16;

    __shared__ float s_xn[64 * C];
    __shared__ float s_dpre[64 * C];
    __shared__ float s_row[8 * C];
    __shared__ float s_col[8 * C];
    __shared__ float s_md[15 * C];
    __shared__ float s_ad[15 * C];
    __shared__ float s_gm[C];
    __shared__ float s_dot[64 * 3];

    const int off_rms   = K_LAYOUT.desc[P_TICK_RMS_G].offset + tick * C;
    const int off_tg    = K_LAYOUT.desc[P_TICK_G].offset     + tick * C;
    const int off_tb    = K_LAYOUT.desc[P_TICK_B].offset     + tick * C;
    const int off_dw_w  = K_LAYOUT.desc[blk_pid(tick, 0)].offset;
    const int off_ax_w  = K_LAYOUT.desc[blk_pid(tick, 1)].offset;
    const int off_dw_b  = K_LAYOUT.desc[blk_pid(tick, 2)].offset;
    const int off_ph_w  = K_LAYOUT.desc[blk_pid(tick, 3)].offset;
    const int off_film  = K_LAYOUT.desc[blk_pid(tick, 4)].offset;

    const float ph  = bcache[b].ph;
    const float ph2 = bcache[b].ph2;
    const float inv = inv_in[(size_t)b * 64 + sq];

    // 1. Recompute xn in LDS & compute dz = d_u * dhswish(pre_in) -> d_pre = dz * gamma
    const float* xr  = x_in   + ((size_t)b * 64 + sq) * C + c0;
    const ActT* prer = pre_in + ((size_t)b * 64 + sq) * C + c0;
    const ActT* dur  = d_u_in + ((size_t)b * 64 + sq) * C + c0;

    float xv[16], dzv[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int ch = c0 + i;
        float x = xr[i];
        xv[i] = x;
        s_xn[sq * C + ch] = x * inv * W_qat[off_rms + ch];

        float z  = from_act(prer[i]);
        float dz = from_act(dur[i]) * o29n_dhswish(z);
        dzv[i] = dz;
        float gamma = 1.0f + ph * W_qat[off_film + ch] + ph2 * W_qat[off_film + C + ch] + W_qat[off_tg + ch];
        s_dpre[sq * C + ch] = dz * gamma;
    }
    __syncthreads();

    // 2. Compute sums of s_xn (for exact pre_spatial -> d_gamma!) AND sums of s_dpre (for symmetric spatial bwd!)
    //    Wait: we can compute pre_spatial directly from s_xn, and simultaneously get d_dw_w, d_ax_w, d_gamma!
    //    Step 2a: sums of s_xn in s_row/s_col/s_gm/s_md/s_ad
    if (tx < C) {
        int ch = tx;
        float gm = 0.0f;
        for (int rr = 0; rr < 8; ++rr) {
            float rs = 0.0f, cs = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                rs += s_xn[(rr * 8 + kk) * C + ch];
                cs += s_xn[(kk * 8 + rr) * C + ch];
            }
            s_row[rr * C + ch] = rs * 0.125f;
            s_col[rr * C + ch] = cs * 0.125f;
            gm += rs;
        }
        s_gm[ch] = gm * (1.0f / 64.0f);
    }
    for (int idx = tx; idx < 15 * C; idx += 192) {
        int d  = idx / C;
        int ch = idx - d * C;
        int diff = d - 7;
        int c_lo = (diff < 0) ? -diff : 0;
        int c_hi = (diff > 0) ? (7 - diff) : 7;
        float ms = 0.0f;
        for (int cc = c_lo; cc <= c_hi; ++cc) ms += s_xn[((cc + diff) * 8 + cc) * C + ch];
        s_md[d * C + ch] = ms * 0.125f;

        int ac_lo = (d > 7) ? (d - 7) : 0;
        int ac_hi = (d < 7) ? d : 7;
        float as = 0.0f;
        for (int cc = ac_lo; cc <= ac_hi; ++cc) as += s_xn[((d - cc) * 8 + cc) * C + ch];
        s_ad[d * C + ch] = as * 0.125f;
    }
    __syncthreads();

    // Step 2b: Accumulate per-channel parameter gradients (1 thread per channel tx < C over all 64 squares!)
    //          Zero atomic contention within a board, 1 atomicAdd per board per channel!
    if (tx < C) {
        int ch = tx;
        float g_dw0 = 0.0f, g_dw1 = 0.0f, g_dw2 = 0.0f;
        float g_ax0 = 0.0f, g_ax1 = 0.0f, g_ax2 = 0.0f;
        float g_dwb = 0.0f, g_gam = 0.0f, g_bet = 0.0f;

        float dw0 = W_qat[off_dw_w + ch * 3 + 0];
        float dw1 = W_qat[off_dw_w + ch * 3 + 1];
        float dw2 = W_qat[off_dw_w + ch * 3 + 2];
        float ax0 = W_qat[off_ax_w + 0 * C + ch];
        float ax1 = W_qat[off_ax_w + 1 * C + ch];
        float ax2 = W_qat[off_ax_w + 2 * C + ch];
        float dwb = W_qat[off_dw_b + ch];
        float gm_v = s_gm[ch];
        float gamma = 1.0f + ph * W_qat[off_film + ch] + ph2 * W_qat[off_film + C + ch] + W_qat[off_tg + ch];
        float inv_gam = (fabsf(gamma) > 1e-12f) ? (1.0f / gamma) : 0.0f;

        for (int s = 0; s < 64; ++s) {
            int rr = s >> 3, cc = s & 7;
            float cen = s_xn[s * C + ch];
            float ort = 0.0f;
            if (rr > 0) ort += s_xn[(s - 8) * C + ch];
            if (rr < 7) ort += s_xn[(s + 8) * C + ch];
            if (cc > 0) ort += s_xn[(s - 1) * C + ch];
            if (cc < 7) ort += s_xn[(s + 1) * C + ch];
            float dg4 = 0.0f;
            if (rr > 0 && cc > 0) dg4 += s_xn[(s - 9) * C + ch];
            if (rr > 0 && cc < 7) dg4 += s_xn[(s - 7) * C + ch];
            if (rr < 7 && cc > 0) dg4 += s_xn[(s + 7) * C + ch];
            if (rr < 7 && cc < 7) dg4 += s_xn[(s + 9) * C + ch];
            float d_ax = s_md[(rr - cc + 7) * C + ch] + s_ad[(rr + cc) * C + ch];
            float rc_s = s_row[rr * C + ch] + s_col[cc * C + ch];

            float pre_sp = cen * dw0 + ort * dw1 + dg4 * dw2 + rc_s * ax0 + gm_v * ax1 + d_ax * ax2 + dwb;
            float dpre   = s_dpre[s * C + ch];
            // Wait: if gamma == 0, dz is NOT recoverable from dpre/gamma! Compute dz directly from pre_in & d_u_in!
            float z_s  = from_act(pre_in[((size_t)b * 64 + s) * C + ch]);
            float dz_s = from_act(d_u_in[((size_t)b * 64 + s) * C + ch]) * o29n_dhswish(z_s);

            g_dw0 = fmaf(dpre, cen,  g_dw0);
            g_dw1 = fmaf(dpre, ort,  g_dw1);
            g_dw2 = fmaf(dpre, dg4,  g_dw2);
            g_ax0 = fmaf(dpre, rc_s, g_ax0);
            g_ax1 = fmaf(dpre, gm_v, g_ax1);
            g_ax2 = fmaf(dpre, d_ax, g_ax2);
            g_dwb += dpre;
            g_gam = fmaf(dz_s, pre_sp, g_gam);
            g_bet += dz_s;
            (void)inv_gam;
        }
        atomicAdd(&G[off_dw_w + ch * 3 + 0], g_dw0);
        atomicAdd(&G[off_dw_w + ch * 3 + 1], g_dw1);
        atomicAdd(&G[off_dw_w + ch * 3 + 2], g_dw2);
        atomicAdd(&G[off_ax_w + 0 * C + ch], g_ax0);
        atomicAdd(&G[off_ax_w + 1 * C + ch], g_ax1);
        atomicAdd(&G[off_ax_w + 2 * C + ch], g_ax2);
        atomicAdd(&G[off_dw_b + ch],         g_dwb);
        atomicAdd(&G[off_film + ch],         g_gam * ph);
        atomicAdd(&G[off_film + C + ch],     g_gam * ph2);
        atomicAdd(&G[off_tg + ch],           g_gam);
        atomicAdd(&G[off_ph_w + ch],         g_bet * ph);
        atomicAdd(&G[off_ph_w + C + ch],     g_bet * ph2);
        atomicAdd(&G[off_tb + ch],           g_bet);
    }
    __syncthreads();

    // 3. Recompute Row/Col/Global/Main-Diag/Anti-Diag sums of s_dpre (SYMMETRIC STENCIL -> exact d_xn!)
    if (tx < C) {
        int ch = tx;
        float gm = 0.0f;
        for (int rr = 0; rr < 8; ++rr) {
            float rs = 0.0f, cs = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                rs += s_dpre[(rr * 8 + kk) * C + ch];
                cs += s_dpre[(kk * 8 + rr) * C + ch];
            }
            s_row[rr * C + ch] = rs * 0.125f;
            s_col[rr * C + ch] = cs * 0.125f;
            gm += rs;
        }
        s_gm[ch] = gm * (1.0f / 64.0f);
    }
    for (int idx = tx; idx < 15 * C; idx += 192) {
        int d  = idx / C;
        int ch = idx - d * C;
        int diff = d - 7;
        int c_lo = (diff < 0) ? -diff : 0;
        int c_hi = (diff > 0) ? (7 - diff) : 7;
        float ms = 0.0f;
        for (int cc = c_lo; cc <= c_hi; ++cc) ms += s_dpre[((cc + diff) * 8 + cc) * C + ch];
        s_md[d * C + ch] = ms * 0.125f;

        int ac_lo = (d > 7) ? (d - 7) : 0;
        int ac_hi = (d < 7) ? d : 7;
        float as = 0.0f;
        for (int cc = ac_lo; cc <= ac_hi; ++cc) as += s_dpre[((d - cc) * 8 + cc) * C + ch];
        s_ad[d * C + ch] = as * 0.125f;
    }
    __syncthreads();

    // 4. Compute d_xn[sq, c0..c0+15] via exact symmetric stencil, then backprop through RMSNorm + add d_x_skip!
    const int md_id = r - c8 + 7;
    const int ad_id = r + c8;
    float dxn_v[16];
    float part_dot = 0.0f;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int ch = c0 + i;
        float cen = s_dpre[sq * C + ch];
        float ort = 0.0f;
        if (r > 0)  ort += s_dpre[(sq - 8) * C + ch];
        if (r < 7)  ort += s_dpre[(sq + 8) * C + ch];
        if (c8 > 0) ort += s_dpre[(sq - 1) * C + ch];
        if (c8 < 7) ort += s_dpre[(sq + 1) * C + ch];
        float dg4 = 0.0f;
        if (r > 0 && c8 > 0) dg4 += s_dpre[(sq - 9) * C + ch];
        if (r > 0 && c8 < 7) dg4 += s_dpre[(sq - 7) * C + ch];
        if (r < 7 && c8 > 0) dg4 += s_dpre[(sq + 7) * C + ch];
        if (r < 7 && c8 < 7) dg4 += s_dpre[(sq + 9) * C + ch];

        float d_ax = s_md[md_id * C + ch] + s_ad[ad_id * C + ch];
        float rc_s = s_row[r * C + ch] + s_col[c8 * C + ch];
        float gm_v = s_gm[ch];

        float dxn = cen * W_qat[off_dw_w + ch * 3 + 0]
                  + ort * W_qat[off_dw_w + ch * 3 + 1]
                  + dg4 * W_qat[off_dw_w + ch * 3 + 2]
                  + rc_s * W_qat[off_ax_w + 0 * C + ch]
                  + gm_v * W_qat[off_ax_w + 1 * C + ch]
                  + d_ax * W_qat[off_ax_w + 2 * C + ch];
        dxn_v[i] = dxn;
        s_xn[sq * C + ch] = dxn * xv[i] * inv; // reuse s_xn for d_rms_g accumulation!
        part_dot = fmaf(dxn * W_qat[off_rms + ch], xv[i], part_dot);
    }
    s_dot[sq * 3 + ck] = part_dot;
    __syncthreads();

    float tot_dot = s_dot[sq * 3 + 0] + s_dot[sq * 3 + 1] + s_dot[sq * 3 + 2];
    float coeff = inv * inv * inv * (1.0f / (float)C) * tot_dot;

    const float* dxsk = d_x_skip + ((size_t)b * 64 + sq) * C + c0;
    float* dxpr       = d_x_prev + ((size_t)b * 64 + sq) * C + c0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int ch = c0 + i;
        dxpr[i] = dxn_v[i] * W_qat[off_rms + ch] * inv - xv[i] * coeff + dxsk[i];
    }

    if (tx < C) {
        int ch = tx;
        float g_rms = 0.0f;
        for (int s = 0; s < 64; ++s) g_rms += s_xn[s * C + ch];
        atomicAdd(&G[off_rms + ch], g_rms);
    }
}

// ============================================================================
// Kernel 18: Stem + Glob + 5-Family Pattern Backward
// 1 WG = 64 threads = 1 board (sq = 0..63)
// Produces d_stem_pre[B*64, 48] (for k_o29n_linear_bwd_dw -> d_stem_w) and
// accumulates stem_{pat_g,pos_b,ph_w,q_g}, glob_w, and pat_{c24,edge,row2,d8,d7}!
// ============================================================================
template <typename ActT>
__global__ void k_o29n_stem_pat_glob_bwd(
    const ActT*           __restrict__ stem_pre,
    const float*          __restrict__ d_x0,
    const float*          __restrict__ W_qat,
    const BoardCacheO29N* __restrict__ bcache,
    const float*          __restrict__ d_g_ctx,
    const float*          __restrict__ d_ps,
    const float*          __restrict__ d_c24_mm,
    int B,
    ActT*                 __restrict__ d_stem_pre_out, // [B*64, 48]
    float*                __restrict__ G
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int sq   = threadIdx.x; // 0..63
    const int wid  = sq >> 5;
    const int lane = sq & 31;
    const int orb  = (int)c_o29n_orbit64[sq];
    const int q    = ((sq >> 3) >= 4 ? 2 : 0) + ((sq & 7) >= 4 ? 1 : 0);

    const BoardCacheO29N& bc = bcache[b];
    const float ph  = bc.ph;
    const float ph2 = bc.ph2;
    const float q14 = bc.q24_sum[q];
    const float q15 = bc.q24_max[q];

    const ActT*  spr = stem_pre + ((size_t)b * 64 + sq) * C;
    const float* dxr = d_x0     + ((size_t)b * 64 + sq) * C;
    ActT*        dsp = d_stem_pre_out + ((size_t)b * 64 + sq) * C;

    const float* spg = W_qat + K_LAYOUT.desc[P_STEM_PAT_G].offset;
    const float* sqg = W_qat + K_LAYOUT.desc[P_STEM_Q_G].offset;

    __shared__ float s_dsp_sum[2][C];
    __shared__ float s_dq14_w[2][C];
    __shared__ float s_dq15_w[2][C];
    __shared__ float s_dorb[ORBITS][C];
    __shared__ float s_dq14_q[4];
    __shared__ float s_dq15_q[4];
    __shared__ float s_dptot[2];

    for (int i = sq; i < ORBITS * C; i += 64) s_dorb[i / C][i % C] = 0.0f;
    if (sq < 4) { s_dq14_q[sq] = 0.0f; s_dq15_q[sq] = 0.0f; }
    __syncthreads();

    float d_ptot_sq = 0.0f;
    float d_q14_sq  = 0.0f;
    float d_q15_sq  = 0.0f;

    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float dz = dxr[c] * o29n_dhswish(from_act(spr[c]));
        dsp[c] = to_act<ActT>(dz);

        d_ptot_sq = fmaf(dz, spg[c], d_ptot_sq);
        d_q14_sq  = fmaf(dz, sqg[c], d_q14_sq);
        d_q15_sq  = fmaf(dz, sqg[C + c], d_q15_sq);

        float w_dz  = o29n_wave32_sum(dz);
        float w_q14 = o29n_wave32_sum(dz * q14);
        float w_q15 = o29n_wave32_sum(dz * q15);
        if (lane == 0) {
            s_dsp_sum[wid][c] = w_dz;
            s_dq14_w[wid][c]  = w_q14;
            s_dq15_w[wid][c]  = w_q15;
        }
        atomicAdd(&s_dorb[orb][c], dz);
    }

    float w_pt = o29n_wave32_sum(d_ptot_sq);
    if (lane == 0) s_dptot[wid] = w_pt;
    atomicAdd(&s_dq14_q[q], d_q14_sq);
    atomicAdd(&s_dq15_q[q], d_q15_sq);
    __syncthreads();

    if (sq < C) {
        float dz_tot = s_dsp_sum[0][sq] + s_dsp_sum[1][sq];
        atomicAdd(&G[K_LAYOUT.desc[P_STEM_PAT_G].offset + sq],     dz_tot * bc.pat_tot);
        atomicAdd(&G[K_LAYOUT.desc[P_STEM_PH_W].offset  + sq],     dz_tot * ph);
        atomicAdd(&G[K_LAYOUT.desc[P_STEM_PH_W].offset  + C + sq], dz_tot * ph2);
        atomicAdd(&G[K_LAYOUT.desc[P_STEM_Q_G].offset   + sq],     s_dq14_w[0][sq] + s_dq14_w[1][sq]);
        atomicAdd(&G[K_LAYOUT.desc[P_STEM_Q_G].offset   + C + sq], s_dq15_w[0][sq] + s_dq15_w[1][sq]);
    }
    for (int i = sq; i < ORBITS * C; i += 64) {
        int o = i / C, c = i % C;
        atomicAdd(&G[K_LAYOUT.desc[P_STEM_POS_B].offset + o * C + c], s_dorb[o][c]);
    }

    // Glob_w backward (32 threads -> 32 cols of aux32!)
    __shared__ float s_daux[32];
    if (sq < 32) {
        float aux_v;
        if (sq < 24)      aux_v = bc.glob24[sq];
        else if (sq < 29) aux_v = bc.ps[sq - 24];
        else if (sq == 29) aux_v = bc.c24_mm[0];
        else if (sq == 30) aux_v = bc.c24_mm[1];
        else              aux_v = ph2;

        const float* gw = W_qat + K_LAYOUT.desc[P_GLOB_W].offset;
        float da = 0.0f;
        #pragma unroll
        for (int g = 0; g < G_CTX; ++g) {
            float gc = bc.g_ctx[g];
            float dt = d_g_ctx[(size_t)b * G_CTX + g] * (1.0f - gc * gc);
            atomicAdd(&G[K_LAYOUT.desc[P_GLOB_W].offset + g * 32 + sq], dt * aux_v);
            da = fmaf(dt, gw[g * 32 + sq], da);
        }
        s_daux[sq] = da;
    }
    __syncthreads();

    // Pattern backward (thread 0 resolves exact tie-splitting across 4 quadrants & scatters 22 instances)
    if (sq == 0) {
        float d_ptot = s_dptot[0] + s_dptot[1];
        float dps[5];
        for (int f = 0; f < 5; ++f) dps[f] = d_ps[(size_t)b * 5 + f] + d_ptot + s_daux[24 + f];

        float dc24_smx = d_c24_mm[(size_t)b * 4 + 0] + s_daux[29];
        float dc24_smn = d_c24_mm[(size_t)b * 4 + 1] + s_daux[30];
        float dc24_mmx = d_c24_mm[(size_t)b * 4 + 2];
        float dc24_mmn = d_c24_mm[(size_t)b * 4 + 3];

        // Exact tie-splitting for max/min over 4 quadrants
        int n_smx = 0, n_smn = 0, n_mmx = 0, n_mmn = 0;
        for (int qq = 0; qq < 4; ++qq) {
            if (bc.q24_sum[qq] == bc.c24_mm[0]) ++n_smx;
            if (bc.q24_sum[qq] == bc.c24_mm[1]) ++n_smn;
            if (bc.q24_max[qq] == bc.c24_mm[2]) ++n_mmx;
            if (bc.q24_max[qq] == bc.c24_mm[3]) ++n_mmn;
        }
        float d_qs[4], d_qm[4];
        for (int qq = 0; qq < 4; ++qq) {
            d_qs[qq] = s_dq14_q[qq] + dps[0]
                     + ((bc.q24_sum[qq] == bc.c24_mm[0]) ? (dc24_smx / (float)n_smx) : 0.0f)
                     + ((bc.q24_sum[qq] == bc.c24_mm[1]) ? (dc24_smn / (float)n_smn) : 0.0f);
            d_qm[qq] = s_dq15_q[qq]
                     + ((bc.q24_max[qq] == bc.c24_mm[2]) ? (dc24_mmx / (float)n_mmx) : 0.0f)
                     + ((bc.q24_max[qq] == bc.c24_mm[3]) ? (dc24_mmn / (float)n_mmn) : 0.0f);
        }

        // Scatter to all 22 pattern instances
        float dpv[22];
        for (int qq = 0; qq < 4; ++qq) {
            float h = bc.pv[qq];
            float v = bc.pv[qq + 4];
            float gh = (h > v) ? d_qm[qq] : ((h == v) ? 0.5f * d_qm[qq] : 0.0f);
            float gv = (v > h) ? d_qm[qq] : ((h == v) ? 0.5f * d_qm[qq] : 0.0f);
            dpv[qq]     = d_qs[qq] + gh;
            dpv[qq + 4] = d_qs[qq] + gv;
        }
        for (int i = 8;  i < 12; ++i) dpv[i] = dps[1];
        for (int i = 12; i < 16; ++i) dpv[i] = dps[2];
        for (int i = 16; i < 18; ++i) dpv[i] = dps[3];
        for (int i = 18; i < 22; ++i) dpv[i] = dps[4];

#ifdef O29P_MODE
        float d_sc_fam[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int inst = 0; inst < 22; ++inst) {
            int fam = (inst < 8) ? 0 : ((inst < 12) ? 1 : ((inst < 16) ? 2 : ((inst < 18) ? 3 : 4)));
            d_sc_fam[fam] += dpv[inst] * bc.pv_raw[inst];
            int8_t sgn = bc.pat_sgn[inst];
            if (sgn == 0) continue;
            float d_raw = dpv[inst] * bc.pat_sc[fam] * (float)sgn;
            int base_off = (fam == 0) ? K_LAYOUT.desc[P_PAT_C24].offset
                         : ((fam == 1) ? K_LAYOUT.desc[P_PAT_EDGE].offset
                         : ((fam == 2) ? K_LAYOUT.desc[P_PAT_ROW2].offset
                         : ((fam == 3) ? K_LAYOUT.desc[P_PAT_D8].offset
                                       : K_LAYOUT.desc[P_PAT_D7].offset)));
            atomicAdd(&G[base_off + bc.pat_idx[inst]], d_raw);
            if (fam == 0)      atomicAdd(&G[K_LAYOUT.desc[P_PAT_C24_DELTA].offset + bc.pat_idx[inst]], d_raw * bc.dt_ph);
            else if (fam == 4) atomicAdd(&G[K_LAYOUT.desc[P_PAT_D7_DELTA].offset  + bc.pat_idx[inst]], d_raw * bc.dt_ph);
        }
        const int off_pf = K_LAYOUT.desc[P_PAT_FILM].offset;
        for (int f = 0; f < 5; ++f) {
            atomicAdd(&G[off_pf + f],     d_sc_fam[f] * ph);
            atomicAdd(&G[off_pf + 5 + f], d_sc_fam[f] * ph2);
        }
#else
        for (int inst = 0; inst < 22; ++inst) {
            int8_t sgn = bc.pat_sgn[inst];
            if (sgn == 0) continue;
            int fam = (inst < 8) ? 0 : ((inst < 12) ? 1 : ((inst < 16) ? 2 : ((inst < 18) ? 3 : 4)));
            int base_off = (fam == 0) ? K_LAYOUT.desc[P_PAT_C24].offset
                         : ((fam == 1) ? K_LAYOUT.desc[P_PAT_EDGE].offset
                         : ((fam == 2) ? K_LAYOUT.desc[P_PAT_ROW2].offset
                         : ((fam == 3) ? K_LAYOUT.desc[P_PAT_D8].offset
                                       : K_LAYOUT.desc[P_PAT_D7].offset)));
            atomicAdd(&G[base_off + bc.pat_idx[inst]], dpv[inst] * (float)sgn);
        }
#endif
    }
}

// ============================================================================
// Device Workspace & Orchestrator (Clean Single-Call Forward / Forward+Backward)
// ============================================================================
inline void init_o29n_device_constants() {
    DevTensorMeta h_tm[N_TENSORS];
    DevLsqNf4Meta h_lm[N_LSQ_MATS];
    int lsq_idx = 0;
    for (int i = 0; i < N_TENSORS; ++i) {
        const auto& d = K_LAYOUT.desc[i];
        int nr = (d.ndim == 3) ? (d.d0 * d.d1) : ((d.ndim == 2) ? d.d0 : 1);
        int rl = (d.ndim == 3) ? d.d2          : ((d.ndim == 2) ? d.d1 : d.d0);
        int psc_off = (d.paired_sc >= 0) ? K_LAYOUT.desc[d.paired_sc].offset : -1;
        h_tm[i] = {d.offset, d.numel, nr, rl, (int)d.quant, psc_off};
        if (d.quant == QuantKind::LSQ_NF4) {
            h_lm[lsq_idx++] = {d.offset, psc_off, nr, rl};
        }
    }
    O29N_HIP_CHK(hipMemcpyToSymbol(HIP_SYMBOL(c_o29n_tmeta),    h_tm, sizeof(h_tm)));
    O29N_HIP_CHK(hipMemcpyToSymbol(HIP_SYMBOL(c_o29n_lsq_meta), h_lm, sizeof(h_lm)));
}

struct O29NDeviceWorkspace {
    int max_B = 0;
    bool fp32_mode = false;

    // Parameters & Gradients (flat 85,642 FP32 floats)
    float*  d_W      = nullptr;
    float*  d_W_qat  = nullptr;
    bf16_t* d_W_bf16 = nullptr;
    float*  d_G      = nullptr;
    float*  d_EMA    = nullptr;

    // Precomputed per-board caches
    BoardCacheO29N* d_bcache = nullptr;
    HeadCacheO29N*  d_hcache = nullptr;

    // Activations: residual stream (d_x[0..6], d_xf) is ALWAYS FP32 (matching PyTorch autocast(bf16)!);
    // WMMA inputs/outputs (pl16, stem_pre, u, sp_pre, y_pw, pol_*, aux_pre) use bf16_t or float!
    void*  d_pl16      = nullptr; // [max_B, 64, 16]
    void*  d_stem_pre  = nullptr; // [max_B, 64, 48]
    float* d_x[7]      = {};      // x[0..6]: [max_B, 64, 48] (FP32!)
    void*  d_u[6]      = {};      // spatial post-hswish: [max_B, 64, 48]
    void*  d_sp_pre[6] = {};      // spatial pre-hswish:  [max_B, 64, 48]
    void*  d_y_pw[6]   = {};      // PW2 output pre-SE:   [max_B, 64, 48]
    float* d_sp_inv[6] = {};      // [max_B, 64]
    float* d_se_sh[6]  = {};      // [max_B, 4]
    float* d_se_g[6]   = {};      // [max_B, 48]

    float* d_xf        = nullptr; // [max_B, 64, 48] (FP32!)
    float* d_finv      = nullptr; // [max_B, 64]
    void*  d_pol_p1    = nullptr; // [max_B, 64, 32]
    void*  d_pol_pre   = nullptr; // [max_B, 64, 32]
    void*  d_aux_pre   = nullptr; // [max_B, 64, 32]

    // Outputs
    float* d_out_val    = nullptr; // [max_B]
    float* d_out_win    = nullptr; // [max_B]
    float* d_out_pol    = nullptr; // [max_B, 64]
    float* d_out_aux_eg = nullptr; // [max_B]
    float* d_out_q_sq   = nullptr; // [max_B, 64]
    float* d_out_w_sq   = nullptr; // [max_B, 64]

    // Backward scratch
    float* d_loss_denoms = nullptr; // [4]
    float* d_loss_acc    = nullptr; // [8]
    float* d_dval        = nullptr; // [max_B]
    float* d_dwin        = nullptr; // [max_B]
    float* d_dpol        = nullptr; // [max_B, 64]
    float* d_deg         = nullptr; // [max_B]
    float* d_dq_sq       = nullptr; // [max_B, 64]
    float* d_dw_sq       = nullptr; // [max_B, 64]
    float* d_dpw2_eff    = nullptr; // [max_B, 32]
    float* d_dpb2_eff    = nullptr; // [max_B]
    float* d_dg_ctx      = nullptr; // [max_B, 6]
    float* d_dps         = nullptr; // [max_B, 5]
    float* d_dc24_mm     = nullptr; // [max_B, 4]
    void*  d_dpol_p1     = nullptr; // [max_B, 64, 32]
    void*  d_daux_pre    = nullptr; // [max_B, 64, 32]
    float* d_dx_a        = nullptr; // [max_B, 64, 48] ping-pong (FP32!)
    float* d_dx_b        = nullptr; // [max_B, 64, 48] ping-pong (FP32!)
    void*  d_dy_pw       = nullptr; // [max_B, 64, 48]
    void*  d_du          = nullptr; // [max_B, 64, 48]
    float* d_fp32_h_buf  = nullptr; // [max_B, 64, 96] (only when fp32_mode)
    float* d_fp32_dhp    = nullptr; // [max_B, 64, 96] (only when fp32_mode)

    void alloc(int B_max, bool use_fp32 = false) {
        free_all();
        max_B = B_max;
        fp32_mode = use_fp32;
        const size_t esz = use_fp32 ? sizeof(float) : sizeof(bf16_t);
        const size_t M   = (size_t)B_max * 64;

        init_o29n_device_constants();

        O29N_HIP_CHK(hipMalloc(&d_W,      TOTAL_PARAM_FLOATS * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_W_qat,  TOTAL_PARAM_FLOATS * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_W_bf16, TOTAL_PARAM_FLOATS * sizeof(bf16_t)));
        O29N_HIP_CHK(hipMalloc(&d_G,      TOTAL_PARAM_FLOATS * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_EMA,    TOTAL_PARAM_FLOATS * sizeof(float)));

        O29N_HIP_CHK(hipMalloc(&d_bcache, (size_t)B_max * sizeof(BoardCacheO29N)));
        O29N_HIP_CHK(hipMalloc(&d_hcache, (size_t)B_max * sizeof(HeadCacheO29N)));

        O29N_HIP_CHK(hipMalloc(&d_pl16,     M * C_IN * esz));
        O29N_HIP_CHK(hipMalloc(&d_stem_pre, M * C    * esz));
        for (int i = 0; i < 7; ++i) O29N_HIP_CHK(hipMalloc(&d_x[i], M * C * sizeof(float)));
        for (int i = 0; i < 6; ++i) {
            O29N_HIP_CHK(hipMalloc(&d_u[i],      M * C * esz));
            O29N_HIP_CHK(hipMalloc(&d_sp_pre[i], M * C * esz));
            O29N_HIP_CHK(hipMalloc(&d_y_pw[i],   M * C * esz));
            O29N_HIP_CHK(hipMalloc(&d_sp_inv[i], M * sizeof(float)));
            O29N_HIP_CHK(hipMalloc(&d_se_sh[i],  (size_t)B_max * SE_R * sizeof(float)));
            O29N_HIP_CHK(hipMalloc(&d_se_g[i],   (size_t)B_max * C    * sizeof(float)));
        }

        O29N_HIP_CHK(hipMalloc(&d_xf,      M * C        * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_finv,    M * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_pol_p1,  M * POL_H    * esz));
        O29N_HIP_CHK(hipMalloc(&d_pol_pre, M * POL_H    * esz));
        O29N_HIP_CHK(hipMalloc(&d_aux_pre, M * AUX_QW_H * esz));

        O29N_HIP_CHK(hipMalloc(&d_out_val,    (size_t)B_max * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_out_win,    (size_t)B_max * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_out_pol,    M * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_out_aux_eg, (size_t)B_max * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_out_q_sq,   M * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_out_w_sq,   M * sizeof(float)));

        O29N_HIP_CHK(hipMalloc(&d_loss_denoms, 4 * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_loss_acc,    8 * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dval,      (size_t)B_max * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dwin,      (size_t)B_max * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dpol,      M * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_deg,       (size_t)B_max * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dq_sq,     M * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dw_sq,     M * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dpw2_eff,  (size_t)B_max * POL_H * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dpb2_eff,  (size_t)B_max * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dg_ctx,    (size_t)B_max * G_CTX * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dps,       (size_t)B_max * PAT_FAMS * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dc24_mm,   (size_t)B_max * 4 * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dpol_p1,   M * POL_H    * esz));
        O29N_HIP_CHK(hipMalloc(&d_daux_pre,  M * AUX_QW_H * esz));
        O29N_HIP_CHK(hipMalloc(&d_dx_a,      M * C * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dx_b,      M * C * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_dy_pw,     M * C * esz));
        O29N_HIP_CHK(hipMalloc(&d_du,        M * C * esz));
        if (use_fp32) {
            O29N_HIP_CHK(hipMalloc(&d_fp32_h_buf, M * PW_H * sizeof(float)));
            O29N_HIP_CHK(hipMalloc(&d_fp32_dhp,   M * PW_H * sizeof(float)));
        }
    }

    void free_all() {
        auto f = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        f(d_W); f(d_W_qat); f(d_W_bf16); f(d_G); f(d_EMA);
        f(d_bcache); f(d_hcache);
        f(d_pl16); f(d_stem_pre);
        for (int i = 0; i < 7; ++i) f(d_x[i]);
        for (int i = 0; i < 6; ++i) {
            f(d_u[i]); f(d_sp_pre[i]); f(d_y_pw[i]); f(d_sp_inv[i]); f(d_se_sh[i]); f(d_se_g[i]);
        }
        f(d_xf); f(d_finv); f(d_pol_p1); f(d_pol_pre); f(d_aux_pre);
        f(d_out_val); f(d_out_win); f(d_out_pol); f(d_out_aux_eg); f(d_out_q_sq); f(d_out_w_sq);
        f(d_loss_denoms); f(d_loss_acc);
        f(d_dval); f(d_dwin); f(d_dpol); f(d_deg); f(d_dq_sq); f(d_dw_sq);
        f(d_dpw2_eff); f(d_dpb2_eff); f(d_dg_ctx); f(d_dps); f(d_dc24_mm);
        f(d_dpol_p1); f(d_daux_pre); f(d_dx_a); f(d_dx_b); f(d_dy_pw); f(d_du);
        f(d_fp32_h_buf); f(d_fp32_dhp);
        max_B = 0;
    }
    ~O29NDeviceWorkspace() { free_all(); }

    template <typename ActT>
    void launch_forward_impl(
        const O29NBatchView& d_batch,
        const float* W_src, // d_W (train) or d_EMA (eval)
        int do_qat,
        int use_aux_qw,
        hipStream_t stream
    ) {
        const int B_tot = d_batch.B_tot();
        const int M = B_tot * 64;
        const int n_waves_16 = (M + 15) / 16;

        hipLaunchKernelGGL(k_o29n_quantize_params, dim3(N_TENSORS), dim3(256), 0, stream,
                           W_src, d_W_qat, d_W_bf16, do_qat, d_loss_denoms, d_loss_acc);

        hipLaunchKernelGGL(k_o29n_prep_batch<ActT>, dim3((B_tot + 7) / 8), dim3(256), 0, stream,
                           d_batch.P, d_batch.O, d_batch.sym, d_batch.flags, d_batch.move,
                           d_batch.t_pol, d_batch.q_soft, d_W_qat,
                           d_batch.B_main, d_batch.B_sq, B_tot,
                           (ActT*)d_pl16, d_bcache, d_loss_denoms);

        hipLaunchKernelGGL(k_o29n_stem_fwd<ActT>, dim3((n_waves_16 + 7) / 8), dim3(256), 0, stream,
                           (const ActT*)d_pl16, d_W_qat, d_W_bf16, d_bcache, B_tot,
                           (ActT*)d_stem_pre, d_x[0]);

        for (int t = 0; t < N_TICKS; ++t) {
            hipLaunchKernelGGL(k_o29n_spatial_fwd<ActT>, dim3(B_tot), dim3(192), 0, stream,
                               d_x[t], d_W_qat, d_bcache, t, B_tot,
                               (ActT*)d_u[t], (ActT*)d_sp_pre[t], d_sp_inv[t]);

            int n_pw_wg = ((M + 511) / 512);
            hipLaunchKernelGGL(k_o29n_pw1_pw2_fwd<ActT>, dim3(n_pw_wg), dim3(256), 0, stream,
                               (const ActT*)d_u[t], d_W_qat, d_W_bf16, t, M, (ActT*)d_y_pw[t]);

            hipLaunchKernelGGL(k_o29n_se_res_fwd<ActT>, dim3(B_tot), dim3(64), 0, stream,
                               d_x[t], (const ActT*)d_y_pw[t], d_W_qat, d_bcache, t, B_tot,
                               d_x[t + 1], d_se_sh[t], d_se_g[t]);
        }

        hipLaunchKernelGGL(k_o29n_final_rms_val_fwd, dim3(B_tot), dim3(64), 0, stream,
                           d_x[N_TICKS], d_W_qat, d_bcache, B_tot,
                           d_xf, d_finv, d_hcache, d_out_val, d_out_win, d_out_aux_eg);

        hipLaunchKernelGGL(k_o29n_pol_auxqw_fwd<ActT>, dim3((n_waves_16 + 7) / 8), dim3(256), 0, stream,
                           d_xf, d_W_qat, d_W_bf16, d_bcache, d_hcache, B_tot, use_aux_qw,
                           (ActT*)d_pol_p1, (ActT*)d_pol_pre, d_out_pol,
                           (ActT*)d_aux_pre, d_out_q_sq, d_out_w_sq);
    }

    template <typename ActT>
    void launch_backward_impl(
        const O29NBatchView& d_batch,
        const O29NLossConfig& lcfg,
        int do_qat,
        hipStream_t stream
    ) {
        const int B_tot = d_batch.B_tot();
        const int M = B_tot * 64;
        const int n_waves_16 = (M + 15) / 16;
        const int dw_grid_x  = (B_tot >= 512) ? 64 : ((B_tot >= 64) ? 16 : 4);

        O29N_HIP_CHK(hipMemsetAsync(d_G, 0, TOTAL_PARAM_FLOATS * sizeof(float), stream));

        // 1. Loss + Head Gradients
        hipLaunchKernelGGL(k_o29n_loss_bwd, dim3((B_tot + 7) / 8), dim3(256), 0, stream,
                           d_bcache, d_batch.y_val, d_batch.w_val, d_batch.w_pol, d_batch.w_eg,
                           d_batch.t_val, d_batch.t_val_w, d_batch.t_win,
                           d_out_val, d_out_win, d_out_pol, d_out_aux_eg, d_out_q_sq, d_out_w_sq,
                           d_loss_denoms, d_batch.B_main, d_batch.B_sq, d_batch.B_anc, lcfg,
                           d_dval, d_dwin, d_dpol, d_deg, d_dq_sq, d_dw_sq, d_loss_acc);

        // 2. Policy + AuxQW Backward
        hipLaunchKernelGGL(k_o29n_pol_auxqw_bwd_prep<ActT>, dim3(B_tot), dim3(64), 0, stream,
                           (const ActT*)d_pol_p1, (const ActT*)d_pol_pre, (const ActT*)d_aux_pre,
                           d_W_qat, d_bcache, d_hcache, d_dpol, d_dq_sq, d_dw_sq, B_tot, lcfg.use_aux_qw,
                           (ActT*)d_dpol_p1, (ActT*)d_daux_pre, d_dpw2_eff, d_dpb2_eff, d_G);

        hipLaunchKernelGGL((k_o29n_linear_bwd_dx<ActT, POL_H, C, false>),
                           dim3((n_waves_16 + 7) / 8), dim3(256), 0, stream,
                           (const ActT*)d_dpol_p1, d_W_qat, d_W_bf16,
                           K_LAYOUT.desc[P_POL_W1].offset, M, d_dx_b);

        hipLaunchKernelGGL((k_o29n_linear_bwd_dw<ActT, float, POL_H, C>),
                           dim3(dw_grid_x, (POL_H / 16) * (C / 16)), dim3(128), 0, stream,
                           (const ActT*)d_dpol_p1, d_xf, M,
                           d_G + K_LAYOUT.desc[P_POL_W1].offset);

        if (lcfg.use_aux_qw) {
            hipLaunchKernelGGL((k_o29n_linear_bwd_dx<ActT, AUX_QW_H, C, true>),
                               dim3((n_waves_16 + 7) / 8), dim3(256), 0, stream,
                               (const ActT*)d_daux_pre, d_W_qat, d_W_bf16,
                               K_LAYOUT.desc[P_AUX_QW_FC1_W].offset, M, d_dx_b);

            hipLaunchKernelGGL((k_o29n_linear_bwd_dw<ActT, float, AUX_QW_H, C>),
                               dim3(dw_grid_x, (AUX_QW_H / 16) * (C / 16)), dim3(128), 0, stream,
                               (const ActT*)d_daux_pre, d_xf, M,
                               d_G + K_LAYOUT.desc[P_AUX_QW_FC1_W].offset);
        }

        // 3. Value/Win/f0/AuxEG + Pooling + Final RMSNorm Backward -> writes FP32 d_dx_a!
        hipLaunchKernelGGL(k_o29n_val_final_rms_bwd, dim3(B_tot), dim3(64), 0, stream,
                           d_x[N_TICKS], d_xf, d_finv, d_W_qat, d_bcache, d_hcache,
                           d_dval, d_dwin, d_deg, d_dpw2_eff, d_dpb2_eff, d_dx_b,
                           B_tot, d_dx_a, d_dg_ctx, d_dps, d_dc24_mm, d_G);

        // 4. Blocks t = 5..0 Backward (FP32 ping-pong d_dx_cur <-> d_dx_prev)
        float* dx_cur  = d_dx_a;
        float* dx_prev = d_dx_b;
        const int pw_bwd_grid = (B_tot >= 256) ? 128 : ((B_tot >= 64) ? 64 : 16);

        for (int t = N_TICKS - 1; t >= 0; --t) {
            hipLaunchKernelGGL(k_o29n_se_res_bwd<ActT>, dim3(B_tot), dim3(64), 0, stream,
                               (const ActT*)d_y_pw[t], d_se_sh[t], d_se_g[t], d_W_qat, d_bcache,
                               dx_cur, t, B_tot, (ActT*)d_dy_pw, d_dg_ctx, d_G);

            if constexpr (std::is_same_v<ActT, bf16_t>) {
                hipLaunchKernelGGL(k_o29n_pw1_pw2_bwd_bf16, dim3(pw_bwd_grid), dim3(128), 0, stream,
                                   (const bf16_t*)d_u[t], (const bf16_t*)d_dy_pw, d_W_qat, d_W_bf16,
                                   t, M, (bf16_t*)d_du, d_G);
            } else {
                hipLaunchKernelGGL(k_o29n_pw1_pw2_bwd_fp32_act, dim3((M + 255) / 256), dim3(256), 0, stream,
                                   (const float*)d_u[t], (const float*)d_dy_pw, d_W_qat, t, M,
                                   d_fp32_h_buf, d_fp32_dhp, (float*)d_du);
                hipLaunchKernelGGL(k_o29n_pw1_pw2_bwd_fp32_bias, dim3(1), dim3(256), 0, stream,
                                   (const float*)d_dy_pw, d_fp32_dhp, t, M, d_G);
                // d_pw1_w[96, 48] = dhp_buf^T @ u
                hipLaunchKernelGGL((k_o29n_linear_bwd_dw<float, float, PW_H, C>),
                                   dim3(dw_grid_x, (PW_H / 16) * (C / 16)), dim3(128), 0, stream,
                                   d_fp32_dhp, (const float*)d_u[t], M,
                                   d_G + K_LAYOUT.desc[blk_pid(t, 5)].offset);
                // d_pw2_w[48, 96] = dy_pw^T @ h_buf
                hipLaunchKernelGGL((k_o29n_linear_bwd_dw<float, float, C, PW_H>),
                                   dim3(dw_grid_x, (C / 16) * (PW_H / 16)), dim3(128), 0, stream,
                                   (const float*)d_dy_pw, d_fp32_h_buf, M,
                                   d_G + K_LAYOUT.desc[blk_pid(t, 7)].offset);
            }

            hipLaunchKernelGGL(k_o29n_spatial_bwd<ActT>, dim3(B_tot), dim3(192), 0, stream,
                               d_x[t], (const ActT*)d_sp_pre[t], d_sp_inv[t],
                               (const ActT*)d_du, dx_cur, d_W_qat, d_bcache, t, B_tot, dx_prev, d_G);

            float* tmp = dx_cur; dx_cur = dx_prev; dx_prev = tmp;
        }

        // 5. Stem + Glob + Pattern Backward
        //    After 6 swaps, dx_cur holds FP32 d_x0! Reuse dx_prev buffer as ActT* d_stem_pre_out!
        ActT* d_stem_pre_buf = reinterpret_cast<ActT*>(dx_prev);
        hipLaunchKernelGGL(k_o29n_stem_pat_glob_bwd<ActT>, dim3(B_tot), dim3(64), 0, stream,
                           (const ActT*)d_stem_pre, dx_cur, d_W_qat, d_bcache,
                           d_dg_ctx, d_dps, d_dc24_mm, B_tot, d_stem_pre_buf, d_G);

        hipLaunchKernelGGL((k_o29n_linear_bwd_dw<ActT, ActT, C, C_IN>),
                           dim3(dw_grid_x, (C / 16) * (C_IN / 16)), dim3(128), 0, stream,
                           d_stem_pre_buf, (const ActT*)d_pl16, M,
                           d_G + K_LAYOUT.desc[P_STEM_W].offset);

        // 6. Post-Backward LSQ-NF4 STE Transform (masks |wn|<=1 & populates *_nf4_scale grads!)
        hipLaunchKernelGGL(k_o29n_lsq_nf4_ste_bwd, dim3(N_LSQ_MATS), dim3(256), 0, stream,
                           d_W, d_G, do_qat);
    }

    void forward(const O29NBatchView& d_batch, bool use_ema, int do_qat, int use_aux_qw, hipStream_t stream = nullptr) {
        const float* w = use_ema ? d_EMA : d_W;
        if (fp32_mode) launch_forward_impl<float>(d_batch, w, do_qat, use_aux_qw, stream);
        else           launch_forward_impl<bf16_t>(d_batch, w, do_qat, use_aux_qw, stream);
    }

    void forward_backward(const O29NBatchView& d_batch, const O29NLossConfig& lcfg, int do_qat, hipStream_t stream = nullptr) {
        if (fp32_mode) {
            launch_forward_impl<float>(d_batch, d_W, do_qat, lcfg.use_aux_qw, stream);
            launch_backward_impl<float>(d_batch, lcfg, do_qat, stream);
        } else {
            launch_forward_impl<bf16_t>(d_batch, d_W, do_qat, lcfg.use_aux_qw, stream);
            launch_backward_impl<bf16_t>(d_batch, lcfg, do_qat, stream);
        }
    }
};

} // namespace o29n_train
