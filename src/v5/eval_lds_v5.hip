#pragma once

#include "../v4/model_spec_v4.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <algorithm>

namespace othello_v5 {

using namespace othello_v4;

using f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using f32x8 = float    __attribute__((ext_vector_type(8)));

// ============================================================================
// Othello v5 Bare-Metal RDNA4 (gfx1201) Zero-Transpose Stripe-4 WMMA + DPP Engine
// - 100% Display-Safe Bounded Launches (< 1 ms per launch, ZERO spin loops!)
// - 100% Q1.15 int16 model on disk & VRAM (63,728 B <= 65,331 B strict cap)
// - 1-time cooperative global->LDS load converts 4 GEMM weight matrices to fp16
//   in-place (and transposes PW2_W [64,32]->[32,64]) in the EXACT same 63,728 B LDS!
// - Zero-Transpose Stripe-4 WMMA layout (Y^T = W * X^T):
//     sq = st * 16 + (lane & 15), ch = ck * 16 + (lane >> 4) * 8 + i
// - ZERO ds_bpermute_b32, ZERO spills, ZERO scratch, <= 192 VGPRs (Occ=8 w/SIMD!)
// - VRAM + hipMemcpyAsync I/O + Bounded Single-Launch GPU-1Ply-Minimax!
// ============================================================================

struct alignas(16) BoardInputV5 {
    uint64_t P;
    uint64_t O;
};

struct alignas(16) Leaf1PlyResultV5 {
    float mm_val_disc;
    float mm_val_u;
    float root_val_disc;
    float root_win_logit;
    int32_t num_children;
    int32_t exact_disc;
    uint32_t flags;        // bit0: terminal/all_exact, bit1: has_proved_win, bit2: is_pass
    int32_t proved_win_sq;
    float pol_logits[64];
};

// ============================================================================
// gfx1201 Hardware VALU Primitives (ZERO ds_bpermute_b32!)
// ============================================================================
template <int CTRL>
__device__ __forceinline__ float dpp_f32(float x) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), CTRL, 0xF, 0xF, true));
}

__device__ __forceinline__ float swap16_f32(float x) {
    int b = __float_as_int(x);
    return __int_as_float(__builtin_amdgcn_permlanex16(b, b, 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ uint32_t swap16_u32(uint32_t x) {
    return (uint32_t)__builtin_amdgcn_permlanex16((int)x, (int)x, 0x76543210u, 0xFEDCBA98u, false, false);
}

__device__ __forceinline__ float readlane_f32(float x, int src_lane) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), src_lane));
}

__device__ __forceinline__ float stripe16_sum(float v) {
    v += dpp_f32<0x0B1>(v);
    v += dpp_f32<0x04E>(v);
    v += dpp_f32<0x141>(v);
    v += dpp_f32<0x118>(v) + dpp_f32<0x108>(v);
    return v;
}

__device__ __forceinline__ float stripe16_max(float v) {
    v = fmaxf(v, dpp_f32<0x0B1>(v));
    v = fmaxf(v, dpp_f32<0x04E>(v));
    v = fmaxf(v, dpp_f32<0x141>(v));
    float dn = dpp_f32<0x118>(v);
    float up = dpp_f32<0x108>(v);
    float other = ((threadIdx.x & 8) != 0) ? dn : up;
    return fmaxf(v, other);
}

__device__ __forceinline__ float wave32_sum_dpp(float v) {
    v = stripe16_sum(v);
    v += swap16_f32(v);
    return v;
}

// ============================================================================
// Compact Zero-Spill Zero-Scratch Base-3 Pattern Evaluator (exact parity with v4!)
// Avoids #pragma unroll explosion of rank_rev_mixed_packed -> ~10x fewer insts, 0 SGPR spills!
// ============================================================================
__device__ __forceinline__ int rank_rev_mixed_v5(uint32_t out_pk, int n_outer, uint32_t in_pk, int n_inner) {
    int do_rev = 0, first_asym = -1;
    #pragma unroll 1
    for (int i = 0; i < n_outer; ++i) {
        int d = (int)((out_pk >> (i * 2)) & 3u);
        if (first_asym < 0 && d != 0) { first_asym = i; if (d == 2) do_rev = 1; }
    }
    #pragma unroll 1
    for (int i = 0; i < n_inner; ++i) {
        int p = (int)((in_pk >> (i * 4)) & 15u);
        int a = p / 3, b = p - a * 3;
        if (first_asym < 0 && a != b) { first_asym = n_outer + i; if (a > b) do_rev = 1; }
    }
    uint32_t od_pk = 0u, ip_pk = 0u;
    #pragma unroll 1
    for (int i = 0; i < n_outer; ++i) {
        int d = (int)((out_pk >> (i * 2)) & 3u);
        od_pk |= ((uint32_t)((do_rev && d != 0) ? (3 - d) : d) << (i * 2));
    }
    #pragma unroll 1
    for (int i = 0; i < n_inner; ++i) {
        int p = (int)((in_pk >> (i * 4)) & 15u);
        int a = p / 3, b = p - a * 3;
        ip_pk |= ((uint32_t)(do_rev ? (b * 3 + a) : p) << (i * 4));
    }
    auto pow3 = [](int e) -> int { return (e == 0) ? 1 : ((e == 1) ? 3 : ((e == 2) ? 9 : ((e == 3) ? 27 : 81))); };
    auto pow9 = [](int e) -> int { return (e == 0) ? 1 : ((e == 1) ? 9 : ((e == 2) ? 81 : ((e == 3) ? 729 : 6561))); };
    if (first_asym < 0) {
        int idx = 0;
        #pragma unroll 1
        for (int i = 0; i < n_inner; ++i) idx = idx * 3 + ((int)((ip_pk >> (i * 4)) & 15u) / 3);
        return idx;
    }
    int base = pow3(n_inner);
    if (first_asym < n_outer) {
        #pragma unroll 1
        for (int f = 0; f < first_asym; ++f) base += pow3(n_outer - 1 - f) * pow9(n_inner);
        int rem = 0;
        #pragma unroll 1
        for (int i = first_asym + 1; i < n_outer; ++i) rem = rem * 3 + (int)((od_pk >> (i * 2)) & 3u);
        #pragma unroll 1
        for (int i = 0; i < n_inner; ++i) rem = rem * 9 + (int)((ip_pk >> (i * 4)) & 15u);
        return base + rem;
    } else {
        #pragma unroll 1
        for (int f = 0; f < n_outer; ++f) base += pow3(n_outer - 1 - f) * pow9(n_inner);
        int fi = first_asym - n_outer;
        #pragma unroll 1
        for (int f = 0; f < fi; ++f) base += pow3(f) * 3 * pow9(n_inner - 1 - f);
        int prefix = 0;
        #pragma unroll 1
        for (int i = 0; i < fi; ++i) prefix = prefix * 3 + ((int)((ip_pk >> (i * 4)) & 15u) / 3);
        int fi_p = (int)((ip_pk >> (fi * 4)) & 15u);
        int a = fi_p / 3, b = fi_p - a * 3;
        int lt_id = (a == 0 && b == 1) ? 0 : ((a == 0 && b == 2) ? 1 : 2);
        int rem = prefix * 3 + lt_id;
        #pragma unroll 1
        for (int i = fi + 1; i < n_inner; ++i) rem = rem * 9 + (int)((ip_pk >> (i * 4)) & 15u);
        return base + rem;
    }
}

__device__ __forceinline__ float eval_pattern_v5(const int16_t* smem, uint64_t P, uint64_t O, int inst_id) {
    uint32_t pk = 0u;
    const uint8_t* sqs = PAT4_SQS[inst_id];
    int len = (inst_id >= 26) ? 9 : ((inst_id >= 18 && inst_id < 22) ? 7 : 8);
    #pragma unroll 1
    for (int i = 0; i < len; ++i) {
        int sq = sqs[i];
        uint32_t bp = (uint32_t)((P >> sq) & 1ULL);
        uint32_t bo = (uint32_t)((O >> sq) & 1ULL);
        pk |= ((bp + (bo << 1)) << (i * 2));
    }

    int idx = 0, sign = 0, off = 0, sc_idx = 0;
    if (inst_id < 8) {
        // Corner 2x4 (nosym_swap_8)
        off = OFF4_PAT_C24; sc_idx = SC4_PAT_C24;
        int k = 8, first_t = 0;
        #pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            int ti = (int)((pk >> (i * 2)) & 3u);
            if (k == 8 && ti != 0) { k = i; first_t = ti; }
        }
        if (k < 8) {
            sign = (first_t == 1) ? 1 : -1;
            int rem = 0;
            #pragma unroll 1
            for (int i = k + 1; i < 8; ++i) {
                int ti = (int)((pk >> (i * 2)) & 3u);
                rem = rem * 3 + ((sign > 0) ? ti : swap_trit(ti));
            }
            int bo = (k == 0) ? 1093 : ((k == 1) ? 364 : ((k == 2) ? 121 : ((k == 3) ? 40 :
                     ((k == 4) ? 13 : ((k == 5) ? 4 : ((k == 6) ? 1 : 0))))));
            idx = bo + rem;
        }
    } else if (inst_id < 26) {
        // Unified palindrome_swap for L=8 (Edge, Diag8, Row2, Row3) and L=7 (Diag7)!
        int is7 = (inst_id >= 18 && inst_id < 22) ? 1 : 0;
        if (inst_id < 12)      { off = OFF4_PAT_EDGE;  sc_idx = SC4_PAT_EDGE; }
        else if (inst_id < 14) { off = OFF4_PAT_DIAG8; sc_idx = SC4_PAT_DIAG8; }
        else if (inst_id < 18) { off = OFF4_PAT_ROW2;  sc_idx = SC4_PAT_ROW2; }
        else if (inst_id < 22) { off = OFF4_PAT_DIAG7; sc_idx = SC4_PAT_DIAG7; }
        else                   { off = OFF4_PAT_ROW3;  sc_idx = SC4_PAT_ROW3; }

        int np = is7 ? 3 : 4;
        int mid = is7 ? (int)((pk >> 6) & 3u) : 0;
        int k = -1, is_s = 0, ak = 0, bk = 0;
        #pragma unroll 1
        for (int i = 0; i < np; ++i) {
            int ai = (int)((pk >> (i * 2)) & 3u);
            int bi = (int)((pk >> (((is7 ? 6 : 7) - i) * 2)) & 3u);
            if (k < 0 && !(ai == 0 && bi == 0) && !((ai == 1 && bi == 2) || (ai == 2 && bi == 1))) {
                k = i; ak = ai; bk = bi; is_s = (ai == bi) ? 1 : 0;
            }
        }
        if (k < 0) {
            if (is7 && mid != 0) {
                int do_swap = (mid == 2) ? 1 : 0;
                sign = do_swap ? -1 : 1;
                uint32_t out_pk = 0u;
                #pragma unroll 1
                for (int i = 0; i < 3; ++i) {
                    int x = do_swap ? swap_trit((int)((pk >> (i * 2)) & 3u)) : (int)((pk >> (i * 2)) & 3u);
                    out_pk |= ((uint32_t)x << (i * 2));
                }
                idx = 546 + rank_rev_mixed_v5(out_pk, 3, 0u, 0);
            }
        } else if (!is_s) {
            int do_rev = (bk == 0) ? 1 : 0, do_swap = (ak == 2 || bk == 2) ? 1 : 0;
            sign = do_swap ? -1 : 1;
            int code = 0;
            #pragma unroll 1
            for (int i = 0; i < np; ++i) {
                int ai = (int)((pk >> (i * 2)) & 3u);
                int bi = (int)((pk >> (((is7 ? 6 : 7) - i) * 2)) & 3u);
                int x = do_rev ? bi : ai, y = do_rev ? ai : bi;
                if (do_swap) { x = swap_trit(x); y = swap_trit(y); }
                if (i < k) code = code * 3 + x;
                else if (i > k) code = code * 9 + (x * 3 + y);
            }
            if (is7) {
                code = code * 3 + (do_swap ? swap_trit(mid) : mid);
                int bo = (k == 0) ? 0 : ((k == 1) ? 243 : 324);
                idx = bo + code;
            } else {
                int bo = (k == 0) ? 0 : ((k == 1) ? 729 : ((k == 2) ? 972 : 1053));
                idx = bo + code;
            }
        } else {
            int do_swap = (ak == 2) ? 1 : 0;
            sign = do_swap ? -1 : 1;
            uint32_t out_pk = 0u, in_pk = 0u;
            #pragma unroll 1
            for (int i = 0; i < np; ++i) {
                int ai = (int)((pk >> (i * 2)) & 3u);
                int bi = (int)((pk >> (((is7 ? 6 : 7) - i) * 2)) & 3u);
                int x = do_swap ? swap_trit(ai) : ai, y = do_swap ? swap_trit(bi) : bi;
                if (i < k) out_pk |= ((uint32_t)x << (i * 2));
                else if (i > k) in_pk |= ((uint32_t)(x * 3 + y) << ((i - k - 1) * 4));
            }
            int r = rank_rev_mixed_v5(out_pk, k, in_pk, np - 1 - k);
            if (is7) {
                int m = do_swap ? swap_trit(mid) : mid;
                int bo = (k == 0) ? 351 : ((k == 1) ? 486 : 531);
                idx = bo + r * 3 + m;
            } else {
                int bo = (k == 0) ? 1080 : ((k == 1) ? 1458 : ((k == 2) ? 1584 : 1626));
                idx = bo + r;
            }
        }
    } else {
        // Corner 3x3 (L=9)
        off = OFF4_PAT_C33; sc_idx = SC4_PAT_C33;
        int a0 = (int)((pk >> 2)  & 3u), b0 = (int)((pk >> 6)  & 3u);
        int a1 = (int)((pk >> 4)  & 3u), b1 = (int)((pk >> 12) & 3u);
        int a2 = (int)((pk >> 10) & 3u), b2 = (int)((pk >> 14) & 3u);
        int f0 = (int)(pk & 3u);
        int f1 = (int)((pk >> 8)  & 3u);
        int f2 = (int)((pk >> 16) & 3u);
        int k = -1, is_s = 0, ak = 0, bk = 0;
        auto chk = [&](int ii, int a, int b) {
            if (k < 0 && !(a == 0 && b == 0) && !((a == 1 && b == 2) || (a == 2 && b == 1))) {
                k = ii; ak = a; bk = b; is_s = (a == b) ? 1 : 0;
            }
        };
        chk(0, a0, b0); chk(1, a1, b1); chk(2, a2, b2);
        if (k < 0) {
            int kf = (f0 != 0) ? 0 : ((f1 != 0) ? 1 : ((f2 != 0) ? 2 : -1));
            if (kf >= 0) {
                int fl = (kf == 0) ? f0 : ((kf == 1) ? f1 : f2);
                int ds = (fl == 2) ? 1 : 0;
                sign = ds ? -1 : 1;
                uint32_t out_pk = (uint32_t)(ds ? swap_trit(a0) : a0)
                                | ((uint32_t)(ds ? swap_trit(a1) : a1) << 2)
                                | ((uint32_t)(ds ? swap_trit(a2) : a2) << 4);
                int r = rank_rev_mixed_v5(out_pk, 3, 0u, 0);
                int sf1 = ds ? swap_trit(f1) : f1, sf2 = ds ? swap_trit(f2) : f2;
                int fc = (kf == 0) ? (4 + sf1 * 3 + sf2) : ((kf == 1) ? (1 + sf2) : 0);
                idx = 4914 + r * 13 + fc;
            }
        } else if (!is_s) {
            int dr = (bk == 0) ? 1 : 0, ds = (ak == 2 || bk == 2) ? 1 : 0;
            sign = ds ? -1 : 1;
            int code = 0;
            auto pp = [&](int ii, int a, int b) {
                int x = dr ? b : a, y = dr ? a : b;
                if (ds) { x = swap_trit(x); y = swap_trit(y); }
                if (ii < k) code = code * 3 + x;
                else if (ii > k) code = code * 9 + (x * 3 + y);
            };
            pp(0, a0, b0); pp(1, a1, b1); pp(2, a2, b2);
            int sf0 = ds ? swap_trit(f0) : f0, sf1 = ds ? swap_trit(f1) : f1, sf2 = ds ? swap_trit(f2) : f2;
            int bo = (k == 0) ? 0 : ((k == 1) ? 2187 : 2916);
            idx = bo + code * 27 + (sf0 * 3 + sf1) * 3 + sf2;
        } else {
            int ds = (ak == 2) ? 1 : 0;
            sign = ds ? -1 : 1;
            uint32_t out_pk = 0u, in_pk = 0u;
            auto pp = [&](int ii, int a, int b) {
                int x = ds ? swap_trit(a) : a, y = ds ? swap_trit(b) : b;
                if (ii < k) out_pk |= ((uint32_t)x << (ii * 2));
                else if (ii > k) in_pk |= ((uint32_t)(x * 3 + y) << ((ii - k - 1) * 4));
            };
            pp(0, a0, b0); pp(1, a1, b1); pp(2, a2, b2);
            int r = rank_rev_mixed_v5(out_pk, k, in_pk, 2 - k);
            int sf0 = ds ? swap_trit(f0) : f0, sf1 = ds ? swap_trit(f1) : f1, sf2 = ds ? swap_trit(f2) : f2;
            int bo = (k == 0) ? 3159 : ((k == 1) ? 4374 : 4779);
            idx = bo + r * 27 + (sf0 * 3 + sf1) * 3 + sf2;
        }
    }
    if (sign == 0) return 0.0f;
    return (float)smem[off + idx] * get_q115_scale_v4(smem, sc_idx) * (float)sign;
}

// ============================================================================
// 1-Time Cooperative Global -> LDS Load (RACE-FREE!)
// ============================================================================
template <int WG_THREADS>
__device__ __forceinline__ void load_model_to_lds_v5(
    const int16_t* __restrict__ g_model,
    int16_t* __restrict__ smem
) {
    // 1) Fast vectorized 16-byte copy of entire 63,728 B Q1.15 model
    const uint4* g_src = reinterpret_cast<const uint4*>(g_model);
    uint4* s_dst = reinterpret_cast<uint4*>(smem);
    constexpr int N_U4 = MODEL4_TOTAL_BYTES / 16; // 3983
    #pragma unroll 4
    for (int i = threadIdx.x; i < N_U4; i += WG_THREADS) {
        s_dst[i] = g_src[i];
    }
    __syncthreads(); // CRITICAL: ensure raw copy completes before in-place fp16 overwrite!

    // 2) Convert the 4 WMMA weight matrices in-place to _Float16 (* 1/256.0f -> 0 subnormals, 0 overflow!)
    //    AND transpose BLK4_PW2_W [64_in, 32_out] -> [32_out, 64_in] for coalesced ds_load_b128!
    _Float16* smem_f16 = reinterpret_cast<_Float16*>(smem);
    constexpr float W_PRESCALE = 1.0f / 256.0f;

    for (int i = threadIdx.x; i < M4_C * M4_C_IN; i += WG_THREADS) {
        smem_f16[OFF4_STEM_W + i] = (_Float16)((float)g_model[OFF4_STEM_W + i] * W_PRESCALE);
    }
    #pragma unroll
    for (int blk = 0; blk < M4_BLOCKS; ++blk) {
        int off_pw1 = OFF4_BLOCKS + blk * SZ4_BLOCK + BLK4_PW1_W;
        int off_pw2 = OFF4_BLOCKS + blk * SZ4_BLOCK + BLK4_PW2_W;
        for (int i = threadIdx.x; i < M4_PW_H * M4_C; i += WG_THREADS) {
            smem_f16[off_pw1 + i] = (_Float16)((float)g_model[off_pw1 + i] * W_PRESCALE);
            int in_m  = i >> 5;
            int out_c = i & 31;
            smem_f16[off_pw2 + out_c * M4_PW_H + in_m] = (_Float16)((float)g_model[off_pw2 + i] * W_PRESCALE);
        }
    }
    for (int i = threadIdx.x; i < M4_POL_H * M4_C; i += WG_THREADS) {
        smem_f16[OFF4_POL_W1 + i] = (_Float16)((float)g_model[OFF4_POL_W1 + i] * W_PRESCALE);
    }
    __syncthreads();
}

__device__ __forceinline__ float compute_glob_lane_v5(
    int lane,
    uint64_t P, uint64_t O,
    uint64_t legal_p, uint64_t legal_o,
    uint64_t front_p, uint64_t front_o,
    uint64_t stable_p, uint64_t stable_o
) {
    int p_cnt = popcnt64(P), o_cnt = popcnt64(O);
    int empties = 64 - p_cnt - o_cnt;
    int mob_p = popcnt64(legal_p), mob_o = popcnt64(legal_o);
    switch (lane) {
        case 0:  return (float)(p_cnt - o_cnt) * (1.0f / 64.0f);
        case 1:  return (float)empties * (1.0f / 60.0f);
        case 2:  return (float)(empties & 1);
        case 3:  return (float)mob_p * (1.0f / 32.0f);
        case 4:  return (float)mob_o * (1.0f / 32.0f);
        case 5:  return (float)(mob_p - mob_o) * (1.0f / 32.0f);
        case 6:  return (mob_p == 0) ? 1.0f : 0.0f;
        case 7:  return (mob_o == 0) ? 1.0f : 0.0f;
        case 8:  return (float)popcnt64(front_p) * (1.0f / 32.0f);
        case 9:  return (float)popcnt64(front_o) * (1.0f / 32.0f);
        case 10: return (float)popcnt64(P & CORNERS_MASK) * 0.25f;
        case 11: return (float)popcnt64(O & CORNERS_MASK) * 0.25f;
        case 12: return (float)popcnt64(P & X_SQUARES_MASK) * 0.25f;
        case 13: return (float)popcnt64(O & X_SQUARES_MASK) * 0.25f;
        case 14: return (float)popcnt64(stable_p) * (1.0f / 28.0f);
        case 15: return (float)popcnt64(stable_o) * (1.0f / 28.0f);
        case 16: return (float)popcnt64(legal_p & CORNERS_MASK) * 0.25f;
        case 17: return (float)popcnt64(legal_o & CORNERS_MASK) * 0.25f;
        case 18: return (float)popcnt64(legal_p & X_SQUARES_MASK) * 0.25f;
        case 19: return (float)popcnt64(legal_o & X_SQUARES_MASK) * 0.25f;
        case 20: return (float)popcnt64(legal_p & C_SQUARES_MASK) * 0.125f;
        case 21: return (float)popcnt64(legal_o & C_SQUARES_MASK) * 0.125f;
        case 22: return (float)popcnt64(P & EDGE_RING_MASK) * (1.0f / 28.0f);
        case 23: return (float)popcnt64(O & EDGE_RING_MASK) * (1.0f / 28.0f);
        default: return 0.0f;
    }
}

__device__ __forceinline__ f16x8 ld_w_f16x8(const _Float16* base, int row, int col_off, int stride) {
    return *reinterpret_cast<const f16x8*>(base + row * stride + col_off);
}

// ============================================================================
// Core Wave32 Single-Board Evaluator: Zero-Transpose Stripe-4 WMMA + DPP!
// Strict <= 192 VGPRs, 0 spills, 0 scratch, 0 ds_bpermute!
// ============================================================================
template <bool COMPILE_POLICY>
__device__ __forceinline__ void eval_one_board_v5(
    const int16_t* __restrict__ smem,
    uint64_t P,
    uint64_t O,
    bool need_policy,
    float& out_val_disc,
    float& out_win_logit,
    float* __restrict__ out_pol
) {
    const _Float16* smem_f16 = reinterpret_cast<const _Float16*>(smem);
    const int lane  = threadIdx.x & 31;
    const int sq16  = lane & 15;
    const int half  = lane >> 4;
    const int col   = lane & 7;
    const int khalf = half * 8;

    uint64_t empty    = ~(P | O);
    uint64_t legal_p  = legal_moves(P, O);
    uint64_t legal_o  = legal_moves(O, P);
    uint64_t front_p  = frontier_discs(P, empty);
    uint64_t front_o  = frontier_discs(O, empty);
    uint64_t stable_p = edge_stable_discs(P);
    uint64_t stable_o = edge_stable_discs(O);

    int empties  = 64 - popcnt64(P | O);
    float phase  = (float)empties * (1.0f / 60.0f);
    float phase2 = phase * phase;

    // 1. Compact Inlined 30-Pattern Eval + v_readlane_b32 Broadcast (0 ds_bpermute, 0 spills!)
    float pv_lane = (lane < 30) ? eval_pattern_v5(smem, P, O, lane) : 0.0f;

    float q24_0 = readlane_f32(pv_lane, 0) + readlane_f32(pv_lane, 4);
    float q24_1 = readlane_f32(pv_lane, 1) + readlane_f32(pv_lane, 5);
    float q24_2 = readlane_f32(pv_lane, 2) + readlane_f32(pv_lane, 6);
    float q24_3 = readlane_f32(pv_lane, 3) + readlane_f32(pv_lane, 7);
    float q33_0 = readlane_f32(pv_lane, 26);
    float q33_1 = readlane_f32(pv_lane, 27);
    float q33_2 = readlane_f32(pv_lane, 28);
    float q33_3 = readlane_f32(pv_lane, 29);

    float ps0 = q24_0 + q24_1 + q24_2 + q24_3;
    float ps1 = readlane_f32(pv_lane, 8)  + readlane_f32(pv_lane, 9)  + readlane_f32(pv_lane, 10) + readlane_f32(pv_lane, 11);
    float ps2 = readlane_f32(pv_lane, 12) + readlane_f32(pv_lane, 13);
    float ps3 = readlane_f32(pv_lane, 14) + readlane_f32(pv_lane, 15) + readlane_f32(pv_lane, 16) + readlane_f32(pv_lane, 17);
    float ps4 = readlane_f32(pv_lane, 18) + readlane_f32(pv_lane, 19) + readlane_f32(pv_lane, 20) + readlane_f32(pv_lane, 21);
    float ps5 = readlane_f32(pv_lane, 22) + readlane_f32(pv_lane, 23) + readlane_f32(pv_lane, 24) + readlane_f32(pv_lane, 25);
    float ps6 = q33_0 + q33_1 + q33_2 + q33_3;
    float pat_tot = ps0 + ps1 + ps2 + ps3 + ps4 + ps5 + ps6;

    float c24_max = fmaxf(fmaxf(q24_0, q24_1), fmaxf(q24_2, q24_3));
    float c24_min = fminf(fminf(q24_0, q24_1), fminf(q24_2, q24_3));
    float c33_max = fmaxf(fmaxf(q33_0, q33_1), fmaxf(q33_2, q33_3));
    float c33_min = fminf(fminf(q33_0, q33_1), fminf(q33_2, q33_3));

    float aux_lane = compute_glob_lane_v5(lane, P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o);
    if (lane == 24) aux_lane = ps0;
    else if (lane == 25) aux_lane = ps1;
    else if (lane == 26) aux_lane = ps2;
    else if (lane == 27) aux_lane = ps3;
    else if (lane == 28) aux_lane = ps4;
    else if (lane == 29) aux_lane = ps5;
    else if (lane == 30) aux_lane = ps6;

    // 2. Balanced 4x calc_flip + 16-Plane Stripe-4 Input + WMMA Stem (8 WMMAs!)
    auto pack_flips = [&](int sq) -> uint32_t {
        uint64_t bit = 1ULL << sq;
        uint64_t fp = (legal_p & bit) ? calc_flip(P, O, sq) : 0ULL;
        uint64_t fo = (legal_o & bit) ? calc_flip(O, P, sq) : 0ULL;
        uint32_t c0 = (uint32_t)popcnt64(fp);
        uint32_t c1 = (uint32_t)popcnt64(fp & EDGE_RING_MASK);
        uint32_t c2 = (uint32_t)popcnt64(fo);
        uint32_t c3 = (uint32_t)popcnt64(fo & EDGE_RING_MASK);
        uint32_t c4 = (uint32_t)popcnt64(fp & front_o);
        uint32_t c5 = (uint32_t)popcnt64(fo & front_p);
        return c0 | (c1 << 5) | (c2 << 10) | (c3 << 15) | (c4 << 20) | (c5 << 25);
    };

    int my_st0 = half * 2;
    uint32_t pk_my0 = pack_flips(my_st0 * 16 + sq16);
    uint32_t pk_my1 = pack_flips((my_st0 + 1) * 16 + sq16);
    uint32_t pk_ot0 = swap16_u32(pk_my0);
    uint32_t pk_ot1 = swap16_u32(pk_my1);

    f16x8 x[4][2];
    {
        const float sc_sw  = get_q115_scale_v4(smem, SC4_STEM_W) * 256.0f;
        const float sc_spg = get_q115_scale_v4(smem, SC4_STEM_PAT_G);
        const float sc_spb = get_q115_scale_v4(smem, SC4_STEM_POS_B);
        const float sc_sph = get_q115_scale_v4(smem, SC4_STEM_PH_W);
        const int16_t* spg = smem + OFF4_STEM_PAT_G;
        const int16_t* spb = smem + OFF4_STEM_POS_B;
        const int16_t* sph = smem + OFF4_STEM_PH_W;

        f16x8 w_st0 = ld_w_f16x8(smem_f16 + OFF4_STEM_W, sq16,      khalf, 16);
        f16x8 w_st1 = ld_w_f16x8(smem_f16 + OFF4_STEM_W, sq16 + 16, khalf, 16);

        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            int sq = st * 16 + sq16;
            f16x8 inp;
            if (half == 0) {
                uint64_t bit = 1ULL << sq;
                inp[0] = (_Float16)((P & bit) ? 1.0f : 0.0f);
                inp[1] = (_Float16)((O & bit) ? 1.0f : 0.0f);
                inp[2] = (_Float16)((empty & bit) ? 1.0f : 0.0f);
                inp[3] = (_Float16)((legal_p & bit) ? 1.0f : 0.0f);
                inp[4] = (_Float16)((legal_o & bit) ? 1.0f : 0.0f);
                inp[5] = (_Float16)((front_p & bit) ? 1.0f : 0.0f);
                inp[6] = (_Float16)((front_o & bit) ? 1.0f : 0.0f);
                inp[7] = (_Float16)((stable_p & bit) ? 1.0f : ((stable_o & bit) ? -1.0f : 0.0f));
            } else {
                uint32_t pk = (st == 0) ? pk_ot0 : ((st == 1) ? pk_ot1 : ((st == 2) ? pk_my0 : pk_my1));
                inp[0] = (_Float16)((float)(pk & 31u) * (1.0f / 16.0f));
                inp[1] = (_Float16)((float)((pk >> 5) & 31u) * 0.125f);
                inp[2] = (_Float16)((float)((pk >> 10) & 31u) * (1.0f / 16.0f));
                inp[3] = (_Float16)((float)((pk >> 15) & 31u) * 0.125f);
                inp[4] = (_Float16)((float)((pk >> 20) & 31u) * 0.125f);
                inp[5] = (_Float16)((float)((pk >> 25) & 31u) * 0.125f);
                float q24_l = (st < 2) ? ((col < 4) ? q24_0 : q24_1) : ((col < 4) ? q24_2 : q24_3);
                float q33_l = (st < 2) ? ((col < 4) ? q33_0 : q33_1) : ((col < 4) ? q33_2 : q33_3);
                inp[6] = (_Float16)q24_l;
                inp[7] = (_Float16)q33_l;
            }
            f32x8 c0 = {0,0,0,0,0,0,0,0};
            f32x8 c1 = {0,0,0,0,0,0,0,0};
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_st0, inp, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_st1, inp, c1);

            int orb = sq_d4_orbit(sq);
            const int16_t* spb_orb = spb + orb * M4_C;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int ch0 = khalf + i;
                int ch1 = 16 + khalf + i;
                float bb0 = pat_tot * ((float)spg[ch0] * sc_spg) + ((float)sph[ch0] * phase + (float)sph[M4_C + ch0] * phase2) * sc_sph;
                float bb1 = pat_tot * ((float)spg[ch1] * sc_spg) + ((float)sph[ch1] * phase + (float)sph[M4_C + ch1] * phase2) * sc_sph;
                x[st][0][i] = (_Float16)fmaxf(0.0f, fmaf(c0[i], sc_sw, bb0 + (float)spb_orb[ch0] * sc_spb));
                x[st][1][i] = (_Float16)fmaxf(0.0f, fmaf(c1[i], sc_sw, bb1 + (float)spb_orb[ch1] * sc_spb));
            }
        }
    }

    // 3. 2 Wide Phase-Conditioned Axial+WMMA Blocks (ZERO ds_bpermute, 128 WMMAs!)
    #pragma unroll 1
    for (int blk = 0; blk < M4_BLOCKS; ++blk) {
        int boff  = OFF4_BLOCKS + blk * SZ4_BLOCK;
        int sbase = SC4_BLOCK_BASE + blk * 9;
        float sc_rg = get_q115_scale_v4(smem, sbase + 0);
        float sc_dw = get_q115_scale_v4(smem, sbase + 1);
        float sc_ax = get_q115_scale_v4(smem, sbase + 2);
        float sc_db = get_q115_scale_v4(smem, sbase + 3);
        float sc_ph = get_q115_scale_v4(smem, sbase + 4);
        float sc_p1 = get_q115_scale_v4(smem, sbase + 5) * 256.0f;
        float sc_b1 = get_q115_scale_v4(smem, sbase + 6);
        float sc_p2 = get_q115_scale_v4(smem, sbase + 7) * 256.0f;
        float sc_b2 = get_q115_scale_v4(smem, sbase + 8);

        const int16_t* rg  = smem + boff + BLK4_RMS_G;
        const int16_t* dw  = smem + boff + BLK4_DW_W;
        const int16_t* ax  = smem + boff + BLK4_AX_W;
        const int16_t* db  = smem + boff + BLK4_DW_B;
        const int16_t* phw = smem + boff + BLK4_PH_W;
        const _Float16* pw1_f16 = smem_f16 + boff + BLK4_PW1_W;
        const int16_t* pb1 = smem + boff + BLK4_PW1_B;
        const _Float16* pw2_f16 = smem_f16 + boff + BLK4_PW2_W;
        const int16_t* pb2 = smem + boff + BLK4_PW2_B;

        // 3a) RMSNorm across 32 channels (4 swap16_f32)
        float inv0, inv1, inv2, inv3;
        auto calc_inv = [&](int st) -> float {
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a = (float)x[st][0][i], b = (float)x[st][1][i];
                ss = fmaf(a, a, fmaf(b, b, ss));
            }
            ss += swap16_f32(ss);
            return rsqrtf(ss * (1.0f / (float)M4_C) + 1e-5f);
        };
        inv0 = calc_inv(0); inv1 = calc_inv(1); inv2 = calc_inv(2); inv3 = calc_inv(3);

        // 3b) Depthwise 3x3 + Axial via 100% 1-cycle DPP!
        f16x8 u[4][2];
        #pragma unroll
        for (int ck = 0; ck < 2; ++ck) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int cc = ck * 16 + khalf + i;
                float g = (float)rg[cc] * sc_rg;
                float n0 = (float)x[0][ck][i] * inv0 * g;
                float n1 = (float)x[1][ck][i] * inv1 * g;
                float n2 = (float)x[2][ck][i] * inv2 * g;
                float n3 = (float)x[3][ck][i] * inv3 * g;

                const int16_t* k = dw + cc * 9;
                float k0 = (float)k[0], k1 = (float)k[1], k2 = (float)k[2];
                float k3 = (float)k[3], k4 = (float)k[4], k5 = (float)k[5];
                float k6 = (float)k[6], k7 = (float)k[7], k8 = (float)k[8];

                auto h3 = [&](float v, float& t, float& m, float& b) {
                    // CRITICAL: execute DPP unconditionally under full EXEC mask before col masking!
                    float l_raw = dpp_f32<0x111>(v);
                    float r_raw = dpp_f32<0x101>(v);
                    float l = (col > 0) ? l_raw : 0.0f;
                    float r = (col < 7) ? r_raw : 0.0f;
                    t = fmaf(l, k0, fmaf(v, k1, r * k2));
                    m = fmaf(l, k3, fmaf(v, k4, r * k5));
                    b = fmaf(l, k6, fmaf(v, k7, r * k8));
                };
                float t0, m0, b0, t1, m1, b1, t2, m2, b2, t3, m3, b3;
                h3(n0, t0, m0, b0); h3(n1, t1, m1, b1); h3(n2, t2, m2, b2); h3(n3, t3, m3, b3);

                float d0 = m0 + dpp_f32<0x118>(t0)                    + dpp_f32<0x108>(b0) + dpp_f32<0x118>(b1);
                float d1 = m1 + dpp_f32<0x118>(t1) + dpp_f32<0x108>(t0) + dpp_f32<0x108>(b1) + dpp_f32<0x118>(b2);
                float d2 = m2 + dpp_f32<0x118>(t2) + dpp_f32<0x108>(t1) + dpp_f32<0x108>(b2) + dpp_f32<0x118>(b3);
                float d3 = m3 + dpp_f32<0x118>(t3) + dpp_f32<0x108>(t2) + dpp_f32<0x108>(b3);

                auto rsum8 = [](float v) -> float {
                    v += dpp_f32<0x0B1>(v);
                    v += dpp_f32<0x04E>(v);
                    v += dpp_f32<0x141>(v);
                    return v;
                };
                float rs0 = rsum8(n0), rs1 = rsum8(n1), rs2 = rsum8(n2), rs3 = rsum8(n3);
                float cs = n0 + n1 + n2 + n3;
                cs += dpp_f32<0x118>(cs) + dpp_f32<0x108>(cs);
                float gs = rs0 + rs1 + rs2 + rs3;
                gs += dpp_f32<0x118>(gs) + dpp_f32<0x108>(gs);

                float aw_r = (float)ax[cc] * sc_ax * 0.125f;
                float aw_c = (float)ax[M4_C + cc] * sc_ax * 0.125f;
                float aw_g = (float)ax[2 * M4_C + cc] * sc_ax * (1.0f / 64.0f);
                float ph_b = ((float)phw[cc] * phase + (float)phw[M4_C + cc] * phase2) * sc_ph;
                float shared = fmaf(cs, aw_c, fmaf(gs, aw_g, (float)db[cc] * sc_db + ph_b));

                u[0][ck][i] = (_Float16)fmaf(d0, sc_dw, fmaf(rs0, aw_r, shared));
                u[1][ck][i] = (_Float16)fmaf(d1, sc_dw, fmaf(rs1, aw_r, shared));
                u[2][ck][i] = (_Float16)fmaf(d2, sc_dw, fmaf(rs2, aw_r, shared));
                u[3][ck][i] = (_Float16)fmaf(d3, sc_dw, fmaf(rs3, aw_r, shared));
                asm volatile("" : "+v"(u[0][ck]), "+v"(u[1][ck]), "+v"(u[2][ck]), "+v"(u[3][ck]));
            }
        }

        // 3c) Pointwise PW1+PW2 (64 WMMAs!) in 2 stripe-pairs -> halves acc_x VGPRs (64->32) -> <= 192 VGPRs!
        #pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
            int s0 = sp * 2;
            int s1 = s0 + 1;
            f32x8 ax00, ax01, ax10, ax11;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float b2_0 = (float)pb2[khalf + i] * sc_b2;
                float b2_1 = (float)pb2[16 + khalf + i] * sc_b2;
                ax00[i] = (float)x[s0][0][i] + b2_0;
                ax01[i] = (float)x[s0][1][i] + b2_1;
                ax10[i] = (float)x[s1][0][i] + b2_0;
                ax11[i] = (float)x[s1][1][i] + b2_1;
            }
            #pragma unroll 1
            for (int ht = 0; ht < 4; ++ht) {
                int h_base = ht * 16;
                f16x8 w1_k0 = ld_w_f16x8(pw1_f16, h_base + sq16, khalf,      M4_C);
                f16x8 w1_k1 = ld_w_f16x8(pw1_f16, h_base + sq16, khalf + 16, M4_C);

                f32x8 hc0 = {0,0,0,0,0,0,0,0};
                f32x8 hc1 = {0,0,0,0,0,0,0,0};
                hc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k0, u[s0][0], hc0);
                hc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k1, u[s0][1], hc0);
                hc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k0, u[s1][0], hc1);
                hc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k1, u[s1][1], hc1);

                f16x8 h0, h1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float b1v = (float)pb1[h_base + khalf + i] * sc_b1;
                    h0[i] = (_Float16)fmaxf(0.0f, fmaf(hc0[i], sc_p1, b1v));
                    h1[i] = (_Float16)fmaxf(0.0f, fmaf(hc1[i], sc_p1, b1v));
                }

                f16x8 w2_n0 = ld_w_f16x8(pw2_f16, sq16,      h_base + khalf, M4_PW_H);
                f16x8 w2_n1 = ld_w_f16x8(pw2_f16, sq16 + 16, h_base + khalf, M4_PW_H);

                f32x8 d00 = {0,0,0,0,0,0,0,0}, d01 = {0,0,0,0,0,0,0,0};
                f32x8 d10 = {0,0,0,0,0,0,0,0}, d11 = {0,0,0,0,0,0,0,0};
                d00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2_n0, h0, d00);
                d01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2_n1, h0, d01);
                d10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2_n0, h1, d10);
                d11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2_n1, h1, d11);

                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ax00[i] = fmaf(d00[i], sc_p2, ax00[i]);
                    ax01[i] = fmaf(d01[i], sc_p2, ax01[i]);
                    ax10[i] = fmaf(d10[i], sc_p2, ax10[i]);
                    ax11[i] = fmaf(d11[i], sc_p2, ax11[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                x[s0][0][i] = (_Float16)ax00[i];
                x[s0][1][i] = (_Float16)ax01[i];
                x[s1][0][i] = (_Float16)ax10[i];
                x[s1][1][i] = (_Float16)ax11[i];
            }
        }
    }

    // 4. Final RMSNorm
    {
        float sc_frg = get_q115_scale_v4(smem, SC4_FINAL_RMS_G);
        const int16_t* frg = smem + OFF4_FINAL_RMS_G;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a = (float)x[st][0][i], b = (float)x[st][1][i];
                ss = fmaf(a, a, fmaf(b, b, ss));
            }
            ss += swap16_f32(ss);
            float inv = rsqrtf(ss * (1.0f / (float)M4_C) + 1e-5f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                x[st][0][i] = (_Float16)((float)x[st][0][i] * inv * ((float)frg[khalf + i] * sc_frg));
                x[st][1][i] = (_Float16)((float)x[st][1][i] * inv * ((float)frg[16 + khalf + i] * sc_frg));
            }
        }
    }

    // 5. Optional Policy Head (16 WMMAs + 4 swap16_f32, 0 ds_bpermute!)
    if constexpr (COMPILE_POLICY) {
        if (need_policy) {
            const float sc_pw1 = get_q115_scale_v4(smem, SC4_POL_W1) * 256.0f;
            const float sc_pb1 = get_q115_scale_v4(smem, SC4_POL_POS_B1);
            const float sc_pph = get_q115_scale_v4(smem, SC4_POL_PH_W1);
            const float sc_pw2 = get_q115_scale_v4(smem, SC4_POL_W2);
            const float pol_b2 = (float)smem[OFF4_POL_B2] * get_q115_scale_v4(smem, SC4_POL_B2);
            const _Float16* pol_w1 = smem_f16 + OFF4_POL_W1;
            const int16_t* pol_pb  = smem + OFF4_POL_POS_B1;
            const int16_t* pol_ph  = smem + OFF4_POL_PH_W1;
            const int16_t* pol_w2  = smem + OFF4_POL_W2;

            f16x8 wp_n0k0 = ld_w_f16x8(pol_w1, sq16,      khalf,      M4_C);
            f16x8 wp_n0k1 = ld_w_f16x8(pol_w1, sq16,      khalf + 16, M4_C);
            f16x8 wp_n1k0 = ld_w_f16x8(pol_w1, sq16 + 16, khalf,      M4_C);
            f16x8 wp_n1k1 = ld_w_f16x8(pol_w1, sq16 + 16, khalf + 16, M4_C);

            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                f32x8 p0 = {0,0,0,0,0,0,0,0};
                f32x8 p1 = {0,0,0,0,0,0,0,0};
                p0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wp_n0k0, x[st][0], p0);
                p0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wp_n0k1, x[st][1], p0);
                p1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wp_n1k0, x[st][0], p1);
                p1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wp_n1k1, x[st][1], p1);

                int sq = st * 16 + sq16;
                int orb = sq_d4_orbit(sq);
                const int16_t* pb_orb = pol_pb + orb * M4_POL_H;
                float logit = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int m0 = khalf + i, m1 = 16 + khalf + i;
                    float h0 = fmaxf(0.0f, fmaf(p0[i], sc_pw1, (float)pb_orb[m0] * sc_pb1 + (float)pol_ph[m0] * phase * sc_pph));
                    float h1 = fmaxf(0.0f, fmaf(p1[i], sc_pw1, (float)pb_orb[m1] * sc_pb1 + (float)pol_ph[m1] * phase * sc_pph));
                    logit = fmaf(h0, (float)pol_w2[m0], fmaf(h1, (float)pol_w2[m1], logit));
                }
                logit += swap16_f32(logit);
                if (half == 0) out_pol[sq] = fmaf(logit, sc_pw2, pol_b2);
            }
        }
    }

    // 6. Dual Value + WinProb Head (100% DPP + swap16 + readlane, ZERO scratch, 0 ds_bpermute!)
    {
        float sc_sk  = get_q115_scale_v4(smem, SC4_VAL_SKIP);
        float sc_v1  = get_q115_scale_v4(smem, SC4_VAL_W1);
        float sc_vb1 = get_q115_scale_v4(smem, SC4_VAL_B1);
        float sc_v2  = get_q115_scale_v4(smem, SC4_VAL_W2);
        float sc_vb2 = get_q115_scale_v4(smem, SC4_VAL_B2);
        float sc_w2  = get_q115_scale_v4(smem, SC4_WIN_W2);
        float sc_wb2 = get_q115_scale_v4(smem, SC4_WIN_B2);
        const int16_t* vsk = smem + OFF4_VAL_SKIP;
        const int16_t* vw1 = smem + OFF4_VAL_W1;
        const int16_t* vb1 = smem + OFF4_VAL_B1;
        const int16_t* vw2 = smem + OFF4_VAL_W2;
        const int16_t* vb2 = smem + OFF4_VAL_B2;
        const int16_t* ww2 = smem + OFF4_WIN_W2;
        const int16_t* wb2 = smem + OFF4_WIN_B2;

        const bool e0 = ((EDGE_RING_MASK >> (0 * 16 + sq16)) & 1ULL) != 0ULL;
        const bool e1 = ((EDGE_RING_MASK >> (1 * 16 + sq16)) & 1ULL) != 0ULL;
        const bool e2 = ((EDGE_RING_MASK >> (2 * 16 + sq16)) & 1ULL) != 0ULL;
        const bool e3 = ((EDGE_RING_MASK >> (3 * 16 + sq16)) & 1ULL) != 0ULL;

        const int16_t* w1_m = vw1 + lane * M4_VAL_IN;
        float acc = 0.0f;

        #pragma unroll
        for (int ck = 0; ck < 2; ++ck) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v0 = (float)x[0][ck][i];
                float v1 = (float)x[1][ck][i];
                float v2 = (float)x[2][ck][i];
                float v3 = (float)x[3][ck][i];

                float gm_mine = stripe16_sum(v0 + v1 + v2 + v3) * (1.0f / 64.0f);
                float ge_mine = stripe16_sum((e0 ? v0 : 0.0f) + (e1 ? v1 : 0.0f) + (e2 ? v2 : 0.0f) + (e3 ? v3 : 0.0f)) * (1.0f / 28.0f);
                float gx_mine = stripe16_max(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));

                float gm_other = swap16_f32(gm_mine);
                float ge_other = swap16_f32(ge_mine);
                float gx_other = swap16_f32(gx_mine);

                int c_mine  = ck * 16 + khalf + i;
                int c_other = c_mine ^ 8;
                acc = fmaf(gm_mine,  (float)w1_m[c_mine],            acc);
                acc = fmaf(ge_mine,  (float)w1_m[M4_C + c_mine],     acc);
                acc = fmaf(gx_mine,  (float)w1_m[2 * M4_C + c_mine], acc);
                acc = fmaf(gm_other, (float)w1_m[c_other],           acc);
                acc = fmaf(ge_other, (float)w1_m[M4_C + c_other],    acc);
                acc = fmaf(gx_other, (float)w1_m[2 * M4_C + c_other],acc);
                asm volatile("" : "+v"(acc));
            }
        }

        #pragma unroll 1
        for (int i = 0; i < 31; ++i) {
            float av = readlane_f32(aux_lane, i);
            acc = fmaf(av, (float)w1_m[96 + i], acc);
        }
        acc = fmaf(c24_max, (float)w1_m[127], acc);
        acc = fmaf(c24_min, (float)w1_m[128], acc);
        acc = fmaf(c33_max, (float)w1_m[129], acc);
        acc = fmaf(c33_min, (float)w1_m[130], acc);

        float vh = fmaxf(0.0f, fmaf(acc, sc_v1, (float)vb1[lane] * sc_vb1));

        // Zero-scratch phase bucket interpolation (no stack array!)
        float t = fmaxf(0.0f, fminf(3.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
        int idx_pb = (int)t;
        float frac = (idx_pb >= 3) ? 0.0f : (t - (float)idx_pb);
        float w_a = (idx_pb >= 3) ? 1.0f : (1.0f - frac);
        float w_b = (idx_pb >= 3) ? 0.0f : frac;
        int pb_a = (idx_pb >= 3) ? 3 : idx_pb;
        int pb_b = (idx_pb >= 3) ? 3 : (idx_pb + 1);

        float raw_v = 0.0f, raw_w = 0.0f;
        auto accum_pb = [&](int pb, float wt) {
            if (wt == 0.0f) return;
            float sum_v = wave32_sum_dpp(vh * (float)vw2[pb * M4_VAL_H + lane]);
            float sum_w = wave32_sum_dpp(vh * (float)ww2[pb * M4_VAL_H + lane]);
            float sk_part = (lane >= 24 && lane < 31) ? (aux_lane * (float)vsk[pb * M4_PAT_FAMS + (lane - 24)]) : 0.0f;
            float skip = wave32_sum_dpp(sk_part);
            raw_v = fmaf(wt, fmaf(sum_v, sc_v2, fmaf(skip, sc_sk, (float)vb2[pb] * sc_vb2)), raw_v);
            raw_w = fmaf(wt, fmaf(sum_w, sc_w2, (float)wb2[pb] * sc_wb2), raw_w);
        };
        accum_pb(pb_a, w_a);
        if (w_b > 0.0f) accum_pb(pb_b, w_b);

        out_val_disc  = 64.0f * tanhf(raw_v);
        out_win_logit = raw_w;
    }
}

// ============================================================================
// H2.1: Bounded Zero-Transpose Stripe-4 WMMA+DPP Batch Evaluation Kernel
// ============================================================================
template <int WG_THREADS, bool NEED_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1)
__attribute__((amdgpu_waves_per_eu((WG_THREADS == 512) ? 8 : (WG_THREADS / 64), 16)))
void eval_lds_v5_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_boards,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies,
    int B
) {
    __shared__ __align__(16) int16_t smem[MODEL4_TOTAL_I16];
    load_model_to_lds_v5<WG_THREADS>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int wave_in_wg = threadIdx.x >> 5;
    const int total_waves = gridDim.x * WAVES_PER_WG;
    const int global_wave = blockIdx.x * WAVES_PER_WG + wave_in_wg;

    for (int pos = global_wave; pos < B; pos += total_waves) {
        BoardInputV5 bi = g_boards[pos];
        float v_disc, w_logit;
        eval_one_board_v5<NEED_POLICY>(smem, bi.P, bi.O, NEED_POLICY, v_disc, w_logit, g_policies ? (g_policies + pos * 64) : nullptr);
        if (lane == 0) {
            g_values[pos] = v_disc;
            g_wins[pos]   = w_logit;
        }
    }
}

// ============================================================================
// H2.2: Bounded Single-Launch GPU-1Ply-Minimax Kernel (ZERO spills, ZERO scratch, <=192 VGPR!)
// Shares ONE single eval_one_board_v5<true> body across Pass 1 (need_pol=true)
// and Pass 2 (need_pol=false) -> ZERO double-inlining, ZERO stack arrays!
// ============================================================================
__device__ __forceinline__ float eval_to_util_dev(float disc, float win_logit, float temp, float win_w) {
    return (1.0f - win_w) * tanhf(disc / temp) + win_w * tanhf(0.5f * win_logit);
}

__device__ __forceinline__ float exact_disc_to_util_dev(int disc) {
    if (disc > 0) return 0.88f + 0.12f * ((float)disc / 64.0f);
    if (disc < 0) return -0.88f + 0.12f * ((float)disc / 64.0f);
    return 0.0f;
}

template <int WG_THREADS>
__global__ __launch_bounds__(WG_THREADS, 1)
__attribute__((amdgpu_waves_per_eu((WG_THREADS == 512) ? 8 : (WG_THREADS / 64), 16)))
void eval_1ply_mm_v5_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_leaves,
    Leaf1PlyResultV5* __restrict__ g_results,
    int B_leaf,
    float value_temp,
    float win_weight,
    float prior_beta
) {
    __shared__ __align__(16) int16_t smem[MODEL4_TOTAL_I16];
    __shared__ uint64_t s_cP[32];
    __shared__ uint64_t s_cO[32];
    __shared__ float    s_cu[32];
    __shared__ int8_t   s_csq[32];
    __shared__ int8_t   s_csign[32];
    __shared__ int8_t   s_cexact[32];
    __shared__ int32_t  s_leaf_nch[2];
    __shared__ float    s_root_v[2];
    __shared__ float    s_root_w[2];

    load_model_to_lds_v5<WG_THREADS>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int bid  = blockIdx.x;
    const int nblk = gridDim.x;
    const int leaves_per_cu_max = (B_leaf + nblk - 1) / nblk;

    for (int base_local = 0; base_local < leaves_per_cu_max; base_local += 2) {
        int li0 = base_local * nblk + bid;
        int li1 = (base_local + 1) * nblk + bid;
        int my_li = (wave == 0) ? li0 : li1;

        if (threadIdx.x < 2) s_leaf_nch[threadIdx.x] = 0;
        __syncthreads();

        // Single-call-site unified loop: pass 0 = roots, pass 1..N = children (handles all <=32 children for any WG!)
        const int max_ch_passes = (32 + WAVES_PER_WG - 1) / WAVES_PER_WG;
        #pragma unroll 1
        for (int pass = 0; pass <= max_ch_passes; ++pass) {
            bool do_eval = false;
            bool do_pol  = false;
            uint64_t bP = 0ULL, bO = 0ULL;
            float* pol_ptr = nullptr;
            int slot_ci = -1;

            if (pass == 0) {
                if (wave < 2 && my_li < B_leaf) {
                    BoardInputV5 bi = g_leaves[my_li];
                    bP = bi.P; bO = bi.O;
                    pol_ptr = g_results[my_li].pol_logits;
                    do_eval = true;
                    do_pol  = true;
                }
            } else {
                int n0 = s_leaf_nch[0];
                int tot_ch = n0 + s_leaf_nch[1];
                if ((pass - 1) * WAVES_PER_WG >= tot_ch) break;
                int ci = (pass - 1) * WAVES_PER_WG + wave;
                if (ci < tot_ch) {
                    slot_ci = (ci < n0) ? ci : (16 + (ci - n0));
                    if (s_csign[slot_ci] != 0) {
                        bP = s_cP[slot_ci]; bO = s_cO[slot_ci];
                        do_eval = true;
                        do_pol  = false;
                    }
                }
            }

            float ev_v = 0.0f, ev_w = 0.0f;
            if (do_eval) {
                eval_one_board_v5<true>(smem, bP, bO, do_pol, ev_v, ev_w, pol_ptr);
            }

            if (pass == 0) {
                if (do_eval && lane == 0) {
                    Leaf1PlyResultV5* res = g_results + my_li;
                    s_root_v[wave] = ev_v;
                    s_root_w[wave] = ev_w;
                    uint64_t moves = legal_moves(bP, bO);
                    int off = wave * 16;
                    if (moves == 0ULL) {
                        if (legal_moves(bO, bP) == 0ULL) {
                            int sc = final_score(bP, bO);
                            s_leaf_nch[wave] = 0;
                            res->root_val_disc = ev_v;
                            res->root_win_logit = ev_w;
                            res->mm_val_disc = (float)sc;
                            res->mm_val_u = exact_disc_to_util_dev(sc);
                            res->num_children = 0;
                            res->exact_disc = sc;
                            res->flags = 1u;
                            res->proved_win_sq = -1;
                        } else {
                            s_cP[off] = bO; s_cO[off] = bP;
                            s_csq[off] = -1; s_csign[off] = -1; s_cexact[off] = 0;
                            s_leaf_nch[wave] = 1;
                        }
                    } else {
                        int total_m = popcnt64(moves);
                        int n_keep = (total_m <= 16) ? total_m : 16;
                        uint64_t rem = moves;
                        for (int i = 0; i < n_keep; ++i) {
                            int picked_sq;
                            if (total_m <= 16) {
                                picked_sq = ctz64(rem);
                                rem &= rem - 1ULL;
                            } else {
                                uint64_t m2 = rem;
                                picked_sq = ctz64(m2);
                                float best_l = res->pol_logits[picked_sq];
                                m2 &= m2 - 1ULL;
                                while (m2) {
                                    int sq = ctz64(m2); m2 &= m2 - 1ULL;
                                    float l = res->pol_logits[sq];
                                    if (l > best_l) { best_l = l; picked_sq = sq; }
                                }
                                rem &= ~(1ULL << picked_sq);
                            }
                            uint64_t cP, cO;
                            apply_move(bP, bO, picked_sq, cP, cO);
                            uint64_t cm = legal_moves(cP, cO);
                            s_csq[off + i] = (int8_t)picked_sq;
                            if (cm == 0ULL) {
                                if (legal_moves(cO, cP) == 0ULL) {
                                    int my_sc = -final_score(cP, cO);
                                    s_csign[off + i] = 0;
                                    s_cexact[off + i] = (int8_t)my_sc;
                                    s_cu[off + i] = exact_disc_to_util_dev(my_sc);
                                } else {
                                    s_cP[off + i] = cO; s_cO[off + i] = cP;
                                    s_csign[off + i] = +1; s_cexact[off + i] = 0;
                                }
                            } else {
                                s_cP[off + i] = cP; s_cO[off + i] = cO;
                                s_csign[off + i] = -1; s_cexact[off + i] = 0;
                            }
                        }
                        s_leaf_nch[wave] = n_keep;
                    }
                }
                __syncthreads();
            } else {
                if (do_eval && lane == 0) {
                    float u = eval_to_util_dev(ev_v, ev_w, value_temp, win_weight);
                    s_cu[slot_ci] = (s_csign[slot_ci] < 0) ? -u : u;
                }
            }
        }
        __syncthreads();

        // BACKUP: Waves 0 & 1 reduce exact 1-ply minimax + sharpen priors!
        if (wave < 2 && lane == 0) {
            int n = s_leaf_nch[wave];
            if (my_li < B_leaf && n > 0) {
                int off = wave * 16;
                Leaf1PlyResultV5* res = g_results + my_li;
                res->root_val_disc  = s_root_v[wave];
                res->root_win_logit = s_root_w[wave];

                if (n == 1 && s_csq[off] < 0) {
                    float u = s_cu[off];
                    res->mm_val_u = u;
                    float uc = fmaxf(-0.995f, fminf(0.995f, u));
                    res->mm_val_disc = atanhf(uc) * value_temp;
                    res->num_children = -1;
                    res->exact_disc = 0;
                    res->flags = 4u;
                    res->proved_win_sq = -1;
                } else {
                    float best_u = -1e9f;
                    bool all_exact = true;
                    int best_ex = -100, proved_win_sq = -1, best_win_d = -100;
                    for (int i = 0; i < n; ++i) {
                        float u = s_cu[off + i];
                        if (u > best_u) best_u = u;
                        if (s_csign[off + i] == 0) {
                            int d = (int)s_cexact[off + i];
                            if (d > best_ex) best_ex = d;
                            if (d > 0 && d > best_win_d) { best_win_d = d; proved_win_sq = (int)s_csq[off + i]; }
                        } else {
                            all_exact = false;
                        }
                    }
                    if (prior_beta > 0.0f) {
                        for (int i = 0; i < n; ++i) {
                            int sq = (int)s_csq[off + i];
                            res->pol_logits[sq] += prior_beta * (s_cu[off + i] - best_u);
                        }
                    }
                    res->num_children = n;
                    res->mm_val_u = best_u;
                    if (all_exact && best_ex > -100) {
                        res->exact_disc = best_ex;
                        res->mm_val_disc = (float)best_ex;
                        res->flags = 1u | ((proved_win_sq >= 0) ? 2u : 0u);
                    } else {
                        float uc = fmaxf(-0.995f, fminf(0.995f, best_u));
                        res->mm_val_disc = atanhf(uc) * value_temp;
                        res->exact_disc = (proved_win_sq >= 0) ? best_win_d : 0;
                        res->flags = (proved_win_sq >= 0) ? 2u : 0u;
                    }
                    res->proved_win_sq = proved_win_sq;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Host Driver Class: VRAM + hipMemcpyAsync Double-Buffered Async Evaluator
// ============================================================================
class HipLdsEvaluatorV5 {
public:
    HipLdsEvaluatorV5() = default;
    ~HipLdsEvaluatorV5() { release(); }

    HipLdsEvaluatorV5(const HipLdsEvaluatorV5&) = delete;
    HipLdsEvaluatorV5& operator=(const HipLdsEvaluatorV5&) = delete;

    void init(const std::vector<int16_t>& model, int max_batch = 2048) {
        release();
        if ((int)model.size() != MODEL4_TOTAL_I16) {
            throw std::runtime_error("HipLdsEvaluatorV5::init invalid model size");
        }
        max_batch_ = max_batch;
        check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "hipStreamCreate");
        check(hipMalloc(&d_model_, MODEL4_TOTAL_BYTES), "hipMalloc d_model");
        check(hipMemcpy(d_model_, model.data(), MODEL4_TOTAL_BYTES, hipMemcpyHostToDevice), "hipMemcpy model");

        for (int s = 0; s < 2; ++s) {
            check(hipEventCreateWithFlags(&events_[s], hipEventDisableTiming), "hipEventCreate");
            check(hipHostMalloc((void**)&h_boards_[s],   (size_t)max_batch * sizeof(BoardInputV5)), "hipHostMalloc boards");
            check(hipHostMalloc((void**)&h_values_[s],   (size_t)max_batch * sizeof(float)),        "hipHostMalloc values");
            check(hipHostMalloc((void**)&h_wins_[s],     (size_t)max_batch * sizeof(float)),        "hipHostMalloc wins");
            check(hipHostMalloc((void**)&h_policies_[s], (size_t)max_batch * 64 * sizeof(float)),   "hipHostMalloc policies");
            check(hipHostMalloc((void**)&h_1ply_[s],     (size_t)max_batch * sizeof(Leaf1PlyResultV5)), "hipHostMalloc 1ply");

            check(hipMalloc(&d_boards_[s],   (size_t)max_batch * sizeof(BoardInputV5)), "hipMalloc boards");
            check(hipMalloc(&d_values_[s],   (size_t)max_batch * sizeof(float)),        "hipMalloc values");
            check(hipMalloc(&d_wins_[s],     (size_t)max_batch * sizeof(float)),        "hipMalloc wins");
            check(hipMalloc(&d_policies_[s], (size_t)max_batch * 64 * sizeof(float)),   "hipMalloc policies");
            check(hipMalloc(&d_1ply_[s],     (size_t)max_batch * sizeof(Leaf1PlyResultV5)), "hipMalloc 1ply");
        }

        for (int i = 0; i < std::min(max_batch, 512); ++i) h_boards_[0][i] = {INIT_BLACK, INIT_WHITE};
        eval_batch(1);
        if (max_batch >= 256) eval_batch(256);
        if (max_batch >= 512) eval_batch(512);
        eval_1ply_batch(std::min(max_batch, 64), 9.5f, 0.38f, 0.0f);
        initialized_ = true;
    }

    BoardInputV5*           host_boards_ptr(int slot = 0)         { return h_boards_[slot & 1]; }
    const float*            host_values_ptr(int slot = 0) const   { return h_values_[slot & 1]; }
    const float*            host_wins_ptr(int slot = 0)   const   { return h_wins_[slot & 1]; }
    const float*            host_policies_ptr(int slot = 0) const { return h_policies_[slot & 1]; }
    const Leaf1PlyResultV5* host_1ply_ptr(int slot = 0)   const   { return h_1ply_[slot & 1]; }
    int max_batch() const { return max_batch_; }
    hipStream_t stream() const { return stream_; }

    void submit_batch(int slot, int B, bool need_policy = true) {
        if (B <= 0) return;
        if (B > max_batch_) throw std::runtime_error("submit_batch: B exceeds max_batch");
        int s = slot & 1;

        check(hipMemcpyAsync(d_boards_[s], h_boards_[s], (size_t)B * sizeof(BoardInputV5), hipMemcpyHostToDevice, stream_), "H2D boards");

        if (need_policy) {
            if (B <= 256) {
                int grid = std::max(1, std::min(64, (B + 3) / 4));
                hipLaunchKernelGGL(HIP_KERNEL_NAME(eval_lds_v5_kernel<128, true>),
                                   dim3(grid), dim3(128), 0, stream_,
                                   d_model_, d_boards_[s], d_values_[s], d_wins_[s], d_policies_[s], B);
            } else {
                // WG=256 (8 waves/CU, Occ=4) keeps ALL 64 CUs active even at >192 VGPRs!
                int grid = std::min(64, (B + 7) / 8);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(eval_lds_v5_kernel<256, true>),
                                   dim3(grid), dim3(256), 0, stream_,
                                   d_model_, d_boards_[s], d_values_[s], d_wins_[s], d_policies_[s], B);
            }
        } else {
            if (B <= 256) {
                int grid = std::max(1, std::min(64, (B + 3) / 4));
                hipLaunchKernelGGL(HIP_KERNEL_NAME(eval_lds_v5_kernel<128, false>),
                                   dim3(grid), dim3(128), 0, stream_,
                                   d_model_, d_boards_[s], d_values_[s], d_wins_[s], nullptr, B);
            } else {
                int grid = std::min(64, (B + 7) / 8);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(eval_lds_v5_kernel<256, false>),
                                   dim3(grid), dim3(256), 0, stream_,
                                   d_model_, d_boards_[s], d_values_[s], d_wins_[s], nullptr, B);
            }
        }

        check(hipMemcpyAsync(h_values_[s], d_values_[s], (size_t)B * sizeof(float), hipMemcpyDeviceToHost, stream_), "D2H vals");
        check(hipMemcpyAsync(h_wins_[s],   d_wins_[s],   (size_t)B * sizeof(float), hipMemcpyDeviceToHost, stream_), "D2H wins");
        if (need_policy) {
            check(hipMemcpyAsync(h_policies_[s], d_policies_[s], (size_t)B * 64 * sizeof(float), hipMemcpyDeviceToHost, stream_), "D2H pols");
        }
        check(hipEventRecord(events_[s], stream_), "hipEventRecord");
    }

    void submit_1ply_batch(int slot, int B_leaf, float value_temp, float win_weight, float prior_beta) {
        if (B_leaf <= 0) return;
        if (B_leaf > max_batch_) throw std::runtime_error("submit_1ply_batch: B_leaf exceeds max_batch");
        int s = slot & 1;

        check(hipMemcpyAsync(d_boards_[s], h_boards_[s], (size_t)B_leaf * sizeof(BoardInputV5), hipMemcpyHostToDevice, stream_), "H2D 1ply");
        int grid = std::max(1, std::min(64, B_leaf));
        hipLaunchKernelGGL(HIP_KERNEL_NAME(eval_1ply_mm_v5_kernel<256>),
                           dim3(grid), dim3(256), 0, stream_,
                           d_model_, d_boards_[s], d_1ply_[s], B_leaf, value_temp, win_weight, prior_beta);
        check(hipMemcpyAsync(h_1ply_[s], d_1ply_[s], (size_t)B_leaf * sizeof(Leaf1PlyResultV5), hipMemcpyDeviceToHost, stream_), "D2H 1ply");
        check(hipEventRecord(events_[s], stream_), "hipEventRecord 1ply");
    }

    void wait_batch(int slot) {
        check(hipEventSynchronize(events_[slot & 1]), "hipEventSynchronize");
    }

    bool is_batch_done(int slot) const {
        return hipEventQuery(events_[slot & 1]) == hipSuccess;
    }

    void eval_batch(int B, bool need_policy = true) {
        submit_batch(0, B, need_policy);
        wait_batch(0);
    }

    void eval_1ply_batch(int B_leaf, float value_temp, float win_weight, float prior_beta) {
        submit_1ply_batch(0, B_leaf, value_temp, win_weight, prior_beta);
        wait_batch(0);
    }

    void release() {
        if (d_model_) { (void)hipFree(d_model_); d_model_ = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (events_[s])     { (void)hipEventDestroy(events_[s]); events_[s] = nullptr; }
            if (h_boards_[s])   { (void)hipHostFree(h_boards_[s]); h_boards_[s] = nullptr; }
            if (h_values_[s])   { (void)hipHostFree(h_values_[s]); h_values_[s] = nullptr; }
            if (h_wins_[s])     { (void)hipHostFree(h_wins_[s]);   h_wins_[s] = nullptr; }
            if (h_policies_[s]) { (void)hipHostFree(h_policies_[s]); h_policies_[s] = nullptr; }
            if (h_1ply_[s])     { (void)hipHostFree(h_1ply_[s]);   h_1ply_[s] = nullptr; }
            if (d_boards_[s])   { (void)hipFree(d_boards_[s]); d_boards_[s] = nullptr; }
            if (d_values_[s])   { (void)hipFree(d_values_[s]); d_values_[s] = nullptr; }
            if (d_wins_[s])     { (void)hipFree(d_wins_[s]);   d_wins_[s] = nullptr; }
            if (d_policies_[s]) { (void)hipFree(d_policies_[s]); d_policies_[s] = nullptr; }
            if (d_1ply_[s])     { (void)hipFree(d_1ply_[s]);   d_1ply_[s] = nullptr; }
        }
        if (stream_) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
        initialized_ = false;
    }

private:
    static void check(hipError_t err, const char* msg) {
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("HIP error in ") + msg + ": " + hipGetErrorString(err));
        }
    }

    bool initialized_ = false;
    int max_batch_ = 0;
    hipStream_t stream_ = nullptr;
    hipEvent_t events_[2] = {nullptr, nullptr};
    int16_t* d_model_ = nullptr;
    BoardInputV5*     h_boards_[2]   = {nullptr, nullptr};
    BoardInputV5*     d_boards_[2]   = {nullptr, nullptr};
    float*            h_values_[2]   = {nullptr, nullptr};
    float*            d_values_[2]   = {nullptr, nullptr};
    float*            h_wins_[2]     = {nullptr, nullptr};
    float*            d_wins_[2]     = {nullptr, nullptr};
    float*            h_policies_[2] = {nullptr, nullptr};
    float*            d_policies_[2] = {nullptr, nullptr};
    Leaf1PlyResultV5* h_1ply_[2]     = {nullptr, nullptr};
    Leaf1PlyResultV5* d_1ply_[2]     = {nullptr, nullptr};
};

} // namespace othello_v5
