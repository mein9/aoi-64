#pragma once

#include "model_spec_v5_axial.hpp"
#include "eval_lds_v5.hip"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <algorithm>

namespace othello_v5 {

// ============================================================================
// OthelloSuperAxial-v5 (V5-A, V5-B, V5-C): Streamlined RDNA4 (gfx1201) WMMA+DPP
// - 100% Display-Safe Bounded Launches (< 1 ms, ZERO spin loops!)
// - Supports all 3 <= 63.80 KB Q1.15 architectures:
//     ARCH 0 (V5-A): 3 Blks (C=32, PW_H=48), SiLU+FiLM, 26 pats (6 fam), 63,952 B
//     ARCH 1 (V5-B): 2 Blks (C=32, PW_H=48), SiLU+FiLM, 1P C33 + 2P {C24,Edge8,Diag8}
//                    (interleaved 1x ds_read_b32!), 65,072 B
//     ARCH 2 (V5-C): 2 Blks (C=32, PW_H=64), SiLU+FiLM, 30 pats (7 fam), 64,000 B
// - Zero ds_bpermute_b32, compact 2-acc fused Wave32 Value Head (~320 insts vs 2,458!).
// ============================================================================

template <int ARCH>
__device__ __forceinline__ float eval_pattern_ax5(
    const int16_t* smem, uint64_t P, uint64_t O, int inst_id,
    float w_early, float w_late
) {
    using L = Ax5Layout<ARCH>;
    if constexpr (L::IS_2P) {
        if (inst_id >= 14 && inst_id < 26) return 0.0f;
    } else if constexpr (ARCH == 0) {
        if (inst_id >= 22 && inst_id < 26) return 0.0f;
    }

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
    bool is2p = false;

    if (inst_id < 8) {
        off = L::OFF_PAT_C24; sc_idx = L::SC_PAT_C24; is2p = L::IS_2P;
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
        int is7 = (!L::IS_2P && inst_id >= 18 && inst_id < 22) ? 1 : 0;
        if (inst_id < 12)      { off = L::OFF_PAT_EDGE;  sc_idx = L::SC_PAT_EDGE;  is2p = L::IS_2P; }
        else if (inst_id < 14) { off = L::OFF_PAT_DIAG8; sc_idx = L::SC_PAT_DIAG8; is2p = L::IS_2P; }
        else if (inst_id < 18) { off = L::OFF_PAT_ROW2;  sc_idx = L::SC_PAT_ROW2; }
        else if (inst_id < 22) { off = L::OFF_PAT_DIAG7; sc_idx = L::SC_PAT_DIAG7; }
        else                   { off = L::OFF_PAT_ROW3;  sc_idx = L::SC_PAT_ROW3; }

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
        off = L::OFF_PAT_C33; sc_idx = L::SC_PAT_C33;
        int a0 = (int)((pk >> 2)  & 3u), b0 = (int)((pk >> 6)  & 3u);
        int a1 = (int)((pk >> 4)  & 3u), b1 = (int)((pk >> 12) & 3u);
        int a2 = (int)((pk >> 10) & 3u), b2 = (int)((pk >> 14) & 3u);
        int f0 = (int)(pk & 3u), f1 = (int)((pk >> 8) & 3u), f2 = (int)((pk >> 16) & 3u);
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
    float raw_v;
    if (L::IS_2P && is2p) {
        // 1 single 32-bit LDS load reads BOTH (early, late) int16 weights!
        int32_t packed = *reinterpret_cast<const int32_t*>(smem + off + idx * 2);
        int16_t ve = (int16_t)(packed & 0xFFFF);
        int16_t vl = (int16_t)(packed >> 16);
        raw_v = fmaf((float)ve, w_early, (float)vl * w_late);
    } else {
        raw_v = (float)smem[off + idx];
    }
    return raw_v * get_q115_scale_ax5(smem, sc_idx) * (float)sign;
}

template <int WG_THREADS, int ARCH>
__device__ __forceinline__ void load_model_to_lds_ax5(
    const int16_t* __restrict__ g_model,
    int16_t* __restrict__ smem
) {
    using L = Ax5Layout<ARCH>;
    const uint4* g_src = reinterpret_cast<const uint4*>(g_model);
    uint4* s_dst = reinterpret_cast<uint4*>(smem);
    constexpr int N_U4 = L::TOTAL_BYTES / 16;
    #pragma unroll 4
    for (int i = threadIdx.x; i < N_U4; i += WG_THREADS) {
        s_dst[i] = g_src[i];
    }
    __syncthreads();

    _Float16* smem_f16 = reinterpret_cast<_Float16*>(smem);
    constexpr float W_PRESCALE = 1.0f / 256.0f;

    for (int i = threadIdx.x; i < AX5_C * AX5_C_IN; i += WG_THREADS) {
        smem_f16[L::OFF_STEM_W + i] = (_Float16)((float)g_model[L::OFF_STEM_W + i] * W_PRESCALE);
    }
    #pragma unroll
    for (int blk = 0; blk < L::N_BLOCKS; ++blk) {
        int off_pw1 = L::OFF_BLOCKS + blk * L::SZ_BLOCK + AX5_BLK_PW1_W;
        int off_pw2 = L::OFF_BLOCKS + blk * L::SZ_BLOCK + L::BLK_PW2_W;
        for (int i = threadIdx.x; i < L::PW_H * AX5_C; i += WG_THREADS) {
            smem_f16[off_pw1 + i] = (_Float16)((float)g_model[off_pw1 + i] * W_PRESCALE);
            int in_m  = i >> 5;
            int out_c = i & 31;
            smem_f16[off_pw2 + out_c * L::PW_H + in_m] = (_Float16)((float)g_model[off_pw2 + i] * W_PRESCALE);
        }
    }
    for (int i = threadIdx.x; i < AX5_POL_H * AX5_C; i += WG_THREADS) {
        smem_f16[L::OFF_POL_W1 + i] = (_Float16)((float)g_model[L::OFF_POL_W1 + i] * W_PRESCALE);
    }
    __syncthreads();
}

template <int ARCH, bool COMPILE_POLICY>
__device__ __forceinline__ void eval_one_board_ax5(
    const int16_t* __restrict__ smem,
    uint64_t P,
    uint64_t O,
    bool need_policy,
    float& out_val_disc,
    float& out_win_logit,
    float* __restrict__ out_pol
) {
    using L = Ax5Layout<ARCH>;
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
    float w_late  = fminf(1.0f, fmaxf(0.0f, (48.0f - (float)empties) * (1.0f / 36.0f)));
    float w_early = 1.0f - w_late;

    // 1. Pattern Eval (1 Wave32 pass, 0 ds_bpermute)
    float pv_lane = (lane < 30) ? eval_pattern_ax5<ARCH>(smem, P, O, lane, w_early, w_late) : 0.0f;

    float q24_0 = readlane_f32(pv_lane, 0) + readlane_f32(pv_lane, 4);
    float q24_1 = readlane_f32(pv_lane, 1) + readlane_f32(pv_lane, 5);
    float q24_2 = readlane_f32(pv_lane, 2) + readlane_f32(pv_lane, 6);
    float q24_3 = readlane_f32(pv_lane, 3) + readlane_f32(pv_lane, 7);
    float q33_0 = readlane_f32(pv_lane, 26);
    float q33_1 = readlane_f32(pv_lane, 27);
    float q33_2 = readlane_f32(pv_lane, 28);
    float q33_3 = readlane_f32(pv_lane, 29);

    float ps_c24   = q24_0 + q24_1 + q24_2 + q24_3;
    float ps_edge  = readlane_f32(pv_lane, 8)  + readlane_f32(pv_lane, 9)  + readlane_f32(pv_lane, 10) + readlane_f32(pv_lane, 11);
    float ps_diag8 = readlane_f32(pv_lane, 12) + readlane_f32(pv_lane, 13);
    float ps_row2  = L::IS_2P ? 0.0f : (readlane_f32(pv_lane, 14) + readlane_f32(pv_lane, 15) + readlane_f32(pv_lane, 16) + readlane_f32(pv_lane, 17));
    float ps_diag7 = L::IS_2P ? 0.0f : (readlane_f32(pv_lane, 18) + readlane_f32(pv_lane, 19) + readlane_f32(pv_lane, 20) + readlane_f32(pv_lane, 21));
    float ps_row3  = (ARCH >= 2) ? (readlane_f32(pv_lane, 22) + readlane_f32(pv_lane, 23) + readlane_f32(pv_lane, 24) + readlane_f32(pv_lane, 25)) : 0.0f;
    float ps_c33   = q33_0 + q33_1 + q33_2 + q33_3;

    float pat_tot = ps_c24 + ps_edge + ps_diag8 + ps_row2 + ps_diag7 + ps_row3 + ps_c33;

    // Pack glob24[0..23] + ps[0..PAT_FAMS-1] + 4 corner minmax into aux_lane (lanes 0..31) + tail3
    float c24_max = fmaxf(fmaxf(q24_0, q24_1), fmaxf(q24_2, q24_3));
    float c24_min = fminf(fminf(q24_0, q24_1), fminf(q24_2, q24_3));
    float c33_max = fmaxf(fmaxf(q33_0, q33_1), fmaxf(q33_2, q33_3));
    float c33_min = fminf(fminf(q33_0, q33_1), fminf(q33_2, q33_3));

    float aux_lane = compute_glob_lane_v5(lane, P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o);
    if constexpr (ARCH == 1) {
        // PAT_FAMS = 4 -> 24 + 4 + 4 = 32 exact!
        if (lane == 24) aux_lane = ps_c24;
        else if (lane == 25) aux_lane = ps_edge;
        else if (lane == 26) aux_lane = ps_diag8;
        else if (lane == 27) aux_lane = ps_c33;
        else if (lane == 28) aux_lane = c24_max;
        else if (lane == 29) aux_lane = c24_min;
        else if (lane == 30) aux_lane = c33_max;
        else if (lane == 31) aux_lane = c33_min;
    } else if constexpr (ARCH == 0) {
        // PAT_FAMS = 6 -> 24 + 6 + 4 = 34 (lanes 0..31 + tail c33_max, c33_min)
        if (lane == 24) aux_lane = ps_c24;
        else if (lane == 25) aux_lane = ps_edge;
        else if (lane == 26) aux_lane = ps_diag8;
        else if (lane == 27) aux_lane = ps_row2;
        else if (lane == 28) aux_lane = ps_diag7;
        else if (lane == 29) aux_lane = ps_c33;
        else if (lane == 30) aux_lane = c24_max;
        else if (lane == 31) aux_lane = c24_min;
    } else {
        // PAT_FAMS = 7 -> 24 + 7 + 4 = 35 (lanes 0..31 + tail c24_min, c33_max, c33_min)
        if (lane == 24) aux_lane = ps_c24;
        else if (lane == 25) aux_lane = ps_edge;
        else if (lane == 26) aux_lane = ps_diag8;
        else if (lane == 27) aux_lane = ps_row2;
        else if (lane == 28) aux_lane = ps_diag7;
        else if (lane == 29) aux_lane = ps_row3;
        else if (lane == 30) aux_lane = ps_c33;
        else if (lane == 31) aux_lane = c24_max;
    }

    // 2. Balanced 2x calc_flip + 16-Plane Input + WMMA Stem (8 WMMAs, SiLU!)
    f16x8 x[4][2];
    {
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

        const float sc_sw  = get_q115_scale_ax5(smem, L::SC_STEM_W) * 256.0f;
        const float sc_spg = get_q115_scale_ax5(smem, L::SC_STEM_PAT_G);
        const float sc_spb = get_q115_scale_ax5(smem, L::SC_STEM_POS_B);
        const float sc_sph = get_q115_scale_ax5(smem, L::SC_STEM_PH_W);
        const int16_t* spg = smem + L::OFF_STEM_PAT_G;
        const int16_t* spb = smem + L::OFF_STEM_POS_B;
        const int16_t* sph = smem + L::OFF_STEM_PH_W;

        f16x8 w_st0 = ld_w_f16x8(smem_f16 + L::OFF_STEM_W, sq16,      khalf, 16);
        f16x8 w_st1 = ld_w_f16x8(smem_f16 + L::OFF_STEM_W, sq16 + 16, khalf, 16);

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
            f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_st0, inp, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_st1, inp, c1);

            int orb = sq_d4_orbit(sq);
            const int16_t* spb_orb = spb + orb * AX5_C;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int ch0 = khalf + i, ch1 = 16 + khalf + i;
                float bb0 = pat_tot * ((float)spg[ch0] * sc_spg) + ((float)sph[ch0] * phase + (float)sph[AX5_C + ch0] * phase2) * sc_sph;
                float bb1 = pat_tot * ((float)spg[ch1] * sc_spg) + ((float)sph[ch1] * phase + (float)sph[AX5_C + ch1] * phase2) * sc_sph;
                x[st][0][i] = (_Float16)act_ax5_f32<ARCH>(fmaf(c0[i], sc_sw, bb0 + (float)spb_orb[ch0] * sc_spb));
                x[st][1][i] = (_Float16)act_ax5_f32<ARCH>(fmaf(c1[i], sc_sw, bb1 + (float)spb_orb[ch1] * sc_spb));
            }
        }
    }

    // 3. N_BLOCKS Wide Axial + FiLM + SiLU + WMMA Blocks!
    #pragma unroll 1
    for (int blk = 0; blk < L::N_BLOCKS; ++blk) {
        int boff  = L::OFF_BLOCKS + blk * L::SZ_BLOCK;
        int sbase = L::SC_BLK_BASE + blk * 10;
        float sc_rg = get_q115_scale_ax5(smem, sbase + 0);
        float sc_dw = get_q115_scale_ax5(smem, sbase + 1);
        float sc_ax = get_q115_scale_ax5(smem, sbase + 2);
        float sc_db = get_q115_scale_ax5(smem, sbase + 3);
        float sc_ph = get_q115_scale_ax5(smem, sbase + 4);
        float sc_fg = get_q115_scale_ax5(smem, sbase + 5);
        float sc_p1 = get_q115_scale_ax5(smem, sbase + 6) * 256.0f;
        float sc_b1 = get_q115_scale_ax5(smem, sbase + 7);
        float sc_p2 = get_q115_scale_ax5(smem, sbase + 8) * 256.0f;
        float sc_b2 = get_q115_scale_ax5(smem, sbase + 9);

        const int16_t* rg  = smem + boff + AX5_BLK_RMS_G;
        const int16_t* dw  = smem + boff + AX5_BLK_DW_W;
        const int16_t* ax  = smem + boff + AX5_BLK_AX_W;
        const int16_t* db  = smem + boff + AX5_BLK_DW_B;
        const int16_t* phw = smem + boff + AX5_BLK_PH_W;
        const int16_t* fgw = smem + boff + AX5_BLK_FILM_G;
        const _Float16* pw1_f16 = smem_f16 + boff + AX5_BLK_PW1_W;
        const int16_t* pb1 = smem + boff + L::BLK_PW1_B;
        const _Float16* pw2_f16 = smem_f16 + boff + L::BLK_PW2_W;
        const int16_t* pb2 = smem + boff + L::BLK_PW2_B;

        // 3a) RMSNorm
        float inv0, inv1, inv2, inv3;
        auto calc_inv = [&](int st) -> float {
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a = (float)x[st][0][i], b = (float)x[st][1][i];
                ss = fmaf(a, a, fmaf(b, b, ss));
            }
            ss += swap16_f32(ss);
            return rsqrtf(ss * (1.0f / (float)AX5_C) + 1e-5f);
        };
        inv0 = calc_inv(0); inv1 = calc_inv(1); inv2 = calc_inv(2); inv3 = calc_inv(3);

        // 3b) Depthwise 3x3 + Axial + Multiplicative FiLM via 100% 1-cycle DPP!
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
                float aw_c = (float)ax[AX5_C + cc] * sc_ax * 0.125f;
                float aw_g = (float)ax[2 * AX5_C + cc] * sc_ax * (1.0f / 64.0f);
                float shared = fmaf(cs, aw_c, fmaf(gs, aw_g, (float)db[cc] * sc_db));
                float gamma  = 1.0f + ((float)fgw[cc] * phase + (float)fgw[AX5_C + cc] * phase2) * sc_fg;
                float beta   = ((float)phw[cc] * phase + (float)phw[AX5_C + cc] * phase2) * sc_ph;

                u[0][ck][i] = (_Float16)fmaf(fmaf(d0, sc_dw, fmaf(rs0, aw_r, shared)), gamma, beta);
                u[1][ck][i] = (_Float16)fmaf(fmaf(d1, sc_dw, fmaf(rs1, aw_r, shared)), gamma, beta);
                u[2][ck][i] = (_Float16)fmaf(fmaf(d2, sc_dw, fmaf(rs2, aw_r, shared)), gamma, beta);
                u[3][ck][i] = (_Float16)fmaf(fmaf(d3, sc_dw, fmaf(rs3, aw_r, shared)), gamma, beta);
            }
            // H10.1 OPT1: Hoist scheduling barrier to 1/ck (instead of 8/ck): -3.5us, 0 VGPR spills, bit-exact!
            asm volatile("" : "+v"(u[0][ck]), "+v"(u[1][ck]), "+v"(u[2][ck]), "+v"(u[3][ck]));
        }

        // 3c) Pointwise PW1+PW2 (SiLU!) in 2 stripe-pairs
        constexpr int N_HT = L::PW_H / 16;
        #pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
            int s0 = sp * 2, s1 = s0 + 1;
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
            for (int ht = 0; ht < N_HT; ++ht) {
                int h_base = ht * 16;
                f16x8 w1_k0 = ld_w_f16x8(pw1_f16, h_base + sq16, khalf,      AX5_C);
                f16x8 w1_k1 = ld_w_f16x8(pw1_f16, h_base + sq16, khalf + 16, AX5_C);

                f32x8 hc0 = {0,0,0,0,0,0,0,0}, hc1 = {0,0,0,0,0,0,0,0};
                hc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k0, u[s0][0], hc0);
                hc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k1, u[s0][1], hc0);
                hc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k0, u[s1][0], hc1);
                hc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k1, u[s1][1], hc1);

                f16x8 h0, h1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float b1v = (float)pb1[h_base + khalf + i] * sc_b1;
                    h0[i] = (_Float16)act_ax5_f32<ARCH>(fmaf(hc0[i], sc_p1, b1v));
                    h1[i] = (_Float16)act_ax5_f32<ARCH>(fmaf(hc1[i], sc_p1, b1v));
                }

                f16x8 w2_n0 = ld_w_f16x8(pw2_f16, sq16,      h_base + khalf, L::PW_H);
                f16x8 w2_n1 = ld_w_f16x8(pw2_f16, sq16 + 16, h_base + khalf, L::PW_H);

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
        float sc_frg = get_q115_scale_ax5(smem, L::SC_FINAL_RMS);
        const int16_t* frg = smem + L::OFF_FINAL_RMS_G;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a = (float)x[st][0][i], b = (float)x[st][1][i];
                ss = fmaf(a, a, fmaf(b, b, ss));
            }
            ss += swap16_f32(ss);
            float inv = rsqrtf(ss * (1.0f / (float)AX5_C) + 1e-5f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                x[st][0][i] = (_Float16)((float)x[st][0][i] * inv * ((float)frg[khalf + i] * sc_frg));
                x[st][1][i] = (_Float16)((float)x[st][1][i] * inv * ((float)frg[16 + khalf + i] * sc_frg));
            }
        }
    }

    // 5. WMMA Policy Head (32 -> 32 -> 1, or 4-phase Phase-Aware Policy Head for ARCH==4!)
    if constexpr (COMPILE_POLICY) {
        if (need_policy && out_pol != nullptr) {
            const _Float16* pw1_f16 = smem_f16 + L::OFF_POL_W1;
            const int16_t* ppb = smem + L::OFF_POL_POS_B1;
            const int16_t* pph = smem + L::OFF_POL_PH_W1;
            const int16_t* pw2 = smem + L::OFF_POL_W2;
            float sc_pw1 = get_q115_scale_ax5(smem, L::SC_POL_W1) * 256.0f;
            float sc_ppb = get_q115_scale_ax5(smem, L::SC_POL_POS_B1);
            float sc_pph = get_q115_scale_ax5(smem, L::SC_POL_PH_W1);
            float sc_pw2 = get_q115_scale_ax5(smem, L::SC_POL_W2);
            float sc_pb2 = get_q115_scale_ax5(smem, L::SC_POL_B2);

            f16x8 w_m0k0 = ld_w_f16x8(pw1_f16, sq16,      khalf,      AX5_C);
            f16x8 w_m0k1 = ld_w_f16x8(pw1_f16, sq16,      khalf + 16, AX5_C);
            f16x8 w_m1k0 = ld_w_f16x8(pw1_f16, sq16 + 16, khalf,      AX5_C);
            f16x8 w_m1k1 = ld_w_f16x8(pw1_f16, sq16 + 16, khalf + 16, AX5_C);

            if constexpr (ARCH == 4) {
                float tp = fminf(3.0f, fmaxf(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
                int bip = (int)floorf(tp);
                float frp = tp - (float)bip;
                int b0 = min(3, bip), b1 = min(3, bip + 1);
                float pb0 = (b0 == 0 ? (1.0f - frp) : 0.0f) + (b1 == 0 ? frp : 0.0f);
                float pb1 = (b0 == 1 ? (1.0f - frp) : 0.0f) + (b1 == 1 ? frp : 0.0f);
                float pb2 = (b0 == 2 ? (1.0f - frp) : 0.0f) + (b1 == 2 ? frp : 0.0f);
                float pb3 = (b0 == 3 ? (1.0f - frp) : 0.0f) + (b1 == 3 ? frp : 0.0f);
                float w_early = pb0 + pb1;
                float w_late  = pb2 + pb3;
                const int16_t* pfg = smem + L::OFF_POL_FILM_G1;
                float sc_pfg = get_q115_scale_ax5(smem, L::SC_POL_FILM_G1);
                float pb2_v = (pb0 * (float)smem[L::OFF_POL_B2 + 0] + pb1 * (float)smem[L::OFF_POL_B2 + 1]
                             + pb2 * (float)smem[L::OFF_POL_B2 + 2] + pb3 * (float)smem[L::OFF_POL_B2 + 3]) * sc_pb2;

                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m0k0, x[st][0], c0);
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m0k1, x[st][1], c0);
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m1k0, x[st][0], c1);
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m1k1, x[st][1], c1);

                    int sq = st * 16 + sq16;
                    int orb = sq_d4_orbit(sq);
                    const int16_t* ppb_e = ppb + orb * AX5_POL_H;
                    const int16_t* ppb_l = ppb + (AX5_ORBITS + orb) * AX5_POL_H;
                    float logit = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int m0 = khalf + i, m1 = 16 + khalf + i;
                        float g0 = 1.0f + ((float)pfg[m0] * phase + (float)pfg[AX5_POL_H + m0] * phase2) * sc_pfg;
                        float g1 = 1.0f + ((float)pfg[m1] * phase + (float)pfg[AX5_POL_H + m1] * phase2) * sc_pfg;
                        float b_0 = ((float)pph[m0] * phase + (float)pph[AX5_POL_H + m0] * phase2) * sc_pph
                                  + (w_early * (float)ppb_e[m0] + w_late * (float)ppb_l[m0]) * sc_ppb;
                        float b_1 = ((float)pph[m1] * phase + (float)pph[AX5_POL_H + m1] * phase2) * sc_pph
                                  + (w_early * (float)ppb_e[m1] + w_late * (float)ppb_l[m1]) * sc_ppb;
                        float h0 = act_ax5_f32<ARCH>(fmaf(c0[i] * sc_pw1, g0, b_0));
                        float h1 = act_ax5_f32<ARCH>(fmaf(c1[i] * sc_pw1, g1, b_1));
                        float w2_0 = (pb0 * (float)pw2[m0] + pb1 * (float)pw2[32 + m0]
                                    + pb2 * (float)pw2[64 + m0] + pb3 * (float)pw2[96 + m0]) * sc_pw2;
                        float w2_1 = (pb0 * (float)pw2[m1] + pb1 * (float)pw2[32 + m1]
                                    + pb2 * (float)pw2[64 + m1] + pb3 * (float)pw2[96 + m1]) * sc_pw2;
                        logit = fmaf(h0, w2_0, fmaf(h1, w2_1, logit));
                    }
                    logit += swap16_f32(logit);
                    if (half == 0) out_pol[sq] = logit + pb2_v;
                }
            } else {
                float pb2_v = (float)smem[L::OFF_POL_B2] * sc_pb2;
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m0k0, x[st][0], c0);
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m0k1, x[st][1], c0);
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m1k0, x[st][0], c1);
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m1k1, x[st][1], c1);

                    int sq = st * 16 + sq16;
                    const int16_t* ppb_orb = ppb + sq_d4_orbit(sq) * AX5_POL_H;
                    float logit = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int m0 = khalf + i, m1 = 16 + khalf + i;
                        float h0 = act_ax5_f32<ARCH>(fmaf(c0[i], sc_pw1, (float)ppb_orb[m0] * sc_ppb + (float)pph[m0] * sc_pph * phase));
                        float h1 = act_ax5_f32<ARCH>(fmaf(c1[i], sc_pw1, (float)ppb_orb[m1] * sc_ppb + (float)pph[m1] * sc_pph * phase));
                        logit = fmaf(h0, (float)pw2[m0] * sc_pw2, fmaf(h1, (float)pw2[m1] * sc_pw2, logit));
                    }
                    logit += swap16_f32(logit);
                    if (half == 0) out_pol[sq] = logit + pb2_v;
                }
            }
        }
    }

    // 6. Compact 2-Accumulator Fused Wave32 Value Head (VAL_IN -> 32 -> 4+4, SiLU!)
    //    Only 2 VGPRs (vh0 for h=sq16, vh1 for h=sq16+16), ~320 insts instead of 2,458!
    {
        const int16_t* vw1_0 = smem + L::OFF_VAL_W1 + sq16 * L::VAL_IN;
        const int16_t* vw1_1 = smem + L::OFF_VAL_W1 + (16 + sq16) * L::VAL_IN;
        float e0_m = ((EDGE_RING_MASK >> (0  + sq16)) & 1ULL) ? 1.0f : 0.0f;
        float e1_m = ((EDGE_RING_MASK >> (16 + sq16)) & 1ULL) ? 1.0f : 0.0f;
        float e2_m = ((EDGE_RING_MASK >> (32 + sq16)) & 1ULL) ? 1.0f : 0.0f;
        float e3_m = ((EDGE_RING_MASK >> (48 + sq16)) & 1ULL) ? 1.0f : 0.0f;

        float vh0 = 0.0f, vh1 = 0.0f;
        // 6a) Mean(32) + EdgeMean(32) + MaxPool(32) fused straight into vh0 & vh1!
        #pragma unroll
        for (int ck = 0; ck < 2; ++ck) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int cc = ck * 16 + khalf + i;
                float x0 = (float)x[0][ck][i], x1 = (float)x[1][ck][i], x2 = (float)x[2][ck][i], x3 = (float)x[3][ck][i];
                float sm = stripe16_sum(x0 + x1 + x2 + x3) * (1.0f / 64.0f);
                float se = stripe16_sum(e0_m * x0 + e1_m * x1 + e2_m * x2 + e3_m * x3) * (1.0f / 28.0f);
                float sx = stripe16_max(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
                vh0 = fmaf(sm, (float)vw1_0[cc], fmaf(se, (float)vw1_0[32 + cc], fmaf(sx, (float)vw1_0[64 + cc], vh0)));
                vh1 = fmaf(sm, (float)vw1_1[cc], fmaf(se, (float)vw1_1[32 + cc], fmaf(sx, (float)vw1_1[64 + cc], vh1)));
            }
        }
        // 6b) 32 aux_lane features split 16+16 across halves!
        #pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            float v_lo = readlane_f32(aux_lane, k);
            float v_hi = readlane_f32(aux_lane, 16 + k);
            float fv = (half == 0) ? v_lo : v_hi;
            int idx_f = 96 + half * 16 + k;
            vh0 = fmaf(fv, (float)vw1_0[idx_f], vh0);
            vh1 = fmaf(fv, (float)vw1_1[idx_f], vh1);
        }
        // Tail 2..3 corner minmax scalars (half == 0 only before swap16 sum!)
        if (half == 0) {
            if constexpr (ARCH == 0) {
                vh0 = fmaf(c33_max, (float)vw1_0[128], fmaf(c33_min, (float)vw1_0[129], vh0));
                vh1 = fmaf(c33_max, (float)vw1_1[128], fmaf(c33_min, (float)vw1_1[129], vh1));
            } else if constexpr (ARCH >= 2) {
                vh0 = fmaf(c24_min, (float)vw1_0[128], fmaf(c33_max, (float)vw1_0[129], fmaf(c33_min, (float)vw1_0[130], vh0)));
                vh1 = fmaf(c24_min, (float)vw1_1[128], fmaf(c33_max, (float)vw1_1[129], fmaf(c33_min, (float)vw1_1[130], vh1)));
            }
        }
        vh0 += swap16_f32(vh0);
        vh1 += swap16_f32(vh1);

        float sc_vw1 = get_q115_scale_ax5(smem, L::SC_VAL_W1);
        float sc_vb1 = get_q115_scale_ax5(smem, L::SC_VAL_B1);
        float h_lane = (half == 0)
                       ? act_ax5_f32<ARCH>(fmaf(vh0, sc_vw1, (float)smem[L::OFF_VAL_B1 + sq16] * sc_vb1))
                       : act_ax5_f32<ARCH>(fmaf(vh1, sc_vw1, (float)smem[L::OFF_VAL_B1 + 16 + sq16] * sc_vb1));

        // 6c) 4 phase-bucket heads -> val_disc & win_logit
        float t = fminf(3.0f, fmaxf(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
        int bi = (int)floorf(t);
        float fr = t - (float)bi;
        float w0 = (bi == 0) ? (1.0f - fr) : 0.0f;
        float w1 = (bi == 0) ? fr : ((bi == 1) ? (1.0f - fr) : 0.0f);
        float w2 = (bi == 1) ? fr : ((bi == 2) ? (1.0f - fr) : 0.0f);
        float w3 = (bi == 2) ? fr : ((bi >= 3) ? 1.0f : 0.0f);

        float sc_vs  = get_q115_scale_ax5(smem, L::SC_VAL_SKIP);
        float sc_vw2 = get_q115_scale_ax5(smem, L::SC_VAL_W2);
        float sc_vb2 = get_q115_scale_ax5(smem, L::SC_VAL_B2);
        float sc_ww2 = get_q115_scale_ax5(smem, L::SC_WIN_W2);
        float sc_wb2 = get_q115_scale_ax5(smem, L::SC_WIN_B2);

        const int16_t* vskip = smem + L::OFF_VAL_SKIP;
        const int16_t* vw2   = smem + L::OFF_VAL_W2;
        const int16_t* vb2   = smem + L::OFF_VAL_B2;
        const int16_t* ww2   = smem + L::OFF_WIN_W2;
        const int16_t* wb2   = smem + L::OFF_WIN_B2;

        float vv = 0.0f, ww = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float pb = (b == 0) ? w0 : ((b == 1) ? w1 : ((b == 2) ? w2 : w3));
            if (pb > 0.0f) {
                float d_val = wave32_sum_dpp(h_lane * ((float)vw2[b * AX5_VAL_H + lane] * sc_vw2));
                float d_win = wave32_sum_dpp(h_lane * ((float)ww2[b * AX5_VAL_H + lane] * sc_ww2));
                float sk = 0.0f;
                if constexpr (ARCH == 1) {
                    sk = ((float)vskip[b*4+0]*ps_c24 + (float)vskip[b*4+1]*ps_edge +
                          (float)vskip[b*4+2]*ps_diag8 + (float)vskip[b*4+3]*ps_c33) * sc_vs;
                } else if constexpr (ARCH == 0) {
                    sk = ((float)vskip[b*6+0]*ps_c24 + (float)vskip[b*6+1]*ps_edge +
                          (float)vskip[b*6+2]*ps_diag8 + (float)vskip[b*6+3]*ps_row2 +
                          (float)vskip[b*6+4]*ps_diag7 + (float)vskip[b*6+5]*ps_c33) * sc_vs;
                } else {
                    sk = ((float)vskip[b*7+0]*ps_c24 + (float)vskip[b*7+1]*ps_edge +
                          (float)vskip[b*7+2]*ps_diag8 + (float)vskip[b*7+3]*ps_row2 +
                          (float)vskip[b*7+4]*ps_diag7 + (float)vskip[b*7+5]*ps_row3 +
                          (float)vskip[b*7+6]*ps_c33) * sc_vs;
                }
                vv += pb * (d_val + (float)vb2[b] * sc_vb2 + sk);
                ww += pb * (d_win + (float)wb2[b] * sc_wb2);
            }
        }
        out_val_disc  = 64.0f * tanhf(vv);
        out_win_logit = ww;
    }
}

template <int WG_THREADS, int ARCH, bool NEED_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1) void eval_lds_ax5_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ boards,
    int batch_size,
    float* __restrict__ out_values,
    float* __restrict__ out_wins,
    float* __restrict__ out_policies
) {
    using L = Ax5Layout<ARCH>;
    __shared__ alignas(16) int16_t smem[L::TOTAL_I16];
    load_model_to_lds_ax5<WG_THREADS, ARCH>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int idx     = blockIdx.x * WAVES_PER_WG + wave_id;
    if (idx >= batch_size) return;

    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = NEED_POLICY ? (out_policies + (size_t)idx * 64) : nullptr;
    eval_one_board_ax5<ARCH, NEED_POLICY>(smem, boards[idx].P, boards[idx].O, NEED_POLICY, val_d, win_l, pol_ptr);

    if (lane == 0) {
        out_values[idx] = val_d;
        out_wins[idx]   = win_l;
    }
}

// Double-Buffered VRAM + hipMemcpyAsync Evaluator for OthelloSuperAxial-v5 (V5-A/B/C)
class HipLdsEvaluatorAx5 {
public:
    HipLdsEvaluatorAx5() = default;
    ~HipLdsEvaluatorAx5() { cleanup(); }
    HipLdsEvaluatorAx5(const HipLdsEvaluatorAx5&) = delete;
    HipLdsEvaluatorAx5& operator=(const HipLdsEvaluatorAx5&) = delete;

    void init(const std::vector<int16_t>& model_i16, int arch, int max_batch = 1024) {
        cleanup();
        arch_ = arch;
        max_batch_ = max_batch;
        int expected = (arch == 0) ? Ax5Layout<0>::TOTAL_BYTES
                     : ((arch == 1) ? Ax5Layout<1>::TOTAL_BYTES
                     : ((arch == 4) ? Ax5Layout<4>::TOTAL_BYTES : Ax5Layout<2>::TOTAL_BYTES));
        if ((int)model_i16.size() * 2 != expected) throw std::runtime_error("HipLdsEvaluatorAx5 size mismatch");

        check_hip(hipMalloc(&d_model_, (size_t)expected), "hipMalloc d_model_");
        check_hip(hipMemcpy(d_model_, model_i16.data(), (size_t)expected, hipMemcpyHostToDevice), "hipMemcpy d_model_");

        for (int s = 0; s < 2; ++s) {
            check_hip(hipStreamCreateWithFlags(&streams_[s], hipStreamNonBlocking), "hipStreamCreate");
            check_hip(hipHostMalloc(&h_boards_[s], (size_t)max_batch_ * sizeof(BoardInputV5), hipHostMallocDefault), "h_boards");
            check_hip(hipHostMalloc(&h_vals_[s],   (size_t)max_batch_ * sizeof(float), hipHostMallocDefault), "h_vals");
            check_hip(hipHostMalloc(&h_wins_[s],   (size_t)max_batch_ * sizeof(float), hipHostMallocDefault), "h_wins");
            check_hip(hipHostMalloc(&h_pols_[s],   (size_t)max_batch_ * 64 * sizeof(float), hipHostMallocDefault), "h_pols");
            check_hip(hipMalloc(&d_boards_[s], (size_t)max_batch_ * sizeof(BoardInputV5)), "d_boards");
            check_hip(hipMalloc(&d_vals_[s],   (size_t)max_batch_ * sizeof(float)), "d_vals");
            check_hip(hipMalloc(&d_wins_[s],   (size_t)max_batch_ * sizeof(float)), "d_wins");
            check_hip(hipMalloc(&d_pols_[s],   (size_t)max_batch_ * 64 * sizeof(float)), "d_pols");
        }
        h_boards_[0][0] = {INIT_BLACK, INIT_WHITE};
        submit_batch(0, 1, true);
        wait_batch(0);
    }

    int max_batch() const { return max_batch_; }
    BoardInputV5* host_boards_ptr(int slot) { return h_boards_[slot]; }
    const float*  host_values_ptr(int slot) const { return h_vals_[slot]; }
    const float*  host_wins_ptr(int slot)   const { return h_wins_[slot]; }
    const float*  host_policies_ptr(int slot) const { return h_pols_[slot]; }

    void submit_batch(int slot, int batch_size, bool need_policy = true) {
        if (batch_size <= 0) return;
        hipStream_t st = streams_[slot];
        check_hip(hipMemcpyAsync(d_boards_[slot], h_boards_[slot], (size_t)batch_size * sizeof(BoardInputV5), hipMemcpyHostToDevice, st), "H2D");

        auto launch = [&](auto tag_arch, auto tag_pol) {
            constexpr int A = decltype(tag_arch)::value;
            constexpr bool P = decltype(tag_pol)::value;
            if (batch_size <= 64) {
                int blks = (batch_size + 3) / 4;
                hipLaunchKernelGGL((eval_lds_ax5_kernel<128, A, P>), dim3(blks), dim3(128), 0, st,
                                   d_model_, d_boards_[slot], batch_size, d_vals_[slot], d_wins_[slot], d_pols_[slot]);
            } else {
                int blks = (batch_size + 7) / 8;
                hipLaunchKernelGGL((eval_lds_ax5_kernel<256, A, P>), dim3(blks), dim3(256), 0, st,
                                   d_model_, d_boards_[slot], batch_size, d_vals_[slot], d_wins_[slot], d_pols_[slot]);
            }
        };
        auto disp_pol = [&](auto tag_arch) {
            if (need_policy) launch(tag_arch, std::true_type{});
            else             launch(tag_arch, std::false_type{});
        };
        if (arch_ == 0)      disp_pol(std::integral_constant<int, 0>{});
        else if (arch_ == 1) disp_pol(std::integral_constant<int, 1>{});
        else if (arch_ == 2) disp_pol(std::integral_constant<int, 2>{});
        else if (arch_ == 3) disp_pol(std::integral_constant<int, 3>{});
        else                 disp_pol(std::integral_constant<int, 4>{});

        check_hip(hipMemcpyAsync(h_vals_[slot], d_vals_[slot], (size_t)batch_size * sizeof(float), hipMemcpyDeviceToHost, st), "D2H vals");
        check_hip(hipMemcpyAsync(h_wins_[slot], d_wins_[slot], (size_t)batch_size * sizeof(float), hipMemcpyDeviceToHost, st), "D2H wins");
        if (need_policy) {
            check_hip(hipMemcpyAsync(h_pols_[slot], d_pols_[slot], (size_t)batch_size * 64 * sizeof(float), hipMemcpyDeviceToHost, st), "D2H pols");
        }
    }

    void wait_batch(int slot) {
        check_hip(hipStreamSynchronize(streams_[slot]), "hipStreamSynchronize");
    }

private:
    static void check_hip(hipError_t err, const char* msg) {
        if (err != hipSuccess) throw std::runtime_error(std::string("HIP Ax5 error [") + msg + "]: " + hipGetErrorString(err));
    }
    void cleanup() {
        for (int s = 0; s < 2; ++s) {
            if (streams_[s]) { (void)hipStreamSynchronize(streams_[s]); (void)hipStreamDestroy(streams_[s]); streams_[s] = nullptr; }
            if (h_boards_[s]) { (void)hipHostFree(h_boards_[s]); h_boards_[s] = nullptr; }
            if (h_vals_[s])   { (void)hipHostFree(h_vals_[s]);   h_vals_[s]   = nullptr; }
            if (h_wins_[s])   { (void)hipHostFree(h_wins_[s]);   h_wins_[s]   = nullptr; }
            if (h_pols_[s])   { (void)hipHostFree(h_pols_[s]);   h_pols_[s]   = nullptr; }
            if (d_boards_[s]) { (void)hipFree(d_boards_[s]); d_boards_[s] = nullptr; }
            if (d_vals_[s])   { (void)hipFree(d_vals_[s]);   d_vals_[s]   = nullptr; }
            if (d_wins_[s])   { (void)hipFree(d_wins_[s]);   d_wins_[s]   = nullptr; }
            if (d_pols_[s])   { (void)hipFree(d_pols_[s]);   d_pols_[s]   = nullptr; }
        }
        if (d_model_) { (void)hipFree(d_model_); d_model_ = nullptr; }
    }

    int arch_ = 0, max_batch_ = 0;
    int16_t* d_model_ = nullptr;
    hipStream_t streams_[2] = {nullptr, nullptr};
    BoardInputV5* h_boards_[2] = {nullptr, nullptr};
    float *h_vals_[2] = {nullptr, nullptr}, *h_wins_[2] = {nullptr, nullptr}, *h_pols_[2] = {nullptr, nullptr};
    BoardInputV5* d_boards_[2] = {nullptr, nullptr};
    float *d_vals_[2] = {nullptr, nullptr}, *d_wins_[2] = {nullptr, nullptr}, *d_pols_[2] = {nullptr, nullptr};
};

} // namespace othello_v5
