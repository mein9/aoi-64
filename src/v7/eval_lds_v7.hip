#pragma once

#include "model_spec_v7.hpp"
#include "../v5/eval_lds_v5_axial.hip"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <algorithm>

namespace othello_v7 {

using namespace othello_v4;
using namespace othello_v5;

// ============================================================================
// Aoi-64 v7 Native RDNA4 (gfx1201) WMMA + Wave32 DPP CU-LDS Inference Kernel
// - 100% Display-Safe Bounded Launches (< 500 us, ZERO spin loops!)
// - Supports BOTH V7-B (5B C=32 PW=[64,64,64,48,48], POL_H=16, VAL_H=24, 65,024 B)
//             AND V7-A (3B C=48 PW=[64,64,64],       POL_H=16, VAL_H=16, 65,280 B)
// - 16-Instance Core Pattern Pass (exact half-wave: {C24, Edge, Row2}!)
// - 0%-Loss D4-3 DW3x3 (3x fewer DW FMAs!) + R=C Axial + 1-WMMA-Tile Policy Head!
// - Zero VGPR/SGPR spills verified via -Rpass-analysis=kernel-resource-usage!
// ============================================================================

template <int V7_ARCH>
__device__ __forceinline__ float eval_pattern_v7(
    const int16_t* smem, uint64_t P, uint64_t O, int inst_id
) {
    using L = Aoi64V7Layout<V7_ARCH>;
    int p4 = v7_inst_to_pat4(inst_id);
    const uint8_t* sqs = PAT4_SQS[p4];
    uint32_t pk = 0u;
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        int sq = sqs[i];
        uint32_t bp = (uint32_t)((P >> sq) & 1ULL);
        uint32_t bo = (uint32_t)((O >> sq) & 1ULL);
        pk |= ((bp + (bo << 1)) << (i * 2));
    }

    int idx = 0, sign = 0, off = 0, sc_idx = 0;
    if (inst_id < 8) {
        off = L::OFF_PAT_C24; sc_idx = L::SC_PAT_C24;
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
    } else {
        if (inst_id < 12) { off = L::OFF_PAT_EDGE; sc_idx = L::SC_PAT_EDGE; }
        else              { off = L::OFF_PAT_ROW2; sc_idx = L::SC_PAT_ROW2; }

        int k = -1, is_s = 0, ak = 0, bk = 0;
        #pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            int ai = (int)((pk >> (i * 2)) & 3u);
            int bi = (int)((pk >> ((7 - i) * 2)) & 3u);
            if (k < 0 && !(ai == 0 && bi == 0) && !((ai == 1 && bi == 2) || (ai == 2 && bi == 1))) {
                k = i; ak = ai; bk = bi; is_s = (ai == bi) ? 1 : 0;
            }
        }
        if (k >= 0 && !is_s) {
            int do_rev = (bk == 0) ? 1 : 0, do_swap = (ak == 2 || bk == 2) ? 1 : 0;
            sign = do_swap ? -1 : 1;
            int code = 0;
            #pragma unroll 1
            for (int i = 0; i < 4; ++i) {
                int ai = (int)((pk >> (i * 2)) & 3u);
                int bi = (int)((pk >> ((7 - i) * 2)) & 3u);
                int x = do_rev ? bi : ai, y = do_rev ? ai : bi;
                if (do_swap) { x = swap_trit(x); y = swap_trit(y); }
                if (i < k) code = code * 3 + x;
                else if (i > k) code = code * 9 + (x * 3 + y);
            }
            int bo = (k == 0) ? 0 : ((k == 1) ? 729 : ((k == 2) ? 972 : 1053));
            idx = bo + code;
        } else if (k >= 0) {
            int do_swap = (ak == 2) ? 1 : 0;
            sign = do_swap ? -1 : 1;
            uint32_t out_pk = 0u, in_pk = 0u;
            #pragma unroll 1
            for (int i = 0; i < 4; ++i) {
                int ai = (int)((pk >> (i * 2)) & 3u);
                int bi = (int)((pk >> ((7 - i) * 2)) & 3u);
                int x = do_swap ? swap_trit(ai) : ai, y = do_swap ? swap_trit(bi) : bi;
                if (i < k) out_pk |= ((uint32_t)x << (i * 2));
                else if (i > k) in_pk |= ((uint32_t)(x * 3 + y) << ((i - k - 1) * 4));
            }
            int r = rank_rev_mixed_v5(out_pk, k, in_pk, 3 - k);
            int bo = (k == 0) ? 1080 : ((k == 1) ? 1458 : ((k == 2) ? 1584 : 1626));
            idx = bo + r;
        }
    }
    if (sign == 0) return 0.0f;
    return (float)smem[off + idx] * get_q115_scale_v7(smem, sc_idx) * (float)sign;
}

template <int WG_THREADS, int V7_ARCH>
__device__ __forceinline__ void load_model_to_lds_v7(
    const int16_t* __restrict__ g_model,
    int16_t* __restrict__ smem
) {
    using L = Aoi64V7Layout<V7_ARCH>;
    constexpr int C = L::C;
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

    for (int i = threadIdx.x; i < C * AX7_C_IN; i += WG_THREADS) {
        smem_f16[L::OFF_STEM_W + i] = (_Float16)((float)g_model[L::OFF_STEM_W + i] * W_PRESCALE);
    }
    #pragma unroll
    for (int blk = 0; blk < L::N_BLOCKS; ++blk) {
        int boff = L::blk_off(blk);
        int pw_h = L::blk_pw_h(blk);
        int off_pw1 = boff + L::BO_PW1_W;
        int off_pw2 = boff + L::bo_pw2_w(pw_h);
        for (int i = threadIdx.x; i < pw_h * C; i += WG_THREADS) {
            smem_f16[off_pw1 + i] = (_Float16)((float)g_model[off_pw1 + i] * W_PRESCALE);
            int in_m  = i / C;
            int out_c = i - in_m * C;
            smem_f16[off_pw2 + out_c * pw_h + in_m] = (_Float16)((float)g_model[off_pw2 + i] * W_PRESCALE);
        }
    }
    for (int i = threadIdx.x; i < L::POL_H * C; i += WG_THREADS) {
        smem_f16[L::OFF_POL_W1 + i] = (_Float16)((float)g_model[L::OFF_POL_W1 + i] * W_PRESCALE);
    }
    __syncthreads();
}

template <int V7_ARCH, bool COMPILE_POLICY>
__device__ __forceinline__ void eval_one_board_v7(
    const int16_t* __restrict__ smem,
    uint64_t P,
    uint64_t O,
    bool need_policy,
    float& out_val_disc,
    float& out_win_logit,
    float* __restrict__ out_pol
) {
    using L = Aoi64V7Layout<V7_ARCH>;
    constexpr int C  = L::C;
    constexpr int CK = L::CK; // 2 (V7-B) or 3 (V7-A)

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

    // 1. 16-Instance Core Pattern Eval (Exact Half-Wave!)
    float pv_lane = (lane < 16) ? eval_pattern_v7<V7_ARCH>(smem, P, O, lane) : 0.0f;

    float h0 = readlane_f32(pv_lane, 0), v0 = readlane_f32(pv_lane, 4);
    float h1 = readlane_f32(pv_lane, 1), v1 = readlane_f32(pv_lane, 5);
    float h2 = readlane_f32(pv_lane, 2), v2 = readlane_f32(pv_lane, 6);
    float h3 = readlane_f32(pv_lane, 3), v3 = readlane_f32(pv_lane, 7);

    float q24s_0 = h0 + v0, q24s_1 = h1 + v1, q24s_2 = h2 + v2, q24s_3 = h3 + v3;
    float q24m_0 = fmaxf(h0, v0), q24m_1 = fmaxf(h1, v1), q24m_2 = fmaxf(h2, v2), q24m_3 = fmaxf(h3, v3);

    float ps_c24  = q24s_0 + q24s_1 + q24s_2 + q24s_3;
    float ps_edge = readlane_f32(pv_lane, 8)  + readlane_f32(pv_lane, 9)  + readlane_f32(pv_lane, 10) + readlane_f32(pv_lane, 11);
    float ps_row2 = readlane_f32(pv_lane, 12) + readlane_f32(pv_lane, 13) + readlane_f32(pv_lane, 14) + readlane_f32(pv_lane, 15);
    float pat_tot = ps_c24 + ps_edge + ps_row2;

    float c24s_max = fmaxf(fmaxf(q24s_0, q24s_1), fmaxf(q24s_2, q24s_3));
    float c24s_min = fminf(fminf(q24s_0, q24s_1), fminf(q24s_2, q24s_3));
    float c24m_max = fmaxf(fmaxf(q24m_0, q24m_1), fmaxf(q24m_2, q24m_3));
    float c24m_min = fminf(fminf(q24m_0, q24m_1), fminf(q24m_2, q24m_3));

    // 31 aux lanes: glob24[0..23] + 3 ps + 4 corner minmax = 31 (lane 31 = 0)
    float aux_lane = compute_glob_lane_v5(lane, P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o);
    if (lane == 24)      aux_lane = ps_c24;
    else if (lane == 25) aux_lane = ps_edge;
    else if (lane == 26) aux_lane = ps_row2;
    else if (lane == 27) aux_lane = c24s_max;
    else if (lane == 28) aux_lane = c24s_min;
    else if (lane == 29) aux_lane = c24m_max;
    else if (lane == 30) aux_lane = c24m_min;
    else if (lane == 31) aux_lane = 0.0f;

    // 2. Balanced 2x calc_flip + 16-Plane Input + WMMA Stem (16 -> C)
    f16x8 x[4][CK];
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

        const float sc_sw  = get_q115_scale_v7(smem, L::SC_STEM_W) * 256.0f;
        const float sc_spg = get_q115_scale_v7(smem, L::SC_STEM_PAT_G);
        const float sc_spb = get_q115_scale_v7(smem, L::SC_STEM_POS_B);
        const float sc_sph = get_q115_scale_v7(smem, L::SC_STEM_PH_W);
        const int16_t* spg = smem + L::OFF_STEM_PAT_G;
        const int16_t* spb = smem + L::OFF_STEM_POS_B;
        const int16_t* sph = smem + L::OFF_STEM_PH_W;

        f16x8 w_st[CK];
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            w_st[ck] = ld_w_f16x8(smem_f16 + L::OFF_STEM_W, ck * 16 + sq16, khalf, 16);
        }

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
                float q14 = (st < 2) ? ((col < 4) ? q24s_0 : q24s_1) : ((col < 4) ? q24s_2 : q24s_3);
                float q15 = (st < 2) ? ((col < 4) ? q24m_0 : q24m_1) : ((col < 4) ? q24m_2 : q24m_3);
                inp[6] = (_Float16)q14;
                inp[7] = (_Float16)q15;
            }
            int orb = sq_d4_orbit(sq);
            const int16_t* spb_orb = spb + orb * C;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                f32x8 c0 = {0,0,0,0,0,0,0,0};
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_st[ck], inp, c0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int ch = ck * 16 + khalf + i;
                    float bb = pat_tot * ((float)spg[ch] * sc_spg)
                             + ((float)sph[ch] * phase + (float)sph[C + ch] * phase2) * sc_sph;
                    x[st][ck][i] = (_Float16)hswish_f32(fmaf(c0[i], sc_sw, bb + (float)spb_orb[ch] * sc_spb));
                }
            }
        }
    }

    // 3. N_BLOCKS SVD-Compressed Axial-FiLM Blocks (D4-3 DW3x3 + R=C Axial + WMMA PW!)
    #pragma unroll 1
    for (int blk = 0; blk < L::N_BLOCKS; ++blk) {
        int boff = L::blk_off(blk);
        int pw_h = L::blk_pw_h(blk);
        int n_ht = pw_h >> 4;
        int off_pw1_b = L::bo_pw1_b(pw_h);
        int off_pw2_w = L::bo_pw2_w(pw_h);
        int off_pw2_b = L::bo_pw2_b(pw_h);

        int sbase = L::SC_BLK_BASE + blk * 10;
        float sc_rg = get_q115_scale_v7(smem, sbase + 0);
        float sc_dw = get_q115_scale_v7(smem, sbase + 1);
        float sc_ax = get_q115_scale_v7(smem, sbase + 2);
        float sc_db = get_q115_scale_v7(smem, sbase + 3);
        float sc_ph = get_q115_scale_v7(smem, sbase + 4);
        float sc_fg = get_q115_scale_v7(smem, sbase + 5);
        float sc_p1 = get_q115_scale_v7(smem, sbase + 6) * 256.0f;
        float sc_b1 = get_q115_scale_v7(smem, sbase + 7);
        float sc_p2 = get_q115_scale_v7(smem, sbase + 8) * 256.0f;
        float sc_b2 = get_q115_scale_v7(smem, sbase + 9);

        const int16_t* rg  = smem + boff + L::BO_RMS_G;
        const int16_t* dw  = smem + boff + L::BO_DW_W;
        const int16_t* ax  = smem + boff + L::BO_AX_W;
        const int16_t* db  = smem + boff + L::BO_DW_B;
        const int16_t* phw = smem + boff + L::BO_PH_W;
        const int16_t* fgw = smem + boff + L::BO_FILM_G;
        const _Float16* pw1_f16 = smem_f16 + boff + L::BO_PW1_W;
        const int16_t* pb1 = smem + boff + off_pw1_b;
        const _Float16* pw2_f16 = smem_f16 + boff + off_pw2_w;
        const int16_t* pb2 = smem + boff + off_pw2_b;

        auto calc_inv = [&](int st) -> float {
            float ss = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float a = (float)x[st][ck][i];
                    ss = fmaf(a, a, ss);
                }
            }
            ss += swap16_f32(ss);
            return rsqrtf(ss * (1.0f / (float)C) + 1e-5f);
        };
        float inv0 = calc_inv(0), inv1 = calc_inv(1), inv2 = calc_inv(2), inv3 = calc_inv(3);

        f16x8 u[4][CK];
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int cc = ck * 16 + khalf + i;
                float g = (float)rg[cc] * sc_rg;
                float n0 = (float)x[0][ck][i] * inv0 * g;
                float n1 = (float)x[1][ck][i] * inv1 * g;
                float n2 = (float)x[2][ck][i] * inv2 * g;
                float n3 = (float)x[3][ck][i] * inv3 * g;

                // 0%-Loss D4-3 DW3x3 (3x fewer FMAs!)
                auto lr_sum = [&](float v) -> float {
                    float l_raw = dpp_f32<0x111>(v);
                    float r_raw = dpp_f32<0x101>(v);
                    return ((col > 0) ? l_raw : 0.0f) + ((col < 7) ? r_raw : 0.0f);
                };
                float h0 = lr_sum(n0), h1 = lr_sum(n1), h2 = lr_sum(n2), h3 = lr_sum(n3);

                float v0 = dpp_f32<0x118>(n0)                    + dpp_f32<0x108>(n0) + dpp_f32<0x118>(n1);
                float v1 = dpp_f32<0x118>(n1) + dpp_f32<0x108>(n0) + dpp_f32<0x108>(n1) + dpp_f32<0x118>(n2);
                float v2 = dpp_f32<0x118>(n2) + dpp_f32<0x108>(n1) + dpp_f32<0x108>(n2) + dpp_f32<0x118>(n3);
                float v3 = dpp_f32<0x118>(n3) + dpp_f32<0x108>(n2) + dpp_f32<0x108>(n3);

                float dg0 = dpp_f32<0x118>(h0)                    + dpp_f32<0x108>(h0) + dpp_f32<0x118>(h1);
                float dg1 = dpp_f32<0x118>(h1) + dpp_f32<0x108>(h0) + dpp_f32<0x108>(h1) + dpp_f32<0x118>(h2);
                float dg2 = dpp_f32<0x118>(h2) + dpp_f32<0x108>(h1) + dpp_f32<0x108>(h2) + dpp_f32<0x118>(h3);
                float dg3 = dpp_f32<0x118>(h3) + dpp_f32<0x108>(h2) + dpp_f32<0x108>(h3);

                float kc = (float)dw[cc * 3 + 0] * sc_dw;
                float ko = (float)dw[cc * 3 + 1] * sc_dw;
                float kd = (float)dw[cc * 3 + 2] * sc_dw;
                float d0 = fmaf(n0, kc, fmaf(h0 + v0, ko, dg0 * kd));
                float d1 = fmaf(n1, kc, fmaf(h1 + v1, ko, dg1 * kd));
                float d2 = fmaf(n2, kc, fmaf(h2 + v2, ko, dg2 * kd));
                float d3 = fmaf(n3, kc, fmaf(h3 + v3, ko, dg3 * kd));

                // 0%-Loss R=C Tied Axial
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

                float aw_rc = (float)ax[cc] * sc_ax * 0.125f;
                float aw_g  = (float)ax[C + cc] * sc_ax * (1.0f / 64.0f);
                float shared = fmaf(cs, aw_rc, fmaf(gs, aw_g, (float)db[cc] * sc_db));
                float gamma  = 1.0f + ((float)fgw[cc] * phase + (float)fgw[C + cc] * phase2) * sc_fg;
                float beta   = ((float)phw[cc] * phase + (float)phw[C + cc] * phase2) * sc_ph;

                u[0][ck][i] = (_Float16)fmaf(d0 + fmaf(rs0, aw_rc, shared), gamma, beta);
                u[1][ck][i] = (_Float16)fmaf(d1 + fmaf(rs1, aw_rc, shared), gamma, beta);
                u[2][ck][i] = (_Float16)fmaf(d2 + fmaf(rs2, aw_rc, shared), gamma, beta);
                u[3][ck][i] = (_Float16)fmaf(d3 + fmaf(rs3, aw_rc, shared), gamma, beta);
            }
            asm volatile("" : "+v"(u[0][ck]), "+v"(u[1][ck]), "+v"(u[2][ck]), "+v"(u[3][ck]));
        }

        // PW1 + HardSwish + PW2 + Residual (2 stripes/iter for C=32, 1 stripe/iter for C=48 -> 0 VGPR spills!)
        if constexpr (CK == 2) {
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
                for (int ht = 0; ht < n_ht; ++ht) {
                    int h_base = ht * 16;
                    f16x8 w1_k0 = ld_w_f16x8(pw1_f16, h_base + sq16, khalf,      C);
                    f16x8 w1_k1 = ld_w_f16x8(pw1_f16, h_base + sq16, khalf + 16, C);

                    f32x8 hc0 = {0,0,0,0,0,0,0,0}, hc1 = {0,0,0,0,0,0,0,0};
                    hc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k0, u[s0][0], hc0);
                    hc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k1, u[s0][1], hc0);
                    hc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k0, u[s1][0], hc1);
                    hc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k1, u[s1][1], hc1);

                    f16x8 h0, h1;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float b1v = (float)pb1[h_base + khalf + i] * sc_b1;
                        h0[i] = (_Float16)hswish_f32(fmaf(hc0[i], sc_p1, b1v));
                        h1[i] = (_Float16)hswish_f32(fmaf(hc1[i], sc_p1, b1v));
                    }

                    f16x8 w2_n0 = ld_w_f16x8(pw2_f16, sq16,      h_base + khalf, pw_h);
                    f16x8 w2_n1 = ld_w_f16x8(pw2_f16, sq16 + 16, h_base + khalf, pw_h);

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
        } else {
            // CK == 3 (V7-A, C=48): 1 stripe per iteration, unrolled st so x[st]/u[st] stay 100% in VGPRs!
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                f32x8 ax0, ax1, ax2;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ax0[i] = (float)x[st][0][i] + (float)pb2[khalf + i] * sc_b2;
                    ax1[i] = (float)x[st][1][i] + (float)pb2[16 + khalf + i] * sc_b2;
                    ax2[i] = (float)x[st][2][i] + (float)pb2[32 + khalf + i] * sc_b2;
                }
                #pragma unroll 1
                for (int ht = 0; ht < n_ht; ++ht) {
                    int h_base = ht * 16;
                    f16x8 w1_k0 = ld_w_f16x8(pw1_f16, h_base + sq16, khalf,      C);
                    f16x8 w1_k1 = ld_w_f16x8(pw1_f16, h_base + sq16, khalf + 16, C);
                    f16x8 w1_k2 = ld_w_f16x8(pw1_f16, h_base + sq16, khalf + 32, C);

                    f32x8 hc = {0,0,0,0,0,0,0,0};
                    hc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k0, u[st][0], hc);
                    hc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k1, u[st][1], hc);
                    hc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1_k2, u[st][2], hc);

                    f16x8 hv;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        hv[i] = (_Float16)hswish_f32(fmaf(hc[i], sc_p1, (float)pb1[h_base + khalf + i] * sc_b1));
                    }

                    f16x8 w2_n0 = ld_w_f16x8(pw2_f16, sq16,      h_base + khalf, pw_h);
                    f16x8 w2_n1 = ld_w_f16x8(pw2_f16, sq16 + 16, h_base + khalf, pw_h);
                    f16x8 w2_n2 = ld_w_f16x8(pw2_f16, sq16 + 32, h_base + khalf, pw_h);

                    f32x8 d0 = {0,0,0,0,0,0,0,0}, d1 = {0,0,0,0,0,0,0,0}, d2 = {0,0,0,0,0,0,0,0};
                    d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2_n0, hv, d0);
                    d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2_n1, hv, d1);
                    d2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2_n2, hv, d2);

                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        ax0[i] = fmaf(d0[i], sc_p2, ax0[i]);
                        ax1[i] = fmaf(d1[i], sc_p2, ax1[i]);
                        ax2[i] = fmaf(d2[i], sc_p2, ax2[i]);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    x[st][0][i] = (_Float16)ax0[i];
                    x[st][1][i] = (_Float16)ax1[i];
                    x[st][2][i] = (_Float16)ax2[i];
                }
            }
        }
    }

    // 4. Final RMSNorm
    {
        float sc_frg = get_q115_scale_v7(smem, L::SC_FINAL_RMS);
        const int16_t* frg = smem + L::OFF_FINAL_RMS_G;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float ss = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float a = (float)x[st][ck][i];
                    ss = fmaf(a, a, ss);
                }
            }
            ss += swap16_f32(ss);
            float inv = rsqrtf(ss * (1.0f / (float)C) + 1e-5f);
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int ch = ck * 16 + khalf + i;
                    x[st][ck][i] = (_Float16)((float)x[st][ck][i] * inv * ((float)frg[ch] * sc_frg));
                }
            }
        }
    }

    // Shared 4-phase bucket weights for Policy & Value heads
    float t = fminf(3.0f, fmaxf(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
    int bi = (int)floorf(t);
    float fr = t - (float)bi;
    int b0 = min(3, bi), b1 = min(3, bi + 1);
    float pb0 = (b0 == 0 ? (1.0f - fr) : 0.0f) + (b1 == 0 ? fr : 0.0f);
    float pb1 = (b0 == 1 ? (1.0f - fr) : 0.0f) + (b1 == 1 ? fr : 0.0f);
    float pb2 = (b0 == 2 ? (1.0f - fr) : 0.0f) + (b1 == 2 ? fr : 0.0f);
    float pb3 = (b0 == 3 ? (1.0f - fr) : 0.0f) + (b1 == 3 ? fr : 0.0f);

    // 5. Compact 4-Phase Policy Head (POL_H = 16 -> 1 SINGLE WMMA output tile, 2x faster!)
    if constexpr (COMPILE_POLICY) {
        if (need_policy && out_pol != nullptr) {
            const _Float16* pw1_f16 = smem_f16 + L::OFF_POL_W1;
            const int16_t* ppb = smem + L::OFF_POL_POS_B1;
            const int16_t* pph = smem + L::OFF_POL_PH_W1;
            const int16_t* pfg = smem + L::OFF_POL_FILM_G1;
            const int16_t* pw2 = smem + L::OFF_POL_W2;
            float sc_pw1 = get_q115_scale_v7(smem, L::SC_POL_W1) * 256.0f;
            float sc_ppb = get_q115_scale_v7(smem, L::SC_POL_POS_B1);
            float sc_pph = get_q115_scale_v7(smem, L::SC_POL_PH_W1);
            float sc_pfg = get_q115_scale_v7(smem, L::SC_POL_FILM_G1);
            float sc_pw2 = get_q115_scale_v7(smem, L::SC_POL_W2);
            float sc_pb2 = get_q115_scale_v7(smem, L::SC_POL_B2);
            float w_early = pb0 + pb1, w_late = pb2 + pb3;
            float pb2_v = (pb0 * (float)smem[L::OFF_POL_B2 + 0] + pb1 * (float)smem[L::OFF_POL_B2 + 1]
                         + pb2 * (float)smem[L::OFF_POL_B2 + 2] + pb3 * (float)smem[L::OFF_POL_B2 + 3]) * sc_pb2;

            f16x8 w_m0[CK];
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                w_m0[ck] = ld_w_f16x8(pw1_f16, sq16, ck * 16 + khalf, C);
            }

            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                f32x8 c0 = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck) {
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m0[ck], x[st][ck], c0);
                }

                int sq = st * 16 + sq16;
                int orb = sq_d4_orbit(sq);
                const int16_t* ppb_e = ppb + orb * L::POL_H;
                const int16_t* ppb_l = ppb + (AX7_ORBITS + orb) * L::POL_H;
                float logit = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int m0 = khalf + i;
                    float g0 = 1.0f + ((float)pfg[m0] * phase + (float)pfg[L::POL_H + m0] * phase2) * sc_pfg;
                    float b_0 = ((float)pph[m0] * phase + (float)pph[L::POL_H + m0] * phase2) * sc_pph
                              + (w_early * (float)ppb_e[m0] + w_late * (float)ppb_l[m0]) * sc_ppb;
                    float h0 = hswish_f32(fmaf(c0[i] * sc_pw1, g0, b_0));
                    float w2_0 = (pb0 * (float)pw2[m0] + pb1 * (float)pw2[L::POL_H + m0]
                                + pb2 * (float)pw2[2 * L::POL_H + m0] + pb3 * (float)pw2[3 * L::POL_H + m0]) * sc_pw2;
                    logit = fmaf(h0, w2_0, logit);
                }
                logit += swap16_f32(logit);
                if (half == 0) out_pol[sq] = logit + pb2_v;
            }
        }
    }

    // 6. Compact Wave32 Value Head (VAL_IN=3*C+31 -> VAL_H in {24, 16} -> 4+4)
    {
        constexpr bool HAS_H1 = (L::VAL_H > 16);
        int h1_row = (HAS_H1 && (16 + sq16 < L::VAL_H)) ? (16 + sq16) : 0;
        const int16_t* vw1_0 = smem + L::OFF_VAL_W1 + sq16   * L::VAL_IN;
        const int16_t* vw1_1 = smem + L::OFF_VAL_W1 + h1_row * L::VAL_IN;
        float e0_m = ((EDGE_RING_MASK >> (0  + sq16)) & 1ULL) ? 1.0f : 0.0f;
        float e1_m = ((EDGE_RING_MASK >> (16 + sq16)) & 1ULL) ? 1.0f : 0.0f;
        float e2_m = ((EDGE_RING_MASK >> (32 + sq16)) & 1ULL) ? 1.0f : 0.0f;
        float e3_m = ((EDGE_RING_MASK >> (48 + sq16)) & 1ULL) ? 1.0f : 0.0f;

        float vh0 = 0.0f, vh1 = 0.0f;
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int cc = ck * 16 + khalf + i;
                float x0 = (float)x[0][ck][i], x1 = (float)x[1][ck][i], x2 = (float)x[2][ck][i], x3 = (float)x[3][ck][i];
                float sm = stripe16_sum(x0 + x1 + x2 + x3) * (1.0f / 64.0f);
                float se = stripe16_sum(e0_m * x0 + e1_m * x1 + e2_m * x2 + e3_m * x3) * (1.0f / 28.0f);
                float sx = stripe16_max(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
                vh0 = fmaf(sm, (float)vw1_0[cc], fmaf(se, (float)vw1_0[C + cc], fmaf(sx, (float)vw1_0[2 * C + cc], vh0)));
                if constexpr (HAS_H1) {
                    vh1 = fmaf(sm, (float)vw1_1[cc], fmaf(se, (float)vw1_1[C + cc], fmaf(sx, (float)vw1_1[2 * C + cc], vh1)));
                }
            }
        }
        #pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            float v_lo = readlane_f32(aux_lane, k);
            float v_hi = readlane_f32(aux_lane, 16 + k);
            float fv = (half == 0) ? v_lo : v_hi;
            int idx_f = 3 * C + half * 16 + k;
            if (idx_f < L::VAL_IN) {
                vh0 = fmaf(fv, (float)vw1_0[idx_f], vh0);
                if constexpr (HAS_H1) vh1 = fmaf(fv, (float)vw1_1[idx_f], vh1);
            }
        }
        vh0 += swap16_f32(vh0);
        if constexpr (HAS_H1) vh1 += swap16_f32(vh1);

        float sc_vw1 = get_q115_scale_v7(smem, L::SC_VAL_W1);
        float sc_vb1 = get_q115_scale_v7(smem, L::SC_VAL_B1);
        int b1_idx = (lane < L::VAL_H) ? lane : 0;
        float h_lane = (lane < L::VAL_H)
                       ? hswish_f32(fmaf((half == 0) ? vh0 : vh1, sc_vw1, (float)smem[L::OFF_VAL_B1 + b1_idx] * sc_vb1))
                       : 0.0f;

        float sc_vs  = get_q115_scale_v7(smem, L::SC_VAL_SKIP);
        float sc_vw2 = get_q115_scale_v7(smem, L::SC_VAL_W2);
        float sc_vb2 = get_q115_scale_v7(smem, L::SC_VAL_B2);
        float sc_ww2 = get_q115_scale_v7(smem, L::SC_WIN_W2);
        float sc_wb2 = get_q115_scale_v7(smem, L::SC_WIN_B2);

        const int16_t* vskip = smem + L::OFF_VAL_SKIP;
        const int16_t* vw2   = smem + L::OFF_VAL_W2;
        const int16_t* vb2   = smem + L::OFF_VAL_B2;
        const int16_t* ww2   = smem + L::OFF_WIN_W2;
        const int16_t* wb2   = smem + L::OFF_WIN_B2;

        float vv = 0.0f, ww = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float pb = (b == 0) ? pb0 : ((b == 1) ? pb1 : ((b == 2) ? pb2 : pb3));
            if (pb > 0.0f) {
                float wv   = (lane < L::VAL_H) ? ((float)vw2[b * L::VAL_H + lane] * sc_vw2) : 0.0f;
                float ww_l = (lane < L::VAL_H) ? ((float)ww2[b * L::VAL_H + lane] * sc_ww2) : 0.0f;
                float d_val = wave32_sum_dpp(h_lane * wv);
                float d_win = wave32_sum_dpp(h_lane * ww_l);
                float sk = ((float)vskip[b * 3 + 0] * ps_c24
                          + (float)vskip[b * 3 + 1] * ps_edge
                          + (float)vskip[b * 3 + 2] * ps_row2) * sc_vs;
                vv += pb * (d_val + (float)vb2[b] * sc_vb2 + sk);
                ww += pb * (d_win + (float)wb2[b] * sc_wb2);
            }
        }
        out_val_disc  = 64.0f * tanhf(vv);
        out_win_logit = ww;
    }
}

template <int WG_THREADS, int V7_ARCH, bool COMPILE_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v7_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_boards,
    int n_boards,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V7Layout<V7_ARCH>;
    __shared__ __align__(16) int16_t smem[L::TOTAL_I16];
    load_model_to_lds_v7<WG_THREADS, V7_ARCH>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_boards) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v7<V7_ARCH, COMPILE_POLICY>(smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

#ifndef HIP_CHECK_V7
#define HIP_CHECK_V7(expr) do { hipError_t _e = (expr); if (_e != hipSuccess) throw std::runtime_error(std::string("HIP error: ") + hipGetErrorString(_e)); } while(0)
#endif

// Unified Aoi-64 v7 GPU Evaluator (arch 0 = V7-B "OX7B", arch 1 = V7-A "OX7A")
class HipLdsEvaluatorV7 {
public:
    HipLdsEvaluatorV7() = default;
    ~HipLdsEvaluatorV7() { destroy(); }

    void init(const std::vector<int16_t>& model, int v7_arch, int max_batch = 2048) {
        destroy();
        v7_arch_ = v7_arch;
        max_batch_ = max_batch;
        HIP_CHECK_V7(hipMalloc(&d_model_, model.size() * sizeof(int16_t)));
        HIP_CHECK_V7(hipMemcpy(d_model_, model.data(), model.size() * sizeof(int16_t), hipMemcpyHostToDevice));
        for (int s = 0; s < 2; ++s) {
            HIP_CHECK_V7(hipStreamCreateWithFlags(&streams_[s], hipStreamNonBlocking));
            HIP_CHECK_V7(hipHostMalloc(&h_boards_[s],   (size_t)max_batch_ * sizeof(BoardInputV5), hipHostMallocDefault));
            HIP_CHECK_V7(hipHostMalloc(&h_values_[s],   (size_t)max_batch_ * sizeof(float), hipHostMallocDefault));
            HIP_CHECK_V7(hipHostMalloc(&h_wins_[s],     (size_t)max_batch_ * sizeof(float), hipHostMallocDefault));
            HIP_CHECK_V7(hipHostMalloc(&h_policies_[s], (size_t)max_batch_ * 64 * sizeof(float), hipHostMallocDefault));
            HIP_CHECK_V7(hipMalloc(&d_boards_[s],   (size_t)max_batch_ * sizeof(BoardInputV5)));
            HIP_CHECK_V7(hipMalloc(&d_values_[s],   (size_t)max_batch_ * sizeof(float)));
            HIP_CHECK_V7(hipMalloc(&d_wins_[s],     (size_t)max_batch_ * sizeof(float)));
            HIP_CHECK_V7(hipMalloc(&d_policies_[s], (size_t)max_batch_ * 64 * sizeof(float)));
        }
        inited_ = true;
    }

    void destroy() {
        if (!inited_) return;
        for (int s = 0; s < 2; ++s) {
            if (streams_[s])    { (void)hipStreamSynchronize(streams_[s]); (void)hipStreamDestroy(streams_[s]); streams_[s] = nullptr; }
            if (h_boards_[s])   { (void)hipHostFree(h_boards_[s]); h_boards_[s] = nullptr; }
            if (h_values_[s])   { (void)hipHostFree(h_values_[s]); h_values_[s] = nullptr; }
            if (h_wins_[s])     { (void)hipHostFree(h_wins_[s]);   h_wins_[s] = nullptr; }
            if (h_policies_[s]) { (void)hipHostFree(h_policies_[s]); h_policies_[s] = nullptr; }
            if (d_boards_[s])   { (void)hipFree(d_boards_[s]); d_boards_[s] = nullptr; }
            if (d_values_[s])   { (void)hipFree(d_values_[s]); d_values_[s] = nullptr; }
            if (d_wins_[s])     { (void)hipFree(d_wins_[s]);   d_wins_[s] = nullptr; }
            if (d_policies_[s]) { (void)hipFree(d_policies_[s]); d_policies_[s] = nullptr; }
        }
        if (d_model_) { (void)hipFree(d_model_); d_model_ = nullptr; }
        inited_ = false;
    }

    int max_batch() const { return max_batch_; }
    BoardInputV5* host_boards_ptr(int slot)   { return h_boards_[slot]; }
    const float*  host_values_ptr(int slot)   const { return h_values_[slot]; }
    const float*  host_wins_ptr(int slot)     const { return h_wins_[slot]; }
    const float*  host_policies_ptr(int slot) const { return h_policies_[slot]; }

    void submit_batch(int slot, int B, bool need_policy = true) {
        if (B <= 0) return;
        hipStream_t st = streams_[slot];
        HIP_CHECK_V7(hipMemcpyAsync(d_boards_[slot], h_boards_[slot], (size_t)B * sizeof(BoardInputV5), hipMemcpyHostToDevice, st));
        constexpr int WG = 256;
        int blocks = (B + 7) / 8;
        float* dpol = need_policy ? d_policies_[slot] : nullptr;
        if (v7_arch_ == 0) {
            if (need_policy) hipLaunchKernelGGL((eval_lds_v7_kernel<WG, 0, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], dpol);
            else             hipLaunchKernelGGL((eval_lds_v7_kernel<WG, 0, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
        } else {
            if (need_policy) hipLaunchKernelGGL((eval_lds_v7_kernel<WG, 1, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], dpol);
            else             hipLaunchKernelGGL((eval_lds_v7_kernel<WG, 1, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
        }
        HIP_CHECK_V7(hipMemcpyAsync(h_values_[slot], d_values_[slot], (size_t)B * sizeof(float), hipMemcpyDeviceToHost, st));
        HIP_CHECK_V7(hipMemcpyAsync(h_wins_[slot],   d_wins_[slot],   (size_t)B * sizeof(float), hipMemcpyDeviceToHost, st));
        if (need_policy) {
            HIP_CHECK_V7(hipMemcpyAsync(h_policies_[slot], d_policies_[slot], (size_t)B * 64 * sizeof(float), hipMemcpyDeviceToHost, st));
        }
    }

    void wait_batch(int slot) {
        HIP_CHECK_V7(hipStreamSynchronize(streams_[slot]));
    }

private:
    bool inited_ = false;
    int v7_arch_ = 0;
    int max_batch_ = 2048;
    int16_t* d_model_ = nullptr;
    hipStream_t streams_[2] = {nullptr, nullptr};
    BoardInputV5* h_boards_[2] = {nullptr, nullptr};
    float* h_values_[2] = {nullptr, nullptr};
    float* h_wins_[2]   = {nullptr, nullptr};
    float* h_policies_[2] = {nullptr, nullptr};
    BoardInputV5* d_boards_[2] = {nullptr, nullptr};
    float* d_values_[2] = {nullptr, nullptr};
    float* d_wins_[2]   = {nullptr, nullptr};
    float* d_policies_[2] = {nullptr, nullptr};
};

} // namespace othello_v7
