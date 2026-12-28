#pragma once

#include "model_spec_v7l48.hpp"
#include "eval_lds_v7g2.hip"

namespace othello_v9 {

// ============================================================================
// Aoi-64 V14 — V7-L48P ("OXL8") Native RDNA4 (gfx1201) WMMA + Wave32 DPP LDS Kernel
// - 64,992 B (63.469 KB <= 63.800 KB), 100% CU-LDS resident, ScratchSize=0, 0 VGPR spills!
// - C = 48 (3x16 RDNA4 WMMA), 3 unique blocks PW=[64,48,48] looped 2x = 6 full C=48 blocks
// - Per-tick RMSNorm + per-tick FiLM + late-tick SE-FiLM (ticks 4 & 5)
// - Upgraded Policy Head: POL_H = 24 (2 WMMA N-tiles, zero OOB reads!)
// - 100% Display-Safe Bounded Launch (< 500 us, ZERO spin loops!)
// ============================================================================

__device__ __forceinline__ float get_f16x8_u(const f16x8& v, int idx) {
    float r = (float)v[0];
    if (idx == 1) r = (float)v[1];
    if (idx == 2) r = (float)v[2];
    if (idx == 3) r = (float)v[3];
    if (idx == 4) r = (float)v[4];
    if (idx == 5) r = (float)v[5];
    if (idx == 6) r = (float)v[6];
    if (idx == 7) r = (float)v[7];
    return r;
}

__device__ __forceinline__ void set_f16x8_u(f16x8& v, int idx, _Float16 val) {
    if (idx == 0) v[0] = val;
    if (idx == 1) v[1] = val;
    if (idx == 2) v[2] = val;
    if (idx == 3) v[3] = val;
    if (idx == 4) v[4] = val;
    if (idx == 5) v[5] = val;
    if (idx == 6) v[6] = val;
    if (idx == 7) v[7] = val;
}

template <int WG_THREADS>
__device__ __forceinline__ void load_model_to_lds_v7l48(
    const int16_t* __restrict__ g_model,
    int16_t* __restrict__ smem
) {
    using L = Aoi64V7L48Layout;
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
    for (int blk = 0; blk < L::N_UNIQ; ++blk) {
        int boff = L::blk_off(blk);
        int pw_h = L::blk_pw_h(blk);
        int off_pw1 = boff + L::BO_PW1_W;
        int off_pw2 = boff + L::bo_pw2_w(blk);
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

template <bool COMPILE_POLICY>
__device__ __forceinline__ void eval_one_board_v7l48(
    const int16_t* __restrict__ smem,
    uint64_t P,
    uint64_t O,
    bool need_policy,
    float& out_val_disc,
    float& out_win_logit,
    float* __restrict__ out_pol
) {
    using L = Aoi64V7L48Layout;
    constexpr int C  = L::C;  // 48
    constexpr int CK = L::CK; // 3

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

    // 1. 16-Instance Core Pattern Eval (Exact Half-Wave! Identical offsets/scales to V7-B/V7-G2)
    float pv_lane = (lane < 16) ? eval_pattern_v7<0>(smem, P, O, lane) : 0.0f;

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

    float aux_lane = compute_glob_lane_v5(lane, P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o);
    if (lane == 24)      aux_lane = ps_c24;
    else if (lane == 25) aux_lane = ps_edge;
    else if (lane == 26) aux_lane = ps_row2;
    else if (lane == 27) aux_lane = c24s_max;
    else if (lane == 28) aux_lane = c24s_min;
    else if (lane == 29) aux_lane = c24m_max;
    else if (lane == 30) aux_lane = c24m_min;
    else if (lane == 31) aux_lane = phase2;

    // Global Context Bus: g_ctx[0..5] = tanh(glob_w[6,32] @ aux32) (wave-uniform SGPRs!)
    float g_ctx0, g_ctx1, g_ctx2, g_ctx3, g_ctx4, g_ctx5;
    {
        float sc_gw = get_q115_scale_v7(smem, L::SC_GLOB_W);
        const int16_t* gw = smem + L::OFF_GLOB_W;
        g_ctx0 = readlane_f32(fast_tanh_f32(wave32_sum_dpp(aux_lane * (float)gw[0 * 32 + lane]) * sc_gw), 0);
        g_ctx1 = readlane_f32(fast_tanh_f32(wave32_sum_dpp(aux_lane * (float)gw[1 * 32 + lane]) * sc_gw), 0);
        g_ctx2 = readlane_f32(fast_tanh_f32(wave32_sum_dpp(aux_lane * (float)gw[2 * 32 + lane]) * sc_gw), 0);
        g_ctx3 = readlane_f32(fast_tanh_f32(wave32_sum_dpp(aux_lane * (float)gw[3 * 32 + lane]) * sc_gw), 0);
        g_ctx4 = readlane_f32(fast_tanh_f32(wave32_sum_dpp(aux_lane * (float)gw[4 * 32 + lane]) * sc_gw), 0);
        g_ctx5 = readlane_f32(fast_tanh_f32(wave32_sum_dpp(aux_lane * (float)gw[5 * 32 + lane]) * sc_gw), 0);
    }

    // Named SSA registers for x[4][3] (48 VGPRs, NEVER lowered to scratch!)
    f16x8 x00, x01, x02, x10, x11, x12, x20, x21, x22, x30, x31, x32;
    auto get_x_st_ck = [&](int st, int ck) -> f16x8 {
        if (st == 0) return (ck == 0) ? x00 : ((ck == 1) ? x01 : x02);
        if (st == 1) return (ck == 0) ? x10 : ((ck == 1) ? x11 : x12);
        if (st == 2) return (ck == 0) ? x20 : ((ck == 1) ? x21 : x22);
        return (ck == 0) ? x30 : ((ck == 1) ? x31 : x32);
    };
    auto set_x_st_ck = [&](int st, int ck, f16x8 v) {
        if (st == 0)      { if (ck == 0) x00 = v; else if (ck == 1) x01 = v; else x02 = v; }
        else if (st == 1) { if (ck == 0) x10 = v; else if (ck == 1) x11 = v; else x12 = v; }
        else if (st == 2) { if (ck == 0) x20 = v; else if (ck == 1) x21 = v; else x22 = v; }
        else              { if (ck == 0) x30 = v; else if (ck == 1) x31 = v; else x32 = v; }
    };

    // 2. Balanced 2x calc_flip + 16-Plane Input + WMMA Stem (16 -> 48)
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

        #pragma unroll 1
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
            #pragma unroll 1
            for (int ck = 0; ck < CK; ++ck) {
                f16x8 w_st = ld_w_f16x8(smem_f16 + L::OFF_STEM_W, ck * 16 + sq16, khalf, 16);
                f32x8 c0 = {0,0,0,0,0,0,0,0};
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_st, inp, c0);
                f16x8 out_v;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int ch = ck * 16 + khalf + i;
                    float bb = pat_tot * ((float)spg[ch] * sc_spg)
                             + ((float)sph[ch] * phase + (float)sph[C + ch] * phase2) * sc_sph;
                    out_v[i] = (_Float16)hswish_f32(fmaf(c0[i], sc_sw, bb + (float)spb_orb[ch] * sc_spb));
                }
                set_x_st_ck(st, ck, out_v);
            }
        }
    }

    // 3. 6-Tick Weight-Tied Axial-FiLM Trunk: [0, 1, 2, 0, 1, 2]
    const float sc_trg = get_q115_scale_v7(smem, L::SC_TICK_RMS_G);
    const float sc_tg  = get_q115_scale_v7(smem, L::SC_TICK_G);
    const float sc_tb  = get_q115_scale_v7(smem, L::SC_TICK_B);

    #pragma unroll 1
    for (int tick = 0; tick < L::N_TICKS; ++tick) {
        int blk  = (tick < 3) ? tick : (tick - 3);
        int boff = L::blk_off(blk);
        int pw_h = L::blk_pw_h(blk);
        int n_ht = pw_h >> 4;
        bool has_se = (tick >= 4);

        int sbase   = L::sc_blk_base(blk);
        float sc_dw = get_q115_scale_v7(smem, sbase + 0);
        float sc_ax = get_q115_scale_v7(smem, sbase + 1);
        float sc_db = get_q115_scale_v7(smem, sbase + 2);
        float sc_ph = get_q115_scale_v7(smem, sbase + 3);
        float sc_fg = get_q115_scale_v7(smem, sbase + 4);
        float sc_p1 = get_q115_scale_v7(smem, sbase + 5) * 256.0f;
        float sc_b1 = get_q115_scale_v7(smem, sbase + 6);
        float sc_p2 = get_q115_scale_v7(smem, sbase + 7) * 256.0f;
        float sc_b2 = get_q115_scale_v7(smem, sbase + 8);

        const int16_t* trg = smem + L::OFF_TICK_RMS_G + tick * C;
        const int16_t* tg  = smem + L::OFF_TICK_G     + tick * C;
        const int16_t* tb  = smem + L::OFF_TICK_B     + tick * C;
        const int16_t* dw  = smem + boff + L::BO_DW_W;
        const int16_t* ax  = smem + boff + L::BO_AX_W;
        const int16_t* db  = smem + boff + L::BO_DW_B;
        const int16_t* phw = smem + boff + L::BO_PH_W;
        const int16_t* fgw = smem + boff + L::BO_FILM_G;
        const _Float16* pw1_f16 = smem_f16 + boff + L::BO_PW1_W;
        const int16_t* pb1 = smem + boff + L::bo_pw1_b(blk);
        const _Float16* pw2_f16 = smem_f16 + boff + L::bo_pw2_w(blk);
        const int16_t* pb2 = smem + boff + L::bo_pw2_b(blk);

        auto calc_inv = [&](const f16x8& a0, const f16x8& a1, const f16x8& a2) -> float {
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v0 = (float)a0[i], v1 = (float)a1[i], v2 = (float)a2[i];
                ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, ss)));
            }
            ss += swap16_f32(ss);
            return rsqrtf(ss * (1.0f / (float)C) + 1e-5f);
        };
        float inv0 = calc_inv(x00, x01, x02);
        float inv1 = calc_inv(x10, x11, x12);
        float inv2 = calc_inv(x20, x21, x22);
        float inv3 = calc_inv(x30, x31, x32);

        // Late-Tick SE-FiLM (ticks 4 & 5, wave-uniform SGPRs!)
        float s_se0 = 0.0f, s_se1 = 0.0f, sc_se2 = 0.0f;
        const int16_t* se2 = smem;
        if (has_se) {
            int off_se1 = (tick == 4) ? L::OFF_SE0_W1 : L::OFF_SE1_W1;
            int off_se2 = (tick == 4) ? L::OFF_SE0_W2 : L::OFF_SE1_W2;
            float sc_se1 = get_q115_scale_v7(smem, (tick == 4) ? L::SC_SE0_W1 : L::SC_SE1_W1);
            sc_se2       = get_q115_scale_v7(smem, (tick == 4) ? L::SC_SE0_W2 : L::SC_SE1_W2);
            se2 = smem + off_se2;
            const int16_t* se1_0 = smem + off_se1;
            const int16_t* se1_1 = se1_0 + 56;
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll 1
            for (int ck = 0; ck < CK; ++ck) {
                f16x8 xv0 = get_x_st_ck(0, ck), xv1 = get_x_st_ck(1, ck);
                f16x8 xv2 = get_x_st_ck(2, ck), xv3 = get_x_st_ck(3, ck);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int cc = ck * 16 + khalf + i;
                    float g = (float)trg[cc] * sc_trg;
                    float s4 = (float)xv0[i] * inv0 + (float)xv1[i] * inv1
                             + (float)xv2[i] * inv2 + (float)xv3[i] * inv3;
                    float gm = stripe16_sum(s4) * (g * (1.0f / 64.0f));
                    a0 = fmaf(gm, (float)se1_0[cc], a0);
                    a1 = fmaf(gm, (float)se1_1[cc], a1);
                }
            }
            a0 += swap16_f32(a0);
            a1 += swap16_f32(a1);
            a0 += (float)se1_0[48] * g_ctx0 + (float)se1_0[49] * g_ctx1 + (float)se1_0[50] * g_ctx2
                + (float)se1_0[51] * g_ctx3 + (float)se1_0[52] * g_ctx4 + (float)se1_0[53] * g_ctx5
                + (float)se1_0[54] * phase  + (float)se1_0[55] * phase2;
            a1 += (float)se1_1[48] * g_ctx0 + (float)se1_1[49] * g_ctx1 + (float)se1_1[50] * g_ctx2
                + (float)se1_1[51] * g_ctx3 + (float)se1_1[52] * g_ctx4 + (float)se1_1[53] * g_ctx5
                + (float)se1_1[54] * phase  + (float)se1_1[55] * phase2;
            s_se0 = readlane_f32(hswish_f32(a0 * sc_se1), 0);
            s_se1 = readlane_f32(hswish_f32(a1 * sc_se1), 0);
        }

        // Named SSA registers for u[4][3] (48 VGPRs, NEVER lowered to scratch!)
        f16x8 u00, u01, u02, u10, u11, u12, u20, u21, u22, u30, u31, u32;
        #pragma unroll 1
        for (int ck = 0; ck < CK; ++ck) {
            f16x8 xv0 = get_x_st_ck(0, ck), xv1 = get_x_st_ck(1, ck);
            f16x8 xv2 = get_x_st_ck(2, ck), xv3 = get_x_st_ck(3, ck);
            f16x8 uv0 = {0}, uv1 = {0}, uv2 = {0}, uv3 = {0};
            #pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                int cc = ck * 16 + khalf + i;
                float g = (float)trg[cc] * sc_trg;
                float n0 = get_f16x8_u(xv0, i) * inv0 * g;
                float n1 = get_f16x8_u(xv1, i) * inv1 * g;
                float n2 = get_f16x8_u(xv2, i) * inv2 * g;
                float n3 = get_f16x8_u(xv3, i) * inv3 * g;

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

                float aw_rc  = (float)ax[cc] * sc_ax * 0.125f;
                float aw_g   = (float)ax[C + cc] * sc_ax * (1.0f / 64.0f);
                float shared = fmaf(cs, aw_rc, fmaf(gs, aw_g, (float)db[cc] * sc_db));
                float gamma  = 1.0f + (float)tg[cc] * sc_tg
                             + ((float)fgw[cc] * phase + (float)fgw[C + cc] * phase2) * sc_fg
                             + 0.5f * fast_tanh_f32(((float)se2[cc * 2 + 0] * s_se0 + (float)se2[cc * 2 + 1] * s_se1) * sc_se2);
                float beta   = (float)tb[cc] * sc_tb
                             + ((float)phw[cc] * phase + (float)phw[C + cc] * phase2) * sc_ph;

                set_f16x8_u(uv0, i, (_Float16)fmaf(d0 + fmaf(rs0, aw_rc, shared), gamma, beta));
                set_f16x8_u(uv1, i, (_Float16)fmaf(d1 + fmaf(rs1, aw_rc, shared), gamma, beta));
                set_f16x8_u(uv2, i, (_Float16)fmaf(d2 + fmaf(rs2, aw_rc, shared), gamma, beta));
                set_f16x8_u(uv3, i, (_Float16)fmaf(d3 + fmaf(rs3, aw_rc, shared), gamma, beta));
            }
            if (ck == 0)      { u00 = uv0; u10 = uv1; u20 = uv2; u30 = uv3; }
            else if (ck == 1) { u01 = uv0; u11 = uv1; u21 = uv2; u31 = uv3; }
            else              { u02 = uv0; u12 = uv1; u22 = uv2; u32 = uv3; }
        }

        // PW1 + HardSwish + PW2 + Residual (2 stripes/iter, #pragma unroll 1 over sp & ht -> 50% less LDS BW!)
        #pragma unroll 1
        for (int sp = 0; sp < 2; ++sp) {
            f16x8 xs0_0 = (sp == 0) ? x00 : x20, xs0_1 = (sp == 0) ? x01 : x21, xs0_2 = (sp == 0) ? x02 : x22;
            f16x8 xs1_0 = (sp == 0) ? x10 : x30, xs1_1 = (sp == 0) ? x11 : x31, xs1_2 = (sp == 0) ? x12 : x32;
            f16x8 us0_0 = (sp == 0) ? u00 : u20, us0_1 = (sp == 0) ? u01 : u21, us0_2 = (sp == 0) ? u02 : u22;
            f16x8 us1_0 = (sp == 0) ? u10 : u30, us1_1 = (sp == 0) ? u11 : u31, us1_2 = (sp == 0) ? u12 : u32;

            f32x8 ax00, ax01, ax02, ax10, ax11, ax12;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float b0 = (float)pb2[0  + khalf + i] * sc_b2;
                float b1 = (float)pb2[16 + khalf + i] * sc_b2;
                float b2 = (float)pb2[32 + khalf + i] * sc_b2;
                ax00[i] = (float)xs0_0[i] + b0; ax10[i] = (float)xs1_0[i] + b0;
                ax01[i] = (float)xs0_1[i] + b1; ax11[i] = (float)xs1_1[i] + b1;
                ax02[i] = (float)xs0_2[i] + b2; ax12[i] = (float)xs1_2[i] + b2;
            }
            #pragma unroll 1
            for (int ht = 0; ht < n_ht; ++ht) {
                int h_base = ht * 16;
                f32x8 hc0 = {0,0,0,0,0,0,0,0}, hc1 = {0,0,0,0,0,0,0,0};
                {
                    f16x8 w1 = ld_w_f16x8(pw1_f16, h_base + sq16, 0  + khalf, C);
                    hc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1, us0_0, hc0);
                    hc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1, us1_0, hc1);
                }
                {
                    f16x8 w1 = ld_w_f16x8(pw1_f16, h_base + sq16, 16 + khalf, C);
                    hc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1, us0_1, hc0);
                    hc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1, us1_1, hc1);
                }
                {
                    f16x8 w1 = ld_w_f16x8(pw1_f16, h_base + sq16, 32 + khalf, C);
                    hc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1, us0_2, hc0);
                    hc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1, us1_2, hc1);
                }

                f16x8 h0, h1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float b1v = (float)pb1[h_base + khalf + i] * sc_b1;
                    h0[i] = (_Float16)hswish_f32(fmaf(hc0[i], sc_p1, b1v));
                    h1[i] = (_Float16)hswish_f32(fmaf(hc1[i], sc_p1, b1v));
                }

                {
                    f16x8 w2 = ld_w_f16x8(pw2_f16, 0  + sq16, h_base + khalf, pw_h);
                    f32x8 d0 = {0,0,0,0,0,0,0,0}, d1 = {0,0,0,0,0,0,0,0};
                    d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2, h0, d0);
                    d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2, h1, d1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) { ax00[i] = fmaf(d0[i], sc_p2, ax00[i]); ax10[i] = fmaf(d1[i], sc_p2, ax10[i]); }
                }
                {
                    f16x8 w2 = ld_w_f16x8(pw2_f16, 16 + sq16, h_base + khalf, pw_h);
                    f32x8 d0 = {0,0,0,0,0,0,0,0}, d1 = {0,0,0,0,0,0,0,0};
                    d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2, h0, d0);
                    d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2, h1, d1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) { ax01[i] = fmaf(d0[i], sc_p2, ax01[i]); ax11[i] = fmaf(d1[i], sc_p2, ax11[i]); }
                }
                {
                    f16x8 w2 = ld_w_f16x8(pw2_f16, 32 + sq16, h_base + khalf, pw_h);
                    f32x8 d0 = {0,0,0,0,0,0,0,0}, d1 = {0,0,0,0,0,0,0,0};
                    d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2, h0, d0);
                    d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2, h1, d1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) { ax02[i] = fmaf(d0[i], sc_p2, ax02[i]); ax12[i] = fmaf(d1[i], sc_p2, ax12[i]); }
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xs0_0[i] = (_Float16)ax00[i]; xs0_1[i] = (_Float16)ax01[i]; xs0_2[i] = (_Float16)ax02[i];
                xs1_0[i] = (_Float16)ax10[i]; xs1_1[i] = (_Float16)ax11[i]; xs1_2[i] = (_Float16)ax12[i];
            }
            if (sp == 0) { x00 = xs0_0; x01 = xs0_1; x02 = xs0_2; x10 = xs1_0; x11 = xs1_1; x12 = xs1_2; }
            else         { x20 = xs0_0; x21 = xs0_1; x22 = xs0_2; x30 = xs1_0; x31 = xs1_1; x32 = xs1_2; }
        }
    }

    // 4. Final RMSNorm
    {
        float sc_frg = get_q115_scale_v7(smem, L::SC_FINAL_RMS);
        const int16_t* frg = smem + L::OFF_FINAL_RMS_G;
        #pragma unroll 1
        for (int st = 0; st < 4; ++st) {
            f16x8 xs0 = get_x_st_ck(st, 0), xs1 = get_x_st_ck(st, 1), xs2 = get_x_st_ck(st, 2);
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a0 = (float)xs0[i], a1 = (float)xs1[i], a2 = (float)xs2[i];
                ss = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, ss)));
            }
            ss += swap16_f32(ss);
            float inv = rsqrtf(ss * (1.0f / (float)C) + 1e-5f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xs0[i] = (_Float16)((float)xs0[i] * inv * ((float)frg[0  + khalf + i] * sc_frg));
                xs1[i] = (_Float16)((float)xs1[i] * inv * ((float)frg[16 + khalf + i] * sc_frg));
                xs2[i] = (_Float16)((float)xs2[i] * inv * ((float)frg[32 + khalf + i] * sc_frg));
            }
            set_x_st_ck(st, 0, xs0); set_x_st_ck(st, 1, xs1); set_x_st_ck(st, 2, xs2);
        }
    }

    // Shared 4-phase bucket weights
    float t = fminf(3.0f, fmaxf(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
    int bi = (int)floorf(t);
    float fr = t - (float)bi;
    int b0 = min(3, bi), b1 = min(3, bi + 1);
    float pb0 = (b0 == 0 ? (1.0f - fr) : 0.0f) + (b1 == 0 ? fr : 0.0f);
    float pb1 = (b0 == 1 ? (1.0f - fr) : 0.0f) + (b1 == 1 ? fr : 0.0f);
    float pb2 = (b0 == 2 ? (1.0f - fr) : 0.0f) + (b1 == 2 ? fr : 0.0f);
    float pb3 = (b0 == 3 ? (1.0f - fr) : 0.0f) + (b1 == 3 ? fr : 0.0f);

    // 5. Upgraded Policy Head (POL_H = 24, 2 WMMA N-tiles, zero OOB reads, 0 spills!)
    if constexpr (COMPILE_POLICY) {
        if (need_policy && out_pol != nullptr) {
            const _Float16* pw1_f16 = smem_f16 + L::OFF_POL_W1;
            const int16_t* ppb  = smem + L::OFF_POL_POS_B1;
            const int16_t* pph  = smem + L::OFF_POL_PH_W1;
            const int16_t* pfg  = smem + L::OFF_POL_FILM_G1;
            const int16_t* pxm  = smem + L::OFF_POL_XM_W1;
            const int16_t* pctx = smem + L::OFF_POL_CTX_W2;
            const int16_t* pw2  = smem + L::OFF_POL_W2;
            float sc_pw1  = get_q115_scale_v7(smem, L::SC_POL_W1) * 256.0f;
            float sc_ppb  = get_q115_scale_v7(smem, L::SC_POL_POS_B1);
            float sc_pph  = get_q115_scale_v7(smem, L::SC_POL_PH_W1);
            float sc_pfg  = get_q115_scale_v7(smem, L::SC_POL_FILM_G1);
            float sc_pxm  = get_q115_scale_v7(smem, L::SC_POL_XM_W1);
            float sc_pctx = get_q115_scale_v7(smem, L::SC_POL_CTX_W2);
            float sc_pw2  = get_q115_scale_v7(smem, L::SC_POL_W2);
            float sc_pb2  = get_q115_scale_v7(smem, L::SC_POL_B2);
            float pb2_v = (pb0 * (float)smem[L::OFF_POL_B2 + 0] + pb1 * (float)smem[L::OFF_POL_B2 + 1]
                         + pb2 * (float)smem[L::OFF_POL_B2 + 2] + pb3 * (float)smem[L::OFF_POL_B2 + 3]) * sc_pb2;

            // s_pol[0..1] = tanh(pol_xm_w1[2,48] @ xm)
            float sp0 = 0.0f, sp1 = 0.0f;
            #pragma unroll 1
            for (int ck = 0; ck < CK; ++ck) {
                f16x8 xv0 = get_x_st_ck(0, ck), xv1 = get_x_st_ck(1, ck);
                f16x8 xv2 = get_x_st_ck(2, ck), xv3 = get_x_st_ck(3, ck);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int cc = ck * 16 + khalf + i;
                    float sm = stripe16_sum((float)xv0[i] + (float)xv1[i]
                                          + (float)xv2[i] + (float)xv3[i]) * (1.0f / 64.0f);
                    sp0 = fmaf(sm, (float)pxm[cc], sp0);
                    sp1 = fmaf(sm, (float)pxm[C + cc], sp1);
                }
            }
            sp0 = readlane_f32(fast_tanh_f32((sp0 + swap16_f32(sp0)) * sc_pxm), 0);
            sp1 = readlane_f32(fast_tanh_f32((sp1 + swap16_f32(sp1)) * sc_pxm), 0);

            auto calc_w2 = [&](int m) -> float {
                float base_w = (pb0 * (float)pw2[m] + pb1 * (float)pw2[L::POL_H + m]
                              + pb2 * (float)pw2[2 * L::POL_H + m] + pb3 * (float)pw2[3 * L::POL_H + m]) * sc_pw2;
                const int16_t* wc = pctx + m * 8;
                float dw = ((float)wc[0] * sp0 + (float)wc[1] * sp1
                          + (float)wc[2] * g_ctx0 + (float)wc[3] * g_ctx1
                          + (float)wc[4] * g_ctx2 + (float)wc[5] * g_ctx3
                          + (float)wc[6] * g_ctx4 + (float)wc[7] * g_ctx5) * sc_pctx;
                return base_w + dw;
            };

            #pragma unroll 1
            for (int st = 0; st < 4; ++st) {
                f16x8 xs0 = get_x_st_ck(st, 0), xs1 = get_x_st_ck(st, 1), xs2 = get_x_st_ck(st, 2);
                int sq  = st * 16 + sq16;
                int orb = sq_d4_orbit(sq);
                const int16_t* ppb_0 = ppb + orb * L::POL_H;
                const int16_t* ppb_1 = ppb + (AX7_ORBITS + orb) * L::POL_H;
                float logit = 0.0f;

                // Tile 0: motifs 0..15
                {
                    f32x8 c0 = {0,0,0,0,0,0,0,0};
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ld_w_f16x8(pw1_f16, sq16, 0  + khalf, C), xs0, c0);
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ld_w_f16x8(pw1_f16, sq16, 16 + khalf, C), xs1, c0);
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ld_w_f16x8(pw1_f16, sq16, 32 + khalf, C), xs2, c0);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int m0 = khalf + i;
                        float pos0 = ((float)ppb_0[m0] + phase * (float)ppb_1[m0]) * sc_ppb;
                        float g0   = 1.0f + ((float)pfg[m0] * phase + (float)pfg[L::POL_H + m0] * phase2) * sc_pfg;
                        float b_0  = ((float)pph[m0] * phase + (float)pph[L::POL_H + m0] * phase2) * sc_pph;
                        float h0   = hswish_f32(fmaf(fmaf(c0[i], sc_pw1, pos0), g0, b_0));
                        logit = fmaf(h0, calc_w2(m0), logit);
                    }
                }
                // Tile 1: motifs 16..23 (half == 0 holds motifs 16..23, half == 1 is padded zero)
                {
                    f32x8 c1 = {0,0,0,0,0,0,0,0};
                    f16x8 zero_w = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0,
                                    (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                    f16x8 w0 = (sq16 < 8) ? ld_w_f16x8(pw1_f16, 16 + sq16, 0  + khalf, C) : zero_w;
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w0, xs0, c1);
                    f16x8 w1 = (sq16 < 8) ? ld_w_f16x8(pw1_f16, 16 + sq16, 16 + khalf, C) : zero_w;
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1, xs1, c1);
                    f16x8 w2 = (sq16 < 8) ? ld_w_f16x8(pw1_f16, 16 + sq16, 32 + khalf, C) : zero_w;
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w2, xs2, c1);
                    if (half == 0) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int m1 = 16 + i;
                            float pos1 = ((float)ppb_0[m1] + phase * (float)ppb_1[m1]) * sc_ppb;
                            float g1   = 1.0f + ((float)pfg[m1] * phase + (float)pfg[L::POL_H + m1] * phase2) * sc_pfg;
                            float b_1  = ((float)pph[m1] * phase + (float)pph[L::POL_H + m1] * phase2) * sc_pph;
                            float h1   = hswish_f32(fmaf(fmaf(c1[i], sc_pw1, pos1), g1, b_1));
                            logit = fmaf(h1, calc_w2(m1), logit);
                        }
                    }
                }
                logit += swap16_f32(logit);
                if (half == 0) out_pol[sq] = logit + pb2_v;
            }
        }
    }

    // 6. Compact Wave32 Value Head (VAL_IN=175: [xm(48), xmx(48), xem(48), gl31(31)] -> VAL_H=20 -> linear pred_v!)
    {
        int h1_row = (16 + sq16 < L::VAL_H) ? (16 + sq16) : 0;
        const int16_t* vw1_0 = smem + L::OFF_VAL_W1 + sq16   * L::VAL_IN;
        const int16_t* vw1_1 = smem + L::OFF_VAL_W1 + h1_row * L::VAL_IN;
        float e0_m = ((EDGE_RING_MASK >> (0  + sq16)) & 1ULL) ? 1.0f : 0.0f;
        float e1_m = ((EDGE_RING_MASK >> (16 + sq16)) & 1ULL) ? 1.0f : 0.0f;
        float e2_m = ((EDGE_RING_MASK >> (32 + sq16)) & 1ULL) ? 1.0f : 0.0f;
        float e3_m = ((EDGE_RING_MASK >> (48 + sq16)) & 1ULL) ? 1.0f : 0.0f;

        float vh0 = 0.0f, vh1 = 0.0f;
        #pragma unroll 1
        for (int ck = 0; ck < CK; ++ck) {
            f16x8 xv0 = get_x_st_ck(0, ck), xv1 = get_x_st_ck(1, ck);
            f16x8 xv2 = get_x_st_ck(2, ck), xv3 = get_x_st_ck(3, ck);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int cc = ck * 16 + khalf + i;
                float x0 = (float)xv0[i], x1 = (float)xv1[i];
                float x2 = (float)xv2[i], x3 = (float)xv3[i];
                float sm = stripe16_sum(x0 + x1 + x2 + x3) * (1.0f / 64.0f);
                float sx = stripe16_max(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
                float se = stripe16_sum(e0_m * x0 + e1_m * x1 + e2_m * x2 + e3_m * x3) * (1.0f / 28.0f);
                // V7-L48P order: [xm, xmx, xem, gl31]!
                vh0 = fmaf(sm, (float)vw1_0[cc], fmaf(sx, (float)vw1_0[C + cc], fmaf(se, (float)vw1_0[2 * C + cc], vh0)));
                vh1 = fmaf(sm, (float)vw1_1[cc], fmaf(sx, (float)vw1_1[C + cc], fmaf(se, (float)vw1_1[2 * C + cc], vh1)));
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
                vh1 = fmaf(fv, (float)vw1_1[idx_f], vh1);
            }
        }
        vh0 += swap16_f32(vh0);
        vh1 += swap16_f32(vh1);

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
        out_val_disc  = vv;
        out_win_logit = ww;
    }
}

template <int WG_THREADS, bool COMPILE_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v7l48_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_boards,
    int n_boards,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V7L48Layout;
    __shared__ __align__(16) int16_t smem[L::TOTAL_I16];
    load_model_to_lds_v7l48<WG_THREADS>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_boards) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v7l48<COMPILE_POLICY>(smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

template <int WG_THREADS>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v7l48_mixed_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_boards,
    int n_pol,
    int n_total,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V7L48Layout;
    __shared__ __align__(16) int16_t smem[L::TOTAL_I16];
    load_model_to_lds_v7l48<WG_THREADS>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_total) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    const bool want_pol = (b_idx < n_pol) && (g_policies != nullptr);
    float* pol_ptr = want_pol ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v7l48<true>(smem, bi.P, bi.O, want_pol, val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

} // namespace othello_v9
