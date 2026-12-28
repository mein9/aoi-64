#pragma once

#include "model_spec_p7l32.hpp"
#include "eval_lds_v7g2.hip"

namespace othello_v9 {

// ============================================================================
// Aoi-64 V16 — P7L32 ("OXP7") Native RDNA4 (gfx1201) WMMA + Wave32 DPP LDS Kernel
// - 64,496 B (62.984 KB <= 63.800 KB), 100% CU-LDS resident, ScratchSize=0, 0 VGPR spills!
// - Single-Wave 30-Instance 7-Family Pattern Eval (lane < 30 -> 0 extra loop iterations!)
// - Exact 32-lane Global Context Bus: [glob24(24), p_sums(7), ph2(1)] -> g_ctx[6]
// - C = 32 (CK = 2), 3 unique PW=64 blocks looped 2x = 6 FULL C=32 PW=64 blocks (~112 us @ B=256!)
// - 100% Display-Safe Bounded Launch (< 500 us, ZERO spin loops!)
// ============================================================================

template <int WG_THREADS>
__device__ __forceinline__ void load_model_to_lds_p7l32(
    const int16_t* __restrict__ g_model,
    int16_t* __restrict__ smem
) {
    using L = Aoi64P7L32Layout;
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
        int boff    = L::blk_off(blk);
        int off_pw1 = boff + L::BO_PW1_W;
        int off_pw2 = boff + L::BO_PW2_W;
        for (int i = threadIdx.x; i < L::PW_H * C; i += WG_THREADS) {
            smem_f16[off_pw1 + i] = (_Float16)((float)g_model[off_pw1 + i] * W_PRESCALE);
            int in_m  = i / C;
            int out_c = i - in_m * C;
            smem_f16[off_pw2 + out_c * L::PW_H + in_m] = (_Float16)((float)g_model[off_pw2 + i] * W_PRESCALE);
        }
    }
    for (int i = threadIdx.x; i < L::POL_H * C; i += WG_THREADS) {
        smem_f16[L::OFF_POL_W1 + i] = (_Float16)((float)g_model[L::OFF_POL_W1 + i] * W_PRESCALE);
    }
    __syncthreads();
}

__device__ __forceinline__ float eval_pattern_p7(
    const int16_t* __restrict__ smem, uint64_t P, uint64_t O, int inst
) {
    using L = Aoi64P7L32Layout;
    int len = (inst >= 26) ? 7 : 8;
    uint32_t pk = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < len) {
            int sq = (int)P7_SQS[inst][k];
            uint32_t bp = (uint32_t)((P >> sq) & 1ULL);
            uint32_t bo = (uint32_t)((O >> sq) & 1ULL);
            pk |= ((bp + (bo << 1)) << (k * 2));
        }
    }
    CanonPat cp;
    int off, sci;
    if (inst < 8)       { cp = canon_nosym_swap_8_packed(pk); off = L::OFF_PAT_C24;  sci = L::SC_PAT_C24; }
    else if (inst < 12) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_EDGE; sci = L::SC_PAT_EDGE; }
    else if (inst < 16) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_ROW2; sci = L::SC_PAT_ROW2; }
    else if (inst < 20) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_ROW3; sci = L::SC_PAT_ROW3; }
    else if (inst < 24) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_ROW4; sci = L::SC_PAT_ROW4; }
    else if (inst < 26) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_D8;   sci = L::SC_PAT_D8; }
    else                { cp = canon_pal_swap_7_packed(pk);   off = L::OFF_PAT_D7;   sci = L::SC_PAT_D7; }
    if (cp.sign == 0) return 0.0f;
    return (float)smem[off + cp.idx] * get_q115_scale_v7(smem, sci) * (float)cp.sign;
}

template <bool COMPILE_POLICY>
__device__ __forceinline__ void eval_one_board_p7l32(
    const int16_t* __restrict__ smem,
    uint64_t P,
    uint64_t O,
    bool need_policy,
    float& out_val_disc,
    float& out_win_logit,
    float* __restrict__ out_pol
) {
    using L = Aoi64P7L32Layout;
    constexpr int C  = L::C;  // 32
    constexpr int CK = L::CK; // 2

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

    // 1. Single-Wave 30-Instance 7-Family Pattern Eval!
    float pv_lane = (lane < 30) ? eval_pattern_p7(smem, P, O, lane) : 0.0f;

    float h0 = readlane_f32(pv_lane, 0), v0 = readlane_f32(pv_lane, 4);
    float h1 = readlane_f32(pv_lane, 1), v1 = readlane_f32(pv_lane, 5);
    float h2 = readlane_f32(pv_lane, 2), v2 = readlane_f32(pv_lane, 6);
    float h3 = readlane_f32(pv_lane, 3), v3 = readlane_f32(pv_lane, 7);

    float q24s_0 = h0 + v0, q24s_1 = h1 + v1, q24s_2 = h2 + v2, q24s_3 = h3 + v3;
    float q24m_0 = fmaxf(h0, v0), q24m_1 = fmaxf(h1, v1), q24m_2 = fmaxf(h2, v2), q24m_3 = fmaxf(h3, v3);

    float ps0 = q24s_0 + q24s_1 + q24s_2 + q24s_3;
    float ps1 = readlane_f32(pv_lane, 8)  + readlane_f32(pv_lane, 9)  + readlane_f32(pv_lane, 10) + readlane_f32(pv_lane, 11);
    float ps2 = readlane_f32(pv_lane, 12) + readlane_f32(pv_lane, 13) + readlane_f32(pv_lane, 14) + readlane_f32(pv_lane, 15);
    float ps3 = readlane_f32(pv_lane, 16) + readlane_f32(pv_lane, 17) + readlane_f32(pv_lane, 18) + readlane_f32(pv_lane, 19);
    float ps4 = readlane_f32(pv_lane, 20) + readlane_f32(pv_lane, 21) + readlane_f32(pv_lane, 22) + readlane_f32(pv_lane, 23);
    float ps5 = readlane_f32(pv_lane, 24) + readlane_f32(pv_lane, 25);
    float ps6 = readlane_f32(pv_lane, 26) + readlane_f32(pv_lane, 27) + readlane_f32(pv_lane, 28) + readlane_f32(pv_lane, 29);
    float pat_tot = ps0 + ps1 + ps2 + ps3 + ps4 + ps5 + ps6;

    float c24s_max = fmaxf(fmaxf(q24s_0, q24s_1), fmaxf(q24s_2, q24s_3));
    float c24s_min = fminf(fminf(q24s_0, q24s_1), fminf(q24s_2, q24s_3));
    float c24m_max = fmaxf(fmaxf(q24m_0, q24m_1), fmaxf(q24m_2, q24m_3));
    float c24m_min = fminf(fminf(q24m_0, q24m_1), fminf(q24m_2, q24m_3));

    // Exact 32-lane Global Context Bus: [glob24(0..23), p_sums(24..30), ph2(31)]!
    float aux_lane = compute_glob_lane_v5(lane, P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o);
    if (lane == 24)      aux_lane = ps0;
    else if (lane == 25) aux_lane = ps1;
    else if (lane == 26) aux_lane = ps2;
    else if (lane == 27) aux_lane = ps3;
    else if (lane == 28) aux_lane = ps4;
    else if (lane == 29) aux_lane = ps5;
    else if (lane == 30) aux_lane = ps6;
    else if (lane == 31) aux_lane = phase2;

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

    // 2. Balanced 2x calc_flip + 16-Plane Input + WMMA Stem (16 -> 32)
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

    // 3. 6-Tick Weight-Tied C=32 PW=64 Trunk: [0, 1, 2, 0, 1, 2] (exact V7-G2 register layout -> 0 spills!)
    const float sc_trg = get_q115_scale_v7(smem, L::SC_TICK_RMS_G);
    const float sc_tg  = get_q115_scale_v7(smem, L::SC_TICK_G);
    const float sc_tb  = get_q115_scale_v7(smem, L::SC_TICK_B);

    #pragma unroll 1
    for (int tick = 0; tick < L::N_TICKS; ++tick) {
        int blk  = (tick < 3) ? tick : (tick - 3);
        int boff = L::blk_off(blk);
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
        const int16_t* pb1 = smem + boff + L::BO_PW1_B;
        const _Float16* pw2_f16 = smem_f16 + boff + L::BO_PW2_W;
        const int16_t* pb2 = smem + boff + L::BO_PW2_B;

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
            const int16_t* se1_1 = se1_0 + 40;
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int cc = ck * 16 + khalf + i;
                    float g = (float)trg[cc] * sc_trg;
                    float s4 = (float)x[0][ck][i] * inv0 + (float)x[1][ck][i] * inv1
                             + (float)x[2][ck][i] * inv2 + (float)x[3][ck][i] * inv3;
                    float gm = stripe16_sum(s4) * (g * (1.0f / 64.0f));
                    a0 = fmaf(gm, (float)se1_0[cc], a0);
                    a1 = fmaf(gm, (float)se1_1[cc], a1);
                }
            }
            a0 += swap16_f32(a0);
            a1 += swap16_f32(a1);
            a0 += (float)se1_0[32] * g_ctx0 + (float)se1_0[33] * g_ctx1 + (float)se1_0[34] * g_ctx2
                + (float)se1_0[35] * g_ctx3 + (float)se1_0[36] * g_ctx4 + (float)se1_0[37] * g_ctx5
                + (float)se1_0[38] * phase  + (float)se1_0[39] * phase2;
            a1 += (float)se1_1[32] * g_ctx0 + (float)se1_1[33] * g_ctx1 + (float)se1_1[34] * g_ctx2
                + (float)se1_1[35] * g_ctx3 + (float)se1_1[36] * g_ctx4 + (float)se1_1[37] * g_ctx5
                + (float)se1_1[38] * phase  + (float)se1_1[39] * phase2;
            s_se0 = readlane_f32(hswish_f32(a0 * sc_se1), 0);
            s_se1 = readlane_f32(hswish_f32(a1 * sc_se1), 0);
        }

        f16x8 u[4][CK];
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int cc = ck * 16 + khalf + i;
                float g = (float)trg[cc] * sc_trg;
                float n0 = (float)x[0][ck][i] * inv0 * g;
                float n1 = (float)x[1][ck][i] * inv1 * g;
                float n2 = (float)x[2][ck][i] * inv2 * g;
                float n3 = (float)x[3][ck][i] * inv3 * g;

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

                u[0][ck][i] = (_Float16)fmaf(d0 + fmaf(rs0, aw_rc, shared), gamma, beta);
                u[1][ck][i] = (_Float16)fmaf(d1 + fmaf(rs1, aw_rc, shared), gamma, beta);
                u[2][ck][i] = (_Float16)fmaf(d2 + fmaf(rs2, aw_rc, shared), gamma, beta);
                u[3][ck][i] = (_Float16)fmaf(d3 + fmaf(rs3, aw_rc, shared), gamma, beta);
            }
            asm volatile("" : "+v"(u[0][ck]), "+v"(u[1][ck]), "+v"(u[2][ck]), "+v"(u[3][ck]));
        }

        // PW1 + HardSwish + PW2 + Residual (2 stripes/iter, C=32, PW_H=64 -> 0 VGPR spills!)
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
            for (int ht = 0; ht < 4; ++ht) {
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

    float t = fminf(3.0f, fmaxf(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
    int bi = (int)floorf(t);
    float fr = t - (float)bi;
    int b0 = min(3, bi), b1 = min(3, bi + 1);
    float pb0 = (b0 == 0 ? (1.0f - fr) : 0.0f) + (b1 == 0 ? fr : 0.0f);
    float pb1 = (b0 == 1 ? (1.0f - fr) : 0.0f) + (b1 == 1 ? fr : 0.0f);
    float pb2 = (b0 == 2 ? (1.0f - fr) : 0.0f) + (b1 == 2 ? fr : 0.0f);
    float pb3 = (b0 == 3 ? (1.0f - fr) : 0.0f) + (b1 == 3 ? fr : 0.0f);

    // 5. Policy Head (POL_H = 16, 1 WMMA N-tile, exact (p1 + pos_p)*pg + pb_lin!)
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

            float sp0 = 0.0f, sp1 = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int cc = ck * 16 + khalf + i;
                    float sm = stripe16_sum((float)x[0][ck][i] + (float)x[1][ck][i] + (float)x[2][ck][i] + (float)x[3][ck][i]) * (1.0f / 64.0f);
                    sp0 = fmaf(sm, (float)pxm[cc], sp0);
                    sp1 = fmaf(sm, (float)pxm[C + cc], sp1);
                }
            }
            sp0 = readlane_f32(fast_tanh_f32((sp0 + swap16_f32(sp0)) * sc_pxm), 0);
            sp1 = readlane_f32(fast_tanh_f32((sp1 + swap16_f32(sp1)) * sc_pxm), 0);

            float w2_loc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int m0 = khalf + i;
                float base_w = (pb0 * (float)pw2[m0] + pb1 * (float)pw2[L::POL_H + m0]
                              + pb2 * (float)pw2[2 * L::POL_H + m0] + pb3 * (float)pw2[3 * L::POL_H + m0]) * sc_pw2;
                const int16_t* wc = pctx + m0 * 8;
                float dw = ((float)wc[0] * sp0 + (float)wc[1] * sp1
                          + (float)wc[2] * g_ctx0 + (float)wc[3] * g_ctx1
                          + (float)wc[4] * g_ctx2 + (float)wc[5] * g_ctx3
                          + (float)wc[6] * g_ctx4 + (float)wc[7] * g_ctx5) * sc_pctx;
                w2_loc[i] = base_w + dw;
            }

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
                int sq  = st * 16 + sq16;
                int orb = sq_d4_orbit(sq);
                const int16_t* ppb_0 = ppb + orb * L::POL_H;
                const int16_t* ppb_1 = ppb + (AX7_ORBITS + orb) * L::POL_H;
                float logit = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int m0 = khalf + i;
                    float pos0 = ((float)ppb_0[m0] + phase * (float)ppb_1[m0]) * sc_ppb;
                    float g0   = 1.0f + ((float)pfg[m0] * phase + (float)pfg[L::POL_H + m0] * phase2) * sc_pfg;
                    float b_0  = ((float)pph[m0] * phase + (float)pph[L::POL_H + m0] * phase2) * sc_pph;
                    float h0   = hswish_f32(fmaf(fmaf(c0[i], sc_pw1, pos0), g0, b_0));
                    logit = fmaf(h0, w2_loc[i], logit);
                }
                logit += swap16_f32(logit);
                if (half == 0) out_pol[sq] = logit + pb2_v;
            }
        }
    }

    // 6. Wave32 Value + Win Head (VAL_IN=131: [xm(32), xmx(32), xem(32), glob24(24), p_sums(7), c24_minmax(4)], VAL_H=24!)
    {
        int h1_row = (16 + sq16 < L::VAL_H) ? (16 + sq16) : 0;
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
                float sx = stripe16_max(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
                float se = stripe16_sum(e0_m * x0 + e1_m * x1 + e2_m * x2 + e3_m * x3) * (1.0f / 28.0f);
                // Order: [xm, xmx, xem]!
                vh0 = fmaf(sm, (float)vw1_0[cc], fmaf(sx, (float)vw1_0[C + cc], fmaf(se, (float)vw1_0[2 * C + cc], vh0)));
                vh1 = fmaf(sm, (float)vw1_1[cc], fmaf(sx, (float)vw1_1[C + cc], fmaf(se, (float)vw1_1[2 * C + cc], vh1)));
            }
        }
        // First 31 of gl35 are aux_lane[0..30] = [glob24(0..23), p_sums(24..30)]!
        #pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            float v_lo = readlane_f32(aux_lane, k);
            float v_hi = readlane_f32(aux_lane, 16 + k);
            float fv = (half == 0) ? v_lo : v_hi;
            int idx_f = 3 * C + half * 16 + k;
            if (idx_f < 3 * C + 31) {
                vh0 = fmaf(fv, (float)vw1_0[idx_f], vh0);
                vh1 = fmaf(fv, (float)vw1_1[idx_f], vh1);
            }
        }
        // Final 4 features of gl35: c24s_max, c24s_min, c24m_max, c24m_min (only accumulate on half == 0 so swap16 doesn't double-count!)
        if (half == 0) {
            vh0 = fmaf(c24s_max, (float)vw1_0[3 * C + 31], fmaf(c24s_min, (float)vw1_0[3 * C + 32],
                  fmaf(c24m_max, (float)vw1_0[3 * C + 33], fmaf(c24m_min, (float)vw1_0[3 * C + 34], vh0))));
            vh1 = fmaf(c24s_max, (float)vw1_1[3 * C + 31], fmaf(c24s_min, (float)vw1_1[3 * C + 32],
                  fmaf(c24m_max, (float)vw1_1[3 * C + 33], fmaf(c24m_min, (float)vw1_1[3 * C + 34], vh1))));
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
                float sk = ((float)vskip[b * 7 + 0] * ps0 + (float)vskip[b * 7 + 1] * ps1
                          + (float)vskip[b * 7 + 2] * ps2 + (float)vskip[b * 7 + 3] * ps3
                          + (float)vskip[b * 7 + 4] * ps4 + (float)vskip[b * 7 + 5] * ps5
                          + (float)vskip[b * 7 + 6] * ps6) * sc_vs;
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
void eval_lds_p7l32_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_boards,
    int n_boards,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64P7L32Layout;
    __shared__ __align__(16) int16_t smem[L::TOTAL_I16];
    load_model_to_lds_p7l32<WG_THREADS>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_boards) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_p7l32<COMPILE_POLICY>(smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

template <int WG_THREADS>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_p7l32_mixed_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_boards,
    int n_pol,
    int n_total,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64P7L32Layout;
    __shared__ __align__(16) int16_t smem[L::TOTAL_I16];
    load_model_to_lds_p7l32<WG_THREADS>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_total) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    const bool want_pol = (b_idx < n_pol) && (g_policies != nullptr);
    float* pol_ptr = want_pol ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_p7l32<true>(smem, bi.P, bi.O, want_pol, val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

} // namespace othello_v9
