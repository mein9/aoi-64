#pragma once

#include "model_spec_v24.hpp"
#include "eval_lds_v19.hip"

namespace othello_v9 {

// ============================================================================
// Aoi-64 V24-Carrier-P32 ("OX24") Native RDNA4 (gfx1201) Low-VGPR WMMA Kernel
// - 64,976 B (63.453 KB <= 63.800 KB), 100% CU-LDS resident, ScratchSize=0, 0 VGPR spills!
// - Target <= 198 VGPRs (Occupancy=4, low T_wait <= 25 us, <= 96 us @ B=256!)
//   * Register-hygiene 2-pass POL_H=32 head: streams pt=0 then pt=1 directly into out_pol[sq]
//     without live logit_st[4] or asm-pinned x[4][2] -> cuts ~35 VGPRs vs OX23's 229 VGPRs!
// - 48 B Frozen OLS5 Carrier Demodulation (f0_lo[12] + f0_hi[12], ~12 FMAs on lane 0):
//   * out_val_disc = 64.0f * tanhf(fmaf(f0, 1.0f / 64.0f, vv));
// - Restored Deep-PV Phase Buckets: Value {52,42,34,27,20,13} & Policy {50,38,27,16}!
// ============================================================================

template <int WG_THREADS>
__device__ __forceinline__ void load_model_to_lds_v24(
    const int16_t* __restrict__ g_model,
    int16_t* __restrict__ smem
) {
    using L = Aoi64V24Layout;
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

template <bool COMPILE_POLICY>
__device__ __forceinline__ void eval_one_board_v24(
    const int16_t* __restrict__ smem,
    uint64_t P,
    uint64_t O,
    bool need_policy,
    float& out_val_disc,
    float& out_win_logit,
    float* __restrict__ out_pol
) {
    using L = Aoi64V24Layout;
    constexpr int C  = L::C;  // 32
    constexpr int CK = L::CK; // 2

    const _Float16* smem_f16 = reinterpret_cast<const _Float16*>(smem);
    const int lane  = threadIdx.x & 31;
    const int sq16  = lane & 15;
    const int half  = lane >> 4;
    const int rb    = sq16 >> 3;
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

    // 1. Single-Wave 22-Instance 5-Family Pattern Eval (exact same OFF_PAT_*/SC_PAT_* as OX19/OX20/OX23!)
    float pv_lane = (lane < 22) ? eval_pattern_p5_v19(smem, P, O, lane) : 0.0f;

    float h0 = readlane_f32(pv_lane, 0), v0 = readlane_f32(pv_lane, 4);
    float h1 = readlane_f32(pv_lane, 1), v1 = readlane_f32(pv_lane, 5);
    float h2 = readlane_f32(pv_lane, 2), v2 = readlane_f32(pv_lane, 6);
    float h3 = readlane_f32(pv_lane, 3), v3 = readlane_f32(pv_lane, 7);

    float q24s_0 = h0 + v0, q24s_1 = h1 + v1, q24s_2 = h2 + v2, q24s_3 = h3 + v3;
    float q24m_0 = fmaxf(h0, v0), q24m_1 = fmaxf(h1, v1), q24m_2 = fmaxf(h2, v2), q24m_3 = fmaxf(h3, v3);

    float ps0 = q24s_0 + q24s_1 + q24s_2 + q24s_3;
    float ps1 = readlane_f32(pv_lane, 8)  + readlane_f32(pv_lane, 9)  + readlane_f32(pv_lane, 10) + readlane_f32(pv_lane, 11);
    float ps2 = readlane_f32(pv_lane, 12) + readlane_f32(pv_lane, 13) + readlane_f32(pv_lane, 14) + readlane_f32(pv_lane, 15);
    float ps3 = readlane_f32(pv_lane, 16) + readlane_f32(pv_lane, 17);
    float ps4 = readlane_f32(pv_lane, 18) + readlane_f32(pv_lane, 19) + readlane_f32(pv_lane, 20) + readlane_f32(pv_lane, 21);
    float pat_tot = ps0 + ps1 + ps2 + ps3 + ps4;

    float c24s_max = fmaxf(fmaxf(q24s_0, q24s_1), fmaxf(q24s_2, q24s_3));
    float c24s_min = fminf(fminf(q24s_0, q24s_1), fminf(q24s_2, q24s_3));
    float c24m_max = fmaxf(fmaxf(q24m_0, q24m_1), fmaxf(q24m_2, q24m_3));
    float c24m_min = fminf(fminf(q24m_0, q24m_1), fminf(q24m_2, q24m_3));

    // Compute Frozen OLS5 Carrier f0(s) early while bitboards are hot in registers -> ZERO extra VGPR lifetime!
    float f0_carrier = 0.0f;
    {
        constexpr uint64_t CORNER_MASK = 0x8100000000000081ULL;
        float t_f0 = fminf(1.0f, fmaxf(0.0f, ((float)empties - 14.0f) * (1.0f / 28.0f)));
        float sc_lo = get_q115_scale_v7(smem, L::SC_F0_LO) * (1.0f - t_f0);
        float sc_hi = get_q115_scale_v7(smem, L::SC_F0_HI) * t_f0;
        const int16_t* fl = smem + L::OFF_F0_LO;
        const int16_t* fh = smem + L::OFF_F0_HI;
        auto fw = [&](int k) -> float { return fmaf((float)fl[k], sc_lo, (float)fh[k] * sc_hi); };
        float f0 = ps0 * fw(0) + ps1 * fw(1) + ps2 * fw(2) + ps3 * fw(3) + ps4 * fw(4);
        f0 = fmaf((float)(popcnt64(P) - popcnt64(O)), fw(5), f0);
        f0 = fmaf((float)(popcnt64(legal_p) - popcnt64(legal_o)), fw(6), f0);
        f0 = fmaf((float)(popcnt64(stable_p) - popcnt64(stable_o)), fw(7), f0);
        f0 = fmaf((float)(popcnt64(front_p) - popcnt64(front_o)), fw(8), f0);
        f0 = fmaf((float)(popcnt64(P & CORNER_MASK) - popcnt64(O & CORNER_MASK)), fw(9), f0);
        f0 = fmaf((empties & 1) ? 1.0f : -1.0f, fw(10), f0);
        f0 += fw(11);
        f0_carrier = f0 * (1.0f / 64.0f);
    }

    float gl24_lane = compute_glob_lane_v5(lane, P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o);
    float aux_lane = gl24_lane;
    if (lane == 24)      aux_lane = ps0;
    else if (lane == 25) aux_lane = ps1;
    else if (lane == 26) aux_lane = ps2;
    else if (lane == 27) aux_lane = ps3;
    else if (lane == 28) aux_lane = ps4;
    else if (lane == 29) aux_lane = c24s_max;
    else if (lane == 30) aux_lane = c24s_min;
    else if (lane == 31) aux_lane = phase2;

    float sc_gw = get_q115_scale_v7(smem, L::SC_GLOB_W);
    const int16_t* gw = smem + L::OFF_GLOB_W;
    float g_ctx0 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[0 * 32 + lane]) * sc_gw), 0);
    float g_ctx1 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[1 * 32 + lane]) * sc_gw), 0);
    float g_ctx2 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[2 * 32 + lane]) * sc_gw), 0);
    float g_ctx3 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[3 * 32 + lane]) * sc_gw), 0);
    float g_ctx4 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[4 * 32 + lane]) * sc_gw), 0);
    float g_ctx5 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[5 * 32 + lane]) * sc_gw), 0);

    // 2. Stem (16 -> 32)
    f16x8 x[4][CK];
    {
        float sc_sw  = get_q115_scale_v7(smem, L::SC_STEM_W) * 256.0f;
        float sc_spg = get_q115_scale_v7(smem, L::SC_STEM_PAT_G);
        float sc_spb = get_q115_scale_v7(smem, L::SC_STEM_POS_B);
        float sc_sph = get_q115_scale_v7(smem, L::SC_STEM_PH_W);
        const int16_t* spg = smem + L::OFF_STEM_PAT_G;
        const int16_t* spb = smem + L::OFF_STEM_POS_B;
        const int16_t* sph = smem + L::OFF_STEM_PH_W;
        const _Float16* sw_f16 = smem_f16 + L::OFF_STEM_W;

        f16x8 sw0 = ld_w_f16x8(sw_f16, sq16,      khalf, AX7_C_IN);
        f16x8 sw1 = ld_w_f16x8(sw_f16, sq16 + 16, khalf, AX7_C_IN);

        float sb_base0[8], sb_base1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int c0 = khalf + i, c1 = 16 + khalf + i;
            sb_base0[i] = pat_tot * ((float)spg[c0] * sc_spg)
                        + (phase * (float)sph[c0] + phase2 * (float)sph[C + c0]) * sc_sph;
            sb_base1[i] = pat_tot * ((float)spg[c1] * sc_spg)
                        + (phase * (float)sph[c1] + phase2 * (float)sph[C + c1]) * sc_sph;
        }

        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            int sq = st * 16 + sq16;
            uint64_t bit = 1ULL << sq;
            f16x8 in_vec;
            if (half == 0) {
                in_vec[0] = (_Float16)((P & bit) ? 1.0f : 0.0f);
                in_vec[1] = (_Float16)((O & bit) ? 1.0f : 0.0f);
                in_vec[2] = (_Float16)((empty & bit) ? 1.0f : 0.0f);
                in_vec[3] = (_Float16)((legal_p & bit) ? 1.0f : 0.0f);
                in_vec[4] = (_Float16)((legal_o & bit) ? 1.0f : 0.0f);
                in_vec[5] = (_Float16)((front_p & bit) ? 1.0f : 0.0f);
                in_vec[6] = (_Float16)((front_o & bit) ? 1.0f : 0.0f);
                in_vec[7] = (_Float16)((stable_p & bit) ? 1.0f : ((stable_o & bit) ? -1.0f : 0.0f));
            } else {
                uint64_t fp = (legal_p & bit) ? calc_flip(P, O, sq) : 0ULL;
                uint64_t fo = (legal_o & bit) ? calc_flip(O, P, sq) : 0ULL;
                int q = ((sq >> 3) >= 4 ? 2 : 0) + ((sq & 7) >= 4 ? 1 : 0);
                float q14v = (q == 0) ? q24s_0 : ((q == 1) ? q24s_1 : ((q == 2) ? q24s_2 : q24s_3));
                float q15v = (q == 0) ? q24m_0 : ((q == 1) ? q24m_1 : ((q == 2) ? q24m_2 : q24m_3));
                in_vec[0] = (_Float16)((float)popcnt64(fp) * (1.0f / 16.0f));
                in_vec[1] = (_Float16)((float)popcnt64(fp & EDGE_RING_MASK) * 0.125f);
                in_vec[2] = (_Float16)((float)popcnt64(fo) * (1.0f / 16.0f));
                in_vec[3] = (_Float16)((float)popcnt64(fo & EDGE_RING_MASK) * 0.125f);
                in_vec[4] = (_Float16)((float)popcnt64(fp & front_o) * 0.125f);
                in_vec[5] = (_Float16)((float)popcnt64(fo & front_p) * 0.125f);
                in_vec[6] = (_Float16)q14v;
                in_vec[7] = (_Float16)q15v;
            }
            f32x8 acc0 = {0,0,0,0,0,0,0,0}, acc1 = {0,0,0,0,0,0,0,0};
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(sw0, in_vec, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(sw1, in_vec, acc1);

            int orb = sq_d4_orbit(sq);
            const int16_t* spb_sq = spb + orb * C;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int c0 = khalf + i, c1 = 16 + khalf + i;
                x[st][0][i] = (_Float16)hswish_f32(fmaf(acc0[i], sc_sw, sb_base0[i] + (float)spb_sq[c0] * sc_spb));
                x[st][1][i] = (_Float16)hswish_f32(fmaf(acc1[i], sc_sw, sb_base1[i] + (float)spb_sq[c1] * sc_spb));
            }
        }
    }

    // 3. 4 Untied Uniform PW=48 C=32 Diag-Axial Blocks + Mid-PE (after tick 1) + 2x SE (ticks 2 & 3)
    #pragma unroll 1
    for (int tick = 0; tick < L::N_TICKS; ++tick) {
        int boff  = L::blk_off(tick);
        int sbase = L::SC_BLK_BASE + tick * 9;
        bool has_se = (tick >= 2);

        float sc_trg = get_q115_scale_v7(smem, L::SC_TICK_RMS_G);
        float sc_tg  = get_q115_scale_v7(smem, L::SC_TICK_G);
        float sc_tb  = get_q115_scale_v7(smem, L::SC_TICK_B);
        float sc_dw  = get_q115_scale_v7(smem, sbase + 0);
        float sc_ax  = get_q115_scale_v7(smem, sbase + 1);
        float sc_db  = get_q115_scale_v7(smem, sbase + 2);
        float sc_ph  = get_q115_scale_v7(smem, sbase + 3);
        float sc_fg  = get_q115_scale_v7(smem, sbase + 4);
        float sc_p1  = get_q115_scale_v7(smem, sbase + 5) * 256.0f;
        float sc_b1  = get_q115_scale_v7(smem, sbase + 6);
        float sc_p2  = get_q115_scale_v7(smem, sbase + 7) * 256.0f;
        float sc_b2  = get_q115_scale_v7(smem, sbase + 8);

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

        // Rank-4 Bounded SE-FiLM on Deep Ticks 2 & 3
        float s_se0 = 0.0f, s_se1 = 0.0f, s_se2 = 0.0f, s_se3 = 0.0f, sc_se2 = 0.0f;
        const int16_t* se2 = smem;
        if (has_se) {
            int s = tick - 2;
            float sc_se1 = get_q115_scale_v7(smem, L::sc_se_w1(s));
            sc_se2       = get_q115_scale_v7(smem, L::sc_se_w2(s));
            se2 = smem + L::se_w2_off(s);
            const int16_t* se1_0 = smem + L::se_w1_off(s);
            const int16_t* se1_1 = se1_0 + 40;
            const int16_t* se1_2 = se1_0 + 80;
            const int16_t* se1_3 = se1_0 + 120;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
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
                    a2 = fmaf(gm, (float)se1_2[cc], a2);
                    a3 = fmaf(gm, (float)se1_3[cc], a3);
                }
            }
            a0 += swap16_f32(a0); a1 += swap16_f32(a1);
            a2 += swap16_f32(a2); a3 += swap16_f32(a3);
            a0 += (float)se1_0[32] * g_ctx0 + (float)se1_0[33] * g_ctx1 + (float)se1_0[34] * g_ctx2
                + (float)se1_0[35] * g_ctx3 + (float)se1_0[36] * g_ctx4 + (float)se1_0[37] * g_ctx5
                + (float)se1_0[38] * phase  + (float)se1_0[39] * phase2;
            a1 += (float)se1_1[32] * g_ctx0 + (float)se1_1[33] * g_ctx1 + (float)se1_1[34] * g_ctx2
                + (float)se1_1[35] * g_ctx3 + (float)se1_1[36] * g_ctx4 + (float)se1_1[37] * g_ctx5
                + (float)se1_1[38] * phase  + (float)se1_1[39] * phase2;
            a2 += (float)se1_2[32] * g_ctx0 + (float)se1_2[33] * g_ctx1 + (float)se1_2[34] * g_ctx2
                + (float)se1_2[35] * g_ctx3 + (float)se1_2[36] * g_ctx4 + (float)se1_2[37] * g_ctx5
                + (float)se1_2[38] * phase  + (float)se1_2[39] * phase2;
            a3 += (float)se1_3[32] * g_ctx0 + (float)se1_3[33] * g_ctx1 + (float)se1_3[34] * g_ctx2
                + (float)se1_3[35] * g_ctx3 + (float)se1_3[36] * g_ctx4 + (float)se1_3[37] * g_ctx5
                + (float)se1_3[38] * phase  + (float)se1_3[39] * phase2;
            s_se0 = readlane_f32(hswish_f32(a0 * sc_se1), 0);
            s_se1 = readlane_f32(hswish_f32(a1 * sc_se1), 0);
            s_se2 = readlane_f32(hswish_f32(a2 * sc_se1), 0);
            s_se3 = readlane_f32(hswish_f32(a3 * sc_se1), 0);
        }

        // Compact #pragma unroll 1 128-bit Shift-Register Spatial Mixing Loop (in-place x reuse, 0 scratch!)
        f16x8 u[4][CK];
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            uint32_t x0w0, x0w1, x0w2, x0w3, x1w0, x1w1, x1w2, x1w3;
            uint32_t x2w0, x2w1, x2w2, x2w3, x3w0, x3w1, x3w2, x3w3;
            {
                uint32_t tmp[4];
                __builtin_memcpy(tmp, &x[0][ck], 16); x0w0=tmp[0]; x0w1=tmp[1]; x0w2=tmp[2]; x0w3=tmp[3];
                __builtin_memcpy(tmp, &x[1][ck], 16); x1w0=tmp[0]; x1w1=tmp[1]; x1w2=tmp[2]; x1w3=tmp[3];
                __builtin_memcpy(tmp, &x[2][ck], 16); x2w0=tmp[0]; x2w1=tmp[1]; x2w2=tmp[2]; x2w3=tmp[3];
                __builtin_memcpy(tmp, &x[3][ck], 16); x3w0=tmp[0]; x3w1=tmp[1]; x3w2=tmp[2]; x3w3=tmp[3];
            }
            uint32_t u0w0=0, u0w1=0, u0w2=0, u0w3=0, u1w0=0, u1w1=0, u1w2=0, u1w3=0;
            uint32_t u2w0=0, u2w1=0, u2w2=0, u2w3=0, u3w0=0, u3w1=0, u3w2=0, u3w3=0;

            #pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                int cc = ck * 16 + khalf + i;
                float g = (float)trg[cc] * sc_trg;
                float n0 = pop_rot_f16(x0w0, x0w1, x0w2, x0w3) * inv0 * g;
                float n1 = pop_rot_f16(x1w0, x1w1, x1w2, x1w3) * inv1 * g;
                float n2 = pop_rot_f16(x2w0, x2w1, x2w2, x2w3) * inv2 * g;
                float n3 = pop_rot_f16(x3w0, x3w1, x3w2, x3w3) * inv3 * g;

                auto lr_sum = [&](float v) -> float {
                    return mask_f32(dpp_f32<0x111>(v), col > 0) + mask_f32(dpp_f32<0x101>(v), col < 7);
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

                float aw_dg = (float)ax[2 * C + cc] * sc_ax * 0.125f;
                add_diag_axial_dpp(n0, n1, n2, n3, sq16, rb, col, aw_dg, d0, d1, d2, d3);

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
                float se_dot = ((float)se2[cc * 4 + 0] * s_se0 + (float)se2[cc * 4 + 1] * s_se1
                              + (float)se2[cc * 4 + 2] * s_se2 + (float)se2[cc * 4 + 3] * s_se3) * sc_se2;
                float gamma  = 1.0f + (float)tg[cc] * sc_tg
                             + ((float)fgw[cc] * phase + (float)fgw[C + cc] * phase2) * sc_fg
                             + 0.5f * fast_tanh_f32(se_dot);
                float beta   = (float)tb[cc] * sc_tb
                             + ((float)phw[cc] * phase + (float)phw[C + cc] * phase2) * sc_ph;

                push_rot_f16(u0w0, u0w1, u0w2, u0w3, fmaf(d0 + fmaf(rs0, aw_rc, shared), gamma, beta));
                push_rot_f16(u1w0, u1w1, u1w2, u1w3, fmaf(d1 + fmaf(rs1, aw_rc, shared), gamma, beta));
                push_rot_f16(u2w0, u2w1, u2w2, u2w3, fmaf(d2 + fmaf(rs2, aw_rc, shared), gamma, beta));
                push_rot_f16(u3w0, u3w1, u3w2, u3w3, fmaf(d3 + fmaf(rs3, aw_rc, shared), gamma, beta));
            }
            {
                uint32_t rx0[4] = {x0w0, x0w1, x0w2, x0w3}; __builtin_memcpy(&x[0][ck], rx0, 16);
                uint32_t rx1[4] = {x1w0, x1w1, x1w2, x1w3}; __builtin_memcpy(&x[1][ck], rx1, 16);
                uint32_t rx2[4] = {x2w0, x2w1, x2w2, x2w3}; __builtin_memcpy(&x[2][ck], rx2, 16);
                uint32_t rx3[4] = {x3w0, x3w1, x3w2, x3w3}; __builtin_memcpy(&x[3][ck], rx3, 16);
                uint32_t t0[4] = {u0w0, u0w1, u0w2, u0w3}; __builtin_memcpy(&u[0][ck], t0, 16);
                uint32_t t1[4] = {u1w0, u1w1, u1w2, u1w3}; __builtin_memcpy(&u[1][ck], t1, 16);
                uint32_t t2[4] = {u2w0, u2w1, u2w2, u2w3}; __builtin_memcpy(&u[2][ck], t2, 16);
                uint32_t t3[4] = {u3w0, u3w1, u3w2, u3w3}; __builtin_memcpy(&u[3][ck], t3, 16);
            }
        }

        // PW1 + HardSwish + PW2 + Residual + Mid-Trunk PE (after tick 1, uniform PW_H = 48 -> 3 tiles!)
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
            for (int ht = 0; ht < 3; ++ht) {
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
            if (tick == 1) {
                float sc_mpb = get_q115_scale_v7(smem, L::SC_MID_POS_B);
                int orb0 = sq_d4_orbit(s0 * 16 + sq16);
                int orb1 = sq_d4_orbit(s1 * 16 + sq16);
                const int16_t* mp0_a = smem + L::OFF_MID_POS_B + orb0 * C;
                const int16_t* mp0_b = smem + L::OFF_MID_POS_B + (AX7_ORBITS + orb0) * C;
                const int16_t* mp1_a = smem + L::OFF_MID_POS_B + orb1 * C;
                const int16_t* mp1_b = smem + L::OFF_MID_POS_B + (AX7_ORBITS + orb1) * C;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int c0 = khalf + i, c1 = 16 + khalf + i;
                    ax00[i] += ((float)mp0_a[c0] + phase * (float)mp0_b[c0]) * sc_mpb;
                    ax01[i] += ((float)mp0_a[c1] + phase * (float)mp0_b[c1]) * sc_mpb;
                    ax10[i] += ((float)mp1_a[c0] + phase * (float)mp1_b[c0]) * sc_mpb;
                    ax11[i] += ((float)mp1_a[c1] + phase * (float)mp1_b[c1]) * sc_mpb;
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

    // 5. Low-VGPR 2-Pass Policy Head (POL_H = 32, Deep-PV buckets {50, 38, 27, 16}!)
    //    No logit_st[4] array & no asm-pinning of x[4][2]: streams pt=0 (store) then pt=1 (add) -> <= 195 VGPRs!
    if constexpr (COMPILE_POLICY) {
        if (need_policy && out_pol != nullptr) {
            float pb4[4];
            phase_buckets_4_v24((float)empties, pb4);
            float pb4_0 = pb4[0], pb4_1 = pb4[1], pb4_2 = pb4[2], pb4_3 = pb4[3];
            float w_early = pb4_0 + pb4_1, w_late = pb4_2 + pb4_3;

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
            float pb2_v = (pb4_0 * (float)smem[L::OFF_POL_B2 + 0] + pb4_1 * (float)smem[L::OFF_POL_B2 + 1]
                         + pb4_2 * (float)smem[L::OFF_POL_B2 + 2] + pb4_3 * (float)smem[L::OFF_POL_B2 + 3]) * sc_pb2;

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

            #pragma unroll 1
            for (int pt = 0; pt < 2; ++pt) {
                int m_base = pt * 16;
                float w2_loc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int m0 = m_base + khalf + i;
                    float base_w = (pb4_0 * (float)pw2[m0] + pb4_1 * (float)pw2[L::POL_H + m0]
                                  + pb4_2 * (float)pw2[2 * L::POL_H + m0] + pb4_3 * (float)pw2[3 * L::POL_H + m0]) * sc_pw2;
                    const int16_t* wc = pctx + m0 * 8;
                    float dw = ((float)wc[0] * sp0 + (float)wc[1] * sp1
                              + (float)wc[2] * g_ctx0 + (float)wc[3] * g_ctx1
                              + (float)wc[4] * g_ctx2 + (float)wc[5] * g_ctx3
                              + (float)wc[6] * g_ctx4 + (float)wc[7] * g_ctx5) * sc_pctx;
                    w2_loc[i] = base_w + dw;
                }

                f16x8 w_m0 = ld_w_f16x8(pw1_f16, m_base + sq16, khalf,      C);
                f16x8 w_m1 = ld_w_f16x8(pw1_f16, m_base + sq16, khalf + 16, C);

                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    f32x8 c0 = {0,0,0,0,0,0,0,0};
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m0, x[st][0], c0);
                    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_m1, x[st][1], c0);
                    int sq = st * 16 + sq16;
                    int orb = sq_d4_orbit(sq);
                    const int16_t* ppb_e = ppb + orb * L::POL_H;
                    const int16_t* ppb_l = ppb + (AX7_ORBITS + orb) * L::POL_H;
                    float lg = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int m0 = m_base + khalf + i;
                        float g0  = 1.0f + ((float)pfg[m0] * phase + (float)pfg[L::POL_H + m0] * phase2) * sc_pfg;
                        float b_0 = ((float)pph[m0] * phase + (float)pph[L::POL_H + m0] * phase2) * sc_pph
                                  + (w_early * (float)ppb_e[m0] + w_late * (float)ppb_l[m0]) * sc_ppb;
                        float h0  = hswish_f32(fmaf(c0[i] * sc_pw1, g0, b_0));
                        lg = fmaf(h0, w2_loc[i], lg);
                    }
                    lg += swap16_f32(lg);
                    if (half == 0) {
                        if (pt == 0) out_pol[sq] = lg + pb2_v;
                        else         out_pol[sq] += lg;
                    }
                }
            }
        }
    }

    // 6. 6-Phase-Bucket Deep-PV Value + Win Head + Frozen OLS5 Carrier Demodulation!
    {
        float pb[L::N_PB];
        phase_buckets_6_v24((float)empties, pb);

        float sc_vw1 = get_q115_scale_v7(smem, L::SC_VAL_W1);
        float sc_vb1 = get_q115_scale_v7(smem, L::SC_VAL_B1);
        float sc_vw2 = get_q115_scale_v7(smem, L::SC_VAL_W2);
        float sc_vb2 = get_q115_scale_v7(smem, L::SC_VAL_B2);
        float sc_ww2 = get_q115_scale_v7(smem, L::SC_WIN_W2);
        float sc_wb2 = get_q115_scale_v7(smem, L::SC_WIN_B2);
        float sc_vs  = get_q115_scale_v7(smem, L::SC_VAL_SKIP);
        const int16_t* vw1_row = smem + L::OFF_VAL_W1 + lane * L::VAL_IN;

        float acc = 0.0f;
        float e_w0 = (sq16 < 8 || col == 0 || col == 7) ? 1.0f : 0.0f;
        float e_wm = (col == 0 || col == 7) ? 1.0f : 0.0f;
        float e_w3 = (sq16 >= 8 || col == 0 || col == 7) ? 1.0f : 0.0f;

        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a0 = (float)x[0][ck][i], a1 = (float)x[1][ck][i];
                float a2 = (float)x[2][ck][i], a3 = (float)x[3][ck][i];
                float sm  = stripe16_sum(a0 + a1 + a2 + a3) * (1.0f / 64.0f);
                float esm = stripe16_sum(a0 * e_w0 + (a1 + a2) * e_wm + a3 * e_w3) * (1.0f / 28.0f);
                float mx  = stripe16_max(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));

                float sm_0  = readlane_f32(sm,  0),  sm_1  = readlane_f32(sm,  16);
                float esm_0 = readlane_f32(esm, 0),  esm_1 = readlane_f32(esm, 16);
                float mx_0  = readlane_f32(mx,  0),  mx_1  = readlane_f32(mx,  16);

                int c0 = ck * 16 + i;
                int c1 = ck * 16 + 8 + i;
                acc = fmaf(sm_0,  (float)vw1_row[c0],         acc);
                acc = fmaf(sm_1,  (float)vw1_row[c1],         acc);
                acc = fmaf(esm_0, (float)vw1_row[C + c0],     acc);
                acc = fmaf(esm_1, (float)vw1_row[C + c1],     acc);
                acc = fmaf(mx_0,  (float)vw1_row[2 * C + c0], acc);
                acc = fmaf(mx_1,  (float)vw1_row[2 * C + c1], acc);
            }
        }

        #pragma unroll
        for (int k = 0; k < 24; ++k) {
            float gk = readlane_f32(gl24_lane, k);
            acc = fmaf(gk, (float)vw1_row[3 * C + k], acc);
        }
        acc = fmaf(ps0,      (float)vw1_row[3 * C + 24], acc);
        acc = fmaf(ps1,      (float)vw1_row[3 * C + 25], acc);
        acc = fmaf(ps2,      (float)vw1_row[3 * C + 26], acc);
        acc = fmaf(ps3,      (float)vw1_row[3 * C + 27], acc);
        acc = fmaf(ps4,      (float)vw1_row[3 * C + 28], acc);
        acc = fmaf(c24s_max, (float)vw1_row[3 * C + 29], acc);
        acc = fmaf(c24s_min, (float)vw1_row[3 * C + 30], acc);
        acc = fmaf(c24m_max, (float)vw1_row[3 * C + 31], acc);
        acc = fmaf(c24m_min, (float)vw1_row[3 * C + 32], acc);

        float vh = hswish_f32(fmaf(acc, sc_vw1, (float)smem[L::OFF_VAL_B1 + lane] * sc_vb1));

        const int16_t* vw2   = smem + L::OFF_VAL_W2;
        const int16_t* vb2   = smem + L::OFF_VAL_B2;
        const int16_t* ww2   = smem + L::OFF_WIN_W2;
        const int16_t* wb2   = smem + L::OFF_WIN_B2;
        const int16_t* vskip = smem + L::OFF_VAL_SKIP;

        float vv = 0.0f, ww = 0.0f;
        #pragma unroll
        for (int b = 0; b < L::N_PB; ++b) {
            float d_val = wave32_sum_v19(vh * (float)vw2[b * L::VAL_H + lane]) * sc_vw2;
            float d_win = wave32_sum_v19(vh * (float)ww2[b * L::VAL_H + lane]) * sc_ww2;
            if (lane == 0) {
                float sk = ((float)vskip[b * 5 + 0] * ps0
                          + (float)vskip[b * 5 + 1] * ps1
                          + (float)vskip[b * 5 + 2] * ps2
                          + (float)vskip[b * 5 + 3] * ps3
                          + (float)vskip[b * 5 + 4] * ps4) * sc_vs;
                vv += pb[b] * (d_val + (float)vb2[b] * sc_vb2 + sk);
                ww += pb[b] * (d_win + (float)wb2[b] * sc_wb2);
            }
        }
        out_val_disc  = 64.0f * tanhf(f0_carrier + vv);
        out_win_logit = ww;
    }
}

template <int WG_THREADS, bool COMPILE_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v24_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_boards,
    int n_boards,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V24Layout;
    __shared__ __align__(16) int16_t smem[L::TOTAL_I16];
    load_model_to_lds_v24<WG_THREADS>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_boards) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v24<COMPILE_POLICY>(smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

template <int WG_THREADS>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v24_mixed_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_boards,
    int n_pol,
    int n_total,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V24Layout;
    __shared__ __align__(16) int16_t smem[L::TOTAL_I16];
    load_model_to_lds_v24<WG_THREADS>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_total) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    const bool want_pol = (b_idx < n_pol) && (g_policies != nullptr);
    float* pol_ptr = want_pol ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v24<true>(smem, bi.P, bi.O, want_pol, val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

} // namespace othello_v9
