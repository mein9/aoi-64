#pragma once

#include "model_spec_v17_la.hpp"
#include "eval_lds_v17.hip"

namespace othello_v9 {

// ============================================================================
// Aoi-64 V17-L32D-LA ("OX7L") Native RDNA4 (gfx1201) WMMA + Pure-DPP + Linear Attn LDS Kernel
// - 65,184 B (63.656 KB <= 63.800 KB), 100% CU-LDS resident, 0 VGPR spills, ScratchSize=0!
// - Bounded Associative Linear Attention (d_k=6, v=xn, x*rsqrt(||x||^2+1)) on Block 3 (Ticks 3 & 5)
//   packed into f16x2 pairs (only 24 VGPRs, 0 LDS, 0 saveexec, ~2.5 us extra!)
// - Exact 4-Axis Pure-DPP Diagonal Axial Mixing + Mid-Trunk D4-Orbit PE + Rank-2 SE (Ticks 3..5)
// - 2x Policy Head (POL_H=32) + Full-Wave32 Value+Win Head (VAL_H=32, 64.0*tanhf(vv)!)
// - 100% Display-Safe Bounded Launch (< 500 us, ZERO spin loops!)
// ============================================================================

__device__ __forceinline__ uint32_t pack_f16x2_v17(float lo_f, float hi_f) {
    _Float16 a = (_Float16)lo_f, b = (_Float16)hi_f;
    uint16_t ua, ub;
    __builtin_memcpy(&ua, &a, 2);
    __builtin_memcpy(&ub, &b, 2);
    return (uint32_t)ua | ((uint32_t)ub << 16);
}

__device__ __forceinline__ float unpack_f16_lo_v17(uint32_t pk) {
    uint16_t u = (uint16_t)(pk & 0xFFFFu);
    _Float16 h;
    __builtin_memcpy(&h, &u, 2);
    return (float)h;
}

__device__ __forceinline__ float unpack_f16_hi_v17(uint32_t pk) {
    uint16_t u = (uint16_t)(pk >> 16);
    _Float16 h;
    __builtin_memcpy(&h, &u, 2);
    return (float)h;
}

template <int WG_THREADS>
__device__ __forceinline__ void load_model_to_lds_v17_la(
    const int16_t* __restrict__ g_model,
    int16_t* __restrict__ smem
) {
    using L = Aoi64V17LALayout;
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
        int pw_h    = L::blk_pw_h(blk);
        int off_pw1 = boff + L::bo_pw1_w(blk);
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
__device__ __forceinline__ void eval_one_board_v17_la(
    const int16_t* __restrict__ smem,
    uint64_t P,
    uint64_t O,
    bool need_policy,
    float& out_val_disc,
    float& out_win_logit,
    float* __restrict__ out_pol
) {
    using L = Aoi64V17LALayout;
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

    // 1. 16-Instance Core Pattern Eval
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

    // 2. Stem (16 -> 32)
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

    // 3. 6-Tick Hybrid Looped Trunk: [0, 1, 2, 3, 2, 3] + Pure-DPP Diag + Bounded Assoc Linear Attn (blk 3)
    const float sc_trg = get_q115_scale_v7(smem, L::SC_TICK_RMS_G);
    const float sc_tg  = get_q115_scale_v7(smem, L::SC_TICK_G);
    const float sc_tb  = get_q115_scale_v7(smem, L::SC_TICK_B);

    #pragma unroll 1
    for (int tick = 0; tick < L::N_TICKS; ++tick) {
        int blk  = L::tick_blk(tick);
        int pw_h = L::blk_pw_h(blk);
        int n_ht = pw_h >> 4;
        int boff = L::blk_off(blk);
        bool has_la = L::blk_has_la(blk);
        bool has_se = (tick >= 3);

        int sbase   = L::sc_blk_base(blk);
        int pw_sb   = has_la ? (sbase + 7) : (sbase + 5);
        float sc_dw = get_q115_scale_v7(smem, sbase + 0);
        float sc_ax = get_q115_scale_v7(smem, sbase + 1);
        float sc_db = get_q115_scale_v7(smem, sbase + 2);
        float sc_ph = get_q115_scale_v7(smem, sbase + 3);
        float sc_fg = get_q115_scale_v7(smem, sbase + 4);
        float sc_p1 = get_q115_scale_v7(smem, pw_sb + 0) * 256.0f;
        float sc_b1 = get_q115_scale_v7(smem, pw_sb + 1);
        float sc_p2 = get_q115_scale_v7(smem, pw_sb + 2) * 256.0f;
        float sc_b2 = get_q115_scale_v7(smem, pw_sb + 3);

        const int16_t* trg = smem + L::OFF_TICK_RMS_G + tick * C;
        const int16_t* tg  = smem + L::OFF_TICK_G     + tick * C;
        const int16_t* tb  = smem + L::OFF_TICK_B     + tick * C;
        const int16_t* dw  = smem + boff + L::BO_DW_W;
        const int16_t* ax  = smem + boff + L::BO_AX_W;
        const int16_t* db  = smem + boff + L::BO_DW_B;
        const int16_t* phw = smem + boff + L::BO_PH_W;
        const int16_t* fgw = smem + boff + L::BO_FILM_G;
        const _Float16* pw1_f16 = smem_f16 + boff + L::bo_pw1_w(blk);
        const int16_t* pb1 = smem + boff + L::bo_pw1_b(blk);
        const _Float16* pw2_f16 = smem_f16 + boff + L::bo_pw2_w(blk);
        const int16_t* pb2 = smem + boff + L::bo_pw2_b(blk);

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

        // Bounded Associative Linear Attention (d_k=6, Block 3 -> Ticks 3 & 5):
        // Pack (q_hat[d], k_hat[d]) into 4x6 f16x2 uint32_t registers (ONLY 24 VGPRs, 0 LDS!)
        uint32_t qk0[L::LA_DK], qk1[L::LA_DK], qk2[L::LA_DK], qk3[L::LA_DK];
        float sc_la_g = 0.0f;
        const int16_t* la_g_ptr = smem;
        if (has_la) {
            float sc_la_w = get_q115_scale_v7(smem, sbase + 5);
            sc_la_g       = get_q115_scale_v7(smem, sbase + 6);
            la_g_ptr      = smem + boff + L::BO_LA_G;
            const int16_t* wqk = smem + boff + L::BO_LA_WQK;

            auto proj_stripe = [&](int st, float inv_s, uint32_t out_pk[L::LA_DK]) {
                float qv[L::LA_DK], kv[L::LA_DK];
                float qs2 = 1.0f, ks2 = 1.0f;
                #pragma unroll
                for (int d = 0; d < L::LA_DK; ++d) {
                    const int16_t* wq = wqk + d * C;
                    const int16_t* wk = wqk + (L::LA_DK + d) * C;
                    float aq = 0.0f, ak = 0.0f;
                    #pragma unroll
                    for (int ck = 0; ck < CK; ++ck) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int cc = ck * 16 + khalf + i;
                            float xn_v = (float)x[st][ck][i] * inv_s * ((float)trg[cc] * sc_trg);
                            aq = fmaf(xn_v, (float)wq[cc], aq);
                            ak = fmaf(xn_v, (float)wk[cc], ak);
                        }
                    }
                    aq = (aq + swap16_f32(aq)) * sc_la_w;
                    ak = (ak + swap16_f32(ak)) * sc_la_w;
                    qv[d] = aq; kv[d] = ak;
                    qs2 = fmaf(aq, aq, qs2);
                    ks2 = fmaf(ak, ak, ks2);
                }
                float iq = rsqrtf(qs2);
                float ik = rsqrtf(ks2);
                #pragma unroll
                for (int d = 0; d < L::LA_DK; ++d) {
                    out_pk[d] = pack_f16x2_v17(qv[d] * iq, kv[d] * ik);
                }
            };
            proj_stripe(0, inv0, qk0);
            asm volatile("" : "+v"(qk0[0]), "+v"(qk0[1]), "+v"(qk0[2]), "+v"(qk0[3]), "+v"(qk0[4]), "+v"(qk0[5]));
            proj_stripe(1, inv1, qk1);
            asm volatile("" : "+v"(qk1[0]), "+v"(qk1[1]), "+v"(qk1[2]), "+v"(qk1[3]), "+v"(qk1[4]), "+v"(qk1[5]));
            proj_stripe(2, inv2, qk2);
            asm volatile("" : "+v"(qk2[0]), "+v"(qk2[1]), "+v"(qk2[2]), "+v"(qk2[3]), "+v"(qk2[4]), "+v"(qk2[5]));
            proj_stripe(3, inv3, qk3);
            asm volatile("" : "+v"(qk3[0]), "+v"(qk3[1]), "+v"(qk3[2]), "+v"(qk3[3]), "+v"(qk3[4]), "+v"(qk3[5]));
        }

        // Rank-2 Bounded SE-FiLM on Ticks 3, 4, 5 (wave-uniform SGPRs s_se0..s_se1!)
        float s_se0 = 0.0f, s_se1 = 0.0f, sc_se2 = 0.0f;
        const int16_t* se2 = smem;
        if (has_se) {
            int s = tick - 3;
            float sc_se1 = get_q115_scale_v7(smem, L::sc_se_w1(s));
            sc_se2       = get_q115_scale_v7(smem, L::sc_se_w2(s));
            se2 = smem + L::se_w2_off(s);
            const int16_t* se1_0 = smem + L::se_w1_off(s);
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

        // Compact #pragma unroll 1 128-bit Shift-Register Spatial Mixing Loop (0 scratch, ~10 KB L0 I-cache!)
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

                // 4-Axis Diagonal Axial Mixing (diag1 + diag2)
                float aw_dg = (float)ax[2 * C + cc] * sc_ax * 0.125f;
                add_diag_axial_dpp(n0, n1, n2, n3, sq16, rb, col, aw_dg, d0, d1, d2, d3);

                // Associative Linear Attention Readout on Block 3 (Ticks 3 & 5, wave-uniform branch!)
                if (has_la) {
                    float la0 = 0.0f, la1 = 0.0f, la2 = 0.0f, la3 = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < L::LA_DK; ++d) {
                        float kh0 = unpack_f16_hi_v17(qk0[d]), kh1 = unpack_f16_hi_v17(qk1[d]);
                        float kh2 = unpack_f16_hi_v17(qk2[d]), kh3 = unpack_f16_hi_v17(qk3[d]);
                        float s_d = stripe16_sum(fmaf(n0, kh0, fmaf(n1, kh1, fmaf(n2, kh2, n3 * kh3)))) * (1.0f / 64.0f);
                        la0 = fmaf(s_d, unpack_f16_lo_v17(qk0[d]), la0);
                        la1 = fmaf(s_d, unpack_f16_lo_v17(qk1[d]), la1);
                        la2 = fmaf(s_d, unpack_f16_lo_v17(qk2[d]), la2);
                        la3 = fmaf(s_d, unpack_f16_lo_v17(qk3[d]), la3);
                        asm volatile("" : "+v"(la0), "+v"(la1), "+v"(la2), "+v"(la3));
                    }
                    float lg = (float)la_g_ptr[cc] * sc_la_g;
                    d0 = fmaf(la0, lg, d0);
                    d1 = fmaf(la1, lg, d1);
                    d2 = fmaf(la2, lg, d2);
                    d3 = fmaf(la3, lg, d3);
                }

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
                float se_dot = ((float)se2[cc * 2 + 0] * s_se0 + (float)se2[cc * 2 + 1] * s_se1) * sc_se2;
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
                // 8 full 16-bit rotations of (x0w..x3w) restore x[0..3][ck] identically -> lets LLVM reuse x's 16 VGPRs!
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

        // PW1 + HardSwish + PW2 + Residual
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
            if (tick == 2) {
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

    float t = fminf(3.0f, fmaxf(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
    int bi = (int)floorf(t);
    float fr = t - (float)bi;
    int b0 = min(3, bi), b1 = min(3, bi + 1);
    float pb0 = (b0 == 0 ? (1.0f - fr) : 0.0f) + (b1 == 0 ? fr : 0.0f);
    float pb1 = (b0 == 1 ? (1.0f - fr) : 0.0f) + (b1 == 1 ? fr : 0.0f);
    float pb2 = (b0 == 2 ? (1.0f - fr) : 0.0f) + (b1 == 2 ? fr : 0.0f);
    float pb3 = (b0 == 3 ? (1.0f - fr) : 0.0f) + (b1 == 3 ? fr : 0.0f);

    // 5. 2x Policy Head (POL_H = 32)
    if constexpr (COMPILE_POLICY) {
        if (need_policy && out_pol != nullptr) {
            asm volatile("" : "+v"(x[0][0]), "+v"(x[0][1]), "+v"(x[1][0]), "+v"(x[1][1]),
                              "+v"(x[2][0]), "+v"(x[2][1]), "+v"(x[3][0]), "+v"(x[3][1]));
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
            float w_early = pb0 + pb1, w_late = pb2 + pb3;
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

            float logit_st[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 1
            for (int pt = 0; pt < 2; ++pt) {
                int m_base = pt * 16;
                float w2_loc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int m0 = m_base + khalf + i;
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
                    w_m0[ck] = ld_w_f16x8(pw1_f16, m_base + sq16, ck * 16 + khalf, C);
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
                    float lg = logit_st[st];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int m0 = m_base + khalf + i;
                        float g0  = 1.0f + ((float)pfg[m0] * phase + (float)pfg[L::POL_H + m0] * phase2) * sc_pfg;
                        float b_0 = ((float)pph[m0] * phase + (float)pph[L::POL_H + m0] * phase2) * sc_pph
                                  + (w_early * (float)ppb_e[m0] + w_late * (float)ppb_l[m0]) * sc_ppb;
                        float h0  = hswish_f32(fmaf(c0[i] * sc_pw1, g0, b_0));
                        lg = fmaf(h0, w2_loc[i], lg);
                    }
                    logit_st[st] = lg;
                    asm volatile("" : "+v"(logit_st[st]),
                                      "+v"(x[0][0]), "+v"(x[0][1]), "+v"(x[1][0]), "+v"(x[1][1]),
                                      "+v"(x[2][0]), "+v"(x[2][1]), "+v"(x[3][0]), "+v"(x[3][1]));
                }
            }
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                float lg = logit_st[st] + swap16_f32(logit_st[st]);
                if (half == 0) out_pol[st * 16 + sq16] = lg + pb2_v;
            }
            asm volatile("" : "+v"(x[0][0]), "+v"(x[0][1]), "+v"(x[1][0]), "+v"(x[1][1]),
                              "+v"(x[2][0]), "+v"(x[2][1]), "+v"(x[3][0]), "+v"(x[3][1]) :: "memory");
        }
    }

    // 6. Full-Wave32 Value + Win Head (VAL_H = 32, 64*tanh!)
    {
        const int16_t* vw1_0 = smem + L::OFF_VAL_W1 + sq16        * L::VAL_IN;
        const int16_t* vw1_1 = smem + L::OFF_VAL_W1 + (16 + sq16) * L::VAL_IN;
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
                vh1 = fmaf(sm, (float)vw1_1[cc], fmaf(se, (float)vw1_1[C + cc], fmaf(sx, (float)vw1_1[2 * C + cc], vh1)));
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
        float h_lane = hswish_f32(fmaf((half == 0) ? vh0 : vh1, sc_vw1, (float)smem[L::OFF_VAL_B1 + lane] * sc_vb1));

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
                float wv   = (float)vw2[b * L::VAL_H + lane] * sc_vw2;
                float ww_l = (float)ww2[b * L::VAL_H + lane] * sc_ww2;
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

template <int WG_THREADS, bool COMPILE_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v17_la_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_boards,
    int n_boards,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V17LALayout;
    __shared__ __align__(16) int16_t smem[L::TOTAL_I16];
    load_model_to_lds_v17_la<WG_THREADS>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_boards) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v17_la<COMPILE_POLICY>(smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

template <int WG_THREADS>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v17_la_mixed_kernel(
    const int16_t* __restrict__ g_model,
    const BoardInputV5* __restrict__ g_boards,
    int n_pol,
    int n_total,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V17LALayout;
    __shared__ __align__(16) int16_t smem[L::TOTAL_I16];
    load_model_to_lds_v17_la<WG_THREADS>(g_model, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_total) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    const bool want_pol = (b_idx < n_pol) && (g_policies != nullptr);
    float* pol_ptr = want_pol ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v17_la<true>(smem, bi.P, bi.O, want_pol, val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

} // namespace othello_v9
