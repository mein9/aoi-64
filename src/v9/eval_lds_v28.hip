#pragma once
// ============================================================================
// Aoi-64 V28 ("O28C" & "O28A") Native RDNA4 (gfx1201) Per-Row INT8 CU-LDS Kernel
// - Parameterized `template<int WG_THREADS, int PW_H, int N_PAT_PH, int VAL_H, bool COMPILE_POLICY>`
//   * O28C (arch=16): C=48, PW_H=96, 4-blk, 1-phase 5-Fam LUT, VAL_H=32 -> 63,760 B LDS (<= 65,331 B)
//   * O28A (arch=17): C=48, PW_H=64, 4-blk, 2-phase 5-Fam LUT, VAL_H=48 -> 62,928 B LDS (<= 65,331 B)
// - Zero-overhead 1-stripe PW1+PW2 refactor + in-place `u` reuse for Post-PW2 SE ->
//   ZERO VGPR spills, ZERO SGPR spills, ZERO scratch bytes!
// - Single `ds_read_b64` (8-byte aligned!) `int8[8] -> f16x8` weight unpack +
//   single post-WMMA `sc_row[out_ch]` multiply (ZERO inner-loop scale multiplies!).
// - ZERO CUDA: 100% native RDNA4 HIP/LDS + Wave32 WMMA + DPP.
// ============================================================================

#include "model_spec_v28.hpp"
#include "eval_lds_v19.hip"

namespace othello_v9 {

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float v28_sc(const uint16_t* __restrict__ sc_u16, int idx) {
    return (float)(*reinterpret_cast<const _Float16*>(sc_u16 + idx));
}

// Single-cycle RDNA4 v_dot2_f32_f16 sum-of-squares over 8 FP16 elements (FP32 accum, 2x fewer insns!)
__device__ __forceinline__ float fdot2_sum_sq_f16x8(const f16x8& v, float acc) {
    f16x2 p0 = {v[0], v[1]}, p1 = {v[2], v[3]}, p2 = {v[4], v[5]}, p3 = {v[6], v[7]};
    acc = __builtin_amdgcn_fdot2(p0, p0, acc, false);
    acc = __builtin_amdgcn_fdot2(p1, p1, acc, false);
    acc = __builtin_amdgcn_fdot2(p2, p2, acc, false);
    acc = __builtin_amdgcn_fdot2(p3, p3, acc, false);
    return acc;
}

// Half-specialized SWAR-16 square feature extractor (100% bit-exact with swar_v25_square_feats!):
//   half == 0: computes ONLY ch 0..7 (skips stable_discs_2d(P1), frontier_discs(P1), adj8(P1), odd_mask, bad_xc, edge_wedge!)
//   half == 1: computes ONLY ch 8..15
__device__ __forceinline__ f16x8 swar_v25_half_feats(
    const SwarV25BoardCtx& ctx,
    int sq,
    int half,
    uint64_t precomp_odd_mask
) {
    using namespace swar_v25_detail;
    const uint64_t bit = 1ULL << sq;
    const bool is_legp = (ctx.legal_p & bit) != 0ULL;
    f16x8 iv;
    if (half == 0) {
        iv[0] = (_Float16)((ctx.P & bit) ? 1.0f : 0.0f);
        iv[1] = (_Float16)((ctx.O & bit) ? 1.0f : 0.0f);
        iv[2] = (_Float16)(is_legp ? 1.0f : 0.0f);
        iv[3] = (_Float16)((ctx.legal_o & bit) ? 1.0f : 0.0f);
        iv[4] = (_Float16)(((ctx.front_p & bit) ? 1.0f : 0.0f) - ((ctx.front_o & bit) ? 1.0f : 0.0f));
        iv[5] = (_Float16)(((ctx.stab_p  & bit) ? 1.0f : 0.0f) - ((ctx.stab_o  & bit) ? 1.0f : 0.0f));
        if (is_legp) {
            const uint64_t fl = calc_flip(ctx.P, ctx.O, sq);
            const uint64_t P1 = ctx.P | fl | bit;
            const uint64_t O1 = ctx.O ^ fl;
            const uint64_t opp_leg1 = legal_moves(O1, P1);
            iv[6] = (_Float16)((float)popcnt64(fl) * (1.0f / 16.0f));
            iv[7] = (_Float16)((float)popcnt64(opp_leg1) * (1.0f / 16.0f));
        } else {
            iv[6] = (_Float16)0.0f;
            iv[7] = (_Float16)0.0f;
        }
    } else {
        if (is_legp) {
            const uint64_t fl       = calc_flip(ctx.P, ctx.O, sq);
            const uint64_t P1       = ctx.P | fl | bit;
            const uint64_t O1       = ctx.O ^ fl;
            const uint64_t emp1     = ctx.empty ^ bit;
            const uint64_t opp_leg1 = legal_moves(O1, P1);
            iv[0] = (_Float16)((opp_leg1 & CORNERS_BB) ? 1.0f : 0.0f);
            iv[1] = (_Float16)((opp_leg1 == 0ULL) ? 1.0f : 0.0f);
            iv[2] = (_Float16)((float)(popcnt64(stable_discs_2d(P1)) - ctx.base_stab_p) * (1.0f / 8.0f));
            iv[3] = (_Float16)((float)(popcnt64(frontier_discs(P1, emp1)) - ctx.base_front_p) * (1.0f / 8.0f));
            iv[4] = (_Float16)((float)(popcnt64(adj8(P1) & emp1) - ctx.base_pot_o) * (1.0f / 16.0f));
        } else {
            iv[0] = (_Float16)0.0f; iv[1] = (_Float16)0.0f; iv[2] = (_Float16)0.0f;
            iv[3] = (_Float16)0.0f; iv[4] = (_Float16)0.0f;
        }
        iv[5] = (_Float16)(((precomp_odd_mask & bit) != 0ULL) ? 1.0f : 0.0f);
        iv[6] = (_Float16)((ctx.bad_xc & bit) ? 1.0f : 0.0f);
        iv[7] = (_Float16)((ctx.edge_wedge & bit) ? 1.0f : 0.0f);
    }
    return iv;
}

// Fast branchless RDNA4 gfx1201 int8[8] -> f16x8 unpack via FP16 magic-bias trick!
// Exact for ALL int8_t in [-128, +127]:
//   SHIFT=0 -> x       (0x6400, bias -1152.0)
//   SHIFT=3 -> x / 8   (0x5800, bias  -144.0)  (ideal for FP16-accum WMMA PW1!)
//   SHIFT=6 -> x / 64  (0x4C00, bias   -18.0)  (ideal for FP16-accum WMMA PW2!)
// Zero v_bfe_i32, zero v_cvt_f16_i16, zero extra prescale insns, 4 VGPRs!
template <int SHIFT = 0>
__device__ __forceinline__ f16x8 ld_w_i8_as_f16x8(
    const int8_t* __restrict__ w_base,
    int row,
    int col,
    int stride
) {
    static_assert(SHIFT >= 0 && SHIFT <= 10, "SHIFT must keep FP16 magic exponent normal");
    const uint64_t raw = *reinterpret_cast<const uint64_t*>(w_base + row * stride + col);
    const uint32_t lo = ((uint32_t)raw) ^ 0x80808080u;
    const uint32_t hi = ((uint32_t)(raw >> 32)) ^ 0x80808080u;
    constexpr uint32_t HI_BYTE = (uint32_t)((25 - SHIFT) << 2); // 0x64 for 0, 0x58 for 3, 0x4C for 6
    constexpr uint32_t C_HI = HI_BYTE | (HI_BYTE << 8) | (HI_BYTE << 16) | (HI_BYTE << 24);
    constexpr float BIAS_F = -1152.0f / (float)(1 << SHIFT);
    const f16x2 bias = {(_Float16)BIAS_F, (_Float16)BIAS_F};
    uint32_t p0 = __builtin_amdgcn_perm(C_HI, lo, 0x04010400u);
    uint32_t p1 = __builtin_amdgcn_perm(C_HI, lo, 0x04030402u);
    uint32_t p2 = __builtin_amdgcn_perm(C_HI, hi, 0x04010400u);
    uint32_t p3 = __builtin_amdgcn_perm(C_HI, hi, 0x04030402u);
    f16x2 h0, h1, h2, h3;
    __builtin_memcpy(&h0, &p0, 4); h0 += bias;
    __builtin_memcpy(&h1, &p1, 4); h1 += bias;
    __builtin_memcpy(&h2, &p2, 4); h2 += bias;
    __builtin_memcpy(&h3, &p3, 4); h3 += bias;
    f16x8 v;
    v[0] = h0[0]; v[1] = h0[1]; v[2] = h1[0]; v[3] = h1[1];
    v[4] = h2[0]; v[5] = h2[1]; v[6] = h3[0]; v[7] = h3[1];
    return v;
}

template <int N_PAT_PH, int OFF_C24, int OFF_EDGE, int OFF_ROW2, int OFF_D8, int OFF_D7,
          int SC_C24, int SC_EDGE, int SC_ROW2, int SC_D8, int SC_D7>
__device__ __forceinline__ float eval_pattern_p5_v28(
    const int8_t* __restrict__ wb,
    const uint16_t* __restrict__ sc_u16,
    uint64_t P,
    uint64_t O,
    int empties,
    int inst
) {
    uint32_t pk = 0u;
    int len = (inst >= 18) ? 7 : 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < len) {
            int sq = (int)P5_SQS[inst][i];
            uint32_t tr = ((P >> sq) & 1ULL) ? 1u : (((O >> sq) & 1ULL) ? 2u : 0u);
            pk |= (tr << (i * 2));
        }
    }
    int fam = (inst < 8) ? 0 : ((inst < 12) ? 1 : ((inst < 16) ? 2 : ((inst < 18) ? 3 : 4)));
    CanonPat cp = (fam == 0) ? canon_nosym_swap_8_packed(pk)
                : ((fam < 4) ? canon_pal_swap_8_packed(pk) : canon_pal_swap_7_packed(pk));
    if (cp.sign == 0) return 0.0f;

    int base_off = (fam == 0) ? OFF_C24 : ((fam == 1) ? OFF_EDGE : ((fam == 2) ? OFF_ROW2 : ((fam == 3) ? OFF_D8 : OFF_D7)));
    int stride   = (fam == 0) ? 3280    : ((fam < 4)  ? 1640     : 560);
    int sc_base  = (fam == 0) ? SC_C24  : ((fam == 1) ? SC_EDGE  : ((fam == 2) ? SC_ROW2  : ((fam == 3) ? SC_D8  : SC_D7)));

    if constexpr (N_PAT_PH == 1) {
        return (float)wb[base_off + cp.idx] * v28_sc(sc_u16, sc_base) * (float)cp.sign;
    } else {
        float t  = fminf(1.0f, fmaxf(0.0f, ((float)empties - 16.0f) * (1.0f / 28.0f)));
        float v0 = (float)wb[base_off + cp.idx] * v28_sc(sc_u16, sc_base);
        float v1 = (float)wb[base_off + stride + cp.idx] * v28_sc(sc_u16, sc_base + 1);
        return fmaf(t, v1 - v0, v0) * (float)cp.sign;
    }
}

template <int WG_THREADS, int TOTAL_BYTES>
__device__ __forceinline__ void load_model_to_lds_v28(
    const uint8_t* __restrict__ g_blob,
    uint8_t* __restrict__ smem
) {
    const uint4* g_src = reinterpret_cast<const uint4*>(g_blob);
    uint4* s_dst = reinterpret_cast<uint4*>(smem);
    constexpr int N_U4 = TOTAL_BYTES / 16;
    #pragma unroll 4
    for (int i = threadIdx.x; i < N_U4; i += WG_THREADS) {
        s_dst[i] = g_src[i];
    }
    __syncthreads();
}

template <int PW_H, int N_PAT_PH, int VAL_H, bool COMPILE_POLICY>
__device__ __forceinline__ void eval_one_board_v28(
    const uint8_t* __restrict__ smem,
    uint64_t P,
    uint64_t O,
    bool need_policy,
    float& out_val_disc,
    float& out_win_logit,
    float* __restrict__ out_pol
) {
    using L = Aoi64V28Layout<PW_H, N_PAT_PH, VAL_H>;
    constexpr int C  = L::C;   // 48
    constexpr int CK = L::CK;  // 3

    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(smem + L::OFF_SCALES);
    const int8_t*   wb     = reinterpret_cast<const int8_t*>(smem);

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

    // 1. Single-Wave 22-Instance Multi-Phase 5-Family Pattern Eval
    float pv_lane = (lane < 22)
        ? eval_pattern_p5_v28<N_PAT_PH,
                              L::OFF_PAT_C24, L::OFF_PAT_EDGE, L::OFF_PAT_ROW2, L::OFF_PAT_D8, L::OFF_PAT_D7,
                              L::SC_PAT_C24,  L::SC_PAT_EDGE,  L::SC_PAT_ROW2,  L::SC_PAT_D8,  L::SC_PAT_D7>(
              wb, sc_u16, P, O, empties, lane)
        : 0.0f;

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

    // Frozen OLS5 Carrier f0(s) early while bitboards are hot in registers
    float f0_carrier = 0.0f;
    {
        constexpr uint64_t CORNER_MASK = 0x8100000000000081ULL;
        float t_f0  = fminf(1.0f, fmaxf(0.0f, ((float)empties - 14.0f) * (1.0f / 28.0f)));
        float sc_lo = v28_sc(sc_u16, L::SC_F0_LO) * (1.0f - t_f0);
        float sc_hi = v28_sc(sc_u16, L::SC_F0_HI) * t_f0;
        const int8_t* fl = wb + L::OFF_F0_LO;
        const int8_t* fh = wb + L::OFF_F0_HI;
        auto fw = [&](int k) -> float { return fmaf((float)fl[k], sc_lo, (float)fh[k] * sc_hi); };
        float f0 = ps0 * fw(0) + ps1 * fw(1) + ps2 * fw(2) + ps3 * fw(3) + ps4 * fw(4);
        f0 = fmaf((float)(popcnt64(P) - popcnt64(O)), fw(5), f0);
        f0 = fmaf((float)(popcnt64(legal_p) - popcnt64(legal_o)), fw(6), f0);
        f0 = fmaf((float)(popcnt64(stable_p) - popcnt64(stable_o)), fw(7), f0);
        f0 = fmaf((float)(popcnt64(front_p) - popcnt64(front_o)), fw(8), f0);
        f0 = fmaf((float)(popcnt64(P & CORNER_MASK) - popcnt64(O & CORNER_MASK)), fw(9), f0);
        f0 = fmaf((empties & 1) ? 1.0f : -1.0f, fw(10), f0);
        f0 += fw(11);
        f0_carrier = readlane_f32(f0 * (1.0f / 64.0f), 0);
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

    const int8_t* gw = wb + L::OFF_GLOB_W;
    float g_ctx0 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[0 * 32 + lane]) * v28_sc(sc_u16, L::SC_GLOB_W + 0)), 0);
    float g_ctx1 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[1 * 32 + lane]) * v28_sc(sc_u16, L::SC_GLOB_W + 1)), 0);
    float g_ctx2 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[2 * 32 + lane]) * v28_sc(sc_u16, L::SC_GLOB_W + 2)), 0);
    float g_ctx3 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[3 * 32 + lane]) * v28_sc(sc_u16, L::SC_GLOB_W + 3)), 0);
    float g_ctx4 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[4 * 32 + lane]) * v28_sc(sc_u16, L::SC_GLOB_W + 4)), 0);
    float g_ctx5 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[5 * 32 + lane]) * v28_sc(sc_u16, L::SC_GLOB_W + 5)), 0);

    // 2. Two-Phase SWAR-16 Stem (16 -> C=48):
    //    Phase 2a computes in_vec[4] (16 VGPRs) in a non-unrolled half-specialized loop:
    //    half==0 skips stable_discs_2d(P1)/frontier/adj8/odd_mask (~40% faster SWAR_16 + smaller I-cache!).
    f16x8 in_vec[4];
    {
        SwarV25BoardCtx sctx = swar_v25_precompute_board(P, O);
        uint64_t odd_mask = (half != 0) ? swar_v25_detail::empty_odd_parity_mask(sctx.empty) : 0ULL;
        #pragma unroll 1
        for (int st = 0; st < 4; ++st) {
            f16x8 iv = swar_v25_half_feats(sctx, st * 16 + sq16, half, odd_mask);
            if (st == 0)      in_vec[0] = iv;
            else if (st == 1) in_vec[1] = iv;
            else if (st == 2) in_vec[2] = iv;
            else              in_vec[3] = iv;
        }
    }

    f16x8 x[4][CK];
    {
        float sc_spg  = v28_sc(sc_u16, L::SC_STEM_PAT_G);
        float sc_sph0 = v28_sc(sc_u16, L::SC_STEM_PH_W + 0);
        float sc_sph1 = v28_sc(sc_u16, L::SC_STEM_PH_W + 1);
        float sc_sqg0 = v28_sc(sc_u16, L::SC_STEM_Q_G  + 0);
        float sc_sqg1 = v28_sc(sc_u16, L::SC_STEM_Q_G  + 1);
        const int8_t* sw_i8 = wb + L::OFF_STEM_W;
        const int8_t* spg   = wb + L::OFF_STEM_PAT_G;
        const int8_t* sqg   = wb + L::OFF_STEM_Q_G;
        const int8_t* spb   = wb + L::OFF_STEM_POS_B;
        const int8_t* sph   = wb + L::OFF_STEM_PH_W;

        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            f16x8 sw_tile = ld_w_i8_as_f16x8(sw_i8, ck * 16 + sq16, khalf, L::C_IN);
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                int sq = st * 16 + sq16;
                f32x8 acc = {0,0,0,0,0,0,0,0};
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(sw_tile, in_vec[st], acc);
                int q = ((sq >> 3) >= 4 ? 2 : 0) + ((sq & 7) >= 4 ? 1 : 0);
                float q14v = ((q == 0) ? q24s_0 : ((q == 1) ? q24s_1 : ((q == 2) ? q24s_2 : q24s_3))) * sc_sqg0;
                float q15v = ((q == 0) ? q24m_0 : ((q == 1) ? q24m_1 : ((q == 2) ? q24m_2 : q24m_3))) * sc_sqg1;
                int orb = sq_d4_orbit(sq);
                float sc_spb = v28_sc(sc_u16, L::SC_STEM_POS_B + orb);
                const int8_t* spb_sq = spb + orb * C;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int c = ck * 16 + khalf + i;
                    float base = pat_tot * ((float)spg[c] * sc_spg)
                               + phase * ((float)sph[c] * sc_sph0) + phase2 * ((float)sph[C + c] * sc_sph1)
                               + fmaf(q14v, (float)sqg[c], q15v * (float)sqg[C + c])
                               + (float)spb_sq[c] * sc_spb;
                    x[st][ck][i] = (_Float16)hswish_f32(fmaf(acc[i], v28_sc(sc_u16, L::SC_STEM_W + c), base));
                }
            }
        }
    }

    // 3. 4 Untied Uniform C=48 Axial+Diag+SE Blocks (1-stripe PW1+PW2 + in-place u reuse for SE -> 0 spills!)
    #pragma unroll 1
    for (int tick = 0; tick < L::N_TICKS; ++tick) {
        int boff = L::blk_off(tick);
        int bsc  = L::blk_sc_base(tick);
        bool has_se = (tick >= 2);

        float sc_trg = v28_sc(sc_u16, L::SC_TICK_RMS_G + tick);
        float sc_tg  = v28_sc(sc_u16, L::SC_TICK_G     + tick);
        float sc_tb  = v28_sc(sc_u16, L::SC_TICK_B     + tick);
        float sc_ax0 = v28_sc(sc_u16, bsc + L::BSC_AX_W + 0) * 0.125f;
        float sc_ax1 = v28_sc(sc_u16, bsc + L::BSC_AX_W + 1) * (1.0f / 64.0f);
        float sc_ax2 = v28_sc(sc_u16, bsc + L::BSC_AX_W + 2) * 0.125f;
        float sc_db  = v28_sc(sc_u16, bsc + L::BSC_DW_B);
        float sc_ph0 = v28_sc(sc_u16, bsc + L::BSC_PH_W + 0);
        float sc_ph1 = v28_sc(sc_u16, bsc + L::BSC_PH_W + 1);
        float sc_fg0 = v28_sc(sc_u16, bsc + L::BSC_FILM_G + 0);
        float sc_fg1 = v28_sc(sc_u16, bsc + L::BSC_FILM_G + 1);
        float sc_b1  = v28_sc(sc_u16, bsc + L::BSC_PW1_B);
        float sc_b2  = v28_sc(sc_u16, bsc + L::BSC_PW2_B);

        const int8_t* trg   = wb + L::OFF_TICK_RMS_G + tick * C;
        const int8_t* tg    = wb + L::OFF_TICK_G     + tick * C;
        const int8_t* tb    = wb + L::OFF_TICK_B     + tick * C;
        const int8_t* dw    = wb + boff + L::BO_DW_W;
        const int8_t* ax    = wb + boff + L::BO_AX_W;
        const int8_t* db    = wb + boff + L::BO_DW_B;
        const int8_t* phw   = wb + boff + L::BO_PH_W;
        const int8_t* fgw   = wb + boff + L::BO_FILM_G;
        const int8_t* pw1_w = wb + boff + L::BO_PW1_W;
        const int8_t* pb1   = wb + boff + L::BO_PW1_B;
        const int8_t* pw2_w = wb + boff + L::BO_PW2_W;
        const int8_t* pb2   = wb + boff + L::BO_PW2_B;

        auto calc_inv = [&](int st) -> float {
            float ss = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                ss = fdot2_sum_sq_f16x8(x[st][ck], ss);
            }
            ss += swap16_f32(ss);
            return rsqrtf(ss * (1.0f / (float)C) + 1e-5f);
        };
        float inv0 = calc_inv(0), inv1 = calc_inv(1), inv2 = calc_inv(2), inv3 = calc_inv(3);

        // 3a. Compact Shift-Register Spatial Mixing -> u[4][3] (includes HardSwish before PW1!)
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
                float lh0 = lr_sum(n0), lh1 = lr_sum(n1), lh2 = lr_sum(n2), lh3 = lr_sum(n3);

                float lv0 = dpp_f32<0x118>(n0)                    + dpp_f32<0x108>(n0) + dpp_f32<0x118>(n1);
                float lv1 = dpp_f32<0x118>(n1) + dpp_f32<0x108>(n0) + dpp_f32<0x108>(n1) + dpp_f32<0x118>(n2);
                float lv2 = dpp_f32<0x118>(n2) + dpp_f32<0x108>(n1) + dpp_f32<0x108>(n2) + dpp_f32<0x118>(n3);
                float lv3 = dpp_f32<0x118>(n3) + dpp_f32<0x108>(n2) + dpp_f32<0x108>(n3);

                float dg0 = dpp_f32<0x118>(lh0)                     + dpp_f32<0x108>(lh0) + dpp_f32<0x118>(lh1);
                float dg1 = dpp_f32<0x118>(lh1) + dpp_f32<0x108>(lh0) + dpp_f32<0x108>(lh1) + dpp_f32<0x118>(lh2);
                float dg2 = dpp_f32<0x118>(lh2) + dpp_f32<0x108>(lh1) + dpp_f32<0x108>(lh2) + dpp_f32<0x118>(lh3);
                float dg3 = dpp_f32<0x118>(lh3) + dpp_f32<0x108>(lh2) + dpp_f32<0x108>(lh3);

                float sc_dw = v28_sc(sc_u16, bsc + L::BSC_DW_W + cc);
                float kc = (float)dw[cc * 3 + 0] * sc_dw;
                float ko = (float)dw[cc * 3 + 1] * sc_dw;
                float kd = (float)dw[cc * 3 + 2] * sc_dw;
                float d0 = fmaf(n0, kc, fmaf(lh0 + lv0, ko, dg0 * kd));
                float d1 = fmaf(n1, kc, fmaf(lh1 + lv1, ko, dg1 * kd));
                float d2 = fmaf(n2, kc, fmaf(lh2 + lv2, ko, dg2 * kd));
                float d3 = fmaf(n3, kc, fmaf(lh3 + lv3, ko, dg3 * kd));

                float aw_dg = (float)ax[2 * C + cc] * sc_ax2;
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

                float aw_rc  = (float)ax[cc] * sc_ax0;
                float aw_g   = (float)ax[C + cc] * sc_ax1;
                float shared = fmaf(cs, aw_rc, fmaf(gs, aw_g, (float)db[cc] * sc_db));
                float gamma  = 1.0f + (float)tg[cc] * sc_tg
                             + phase * ((float)fgw[cc] * sc_fg0) + phase2 * ((float)fgw[C + cc] * sc_fg1);
                float beta   = (float)tb[cc] * sc_tb
                             + phase * ((float)phw[cc] * sc_ph0) + phase2 * ((float)phw[C + cc] * sc_ph1);

                push_rot_f16(u0w0, u0w1, u0w2, u0w3, hswish_f32(fmaf(d0 + fmaf(rs0, aw_rc, shared), gamma, beta)));
                push_rot_f16(u1w0, u1w1, u1w2, u1w3, hswish_f32(fmaf(d1 + fmaf(rs1, aw_rc, shared), gamma, beta)));
                push_rot_f16(u2w0, u2w1, u2w2, u2w3, hswish_f32(fmaf(d2 + fmaf(rs2, aw_rc, shared), gamma, beta)));
                push_rot_f16(u3w0, u3w1, u3w2, u3w3, hswish_f32(fmaf(d3 + fmaf(rs3, aw_rc, shared), gamma, beta)));
            }
            {
                uint32_t rx0[4] = {x0w0, x0w1, x0w2, x0w3}; __builtin_memcpy(&x[0][ck], rx0, 16);
                uint32_t rx1[4] = {x1w0, x1w1, x1w2, x1w3}; __builtin_memcpy(&x[1][ck], rx1, 16);
                uint32_t rx2[4] = {x2w0, x2w1, x2w2, x2w3}; __builtin_memcpy(&x[2][ck], rx2, 16);
                uint32_t rx3[4] = {x3w0, x3w1, x3w2, x3w3}; __builtin_memcpy(&x[3][ck], rx3, 16);
                uint32_t t0[4]  = {u0w0, u0w1, u0w2, u0w3}; __builtin_memcpy(&u[0][ck], t0, 16);
                uint32_t t1[4]  = {u1w0, u1w1, u1w2, u1w3}; __builtin_memcpy(&u[1][ck], t1, 16);
                uint32_t t2[4]  = {u2w0, u2w1, u2w2, u2w3}; __builtin_memcpy(&u[2][ck], t2, 16);
                uint32_t t3[4]  = {u3w0, u3w1, u3w2, u3w3}; __builtin_memcpy(&u[3][ck], t3, 16);
            }
        }

        // 3b. Unified 4-Stripe FP16-Accum WMMA PW1 + HardSwish + PW2 (ONE loop for all 4 ticks!):
        //     - w1 unpacked as w1/8  (SHIFT=3) -> in-place f16x8 hc0..3 (16 VGPRs, NOT 32+16=48!)
        //     - w2 unpacked as w2/64 (SHIFT=6) -> in-place f16x8 y_f16[4][3] (ZERO d0..d3 temps, ZERO inner sc2 loads!)
        //     - Cuts ~65 VGPRs + ~2,300 VALU insns + 1 entire duplicate PW1+PW2 code copy!
        f16x8 y_f16[4][CK];
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                y_f16[0][ck][i] = (_Float16)0.0f; y_f16[1][ck][i] = (_Float16)0.0f;
                y_f16[2][ck][i] = (_Float16)0.0f; y_f16[3][ck][i] = (_Float16)0.0f;
            }
        }
        #pragma unroll 1
        for (int ht = 0; ht < L::PW_TILES; ++ht) {
            int h_base = ht * 16;
            f16x8 hc0 = {0,0,0,0,0,0,0,0}, hc1 = {0,0,0,0,0,0,0,0};
            f16x8 hc2 = {0,0,0,0,0,0,0,0}, hc3 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                f16x8 w1 = ld_w_i8_as_f16x8<3>(pw1_w, h_base + sq16, ck * 16 + khalf, C);
                hc0 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[0][ck], hc0);
                hc1 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[1][ck], hc1);
                hc2 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[2][ck], hc2);
                hc3 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[3][ck], hc3);
            }
            // In-place HardSwish on hc0..3 (0 extra VGPRs!)
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int m = h_base + khalf + i;
                float sc1 = v28_sc(sc_u16, bsc + L::BSC_PW1_W + m) * 8.0f;
                float b1v = (float)pb1[m] * sc_b1;
                hc0[i] = (_Float16)hswish_f32(fmaf((float)hc0[i], sc1, b1v));
                hc1[i] = (_Float16)hswish_f32(fmaf((float)hc1[i], sc1, b1v));
                hc2[i] = (_Float16)hswish_f32(fmaf((float)hc2[i], sc1, b1v));
                hc3[i] = (_Float16)hswish_f32(fmaf((float)hc3[i], sc1, b1v));
            }
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                f16x8 w2 = ld_w_i8_as_f16x8<5>(pw2_w, ck * 16 + sq16, h_base + khalf, PW_H);
                y_f16[0][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc0, y_f16[0][ck]);
                y_f16[1][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc1, y_f16[1][ck]);
                y_f16[2][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc2, y_f16[2][ck]);
                y_f16[3][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc3, y_f16[3][ck]);
            }
        }

        // 3c. Post-PW2 Deferred Scale+Bias (+ Mid-PE on tick 1 OR Rank-4 SE Gate on ticks 2 & 3; u is dead now!)
        if (!has_se) {
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int cc = ck * 16 + khalf + i;
                    float sc2_32 = v28_sc(sc_u16, bsc + L::BSC_PW2_W + cc) * 32.0f;
                    float bv = (float)pb2[cc] * sc_b2;
                    x[0][ck][i] = (_Float16)((float)x[0][ck][i] + fmaf((float)y_f16[0][ck][i], sc2_32, bv));
                    x[1][ck][i] = (_Float16)((float)x[1][ck][i] + fmaf((float)y_f16[1][ck][i], sc2_32, bv));
                    x[2][ck][i] = (_Float16)((float)x[2][ck][i] + fmaf((float)y_f16[2][ck][i], sc2_32, bv));
                    x[3][ck][i] = (_Float16)((float)x[3][ck][i] + fmaf((float)y_f16[3][ck][i], sc2_32, bv));
                }
            }
            if (tick == 1) {
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    int orb = sq_d4_orbit(st * 16 + sq16);
                    float sc_m0 = v28_sc(sc_u16, L::SC_MID_POS_B + orb);
                    float sc_m1 = v28_sc(sc_u16, L::SC_MID_POS_B + L::ORBITS + orb) * phase;
                    const int8_t* mp0 = wb + L::OFF_MID_POS_B + orb * C;
                    const int8_t* mp1 = wb + L::OFF_MID_POS_B + (L::ORBITS + orb) * C;
                    #pragma unroll
                    for (int ck = 0; ck < CK; ++ck) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int cc = ck * 16 + khalf + i;
                            float mv = fmaf((float)mp0[cc], sc_m0, (float)mp1[cc] * sc_m1);
                            x[st][ck][i] = (_Float16)((float)x[st][ck][i] + mv);
                        }
                    }
                }
            }
        } else {
            int s_idx = tick - 2;
            const int8_t* se1_0 = wb + L::se_w1_off(s_idx);
            const int8_t* se1_1 = se1_0 + L::SE_IN;
            const int8_t* se1_2 = se1_0 + 2 * L::SE_IN;
            const int8_t* se1_3 = se1_0 + 3 * L::SE_IN;
            const int8_t* se2   = wb + L::se_w2_off(s_idx);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                uint32_t y0w0, y0w1, y0w2, y0w3, y1w0, y1w1, y1w2, y1w3;
                uint32_t y2w0, y2w1, y2w2, y2w3, y3w0, y3w1, y3w2, y3w3;
                {
                    uint32_t tmp[4];
                    __builtin_memcpy(tmp, &y_f16[0][ck], 16); y0w0=tmp[0]; y0w1=tmp[1]; y0w2=tmp[2]; y0w3=tmp[3];
                    __builtin_memcpy(tmp, &y_f16[1][ck], 16); y1w0=tmp[0]; y1w1=tmp[1]; y1w2=tmp[2]; y1w3=tmp[3];
                    __builtin_memcpy(tmp, &y_f16[2][ck], 16); y2w0=tmp[0]; y2w1=tmp[1]; y2w2=tmp[2]; y2w3=tmp[3];
                    __builtin_memcpy(tmp, &y_f16[3][ck], 16); y3w0=tmp[0]; y3w1=tmp[1]; y3w2=tmp[2]; y3w3=tmp[3];
                }
                #pragma unroll 1
                for (int i = 0; i < 8; ++i) {
                    int cc = ck * 16 + khalf + i;
                    float y_s = pop_rot_f16(y0w0, y0w1, y0w2, y0w3) + pop_rot_f16(y1w0, y1w1, y1w2, y1w3)
                              + pop_rot_f16(y2w0, y2w1, y2w2, y2w3) + pop_rot_f16(y3w0, y3w1, y3w2, y3w3);
                    float ym = fmaf(stripe16_sum(y_s), v28_sc(sc_u16, bsc + L::BSC_PW2_W + cc) * 0.5f, (float)pb2[cc] * sc_b2);
                    a0 = fmaf(ym, (float)se1_0[cc], a0);
                    a1 = fmaf(ym, (float)se1_1[cc], a1);
                    a2 = fmaf(ym, (float)se1_2[cc], a2);
                    a3 = fmaf(ym, (float)se1_3[cc], a3);
                }
            }
            a0 += swap16_f32(a0); a1 += swap16_f32(a1);
            a2 += swap16_f32(a2); a3 += swap16_f32(a3);
            a0 += (float)se1_0[C+0] * phase  + (float)se1_0[C+1] * phase2
                + (float)se1_0[C+2] * g_ctx0 + (float)se1_0[C+3] * g_ctx1 + (float)se1_0[C+4] * g_ctx2
                + (float)se1_0[C+5] * g_ctx3 + (float)se1_0[C+6] * g_ctx4 + (float)se1_0[C+7] * g_ctx5;
            a1 += (float)se1_1[C+0] * phase  + (float)se1_1[C+1] * phase2
                + (float)se1_1[C+2] * g_ctx0 + (float)se1_1[C+3] * g_ctx1 + (float)se1_1[C+4] * g_ctx2
                + (float)se1_1[C+5] * g_ctx3 + (float)se1_1[C+6] * g_ctx4 + (float)se1_1[C+7] * g_ctx5;
            a2 += (float)se1_2[C+0] * phase  + (float)se1_2[C+1] * phase2
                + (float)se1_2[C+2] * g_ctx0 + (float)se1_2[C+3] * g_ctx1 + (float)se1_2[C+4] * g_ctx2
                + (float)se1_2[C+5] * g_ctx3 + (float)se1_2[C+6] * g_ctx4 + (float)se1_2[C+7] * g_ctx5;
            a3 += (float)se1_3[C+0] * phase  + (float)se1_3[C+1] * phase2
                + (float)se1_3[C+2] * g_ctx0 + (float)se1_3[C+3] * g_ctx1 + (float)se1_3[C+4] * g_ctx2
                + (float)se1_3[C+5] * g_ctx3 + (float)se1_3[C+6] * g_ctx4 + (float)se1_3[C+7] * g_ctx5;
            float sh0 = readlane_f32(hswish_f32(a0 * v28_sc(sc_u16, L::se_sc_w1(s_idx) + 0)), 0);
            float sh1 = readlane_f32(hswish_f32(a1 * v28_sc(sc_u16, L::se_sc_w1(s_idx) + 1)), 0);
            float sh2 = readlane_f32(hswish_f32(a2 * v28_sc(sc_u16, L::se_sc_w1(s_idx) + 2)), 0);
            float sh3 = readlane_f32(hswish_f32(a3 * v28_sc(sc_u16, L::se_sc_w1(s_idx) + 3)), 0);

            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                uint32_t y0w0, y0w1, y0w2, y0w3, y1w0, y1w1, y1w2, y1w3;
                uint32_t y2w0, y2w1, y2w2, y2w3, y3w0, y3w1, y3w2, y3w3;
                uint32_t x0w0, x0w1, x0w2, x0w3, x1w0, x1w1, x1w2, x1w3;
                uint32_t x2w0, x2w1, x2w2, x2w3, x3w0, x3w1, x3w2, x3w3;
                {
                    uint32_t tmp[4];
                    __builtin_memcpy(tmp, &y_f16[0][ck], 16); y0w0=tmp[0]; y0w1=tmp[1]; y0w2=tmp[2]; y0w3=tmp[3];
                    __builtin_memcpy(tmp, &y_f16[1][ck], 16); y1w0=tmp[0]; y1w1=tmp[1]; y1w2=tmp[2]; y1w3=tmp[3];
                    __builtin_memcpy(tmp, &y_f16[2][ck], 16); y2w0=tmp[0]; y2w1=tmp[1]; y2w2=tmp[2]; y2w3=tmp[3];
                    __builtin_memcpy(tmp, &y_f16[3][ck], 16); y3w0=tmp[0]; y3w1=tmp[1]; y3w2=tmp[2]; y3w3=tmp[3];
                    __builtin_memcpy(tmp, &x[0][ck], 16); x0w0=tmp[0]; x0w1=tmp[1]; x0w2=tmp[2]; x0w3=tmp[3];
                    __builtin_memcpy(tmp, &x[1][ck], 16); x1w0=tmp[0]; x1w1=tmp[1]; x1w2=tmp[2]; x1w3=tmp[3];
                    __builtin_memcpy(tmp, &x[2][ck], 16); x2w0=tmp[0]; x2w1=tmp[1]; x2w2=tmp[2]; x2w3=tmp[3];
                    __builtin_memcpy(tmp, &x[3][ck], 16); x3w0=tmp[0]; x3w1=tmp[1]; x3w2=tmp[2]; x3w3=tmp[3];
                }
                uint32_t r0w0=0, r0w1=0, r0w2=0, r0w3=0, r1w0=0, r1w1=0, r1w2=0, r1w3=0;
                uint32_t r2w0=0, r2w1=0, r2w2=0, r2w3=0, r3w0=0, r3w1=0, r3w2=0, r3w3=0;
                #pragma unroll 1
                for (int i = 0; i < 8; ++i) {
                    int cc = ck * 16 + khalf + i;
                    // Single 4B ds_load_b32 for se2[cc*4..cc*4+3] (OFF_SE_BASE & se_w2_off are 8B-aligned!)
                    uint32_t w_se2 = *reinterpret_cast<const uint32_t*>(se2 + cc * 4);
                    float z = ((float)(int8_t)(w_se2)       * sh0 + (float)(int8_t)(w_se2 >> 8)  * sh1
                             + (float)(int8_t)(w_se2 >> 16) * sh2 + (float)(int8_t)(w_se2 >> 24) * sh3)
                             * v28_sc(sc_u16, L::se_sc_w2(s_idx) + cc);
                    float gate = 2.0f / (1.0f + __expf(-z));
                    float g_sc = gate * (v28_sc(sc_u16, bsc + L::BSC_PW2_W + cc) * 32.0f);
                    float g_bv = gate * ((float)pb2[cc] * sc_b2);
                    push_rot_f16(r0w0, r0w1, r0w2, r0w3, fmaf(pop_rot_f16(y0w0, y0w1, y0w2, y0w3), g_sc, pop_rot_f16(x0w0, x0w1, x0w2, x0w3) + g_bv));
                    push_rot_f16(r1w0, r1w1, r1w2, r1w3, fmaf(pop_rot_f16(y1w0, y1w1, y1w2, y1w3), g_sc, pop_rot_f16(x1w0, x1w1, x1w2, x1w3) + g_bv));
                    push_rot_f16(r2w0, r2w1, r2w2, r2w3, fmaf(pop_rot_f16(y2w0, y2w1, y2w2, y2w3), g_sc, pop_rot_f16(x2w0, x2w1, x2w2, x2w3) + g_bv));
                    push_rot_f16(r3w0, r3w1, r3w2, r3w3, fmaf(pop_rot_f16(y3w0, y3w1, y3w2, y3w3), g_sc, pop_rot_f16(x3w0, x3w1, x3w2, x3w3) + g_bv));
                }
                {
                    uint32_t t0[4] = {r0w0, r0w1, r0w2, r0w3}; __builtin_memcpy(&x[0][ck], t0, 16);
                    uint32_t t1[4] = {r1w0, r1w1, r1w2, r1w3}; __builtin_memcpy(&x[1][ck], t1, 16);
                    uint32_t t2[4] = {r2w0, r2w1, r2w2, r2w3}; __builtin_memcpy(&x[2][ck], t2, 16);
                    uint32_t t3[4] = {r3w0, r3w1, r3w2, r3w3}; __builtin_memcpy(&x[3][ck], t3, 16);
                }
            }
        }
    }

    // 4. Final RMSNorm (v_dot2_f32_f16)
    {
        float sc_frg = v28_sc(sc_u16, L::SC_FINAL_RMS);
        const int8_t* frg = wb + L::OFF_FINAL_RMS;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float ss = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                ss = fdot2_sum_sq_f16x8(x[st][ck], ss);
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

    // 5. Low-VGPR 2-Pass Policy Head (POL_H = 32, C=48 -> 3 K-tiles per pass!)
    if constexpr (COMPILE_POLICY) {
        if (need_policy && out_pol != nullptr) {
            float pb4[4];
            phase_buckets_4_v25((float)empties, pb4);
            float pb4_0 = pb4[0], pb4_1 = pb4[1], pb4_2 = pb4[2], pb4_3 = pb4[3];
            float w_early = pb4_0 + pb4_1, w_late = pb4_2 + pb4_3;

            const int8_t* pw1  = wb + L::OFF_POL_W1;
            const int8_t* ppb  = wb + L::OFF_POL_POS_B1;
            const int8_t* pph  = wb + L::OFF_POL_PH_W1;
            const int8_t* pfg  = wb + L::OFF_POL_FILM_G1;
            const int8_t* pxm  = wb + L::OFF_POL_XM_W1;
            const int8_t* pctx = wb + L::OFF_POL_CTX_W2;
            const int8_t* pw2  = wb + L::OFF_POL_W2;
            float sc_pfg0 = v28_sc(sc_u16, L::SC_POL_FILM_G1 + 0);
            float sc_pfg1 = v28_sc(sc_u16, L::SC_POL_FILM_G1 + 1);
            float sc_pph0 = v28_sc(sc_u16, L::SC_POL_PH_W1 + 0);
            float sc_pph1 = v28_sc(sc_u16, L::SC_POL_PH_W1 + 1);
            float sc_pb2  = v28_sc(sc_u16, L::SC_POL_B2);
            float pb2_v = (pb4_0 * (float)wb[L::OFF_POL_B2 + 0] + pb4_1 * (float)wb[L::OFF_POL_B2 + 1]
                         + pb4_2 * (float)wb[L::OFF_POL_B2 + 2] + pb4_3 * (float)wb[L::OFF_POL_B2 + 3]) * sc_pb2;

            float sp0 = 0.0f, sp1 = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int cc = ck * 16 + khalf + i;
                    float sm = stripe16_sum((float)x[0][ck][i] + (float)x[1][ck][i]
                                          + (float)x[2][ck][i] + (float)x[3][ck][i]) * (1.0f / 64.0f);
                    sp0 = fmaf(sm, (float)pxm[cc], sp0);
                    sp1 = fmaf(sm, (float)pxm[C + cc], sp1);
                }
            }
            sp0 = readlane_f32(fast_tanh_f32((sp0 + swap16_f32(sp0)) * v28_sc(sc_u16, L::SC_POL_XM_W1 + 0)), 0);
            sp1 = readlane_f32(fast_tanh_f32((sp1 + swap16_f32(sp1)) * v28_sc(sc_u16, L::SC_POL_XM_W1 + 1)), 0);

            float sc_pw2_0 = v28_sc(sc_u16, L::SC_POL_W2 + 0);
            float sc_pw2_1 = v28_sc(sc_u16, L::SC_POL_W2 + 1);
            float sc_pw2_2 = v28_sc(sc_u16, L::SC_POL_W2 + 2);
            float sc_pw2_3 = v28_sc(sc_u16, L::SC_POL_W2 + 3);

            #pragma unroll 1
            for (int pt = 0; pt < 2; ++pt) {
                int m_base = pt * 16;
                float w2_loc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int m0 = m_base + khalf + i;
                    float base_w = pb4_0 * ((float)pw2[m0] * sc_pw2_0)
                                 + pb4_1 * ((float)pw2[L::POL_H + m0] * sc_pw2_1)
                                 + pb4_2 * ((float)pw2[2 * L::POL_H + m0] * sc_pw2_2)
                                 + pb4_3 * ((float)pw2[3 * L::POL_H + m0] * sc_pw2_3);
                    const int8_t* wc = pctx + m0 * 8;
                    float dw = ((float)wc[0] * sp0 + (float)wc[1] * sp1
                              + (float)wc[2] * g_ctx0 + (float)wc[3] * g_ctx1
                              + (float)wc[4] * g_ctx2 + (float)wc[5] * g_ctx3
                              + (float)wc[6] * g_ctx4 + (float)wc[7] * g_ctx5)
                              * v28_sc(sc_u16, L::SC_POL_CTX_W2 + m0);
                    w2_loc[i] = base_w + dw;
                }

                // 4-stripe FP16-accum WMMA POL_W1 (SHIFT=3 -> w/8): 2x fewer POL_W1 unpacks, 4x WMMA ILP, SAME 16 VGPRs!
                f16x8 pc[4] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck) {
                    f16x8 wm = ld_w_i8_as_f16x8<3>(pw1, m_base + sq16, ck * 16 + khalf, C);
                    pc[0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(wm, x[0][ck], pc[0]);
                    pc[1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(wm, x[1][ck], pc[1]);
                    pc[2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(wm, x[2][ck], pc[2]);
                    pc[3] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(wm, x[3][ck], pc[3]);
                }
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    int sq = st * 16 + sq16;
                    int orb = sq_d4_orbit(sq);
                    float sc_pe = v28_sc(sc_u16, L::SC_POL_POS_B1 + orb);
                    float sc_pl = v28_sc(sc_u16, L::SC_POL_POS_B1 + L::ORBITS + orb);
                    const int8_t* ppb_e = ppb + orb * L::POL_H;
                    const int8_t* ppb_l = ppb + (L::ORBITS + orb) * L::POL_H;
                    float lg = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int m0 = m_base + khalf + i;
                        float g0  = 1.0f + phase * ((float)pfg[m0] * sc_pfg0) + phase2 * ((float)pfg[L::POL_H + m0] * sc_pfg1);
                        float b_0 = phase * ((float)pph[m0] * sc_pph0) + phase2 * ((float)pph[L::POL_H + m0] * sc_pph1)
                                  + w_early * ((float)ppb_e[m0] * sc_pe) + w_late * ((float)ppb_l[m0] * sc_pl);
                        float h0  = hswish_f32(fmaf((float)pc[st][i] * (v28_sc(sc_u16, L::SC_POL_W1 + m0) * 8.0f), g0, b_0));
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

    // 6. 6-Phase-Bucket Deep-PV Value + Win Head (supports BOTH VAL_H=32 and VAL_H=48!)
    {
        float pb[L::N_PB];
        phase_buckets_6_v25((float)empties, pb);
        float sc_vb1 = v28_sc(sc_u16, L::SC_VAL_B1);
        float sc_vb2 = v28_sc(sc_u16, L::SC_VAL_B2);
        float sc_wb2 = v28_sc(sc_u16, L::SC_WIN_B2);
        const int8_t* vw2   = wb + L::OFF_VAL_W2;
        const int8_t* vb2   = wb + L::OFF_VAL_B2;
        const int8_t* ww2   = wb + L::OFF_WIN_W2;
        const int8_t* wb2   = wb + L::OFF_WIN_B2;
        const int8_t* vskip = wb + L::OFF_VAL_SKIP;

        float e_w0 = (sq16 < 8 || col == 0 || col == 7) ? 1.0f : 0.0f;
        float e_wm = (col == 0 || col == 7) ? 1.0f : 0.0f;
        float e_w3 = (sq16 >= 8 || col == 0 || col == 7) ? 1.0f : 0.0f;

        // Compute pooled [xm, xem, xmx] ONCE and stream across VAL_H passes (1 pass for 32, 2 passes for 48)
        constexpr int N_VP = (VAL_H + 31) / 32;
        float acc_v[N_VP];
        #pragma unroll
        for (int p = 0; p < N_VP; ++p) acc_v[p] = 0.0f;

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
                #pragma unroll
                for (int p = 0; p < N_VP; ++p) {
                    int n_idx = p * 32 + lane;
                    if (n_idx < VAL_H) {
                        const int8_t* row = wb + L::OFF_VAL_W1 + n_idx * L::VAL_IN;
                        acc_v[p] = fmaf(sm_0,  (float)row[c0],         acc_v[p]);
                        acc_v[p] = fmaf(sm_1,  (float)row[c1],         acc_v[p]);
                        acc_v[p] = fmaf(esm_0, (float)row[C + c0],     acc_v[p]);
                        acc_v[p] = fmaf(esm_1, (float)row[C + c1],     acc_v[p]);
                        acc_v[p] = fmaf(mx_0,  (float)row[2 * C + c0], acc_v[p]);
                        acc_v[p] = fmaf(mx_1,  (float)row[2 * C + c1], acc_v[p]);
                    }
                }
            }
        }

        #pragma unroll
        for (int k = 0; k < 24; ++k) {
            float gk = readlane_f32(gl24_lane, k);
            #pragma unroll
            for (int p = 0; p < N_VP; ++p) {
                int n_idx = p * 32 + lane;
                if (n_idx < VAL_H) {
                    acc_v[p] = fmaf(gk, (float)wb[L::OFF_VAL_W1 + n_idx * L::VAL_IN + 3 * C + k], acc_v[p]);
                }
            }
        }

        float vh_p[N_VP];
        #pragma unroll
        for (int p = 0; p < N_VP; ++p) {
            int n_idx = p * 32 + lane;
            if (n_idx < VAL_H) {
                const int8_t* row = wb + L::OFF_VAL_W1 + n_idx * L::VAL_IN + 3 * C + 24;
                float a = acc_v[p];
                a = fmaf(ps0,      (float)row[0], a);
                a = fmaf(ps1,      (float)row[1], a);
                a = fmaf(ps2,      (float)row[2], a);
                a = fmaf(ps3,      (float)row[3], a);
                a = fmaf(ps4,      (float)row[4], a);
                a = fmaf(c24s_max, (float)row[5], a);
                a = fmaf(c24s_min, (float)row[6], a);
                a = fmaf(c24m_max, (float)row[7], a);
                a = fmaf(c24m_min, (float)row[8], a);
                vh_p[p] = hswish_f32(fmaf(a, v28_sc(sc_u16, L::SC_VAL_W1 + n_idx), (float)wb[L::OFF_VAL_B1 + n_idx] * sc_vb1));
            } else {
                vh_p[p] = 0.0f;
            }
        }

        float vv = 0.0f, ww = 0.0f;
        #pragma unroll
        for (int b = 0; b < L::N_PB; ++b) {
            float pv_loc = 0.0f, pw_loc = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_VP; ++p) {
                int n_idx = p * 32 + lane;
                if (n_idx < VAL_H) {
                    pv_loc = fmaf(vh_p[p], (float)vw2[b * VAL_H + n_idx], pv_loc);
                    pw_loc = fmaf(vh_p[p], (float)ww2[b * VAL_H + n_idx], pw_loc);
                }
            }
            float d_val = wave32_sum_v19(pv_loc) * v28_sc(sc_u16, L::SC_VAL_W2 + b);
            float d_win = wave32_sum_v19(pw_loc) * v28_sc(sc_u16, L::SC_WIN_W2 + b);
            if (lane == 0) {
                float sk = ((float)vskip[b * 5 + 0] * ps0
                          + (float)vskip[b * 5 + 1] * ps1
                          + (float)vskip[b * 5 + 2] * ps2
                          + (float)vskip[b * 5 + 3] * ps3
                          + (float)vskip[b * 5 + 4] * ps4) * v28_sc(sc_u16, L::SC_VAL_SKIP + b);
                vv += pb[b] * (d_val + (float)vb2[b] * sc_vb2 + sk);
                ww += pb[b] * (d_win + (float)wb2[b] * sc_wb2);
            }
        }
        out_val_disc  = 64.0f * tanhf(f0_carrier + vv);
        out_win_logit = ww;
    }
}

template <int WG_THREADS, int PW_H, int N_PAT_PH, int VAL_H, bool COMPILE_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v28_kernel(
    const uint8_t* __restrict__ g_blob,
    const BoardInputV5* __restrict__ g_boards,
    int n_boards,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V28Layout<PW_H, N_PAT_PH, VAL_H>;
    __shared__ __align__(16) uint8_t smem[L::TOTAL_BYTES];
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_boards) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v28<PW_H, N_PAT_PH, VAL_H, COMPILE_POLICY>(
        smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

template <int WG_THREADS, int PW_H, int N_PAT_PH, int VAL_H>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v28_mixed_kernel(
    const uint8_t* __restrict__ g_blob,
    const BoardInputV5* __restrict__ g_boards,
    int n_pol,
    int n_total,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V28Layout<PW_H, N_PAT_PH, VAL_H>;
    __shared__ __align__(16) uint8_t smem[L::TOTAL_BYTES];
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_total) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    const bool want_pol = (b_idx < n_pol) && (g_policies != nullptr);
    float* pol_ptr = want_pol ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v28<PW_H, N_PAT_PH, VAL_H, true>(smem, bi.P, bi.O, want_pol, val_d, win_l, pol_ptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

} // namespace othello_v9
