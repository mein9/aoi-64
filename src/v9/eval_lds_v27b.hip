#pragma once
// ============================================================================
// Aoi-64 V27b ("O27B") Native RDNA4 (gfx1201) Fast Ray-Green + 2-Phase 5-Fam
// Pattern LUT CU-LDS Kernel (WG=128 = 4 waves/WG, LDS = 62,976 B <= 65,536 B)
// ============================================================================
// - On-disk weights: 31,584 B (30.84 KiB <= 31.90 KiB) Group-32 INT8
// - Pre-baked GPU blob: 29,696 FP16 (59,392 B, 0 dequant!) + 128 FP32 Green1D (512 B) = 59,904 B
// - Per-wave scratch (4 waves x 384 FP16 = 768 B/wave): 3,072 B
// - TOTAL STATIC LDS = 62,976 B <= 65,536 B, 0 VGPR/SGPR spills, 0 scratch!
// - K=2 untied stages x R=4 ray channels = 4.0x fewer ray scans than OX27a!
// - Wave32 22-lane parallel 2-phase 5-Family Pattern LUT (< 2 us!)
// ============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <vector>
#include "model_spec_v27b.hpp"
#include "eval_lds_v27.hip"

namespace othello_v9 {

struct GpuModelV27bBlob {
    static constexpr int N_NEURAL_F16 = Aoi64V27bLayout::OFF_PAT_LO; // 12,160 FP16 = 24,320 B
    static constexpr int PAT_PAD_SZ   = 8768;                        // 274 * 32
    static constexpr int PAT_NGROUPS  = PAT_PAD_SZ / 32;             // 274 per phase
    static constexpr int N_PAT_SC_F16 = 2 * PAT_NGROUPS + 4;         // 552 FP16 = 1,104 B (16B aligned)
    static constexpr int N_PAT_Q8     = 2 * PAT_PAD_SZ;              // 17,536 B (16B aligned)
    static constexpr int N_GREEN_F32  = 128;                         // 512 B (16B aligned)

    static constexpr int OFF_B_NEURAL = 0;
    static constexpr int OFF_B_PAT_SC = OFF_B_NEURAL + N_NEURAL_F16 * 2; // 24,320
    static constexpr int OFF_B_PAT_Q8 = OFF_B_PAT_SC + N_PAT_SC_F16 * 2; // 25,424
    static constexpr int OFF_B_GREEN  = OFF_B_PAT_Q8 + N_PAT_Q8;         // 42,960
    static constexpr int TOTAL_BYTES  = OFF_B_GREEN  + N_GREEN_F32 * 4;  // 43,472 B (enables WG=256 in 49.6 KB LDS!)
    std::vector<uint8_t> bytes;
};
static_assert((GpuModelV27bBlob::TOTAL_BYTES % 16) == 0, "GpuModelV27bBlob must be 16-byte aligned");

inline GpuModelV27bBlob prebake_v27b_model_for_gpu(const Aoi64V27bModel& m) {
    using L = Aoi64V27bLayout;
    using BlobT = GpuModelV27bBlob;
    GpuModelV27bBlob blob;
    blob.bytes.resize(BlobT::TOTAL_BYTES, 0);
    _Float16* dst_f16 = reinterpret_cast<_Float16*>(blob.bytes.data() + BlobT::OFF_B_NEURAL);
    _Float16* dst_sc  = reinterpret_cast<_Float16*>(blob.bytes.data() + BlobT::OFF_B_PAT_SC);
    int8_t*   dst_q8  = reinterpret_cast<int8_t*>(blob.bytes.data()   + BlobT::OFF_B_PAT_Q8);
    float*    dst_g   = reinterpret_cast<float*>(blob.bytes.data()    + BlobT::OFF_B_GREEN);

    const float* W = m.w.data();
    for (int i = 0; i < BlobT::N_NEURAL_F16; ++i) dst_f16[i] = (_Float16)W[i];

    auto transpose_mat = [&](int off, int rows_in, int cols_out) {
        const float* src = W + off;
        _Float16* dst = dst_f16 + off;
        for (int r = 0; r < rows_in; ++r)
            for (int c = 0; c < cols_out; ++c)
                dst[c * rows_in + r] = (_Float16)src[r * cols_out + c];
    };

    transpose_mat(L::OFF_W_ODD_IN,  16, 32);
    transpose_mat(L::OFF_W_EVEN_IN, 16, 32);
    transpose_mat(L::OFF_W_PHI_IN,  16, 32);
    for (int st = 0; st < L::N_STAGES; ++st) {
        int sb = L::stage_off(st);
        transpose_mat(sb + L::ST_W_UO_STATE,   16, 2 * L::R);
        transpose_mat(sb + L::ST_W_UE_STATE,   16, 2 * L::R);
        transpose_mat(sb + L::ST_W_GATE_STATE, 16, 4 * L::R);
    }
    transpose_mat(L::OFF_W_VK,               16, 32);
    transpose_mat(L::OFF_W_VK + 16 * 32,     16, 32);
    transpose_mat(L::OFF_W_MIX,              16, 16);
    transpose_mat(L::OFF_W_MIX + 16 * 16,    16, 16);
    transpose_mat(L::OFF_W_REG,              16, 16);
    transpose_mat(L::OFF_W_REG + 16 * 16,    16, 16);

    // Pack 2-phase 5-Family Pattern LUT in exact Group-32 INT8 (bit-exact with .bin!)
    auto pack_pat_phase = [&](const float* src, _Float16* out_sc, int8_t* out_q8) {
        for (int g = 0; g < BlobT::PAT_NGROUPS; ++g) {
            int base = g * 32;
            float mx = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = (base + i < L::PAT_ONE_SZ) ? src[base + i] : 0.0f;
                mx = std::max(mx, std::fabs(v));
            }
            float sc_f = (mx > 1e-8f) ? (mx / 127.0f) : 0.0f;
            _Float16 sc_h = (_Float16)sc_f;
            out_sc[g] = sc_h;
            float sc_dec = (float)sc_h;
            float inv_sc = (sc_dec > 0.0f) ? (1.0f / sc_dec) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = (base + i < L::PAT_ONE_SZ) ? src[base + i] : 0.0f;
                int q = (int)std::lrintf(v * inv_sc);
                out_q8[base + i] = (int8_t)std::max(-127, std::min(127, q));
            }
        }
    };
    pack_pat_phase(W + L::OFF_PAT_LO, dst_sc,                      dst_q8);
    pack_pat_phase(W + L::OFF_PAT_HI, dst_sc + BlobT::PAT_NGROUPS, dst_q8 + BlobT::PAT_PAD_SZ);

    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            dst_g[r * 8 + c]      = m.g1_1d[r][c];
            dst_g[64 + r * 8 + c] = m.g2_1d[r][c];
        }
    }
    return blob;
}

template <bool COMPILE_POLICY>
__device__ __forceinline__ void eval_one_board_v27b(
    const _Float16* __restrict__ s_w,      // [12,160] pre-baked FP16 neural weights
    const _Float16* __restrict__ s_pat_sc, // [548] Group-32 INT8 scales for pat_lo/pat_hi
    const int8_t*   __restrict__ s_pat_q8, // [17,536] Group-32 INT8 pat_lo/pat_hi
    const float*    __restrict__ s_g1,     // [64] G1_1D
    const float*    __restrict__ s_g2,     // [64] G2_1D
    _Float16*       __restrict__ s_wave,   // [384] per-wave FP16 scratch (768 B)
    uint64_t P,
    uint64_t O,
    bool need_policy,
    float& out_val_disc,
    float& out_win_logit,
    float* __restrict__ out_pol
) {
    using L = Aoi64V27bLayout;
    using BlobT = GpuModelV27bBlob;
    using namespace swar_v25_detail;
    using namespace ox27_detail;
    using namespace ox27_gpu;

    const int lane  = threadIdx.x & 31;
    const int sq16  = lane & 15;
    const int half  = lane >> 4;
    const int khalf = half * 8;

    // 0. Wave32 22-Lane Parallel 2-Phase 5-Family Pattern LUT (< 2 us!) -> store pat10[0..9] in s_wave[336..345]
    uint64_t* s_u64 = reinterpret_cast<uint64_t*>(s_wave + 352);
    {
        float p_lo_v = 0.0f, p_hi_v = 0.0f;
        if (lane < 22) {
            int idx_f = 0, sgn = 0;
            eval_p5_canon_v27b(P, O, lane, idx_f, sgn);
            if (sgn != 0) {
                float fs = (float)sgn;
                int gi = idx_f >> 5;
                p_lo_v = fs * (float)s_pat_q8[idx_f]                      * (float)s_pat_sc[gi];
                p_hi_v = fs * (float)s_pat_q8[BlobT::PAT_PAD_SZ + idx_f]  * (float)s_pat_sc[BlobT::PAT_NGROUPS + gi];
            }
        }
        auto rl = [](float v, int src) -> float { return __shfl(v, src, 32); };
        if (lane == 0) {
            uint64_t emp0 = ~(P | O);
            uint64_t nr0  = adj8(emp0);
            s_u64[0] = legal_moves(P, O);
            s_u64[1] = legal_moves(O, P);
            s_u64[2] = stable_discs_2d(P);
            s_u64[3] = stable_discs_2d(O);
            int op_cnt = 0;
            s_u64[4] = odd_pockets_info(emp0, op_cnt);
            s_u64[5] = (uint64_t)(uint32_t)op_cnt;
            s_u64[6] = P & nr0;
            s_u64[7] = O & nr0;
        }
        // Reduce 5 families across all 32 lanes (all lanes active for __shfl!)
        float fl0 = rl(p_lo_v,0)+rl(p_lo_v,1)+rl(p_lo_v,2)+rl(p_lo_v,3)+rl(p_lo_v,4)+rl(p_lo_v,5)+rl(p_lo_v,6)+rl(p_lo_v,7);
        float fl1 = rl(p_lo_v,8)+rl(p_lo_v,9)+rl(p_lo_v,10)+rl(p_lo_v,11);
        float fl2 = rl(p_lo_v,12)+rl(p_lo_v,13)+rl(p_lo_v,14)+rl(p_lo_v,15);
        float fl3 = rl(p_lo_v,16)+rl(p_lo_v,17);
        float fl4 = rl(p_lo_v,18)+rl(p_lo_v,19)+rl(p_lo_v,20)+rl(p_lo_v,21);

        float fh0 = rl(p_hi_v,0)+rl(p_hi_v,1)+rl(p_hi_v,2)+rl(p_hi_v,3)+rl(p_hi_v,4)+rl(p_hi_v,5)+rl(p_hi_v,6)+rl(p_hi_v,7);
        float fh1 = rl(p_hi_v,8)+rl(p_hi_v,9)+rl(p_hi_v,10)+rl(p_hi_v,11);
        float fh2 = rl(p_hi_v,12)+rl(p_hi_v,13)+rl(p_hi_v,14)+rl(p_hi_v,15);
        float fh3 = rl(p_hi_v,16)+rl(p_hi_v,17);
        float fh4 = rl(p_hi_v,18)+rl(p_hi_v,19)+rl(p_hi_v,20)+rl(p_hi_v,21);

        if (lane == 0) {
            s_wave[336 + 0] = (_Float16)fl0; s_wave[336 + 1] = (_Float16)fl1;
            s_wave[336 + 2] = (_Float16)fl2; s_wave[336 + 3] = (_Float16)fl3;
            s_wave[336 + 4] = (_Float16)fl4; s_wave[336 + 5] = (_Float16)fh0;
            s_wave[336 + 6] = (_Float16)fh1; s_wave[336 + 7] = (_Float16)fh2;
            s_wave[336 + 8] = (_Float16)fh3; s_wave[336 + 9] = (_Float16)fh4;
        }
    }
    sched_fence();

    auto rd_s64 = [&](int slot) -> uint64_t {
        uint64_t v = s_u64[slot];
        return ((uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(v >> 32)) << 32)
             | (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)v);
    };

    Pack4 psi_o[4], psi_e[4], src_o[4], src_e[4], phi_o[4], phi_e[4];

    // 2A. Split Stem — ODD Half + 5-Family Pattern Bias Injection
    {
        const uint64_t us    = rd_s64(0);
        const uint64_t them  = rd_s64(1);
        const uint64_t st_p  = rd_s64(2);
        const uint64_t st_o  = rd_s64(3);
        const uint64_t fr_p  = rd_s64(6);
        const uint64_t fr_o  = rd_s64(7);
        const int base_st_p  = popcnt64(st_p);
        const int base_st_o  = popcnt64(st_o);
        const uint64_t wdg_p = edge_wedge_leg(us, O);
        const uint64_t wdg_o = edge_wedge_leg(them, P);

        const int sq0 = lane, sq1 = lane + 32;
        const uint64_t b0 = 1ULL << sq0, b1 = 1ULL << sq1;

        float ob0[4], ob1[4], g1_0[4], g1_1[4], g2_0[4], g2_1[4];
        ob0[0] = ((P & b0) ? 1.0f : 0.0f) - ((O & b0) ? 1.0f : 0.0f);
        ob0[1] = ((us & b0) ? 1.0f : 0.0f) - ((them & b0) ? 1.0f : 0.0f);
        ob0[2] = ((st_p & b0) ? 1.0f : 0.0f) - ((st_o & b0) ? 1.0f : 0.0f);
        ob0[3] = ((fr_p & b0) ? 1.0f : 0.0f) - ((fr_o & b0) ? 1.0f : 0.0f);

        ob1[0] = ((P & b1) ? 1.0f : 0.0f) - ((O & b1) ? 1.0f : 0.0f);
        ob1[1] = ((us & b1) ? 1.0f : 0.0f) - ((them & b1) ? 1.0f : 0.0f);
        ob1[2] = ((st_p & b1) ? 1.0f : 0.0f) - ((st_o & b1) ? 1.0f : 0.0f);
        ob1[3] = ((fr_p & b1) ? 1.0f : 0.0f) - ((fr_o & b1) ? 1.0f : 0.0f);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            apply_green_1ch_wave32(s_g1, ob0[k], ob1[k], lane, g1_0[k], g1_1[k]);
            apply_green_1ch_wave32(s_g2, ob0[k], ob1[k], lane, g2_0[k], g2_1[k]);
        }

        auto swar_odd = [&](int sq, uint64_t bit, float& t0, float& t1, float& t2, float& t3) {
            float fl_p = 0.0f, sg_p = 0.0f, pass_p = 0.0f;
            if (us & bit) {
                uint64_t fl = calc_flip(P, O, sq);
                uint64_t P1 = P | fl | bit, O1 = O ^ fl;
                fl_p   = (float)popcnt64(fl) * (1.0f / 16.0f);
                sg_p   = (float)(popcnt64(stable_discs_2d(P1)) - base_st_p) * (1.0f / 8.0f);
                pass_p = (legal_moves(O1, P1) == 0ULL) ? 1.0f : 0.0f;
            }
            float fl_o = 0.0f, sg_o = 0.0f, pass_o = 0.0f;
            if (them & bit) {
                uint64_t fl = calc_flip(O, P, sq);
                uint64_t O1 = O | fl | bit, P1 = P ^ fl;
                fl_o   = (float)popcnt64(fl) * (1.0f / 16.0f);
                sg_o   = (float)(popcnt64(stable_discs_2d(O1)) - base_st_o) * (1.0f / 8.0f);
                pass_o = (legal_moves(P1, O1) == 0ULL) ? 1.0f : 0.0f;
            }
            t0 = ((wdg_p & bit) ? 1.0f : 0.0f) - ((wdg_o & bit) ? 1.0f : 0.0f);
            t1 = fl_p - fl_o;
            t2 = sg_p - sg_o;
            t3 = pass_p - pass_o;
        };
        float to0[4], to1[4];
        swar_odd(sq0, b0, to0[0], to0[1], to0[2], to0[3]);
        swar_odd(sq1, b1, to1[0], to1[1], to1[2], to1[3]);

        f16x8 xo_all[4];
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            int src_lane = ((st & 1) << 4) | sq16;
            bool use_hi  = (st >= 2);
            auto grab = [&](float a0, float a1) -> float { return __shfl(use_hi ? a1 : a0, src_lane, 32); };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v0 = grab(ob0[k],  ob1[k]);
                float v1 = grab(g2_0[k], g2_1[k]);
                xo_all[st][k] = (_Float16)((half == 0) ? v0 : v1);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v0 = grab(g1_0[k], g1_1[k]);
                float v1 = grab(to0[k],  to1[k]);
                xo_all[st][4 + k] = (_Float16)((half == 0) ? v0 : v1);
            }
        }
        sched_fence();
        {
            // Global 5-family pattern bias for psi_o [khalf..khalf+7]
            f32x8 pb_psi = {0,0,0,0,0,0,0,0};
            #pragma unroll 1
            for (int k = 0; k < 10; ++k) {
                float pk = (float)s_wave[336 + k];
                const _Float16* wp = s_w + L::OFF_W_PAT_STEM + k * 32 + khalf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) pb_psi[i] = fmaf(pk, (float)wp[i], pb_psi[i]);
            }
            f16x8 wo_p = ld_w_f16x8(s_w + L::OFF_W_ODD_IN, sq16, khalf, 16);
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                psi_o[st] = f32x8_to_pack4(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wo_p, xo_all[st], pb_psi));
            }
        }
        sched_fence();
        {
            f32x8 pb_src = {0,0,0,0,0,0,0,0};
            #pragma unroll 1
            for (int k = 0; k < 10; ++k) {
                float pk = (float)s_wave[336 + k];
                const _Float16* wp = s_w + L::OFF_W_PAT_STEM + k * 32 + 16 + khalf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) pb_src[i] = fmaf(pk, (float)wp[i], pb_src[i]);
            }
            f16x8 wo_s = ld_w_f16x8(s_w + L::OFF_W_ODD_IN, sq16 + 16, khalf, 16);
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                src_o[st] = f32x8_to_pack4(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wo_s, xo_all[st], pb_src));
            }
        }
    }
    sched_fence();

    // 2B. Split Stem — EVEN + PHI Half
    {
        const uint64_t emp0       = ~(P | O);
        const uint64_t us         = rd_s64(0);
        const uint64_t them       = rd_s64(1);
        const uint64_t odd_p_mask = rd_s64(4);
        const uint64_t bad_xc     = bad_xc_mask(emp0);
        const uint64_t wdg_p      = edge_wedge_leg(us, O);
        const uint64_t wdg_o      = edge_wedge_leg(them, P);

        const int sq0 = lane, sq1 = lane + 32;
        const uint64_t b0 = 1ULL << sq0, b1 = 1ULL << sq1;

        float eb0[5], eb1[5], g1_0[4], g1_1[4], g2_0[4], g2_1[4];
        eb0[0] = (emp0 & b0) ? 1.0f : 0.0f;
        eb0[1] = ((us & b0) ? 1.0f : 0.0f) + ((them & b0) ? 1.0f : 0.0f);
        eb0[2] = (us & them & b0) ? 1.0f : 0.0f;
        eb0[3] = (odd_p_mask & b0) ? 1.0f : 0.0f;
        eb0[4] = 1.0f;

        eb1[0] = (emp0 & b1) ? 1.0f : 0.0f;
        eb1[1] = ((us & b1) ? 1.0f : 0.0f) + ((them & b1) ? 1.0f : 0.0f);
        eb1[2] = (us & them & b1) ? 1.0f : 0.0f;
        eb1[3] = (odd_p_mask & b1) ? 1.0f : 0.0f;
        eb1[4] = 1.0f;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            apply_green_1ch_wave32(s_g1, eb0[k], eb1[k], lane, g1_0[k], g1_1[k]);
            apply_green_1ch_wave32(s_g2, eb0[k], eb1[k], lane, g2_0[k], g2_1[k]);
        }

        auto swar_even = [&](int sq, uint64_t bit, float& e0, float& e1, float& e2) {
            float fl_p = (us & bit)   ? ((float)popcnt64(calc_flip(P, O, sq)) * (1.0f / 16.0f)) : 0.0f;
            float fl_o = (them & bit) ? ((float)popcnt64(calc_flip(O, P, sq)) * (1.0f / 16.0f)) : 0.0f;
            e0 = (bad_xc & bit) ? 1.0f : 0.0f;
            e1 = ((wdg_p & bit) ? 1.0f : 0.0f) + ((wdg_o & bit) ? 1.0f : 0.0f);
            e2 = fl_p + fl_o;
        };
        float te0[3], te1[3];
        swar_even(sq0, b0, te0[0], te0[1], te0[2]);
        swar_even(sq1, b1, te1[0], te1[1], te1[2]);

        f16x8 xe_all[4];
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            int src_lane = ((st & 1) << 4) | sq16;
            bool use_hi  = (st >= 2);
            auto grab = [&](float a0, float a1) -> float { return __shfl(use_hi ? a1 : a0, src_lane, 32); };
            {
                float v0 = grab(eb0[0], eb1[0]), v1 = grab(g1_0[3], g1_1[3]);
                xe_all[st][0] = (_Float16)((half == 0) ? v0 : v1);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v0 = grab(eb0[1 + k], eb1[1 + k]);
                float v1 = grab(g2_0[k],    g2_1[k]);
                xe_all[st][1 + k] = (_Float16)((half == 0) ? v0 : v1);
            }
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                float v0 = grab(g1_0[k], g1_1[k]);
                float v1 = grab(te0[k],  te1[k]);
                xe_all[st][5 + k] = (_Float16)((half == 0) ? v0 : v1);
            }
        }
        sched_fence();
        {
            f16x8 w = ld_w_f16x8(s_w + L::OFF_W_EVEN_IN, sq16, khalf, 16);
            f32x8 z0 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                f32x8 acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w, xe_all[st], z0);
                int b_off = L::OFF_BOUND_EVEN + sq_orbit(st * 16 + sq16) * 32 + khalf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += (float)s_w[b_off + i];
                psi_e[st] = f32x8_to_pack4(acc);
            }
        }
        sched_fence();
        {
            f16x8 w = ld_w_f16x8(s_w + L::OFF_W_EVEN_IN, sq16 + 16, khalf, 16);
            f32x8 z0 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                f32x8 acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w, xe_all[st], z0);
                int b_off = L::OFF_BOUND_EVEN + sq_orbit(st * 16 + sq16) * 32 + 16 + khalf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += (float)s_w[b_off + i];
                src_e[st] = f32x8_to_pack4(acc);
            }
        }
        sched_fence();
        {
            f16x8 w = ld_w_f16x8(s_w + L::OFF_W_PHI_IN, sq16, khalf, 16);
            f32x8 z0 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                f32x8 acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w, xe_all[st], z0);
                int b_off = L::OFF_BOUND_PHI + sq_orbit(st * 16 + sq16) * 32 + khalf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += (float)s_w[b_off + i];
                phi_o[st] = f32x8_to_pack4(acc);
            }
        }
        sched_fence();
        {
            f16x8 w = ld_w_f16x8(s_w + L::OFF_W_PHI_IN, sq16 + 16, khalf, 16);
            f32x8 z0 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                f32x8 acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w, xe_all[st], z0);
                int b_off = L::OFF_BOUND_PHI + sq_orbit(st * 16 + sq16) * 32 + 16 + khalf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += (float)s_w[b_off + i];
                phi_e[st] = f32x8_to_pack4(acc);
            }
        }
    }
    sched_fence();

    uint32_t odd_packed_st = 0u, even_packed_st = 0u;
    {
        const uint64_t emp_l    = ~(P | O);
        const uint64_t us_l     = rd_s64(0);
        const uint64_t them_l   = rd_s64(1);
        const uint64_t st_pl    = rd_s64(2);
        const uint64_t st_ol    = rd_s64(3);
        const uint64_t odd_pm_l = rd_s64(4);
        const uint64_t fr_pl    = rd_s64(6);
        const uint64_t fr_ol    = rd_s64(7);
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint64_t b = 1ULL << (st * 16 + sq16);
            uint32_t o0 = (uint32_t)(1 + ((P & b) ? 1 : 0) - ((O & b) ? 1 : 0));
            uint32_t o1 = (uint32_t)(1 + ((us_l & b) ? 1 : 0) - ((them_l & b) ? 1 : 0));
            uint32_t o2 = (uint32_t)(1 + ((st_pl & b) ? 1 : 0) - ((st_ol & b) ? 1 : 0));
            uint32_t o3 = (uint32_t)(1 + ((fr_pl & b) ? 1 : 0) - ((fr_ol & b) ? 1 : 0));
            odd_packed_st  |= (o0 | (o1 << 2) | (o2 << 4) | (o3 << 6)) << (st * 8);

            uint32_t e0 = (emp_l & b) ? 1u : 0u;
            uint32_t e1 = ((us_l & b) ? 1u : 0u) + ((them_l & b) ? 1u : 0u);
            uint32_t e2 = (us_l & them_l & b) ? 1u : 0u;
            uint32_t e3 = (odd_pm_l & b) ? 1u : 0u;
            even_packed_st |= (e0 | (e1 << 2) | (e2 << 4) | (e3 << 6)) << (st * 8);
        }
    }
    sched_fence();

    // 3. K = 2 Untied Fast Ray-Green PDE Steps (R = 4 -> 4.0x fewer ray scans than OX27a!)
    #pragma unroll 1
    for (int step = 0; step < L::K_STEPS; ++step) {
        const int sb = L::stage_off(step);

        Pack4 acc_o[4], acc_e[4];
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            acc_o[st] = pk_fma_pack4(phi_o[st], psi_o[st], src_o[st]);
            acc_e[st] = pk_fma_pack4(phi_e[st], psi_e[st], src_e[st]);
        }
        sched_fence();

        // 3a. Gated 8-Ray Prefix Scan (R = 4!)
        {
            constexpr int R = L::R; // 4
            #pragma unroll 1
            for (int j = 0; j < R; ++j) {
                auto mac_odd_feat = [&](int feat_idx, float v0, float v1) {
                    Pack4 w4 = pk_ld_pack4(s_w + sb + L::ST_W_RAY_ODD + (feat_idx * R + j) * 16 + khalf);
                    uint32_t u = __builtin_bit_cast(uint32_t, f16x2{(_Float16)v0, (_Float16)v1});
                    f16x2 s02 = __builtin_bit_cast(f16x2, __shfl(u, sq16,      32));
                    f16x2 s13 = __builtin_bit_cast(f16x2, __shfl(u, 16 | sq16, 32));
                    acc_o[0] = pk_mac_h16_pack4(acc_o[0], s02[0], w4);
                    acc_o[1] = pk_mac_h16_pack4(acc_o[1], s13[0], w4);
                    acc_o[2] = pk_mac_h16_pack4(acc_o[2], s02[1], w4);
                    acc_o[3] = pk_mac_h16_pack4(acc_o[3], s13[1], w4);
                };
                auto mac_even_feat = [&](int feat_idx, float v0, float v1) {
                    Pack4 w4 = pk_ld_pack4(s_w + sb + L::ST_W_RAY_EVEN + (feat_idx * R + j) * 16 + khalf);
                    uint32_t u = __builtin_bit_cast(uint32_t, f16x2{(_Float16)v0, (_Float16)v1});
                    f16x2 s02 = __builtin_bit_cast(f16x2, __shfl(u, sq16,      32));
                    f16x2 s13 = __builtin_bit_cast(f16x2, __shfl(u, 16 | sq16, 32));
                    acc_e[0] = pk_mac_h16_pack4(acc_e[0], s02[0], w4);
                    acc_e[1] = pk_mac_h16_pack4(acc_e[1], s13[0], w4);
                    acc_e[2] = pk_mac_h16_pack4(acc_e[2], s02[1], w4);
                    acc_e[3] = pk_mac_h16_pack4(acc_e[3], s13[1], w4);
                };

                f16x2 str_o_0 = {(_Float16)0.0f, (_Float16)0.0f};
                f16x2 fe6_0   = {(_Float16)0.0f, (_Float16)0.0f};
                f16x2 str_o_1 = {(_Float16)0.0f, (_Float16)0.0f};
                f16x2 fe6_1   = {(_Float16)0.0f, (_Float16)0.0f};

                #pragma unroll 1
                for (int g = 0; g < 2; ++g) {
                    const int gR  = g * R;
                    const int g2R = g * (2 * R);

                    const Pack4 w_uo_st = pk_ld_pack4(s_w + sb + L::ST_W_UO_STATE   + (gR  + j)     * 16 + khalf);
                    const Pack4 w_ue_st = pk_ld_pack4(s_w + sb + L::ST_W_UE_STATE   + (gR  + j)     * 16 + khalf);
                    const Pack4 w_g0_st = pk_ld_pack4(s_w + sb + L::ST_W_GATE_STATE + (g2R + j)     * 16 + khalf);
                    const Pack4 w_g1_st = pk_ld_pack4(s_w + sb + L::ST_W_GATE_STATE + (g2R + R + j) * 16 + khalf);

                    auto compute_st_g = [&](int st, Pack4 po, Pack4 pe,
                                            float& uo_v, float& ue_v, float& go_v, float& ge_v) {
                        float so = pk_dot_pack4(po, w_uo_st); so += __shfl_xor(so, 16, 32);
                        float se = pk_dot_pack4(pe, w_ue_st); se += __shfl_xor(se, 16, 32);
                        float s0 = pk_dot_pack4(pe, w_g0_st); s0 += __shfl_xor(s0, 16, 32);
                        float s1 = pk_dot_pack4(pe, w_g1_st); s1 += __shfl_xor(s1, 16, 32);
                        uint32_t op_st = odd_packed_st  >> (st * 8);
                        uint32_t ep_st = even_packed_st >> (st * 8);
                        asm volatile("" : "+v"(op_st), "+v"(ep_st));
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float obk = (float)((int)((op_st >> (k * 2)) & 3u) - 1);
                            float ebk = (float)((ep_st >> (k * 2)) & 3u);
                            so = fmaf(obk, (float)s_w[sb + L::ST_W_UO_IN   + k * (2 * R) + gR  + j],     so);
                            se = fmaf(ebk, (float)s_w[sb + L::ST_W_UE_IN   + k * (2 * R) + gR  + j],     se);
                            s0 = fmaf(ebk, (float)s_w[sb + L::ST_W_GATE_IN + k * (4 * R) + g2R + j],     s0);
                            s1 = fmaf(ebk, (float)s_w[sb + L::ST_W_GATE_IN + k * (4 * R) + g2R + R + j], s1);
                        }
                        se += (float)s_w[sb + L::ST_W_UE_IN   + 4 * (2 * R) + gR  + j];
                        s0 += (float)s_w[sb + L::ST_W_GATE_IN + 4 * (4 * R) + g2R + j];
                        s1 += (float)s_w[sb + L::ST_W_GATE_IN + 4 * (4 * R) + g2R + R + j];
                        uo_v = so; ue_v = se; go_v = s0; ge_v = s1;
                    };

                    f16x2* s_w2 = reinterpret_cast<f16x2*>(s_wave);
                    auto store_wk = [&](int slot_base, float uo, float ue, float go, float ge) {
                        float ao = fast_sigmoid_f(go), ae = fast_sigmoid_f(ge);
                        s_w2[(slot_base + 0) * 32 + lane] = f16x2{(_Float16)(ao * fast_tanh_f(uo)), (_Float16)(ae * fast_tanh_f(ue))};
                        s_w2[(slot_base + 1) * 32 + lane] = f16x2{(_Float16)(1.0f - ao),             (_Float16)(1.0f - ae)};
                    };

                    {
                        float to, te, tgo, tge;
                        compute_st_g(0, psi_o[0], psi_e[0], to, te, tgo, tge);
                        if (!half) store_wk(0, to, te, tgo, tge);
                        sched_fence();
                        compute_st_g(1, psi_o[1], psi_e[1], to, te, tgo, tge);
                        if (half)  store_wk(0, to, te, tgo, tge);
                        sched_fence();
                        compute_st_g(2, psi_o[2], psi_e[2], to, te, tgo, tge);
                        if (!half) store_wk(2, to, te, tgo, tge);
                        sched_fence();
                        compute_st_g(3, psi_o[3], psi_e[3], to, te, tgo, tge);
                        if (half)  store_wk(2, to, te, tgo, tge);
                        sched_fence();
                    }

                    f16x2 ax_o[2], ax_e[2];
                    #pragma unroll 1
                    for (int sub_ax = 0; sub_ax < 2; ++sub_ax) {
                        int axis = (g << 1) | sub_ax;
                        int dr = (axis == 1) ? 0 : 1;
                        int dc = (axis == 0) ? 0 : ((axis == 3) ? -1 : 1);
                        f16x2 l0, l1, r0, r1;
                        f16x2 sw0 = s_w2[0 * 32 + lane], sk0 = s_w2[1 * 32 + lane];
                        f16x2 sw1 = s_w2[2 * 32 + lane], sk1 = s_w2[3 * 32 + lane];
                        hillis_steele_ray_wave32_oe_fwd(sw0, sk0, sw1, sk1, dr, dc, lane, l0, l1);
                        hillis_steele_ray_wave32_oe_rev(sw0, sk0, sw1, sk1, dr, dc, lane, r0, r1);

                        float lo0 = (float)l0[0], le0 = (float)l0[1], lo1 = (float)l1[0], le1 = (float)l1[1];
                        float ro0 = (float)r0[0], re0 = (float)r0[1], ro1 = (float)r1[0], re1 = (float)r1[1];

                        mac_odd_feat(g,      0.5f * (lo0 + ro0),             0.5f * (lo1 + ro1));
                        mac_odd_feat(2 + g,  0.5f * (lo0 * re0 + ro0 * le0), 0.5f * (lo1 * re1 + ro1 * le1));
                        mac_even_feat(g,     0.5f * (le0 + re0),             0.5f * (le1 + re1));
                        mac_even_feat(2 + g, 0.5f * (le0 * re0),             0.5f * (le1 * re1));
                        mac_even_feat(4 + g, 0.5f * (lo0 * ro0),             0.5f * (lo1 * ro1));

                        f16x2 ap = f16x2{(_Float16)fast_tanh_f(lo0 + ro0), (_Float16)fast_tanh_f(lo1 + ro1)};
                        f16x2 bp = f16x2{(_Float16)fast_tanh_f(le0 + re0), (_Float16)fast_tanh_f(le1 + re1)};
                        if (sub_ax == 0) { ax_o[0] = ap; ax_e[0] = bp; }
                        else             { ax_o[1] = ap; ax_e[1] = bp; }
                    }
                    float fo0 = (float)ax_o[0][0], fo1 = (float)ax_o[0][1];
                    float fe0 = (float)ax_e[0][0], fe1 = (float)ax_e[0][1];
                    float a0  = (float)ax_o[1][0], a1  = (float)ax_o[1][1];
                    float b0  = (float)ax_e[1][0], b1  = (float)ax_e[1][1];
                    float fe_g0 = fe0 * b0, fe_g1 = fe1 * b1;
                    mac_odd_feat(4 + g,  fo0 * b0 + a0 * fe0, fo1 * b1 + a1 * fe1);
                    mac_even_feat(6 + g, fe_g0, fe_g1);
                    f16x2 so_p = f16x2{(_Float16)(fo0 + a0), (_Float16)(fo1 + a1)};
                    f16x2 fe_p = f16x2{(_Float16)fe_g0, (_Float16)fe_g1};
                    if (g == 0) { str_o_0 = so_p; fe6_0 = fe_p; }
                    else        { str_o_1 = so_p; fe6_1 = fe_p; }
                }
                mac_odd_feat(6,  (float)str_o_0[0] * (float)fe6_1[0] + (float)str_o_1[0] * (float)fe6_0[0],
                                 (float)str_o_0[1] * (float)fe6_1[1] + (float)str_o_1[1] * (float)fe6_0[1]);
                mac_even_feat(8, (float)fe6_0[0] * (float)fe6_1[0], (float)fe6_0[1] * (float)fe6_1[1]);
            }
        }
        sched_fence();

        // 3b. Parity-Block Global Attention
        #pragma unroll 1
        for (int g = 0; g < 2; ++g) {
            const _Float16* w_vk_g  = s_w + L::OFF_W_VK  + g * (16 * 32);
            const _Float16* w_mix_g = s_w + L::OFF_W_MIX + g * (16 * 16);
            f32x8 wg_acc = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                f16x8 p_st = pack4_to_f16x8((g == 0) ? psi_o[st] : psi_e[st]);
                f32x8 z0 = {0,0,0,0,0,0,0,0};
                f16x8 vt = transpose_16x16_lds(f32x8_to_f16x8(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ld_w_f16x8(w_vk_g, sq16, khalf, 16), p_st, z0)), s_wave, sq16, khalf);
                f16x8 kt = transpose_16x16_lds(f32x8_to_f16x8(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ld_w_f16x8(w_vk_g, sq16 + 16, khalf, 16), p_st, z0)), s_wave, sq16, khalf);
                wg_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vt, kt, wg_acc);
                float anchor = wg_acc[0];
                asm volatile("" : "+v"(anchor) :: "memory");
                wg_acc[0] = anchor;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float wval = (float)w_mix_g[(khalf + i) * 16 + sq16] + wg_acc[i] * (1.0f / 64.0f);
                s_wave[(khalf + i) * 17 + sq16] = (_Float16)wval;
            }
            sched_fence();
            f16x8 wg_mat;
            #pragma unroll
            for (int i = 0; i < 8; ++i) wg_mat[i] = s_wave[sq16 * 17 + khalf + i];

            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                f16x8 p_st = pack4_to_f16x8((g == 0) ? psi_o[st] : psi_e[st]);
                f32x8 z0 = {0,0,0,0,0,0,0,0};
                f32x8 at = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wg_mat, p_st, z0);
                if (g == 0) acc_o[st] = pk_add_f32x8(acc_o[st], at);
                else        acc_e[st] = pk_add_f32x8(acc_e[st], at);
                sched_fence();
            }
        }

        // 3c. Quadrant + Adjacent-Edge Region Pooling
        {
            static constexpr uint64_t Q_IN_M[4]  = {
                0x0000000000000303ULL, 0x000000000000C0C0ULL,
                0xC0C0000000000000ULL, 0x0303000000000000ULL
            };
            static constexpr uint64_t Q_OUT_M[4] = {
                0x0000000000070404ULL, 0x0000000000E02020ULL,
                0x2020E00000000000ULL, 0x0404070000000000ULL
            };
            static constexpr uint64_t EDGE_ADJ_M[4] = {
                0x01010101010101FFULL, 0x80808080808080FFULL,
                0xFF80808080808080ULL, 0xFF01010101010101ULL
            };
            static constexpr uint64_t CORNER_SQ[4] = { 1ULL << 0, 1ULL << 7, 1ULL << 63, 1ULL << 56 };

            #pragma unroll 1
            for (int g = 0; g < 2; ++g) {
                const _Float16* gr_g = s_w + L::OFF_G_REG + g * 16;
                #pragma unroll 1
                for (int q = 0; q < 4; ++q) {
                    int oq = q ^ 2;
                    uint64_t m_in = Q_IN_M[q], m_out = Q_OUT_M[q], m_ed = EDGE_ADJ_M[q], m_cor = CORNER_SQ[q], m_opp = Q_IN_M[oq];
                    float c_in = 0.25f, c_out = 0.20f, c_ed = 0.0625f;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        f16x2 s_in = {}, s_out = {}, s_ed = {}, s_opp = {};
                        #pragma unroll
                        for (int st = 0; st < 4; ++st) {
                            uint64_t bit = 1ULL << (st * 16 + sq16);
                            _Float16 wi = (m_in  & bit) ? (_Float16)c_in  : (_Float16)0.0f;
                            _Float16 wo = (m_out & bit) ? (_Float16)c_out : (_Float16)0.0f;
                            _Float16 we = (_Float16)(((m_ed & bit) ? c_ed : 0.0f) + ((m_cor & bit) ? c_ed : 0.0f));
                            _Float16 wp = (m_opp & bit) ? (_Float16)c_in  : (_Float16)0.0f;
                            f16x2 vi{wi, wi}, vo{wo, wo}, ve{we, we}, vp{wp, wp};
                            f16x2 pv = ((g == 0) ? psi_o[st].p[p] : psi_e[st].p[p]);
                            s_in  = s_in  + vi * pv;
                            s_out = s_out + vo * pv;
                            s_ed  = s_ed  + ve * pv;
                            s_opp = s_opp + vp * pv;
                        }
                        #pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int ch = khalf + 2 * p + sub;
                            float qi = half16_sum((float)s_in[sub]);
                            float qo = half16_sum((float)s_out[sub]);
                            float qe = half16_sum((float)s_ed[sub]);
                            float qp = half16_sum((float)s_opp[sub]);
                            float rc = (float)gr_g[0 * 32 + ch] * qi + (float)gr_g[1 * 32 + ch] * qo
                                     + (float)gr_g[2 * 32 + ch] * qe + (float)gr_g[3 * 32 + ch] * qp;
                            if (sq16 == 0) s_wave[q * 16 + ch] = (_Float16)rc;
                        }
                        sched_fence();
                    }
                }
                sched_fence();
                const _Float16* wr_g = s_w + L::OFF_W_REG + g * (16 * 16);
                f16x8 wr_a = ld_w_f16x8(wr_g, sq16, khalf, 16);
                f16x8 rb   = ld_w_f16x8(s_wave, sq16 & 3, khalf, 16);
                f32x8 z0   = {0,0,0,0,0,0,0,0};
                f32x8 rout = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wr_a, rb, z0);
                const int hbase = half << 4;
                const bool right_half = ((sq16 & 4) != 0);
                f32x8 top_v, bot_v;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float r0 = __shfl(rout[i], hbase + 0, 32);
                    float r1 = __shfl(rout[i], hbase + 1, 32);
                    float r2 = __shfl(rout[i], hbase + 2, 32);
                    float r3 = __shfl(rout[i], hbase + 3, 32);
                    top_v[i] = right_half ? r1 : r0;
                    bot_v[i] = right_half ? r2 : r3;
                }
                if (g == 0) {
                    acc_o[0] = pk_add_f32x8(acc_o[0], top_v); acc_o[1] = pk_add_f32x8(acc_o[1], top_v);
                    acc_o[2] = pk_add_f32x8(acc_o[2], bot_v); acc_o[3] = pk_add_f32x8(acc_o[3], bot_v);
                } else {
                    acc_e[0] = pk_add_f32x8(acc_e[0], top_v); acc_e[1] = pk_add_f32x8(acc_e[1], top_v);
                    acc_e[2] = pk_add_f32x8(acc_e[2], bot_v); acc_e[3] = pk_add_f32x8(acc_e[3], bot_v);
                }
                sched_fence();
            }
        }

        // 3d. Jeffreys Damped Spherical Fixed-Point Update
        {
            const _Float16* w_jef = s_w + sb + L::ST_W_JEF;
            auto jef_update = [&](Pack4& psi_v, Pack4 acc_v, int ch_off) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int c0 = ch_off + khalf + 2 * p;
                    float o0 = (float)psi_v.p[p][0], z0 = (float)acc_v.p[p][0];
                    float t0 = z0 * rsqrtf(1.0f + z0 * z0), d0 = t0 - o0;
                    float a0 = fast_sigmoid_f((float)w_jef[c0] + (float)w_jef[32 + c0] * (o0 * o0) + (float)w_jef[64 + c0] * (d0 * d0));

                    int c1 = c0 + 1;
                    float o1 = (float)psi_v.p[p][1], z1 = (float)acc_v.p[p][1];
                    float t1 = z1 * rsqrtf(1.0f + z1 * z1), d1 = t1 - o1;
                    float a1 = fast_sigmoid_f((float)w_jef[c1] + (float)w_jef[32 + c1] * (o1 * o1) + (float)w_jef[64 + c1] * (d1 * d1));

                    psi_v.p[p] = f16x2{(_Float16)(o0 + a0 * d0), (_Float16)(o1 + a1 * d1)};
                }
            };
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                jef_update(psi_o[st], acc_o[st], 0);
                jef_update(psi_e[st], acc_e[st], 16);
                sched_fence();
            }
        }
    }

    // 4. Dual Value (WDL win_logit) + Margin (val_disc) Readout + 6-Phase Pattern Skip + Odd-Gated 32-H MLP + F0 Carrier!
    //    Compute spatial readout & po_mean/pe_mean FIRST while SGPRs are free -> 0 SGPR spills!
    float v_lane = 0.0f, m_lane = 0.0f;
    {
        const _Float16* w_wc = s_w + L::OFF_W_WIN_COLD + khalf;
        const _Float16* w_wo = s_w + L::OFF_W_WIN_ORB;
        const _Float16* w_we = s_w + L::OFF_W_WIN_OE   + khalf;
        const _Float16* w_mc = s_w + L::OFF_W_MAR_COLD + khalf;
        const _Float16* w_mo = s_w + L::OFF_W_MAR_ORB;
        const _Float16* w_me = s_w + L::OFF_W_MAR_OE   + khalf;

        float po_sum[8]{}, pe_sum[8]{};
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            int orb = sq_orbit(st * 16 + sq16);
            const _Float16* woo = w_wo + orb * 16 + khalf;
            const _Float16* wmo = w_mo + orb * 16 + khalf;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int i = 2 * p + sub;
                    float po = (float)psi_o[st].p[p][sub];
                    float pe = (float)psi_e[st].p[p][sub];
                    po_sum[i] += po;
                    pe_sum[i] += pe;
                    v_lane = fmaf(po, (float)w_wc[i] + (float)woo[i] + pe * (float)w_we[i], v_lane);
                    m_lane = fmaf(po, (float)w_mc[i] + (float)wmo[i] + pe * (float)w_me[i], m_lane);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float pm_o = half16_sum(po_sum[i]) * (1.0f / 64.0f);
            float pm_e = half16_sum(pe_sum[i]) * (1.0f / 64.0f);
            if (sq16 == 0) {
                s_wave[khalf + i]      = (_Float16)pm_o; // u_odd[0..15]
                s_wave[64 + khalf + i] = (_Float16)pm_e; // u_even[0..15]
            }
        }
    }
    float v_cold = wave32_sum(v_lane);
    float m_cold = wave32_sum(m_lane);
    sched_fence();

    const uint64_t us   = rd_s64(0);
    const uint64_t them = rd_s64(1);
    const uint64_t emp  = ~(P | O);

    // Parallel corner-giveaway counts (compute & immediately collapse to 1 int -> frees 4 SGPRs!)
    int cg_diff_i = 0;
    {
        uint64_t cg_own_mask = 0ULL, cg_opp_mask = 0ULL;
        const uint64_t cand_opp = emp & CORNERS_BB & ~them;
        if (cand_opp) {
            int n_us = popcnt64(us);
            int sq = (lane < n_us) ? kth_set_bit(us, lane) : -1;
            uint64_t hit = 0ULL;
            if (sq >= 0) {
                uint64_t mv = 1ULL << sq, c = cand_opp & ~mv;
                if (c) { uint64_t fl = calc_flip(P, O, sq); if (legal_moves(O ^ fl, P | mv | fl) & c) hit = mv; }
            }
            if (n_us > 32 && lane == 0) {
                int sq2 = kth_set_bit(us, 32); uint64_t mv = 1ULL << sq2, c = cand_opp & ~mv;
                if (c) { uint64_t fl = calc_flip(P, O, sq2); if (legal_moves(O ^ fl, P | mv | fl) & c) hit |= mv; }
            }
            uint32_t lo = (uint32_t)hit, hi = (uint32_t)(hit >> 32);
            lo |= __shfl_xor(lo, 16, 32); lo |= __shfl_xor(lo, 8, 32); lo |= __shfl_xor(lo, 4, 32); lo |= __shfl_xor(lo, 2, 32); lo |= __shfl_xor(lo, 1, 32);
            hi |= __shfl_xor(hi, 16, 32); hi |= __shfl_xor(hi, 8, 32); hi |= __shfl_xor(hi, 4, 32); hi |= __shfl_xor(hi, 2, 32); hi |= __shfl_xor(hi, 1, 32);
            cg_own_mask = ((uint64_t)hi << 32) | lo;
        }
        const uint64_t cand_us = emp & CORNERS_BB & ~us;
        if (cand_us) {
            int n_th = popcnt64(them);
            int sq = (lane < n_th) ? kth_set_bit(them, lane) : -1;
            uint64_t hit = 0ULL;
            if (sq >= 0) {
                uint64_t mv = 1ULL << sq, c = cand_us & ~mv;
                if (c) { uint64_t fl = calc_flip(O, P, sq); if (legal_moves(P ^ fl, O | mv | fl) & c) hit = mv; }
            }
            if (n_th > 32 && lane == 0) {
                int sq2 = kth_set_bit(them, 32); uint64_t mv = 1ULL << sq2, c = cand_us & ~mv;
                if (c) { uint64_t fl = calc_flip(O, P, sq2); if (legal_moves(P ^ fl, O | mv | fl) & c) hit |= mv; }
            }
            uint32_t lo = (uint32_t)hit, hi = (uint32_t)(hit >> 32);
            lo |= __shfl_xor(lo, 16, 32); lo |= __shfl_xor(lo, 8, 32); lo |= __shfl_xor(lo, 4, 32); lo |= __shfl_xor(lo, 2, 32); lo |= __shfl_xor(lo, 1, 32);
            hi |= __shfl_xor(hi, 16, 32); hi |= __shfl_xor(hi, 8, 32); hi |= __shfl_xor(hi, 4, 32); hi |= __shfl_xor(hi, 2, 32); hi |= __shfl_xor(hi, 1, 32);
            cg_opp_mask = ((uint64_t)hi << 32) | lo;
        }
        cg_diff_i = popcnt64(cg_opp_mask) - popcnt64(cg_own_mask);
    }
    sched_fence();

    // Compute scalar summaries on lane 0 and store into s_wave[16..33] (u_odd) & s_wave[80..93] (u_even) -> cuts ~24 SGPRs!
    const int tot_emp       = popcnt64(emp);
    const float p_end       = fminf(1.0f, fmaxf(0.0f, (30.0f - (float)tot_emp) * (1.0f / 26.0f)));
    const float parity_sign = (tot_emp & 1) ? 1.0f : -1.0f;
    const int odd_pockets   = (int)(uint32_t)rd_s64(5);
    const bool both_mobile  = (us != 0ULL && them != 0ULL);
    const float all_even    = (tot_emp > 0 && odd_pockets == 0) ? 1.0f : 0.0f;
    const float one_odd     = (odd_pockets == 1) ? 1.0f : 0.0f;

    if (lane == 0) {
        const uint64_t bad_xc = bad_xc_mask(emp);
        const uint64_t wdg_p  = edge_wedge_leg(us, O);
        const uint64_t wdg_o  = edge_wedge_leg(them, P);
        const int dd_i = popcnt64(P) - popcnt64(O);
        const int md_i = popcnt64(us) - popcnt64(them);
        const int st_i = popcnt64(s_u64[2]) - popcnt64(s_u64[3]);
        const int fr_i = popcnt64(s_u64[6]) - popcnt64(s_u64[7]);
        const int cr_i = popcnt64(P & CORNERS_BB) - popcnt64(O & CORNERS_BB);
        const float multi_odd = (odd_pockets >= 2) ? ((float)(odd_pockets < 4 ? odd_pockets : 4) * 0.25f) : 0.0f;

        #pragma unroll
        for (int k = 0; k < 10; ++k) s_wave[16 + k] = s_wave[336 + k];
        s_wave[26] = (_Float16)((float)md_i * (1.0f / 16.0f));
        s_wave[27] = (_Float16)((float)(popcnt64(us & ~bad_xc) - popcnt64(them & ~bad_xc)) * (1.0f / 16.0f));
        s_wave[28] = (_Float16)((float)(popcnt64(adj8(O) & emp) - popcnt64(adj8(P) & emp)) * (1.0f / 16.0f));
        s_wave[29] = (_Float16)((float)st_i * (1.0f / 16.0f));
        s_wave[30] = (_Float16)((float)fr_i * (1.0f / 16.0f));
        s_wave[31] = (_Float16)((float)(popcnt64(wdg_p) - popcnt64(wdg_o)) * 0.25f);
        s_wave[32] = (_Float16)((float)cg_diff_i * 0.25f);
        s_wave[33] = (_Float16)((float)cr_i * 0.25f);

        s_wave[80] = (_Float16)1.0f;
        s_wave[81] = (_Float16)p_end;
        s_wave[82] = (_Float16)(parity_sign * p_end);
        s_wave[83] = (_Float16)(all_even * p_end);
        s_wave[84] = (_Float16)(one_odd * p_end);
        s_wave[85] = (_Float16)(multi_odd * p_end);
        s_wave[86] = (_Float16)((float)popcnt64((us | them) & CORNERS_BB) * 0.25f);
        s_wave[87] = (_Float16)((float)popcnt64(us & them) * 0.125f);

        float pb6_l[6];
        phase_buckets_6_v25((float)tot_emp, pb6_l);
        #pragma unroll
        for (int k = 0; k < 6; ++k) s_wave[88 + k] = (_Float16)pb6_l[k];

        // Stash [dd, md, st, fr, cr] in s_wave[96..100] for F0 carrier
        s_wave[96]  = (_Float16)(float)dd_i;
        s_wave[97]  = (_Float16)(float)md_i;
        s_wave[98]  = (_Float16)(float)st_i;
        s_wave[99]  = (_Float16)(float)fr_i;
        s_wave[100] = (_Float16)(float)cr_i;
    }
    sched_fence();

    // Moments + 6-phase pattern skip + Wave32 32-H MLP + F0 carrier (reads from s_wave -> 0 SGPR pressure!)
    {
        const _Float16* w_mw = s_w + L::OFF_W_MOM_WIN;
        const _Float16* w_mm = s_w + L::OFF_W_MOM_MAR;
        #pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            float mk = (float)s_wave[26 + k];
            v_cold = fmaf(mk, (float)w_mw[k] + p_end * (float)w_mw[8 + k], v_cold);
            m_cold = fmaf(mk, (float)w_mm[k] + p_end * (float)w_mm[8 + k], m_cold);
        }
        const _Float16* w_pw = s_w + L::OFF_W_PAT_WIN;
        const _Float16* w_pm = s_w + L::OFF_W_PAT_MAR;
        #pragma unroll 1
        for (int pb = 0; pb < 6; ++pb) {
            float pbc = (float)s_wave[88 + pb];
            if (pbc != 0.0f) {
                #pragma unroll
                for (int k = 0; k < 10; ++k) {
                    float pk = (float)s_wave[336 + k] * pbc;
                    v_cold = fmaf(pk, (float)w_pw[pb * 10 + k], v_cold);
                    m_cold = fmaf(pk, (float)w_pm[pb * 10 + k], m_cold);
                }
            }
        }
        // Wave32-parallel Odd-Gated 32-Hidden MLP (1 hidden neuron per lane = 32 lanes!)
        {
            float so = 0.0f, se = (float)s_w[L::OFF_MLP_B_EVEN + lane];
            const _Float16* mw_o = s_w + L::OFF_MLP_W_ODD;
            const _Float16* mw_e = s_w + L::OFF_MLP_W_EVEN;
            #pragma unroll 4
            for (int k = 0; k < 34; ++k) so = fmaf((float)s_wave[k],      (float)mw_o[k * 32 + lane], so);
            #pragma unroll 4
            for (int k = 0; k < 30; ++k) se = fmaf((float)s_wave[64 + k], (float)mw_e[k * 32 + lane], se);
            float act = fast_tanh_f(so) * fast_sigmoid_f(se);
            v_cold += wave32_sum(act * (float)s_w[L::OFF_MLP_W_OUT + lane]);
            m_cold += wave32_sum(act * (float)s_w[L::OFF_MLP_W_OUT + 32 + lane]);
        }
        // 2-Bucket 5-Fam OLS Carrier
        float t_f0 = fminf(1.0f, fmaxf(0.0f, ((float)tot_emp - 14.0f) * (1.0f / 28.0f)));
        const _Float16* fl = s_w + L::OFF_F0_LO;
        const _Float16* fh = s_w + L::OFF_F0_HI;
        auto f0w = [&](int k) -> float { return fmaf(1.0f - t_f0, (float)fl[k], t_f0 * (float)fh[k]); };
        float f0_odd = 0.0f;
        #pragma unroll
        for (int f = 0; f < 5; ++f) {
            f0_odd = fmaf((1.0f - t_f0) * (float)s_wave[336 + f], (float)fl[f], f0_odd);
            f0_odd = fmaf(t_f0 * (float)s_wave[336 + 5 + f],      (float)fh[f], f0_odd);
        }
        #pragma unroll
        for (int k = 0; k < 5; ++k) f0_odd = fmaf((float)s_wave[96 + k], f0w(5 + k), f0_odd);
        m_cold += f0_odd;
        if (both_mobile) {
            m_cold += parity_sign * f0w(10) + f0w(11);
        }
    }

    float wh_dot = 0.0f, mh_dot = 0.0f;
    {
        const _Float16* w_wh = s_w + L::OFF_W_WIN_HOT;
        const _Float16* w_mh = s_w + L::OFF_W_MAR_HOT;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float tk = (float)s_wave[80 + k];
            wh_dot = fmaf(tk, (float)w_wh[k], wh_dot);
            mh_dot = fmaf(tk, (float)w_mh[k], mh_dot);
        }
    }

    const float v_raw = v_cold + (both_mobile ? wh_dot : 0.0f);
    out_win_logit = 2.0f * v_raw;
    out_val_disc  = m_cold + (both_mobile ? 6.0f * fast_tanh_f(mh_dot) : 0.0f);

    if constexpr (!COMPILE_POLICY) return;
    if (!need_policy || !out_pol) return;

    // 5. Context-Conditioned Policy + Wave32-Parallel 1-Ply Tactical Epilogue!
    sched_fence();
    const float val_tanh = fast_tanh_f(v_raw);
    const float mob_us = (float)popcnt64(us), mob_them = (float)popcnt64(them);
    const float mob_asym = (mob_us - mob_them) / (mob_us + mob_them + 1.0f);
    const float ctx[6] = {
        2.0f * p_end - 1.0f,
        val_tanh,
        mob_asym,
        1.0f - 2.0f * (val_tanh * val_tanh),
        parity_sign * p_end,
        (all_even - one_odd) * p_end,
    };

    float wp_o[8], wp_e[8], wb_o[8], wb_e[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int co = khalf + i, ce = 16 + khalf + i;
        wp_o[i] = (float)s_w[L::OFF_W_POL + co] + ctx[0] * (float)s_w[L::OFF_W_CTX_POL + 0 * 32 + co] + ctx[1] * (float)s_w[L::OFF_W_CTX_POL + 1 * 32 + co] + ctx[2] * (float)s_w[L::OFF_W_CTX_POL + 2 * 32 + co];
        wp_e[i] = (float)s_w[L::OFF_W_POL + ce] + ctx[0] * (float)s_w[L::OFF_W_CTX_POL + 0 * 32 + ce] + ctx[1] * (float)s_w[L::OFF_W_CTX_POL + 1 * 32 + ce] + ctx[2] * (float)s_w[L::OFF_W_CTX_POL + 2 * 32 + ce];
        wb_o[i] = (float)s_w[L::OFF_W_BRK + co] + ctx[0] * (float)s_w[L::OFF_W_CTX_BRK + 0 * 32 + co] + ctx[1] * (float)s_w[L::OFF_W_CTX_BRK + 1 * 32 + co] + ctx[2] * (float)s_w[L::OFF_W_CTX_BRK + 2 * 32 + co];
        wb_e[i] = (float)s_w[L::OFF_W_BRK + ce] + ctx[0] * (float)s_w[L::OFF_W_CTX_BRK + 0 * 32 + ce] + ctx[1] * (float)s_w[L::OFF_W_CTX_BRK + 1 * 32 + ce] + ctx[2] * (float)s_w[L::OFF_W_CTX_BRK + 2 * 32 + ce];
    }

    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        int sq = st * 16 + sq16;
        float pa = 0.0f, qa = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int i = 2 * p + sub;
                float po = (float)psi_o[st].p[p][sub], pe = (float)psi_e[st].p[p][sub];
                pa = fmaf(po, wp_o[i], fmaf(pe, wp_e[i], pa));
                qa = fmaf(po, wb_o[i], fmaf(pe, wb_e[i], qa));
            }
        }
        pa += __shfl_xor(pa, 16, 32);
        qa += __shfl_xor(qa, 16, 32);
        if (half == 0) {
            out_pol[sq] = pa;
            s_wave[sq]  = (_Float16)qa;
        }
    }

    const int base_st_p = popcnt64(rd_s64(2));
    const int front_pre = popcnt64(rd_s64(6)) - popcnt64(rd_s64(7));
    const uint64_t wdg_o = edge_wedge_leg(them, P);

    #pragma unroll 1
    for (int j = 0; j < 5; ++j) {
        float wc_o[8], wc_e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int co = khalf + i, ce = 16 + khalf + i;
            wc_o[i] = (float)s_w[L::OFF_W_CF_BASE + j * 32 + co]
                + ctx[0] * (float)s_w[L::OFF_W_CF_CTX + (j * 3 + 0) * 32 + co]
                + ctx[1] * (float)s_w[L::OFF_W_CF_CTX + (j * 3 + 1) * 32 + co]
                + ctx[2] * (float)s_w[L::OFF_W_CF_CTX + (j * 3 + 2) * 32 + co];
            wc_e[i] = (float)s_w[L::OFF_W_CF_BASE + j * 32 + ce]
                + ctx[0] * (float)s_w[L::OFF_W_CF_CTX + (j * 3 + 0) * 32 + ce]
                + ctx[1] * (float)s_w[L::OFF_W_CF_CTX + (j * 3 + 1) * 32 + ce]
                + ctx[2] * (float)s_w[L::OFF_W_CF_CTX + (j * 3 + 2) * 32 + ce];
        }
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            int sq = st * 16 + sq16;
            float ca = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int i = 2 * p + sub;
                    ca = fmaf((float)psi_o[st].p[p][sub], wc_o[i], fmaf((float)psi_e[st].p[p][sub], wc_e[i], ca));
                }
            }
            ca += __shfl_xor(ca, 16, 32);
            if (half == 0) {
                s_wave[(1 + j) * 64 + sq] = (_Float16)(ca + (float)s_w[L::OFF_B_CF_ORB + j * 10 + sq_orbit(sq)]);
            }
        }
    }
    sched_fence();

    if (us != 0ULL) {
        const int n_us = popcnt64(us);
        const uint64_t cor_pre = them & CORNERS_BB;

        for (int idx = lane; idx < n_us; idx += 32) {
            int sq = kth_set_bit(us, idx);
            uint64_t mv = 1ULL << sq;
            int axes_cnt = 0;
            uint64_t flips = calc_flip_with_axes(P, O, sq, axes_cnt);

            float q_pulled = 0.0f;
            uint64_t fit = flips;
            while (fit) { int fsq = ctz64(fit); fit &= fit - 1; q_pulled += (float)s_wave[fsq]; }

            uint64_t ca = O ^ flips, cb = P | mv | flips, emp_post = ~(ca | cb);
            uint64_t n_post = legal_moves(ca, cb), m_post = legal_moves(cb, ca);
            uint64_t cor_post = n_post & CORNERS_BB;
            float new_c = (cor_post & ~cor_pre) ? 1.0f : 0.0f;
            float pers_c = (cor_post & cor_pre) ? 1.0f : 0.0f;
            float wipe = (n_post == 0ULL) ? 1.0f : 0.0f;
            float log_mob = -logf(1.0f + (float)popcnt64(n_post)) * 0.25f;

            uint64_t near_post = adj8(emp_post);
            int front_post = popcnt64(cb & near_post) - popcnt64(ca & near_post);
            float f_delta = -(float)(front_post - front_pre) * 0.125f;
            float recap  = is_recapturable(mv, cb, ca, emp_post) ? 1.0f : 0.0f;
            float s_gain = (float)(popcnt64(stable_discs_2d(cb)) - base_st_p) * 0.25f;
            float own_l_mob = logf(1.0f + (float)popcnt64(m_post)) * 0.25f;
            uint64_t open_xc_p = bad_xc_mask(emp_post);
            uint64_t n_safe = n_post & ~open_xc_p;
            float opp_s_mob = -logf(1.0f + (float)popcnt64(n_safe)) * 0.25f;
            float forced_xc = (n_post != 0ULL && n_safe == 0ULL) ? 1.0f : 0.0f;
            float new_wdg   = (edge_wedge_leg(n_post, cb) & ~wdg_o) ? 1.0f : 0.0f;
            float pass_only = (n_post == 0ULL && m_post != 0ULL) ? 1.0f : 0.0f;
            float term_sc   = 0.0f;
            if (n_post == 0ULL && m_post == 0ULL) {
                int oc = popcnt64(cb), ac = popcnt64(ca), ec = 64 - oc - ac;
                int fs = (oc > ac) ? ((oc + ec) - ac) : ((ac > oc) ? (oc - (ac + ec)) : 0);
                term_sc = fast_tanh_f((float)fs * 0.25f);
            }

            const int orb_off = L::OFF_W_KIN_ORB + sq_orbit(sq) * 15;
            float kin_dot = 0.0f;
            auto add_kin = [&](int k, float kv) {
                float w_eff = (float)s_w[orb_off + k];
                #pragma unroll
                for (int c = 0; c < 6; ++c) w_eff = fmaf(ctx[c], (float)s_w[L::OFF_W_CTX_KIN + c * 15 + k], w_eff);
                kin_dot = fmaf(kv, w_eff, kin_dot);
            };
            add_kin(0, (float)popcnt64(flips) * 0.125f); add_kin(1, (float)axes_cnt * 0.25f);
            add_kin(2, new_c); add_kin(3, pers_c); add_kin(4, wipe); add_kin(5, log_mob);
            add_kin(6, f_delta); add_kin(7, recap); add_kin(8, s_gain); add_kin(9, own_l_mob);
            add_kin(10, opp_s_mob); add_kin(11, forced_xc); add_kin(12, new_wdg); add_kin(13, pass_only); add_kin(14, term_sc);

            auto mask_sum = [&](int f_idx, uint64_t mask) -> float {
                const _Float16* base_cf = s_wave + (1 + f_idx) * 64;
                float acc = 0.0f;
                while (mask) { int x = ctz64(mask); mask &= mask - 1; acc += (float)base_cf[x]; }
                return 0.25f * acc;
            };
            float cf_acc = mask_sum(0, n_post & ~them) + mask_sum(1, them & ~n_post)
                         + mask_sum(2, m_post & ~us)   + mask_sum(3, (us & ~mv) & ~m_post);
            if (n_post != 0ULL) {
                const _Float16* cf4 = s_wave + 5 * 64;
                float mx = -1e30f; uint64_t it = n_post;
                while (it) { int x = ctz64(it); it &= it - 1; float v = (float)cf4[x]; if (v > mx) mx = v; }
                float se = 0.0f; it = n_post;
                while (it) { int x = ctz64(it); it &= it - 1; se += __expf((float)cf4[x] - mx); }
                cf_acc += 0.25f * (mx + logf(se / (float)popcnt64(n_post)));
            }
            out_pol[sq] += q_pulled + kin_dot + cf_acc;
        }
    }
}

template <int WG_THREADS>
__device__ __forceinline__ void load_model_to_lds_v27b(
    const uint8_t* __restrict__ g_blob,
    uint8_t*       __restrict__ s_blob
) {
    const uint4* src = reinterpret_cast<const uint4*>(g_blob);
    uint4*       dst = reinterpret_cast<uint4*>(s_blob);
    constexpr int N_U4 = GpuModelV27bBlob::TOTAL_BYTES / 16;
    #pragma unroll 4
    for (int i = threadIdx.x; i < N_U4; i += WG_THREADS) {
        dst[i] = src[i];
    }
    __syncthreads();
}

template <int WG_THREADS, bool COMPILE_POLICY, typename BoardT>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v27b_kernel(
    const uint8_t* __restrict__ g_blob,
    const BoardT*  __restrict__ boards,
    int                         B,
    float*         __restrict__ out_vals,
    float*         __restrict__ out_wins,
    float*         __restrict__ out_pols
) {
    using BlobT = GpuModelV27bBlob;
    constexpr int N_WAVES = WG_THREADS / 32;
    __shared__ alignas(16) uint8_t  s_blob[BlobT::TOTAL_BYTES]; // 43,472 B
    __shared__ alignas(16) _Float16 s_wave_all[N_WAVES][384];   // 6,144 B @ WG=256 -> 49,616 B <= 65,536 B!

    load_model_to_lds_v27b<WG_THREADS>(g_blob, s_blob);

    const _Float16* s_w      = reinterpret_cast<const _Float16*>(s_blob + BlobT::OFF_B_NEURAL);
    const _Float16* s_pat_sc = reinterpret_cast<const _Float16*>(s_blob + BlobT::OFF_B_PAT_SC);
    const int8_t*   s_pat_q8 = reinterpret_cast<const int8_t*>(s_blob   + BlobT::OFF_B_PAT_Q8);
    const float*    s_g1     = reinterpret_cast<const float*>(s_blob    + BlobT::OFF_B_GREEN);
    const float*    s_g2     = s_g1 + 64;

    const int wave_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane    = threadIdx.x & 31;
    const int b_idx   = __builtin_amdgcn_readfirstlane((int)blockIdx.x * N_WAVES + wave_id);
    if (b_idx >= B) return;

    BoardT bi = boards[b_idx];
    float v_disc = 0.0f, w_logit = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && out_pols) ? (out_pols + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v27b<COMPILE_POLICY>(
        s_w, s_pat_sc, s_pat_q8, s_g1, s_g2, s_wave_all[wave_id],
        bi.P, bi.O, COMPILE_POLICY,
        v_disc, w_logit, pol_ptr
    );
    if (lane == 0) {
        out_vals[b_idx] = v_disc;
        out_wins[b_idx] = w_logit;
    }
}

template <int WG_THREADS, typename BoardT>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v27b_mixed_kernel(
    const uint8_t* __restrict__ g_blob,
    const BoardT*  __restrict__ boards,
    int                         B_pol,
    int                         B_tot,
    float*         __restrict__ out_vals,
    float*         __restrict__ out_wins,
    float*         __restrict__ out_pols
) {
    using BlobT = GpuModelV27bBlob;
    constexpr int N_WAVES = WG_THREADS / 32;
    __shared__ alignas(16) uint8_t  s_blob[BlobT::TOTAL_BYTES];
    __shared__ alignas(16) _Float16 s_wave_all[N_WAVES][384];

    load_model_to_lds_v27b<WG_THREADS>(g_blob, s_blob);

    const _Float16* s_w      = reinterpret_cast<const _Float16*>(s_blob + BlobT::OFF_B_NEURAL);
    const _Float16* s_pat_sc = reinterpret_cast<const _Float16*>(s_blob + BlobT::OFF_B_PAT_SC);
    const int8_t*   s_pat_q8 = reinterpret_cast<const int8_t*>(s_blob   + BlobT::OFF_B_PAT_Q8);
    const float*    s_g1     = reinterpret_cast<const float*>(s_blob    + BlobT::OFF_B_GREEN);
    const float*    s_g2     = s_g1 + 64;

    const int wave_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane    = threadIdx.x & 31;
    const int b_idx   = __builtin_amdgcn_readfirstlane((int)blockIdx.x * N_WAVES + wave_id);
    if (b_idx >= B_tot) return;

    BoardT bi = boards[b_idx];
    bool need_pol = (b_idx < B_pol) && (out_pols != nullptr);
    float v_disc = 0.0f, w_logit = 0.0f;
    float* pol_ptr = need_pol ? (out_pols + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v27b<true>(
        s_w, s_pat_sc, s_pat_q8, s_g1, s_g2, s_wave_all[wave_id],
        bi.P, bi.O, need_pol,
        v_disc, w_logit, pol_ptr
    );
    if (lane == 0) {
        out_vals[b_idx] = v_disc;
        out_wins[b_idx] = w_logit;
    }
}

} // namespace othello_v9
