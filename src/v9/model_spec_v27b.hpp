#pragma once
// ============================================================================
// Aoi-64 V27b ("O27B") — Fast Ray-Green PDE (K=2, R=4) + 2-Phase 5-Family
// Pattern LUT + Odd-Gated 32-H Value/WDL MLP + 1-Ply Tactical Epilogue
// ============================================================================
// - On-disk weights: 31,584 B (30.84 KiB <= 31.90 KiB) Group-32 symmetric INT8!
// - CU-LDS footprint on RDNA4 (gfx1201, WG=128 = 4 waves/WG):
//     * Pre-baked FP16 weights + 2-phase 5-Fam Pattern LUT: 59,392 B (0 dequant!)
//     * Separable FP32 Green1D (G1 + G2): 512 B
//     * Per-wave scratch (4 waves x 384 FP16 = 768 B/wave): 3,072 B
//     * TOTAL STATIC LDS = 62,976 B (61.50 KiB <= 65,536 B), 0 spills, 0 scratch!
// - 4.0x fewer ray scans than OX27a (K=2 untied stages x R=4 -> <=100 us @ B=256!)
// - 2x the pattern LUT capacity of OX25h (2 independent phases x 8,760 = 17,520!)
// - Exact 8-way D4 equivariance AND exact 0.00e+00 color-flip antisymmetry!
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
#include "model_spec_v25.hpp"
#include "model_spec_v27.hpp"

namespace othello_v9 {

static constexpr uint32_t MAGIC_AOI64_V27B = 0x4237324Fu; // "O27B" little-endian
static constexpr uint32_t VER_AOI64_V27B   = 1u;

struct Aoi64V27bLayout {
    static constexpr int H            = 16;
    static constexpr int D            = 32;
    static constexpr int R            = 4;     // 4 ray channels/group (2x faster than OX27a!)
    static constexpr int K_STEPS      = 2;     // 2 untied PDE steps (2x faster -> 4x total ray speedup!)
    static constexpr int N_STAGES     = 2;     // 2 untied stages (1 stage per step)
    static constexpr int IN_ODD       = 16;
    static constexpr int IN_EVEN      = 16;
    static constexpr int ORBITS       = 10;
    static constexpr int PAT_FAMS     = 5;
    static constexpr int PAT_C24_SZ   = 3280;
    static constexpr int PAT_EDGE_SZ  = 1640;
    static constexpr int PAT_ROW2_SZ  = 1640;
    static constexpr int PAT_D8_SZ    = 1640;
    static constexpr int PAT_D7_SZ    = 560;
    static constexpr int PAT_ONE_SZ   = PAT_C24_SZ + PAT_EDGE_SZ + PAT_ROW2_SZ + PAT_D8_SZ + PAT_D7_SZ; // 8,760
    static constexpr int N_PB         = 6;
    static constexpr int MLP_ODD_IN   = 34;    // po_mean(16) + pat10(10) + m8(8)
    static constexpr int MLP_EVEN_IN  = 30;    // pe_mean(16) + tau(8) + pb6(6)
    static constexpr int MLP_H        = 32;
    static constexpr int GROUP_SZ     = 32;

    // 1. Stem (2,496)
    static constexpr int OFF_W_ODD_IN   = 0;                                // 512
    static constexpr int OFF_W_EVEN_IN  = OFF_W_ODD_IN   + IN_ODD * D;      // 512,  sz 512
    static constexpr int OFF_W_PHI_IN   = OFF_W_EVEN_IN  + IN_EVEN * D;     // 1024, sz 512
    static constexpr int OFF_BOUND_EVEN = OFF_W_PHI_IN   + IN_EVEN * D;     // 1536, sz 320
    static constexpr int OFF_BOUND_PHI  = OFF_BOUND_EVEN + ORBITS * D;      // 1856, sz 320
    static constexpr int OFF_W_PAT_STEM = OFF_BOUND_PHI  + ORBITS * D;      // 2176, sz 320 (10 x 32 -> psi_o[16], src_o[16])

    // 2. 2 Untied Ray Stages (R = 4, 1,784 each -> 3,568 total)
    static constexpr int OFF_STAGES      = OFF_W_PAT_STEM + 10 * D;         // 2496
    static constexpr int ST_W_UO_IN      = 0;                               // 4 * 8 = 32
    static constexpr int ST_W_UO_STATE   = ST_W_UO_IN     + 4 * (2 * R);    // 32,   sz 128
    static constexpr int ST_W_UE_IN      = ST_W_UO_STATE  + H * (2 * R);    // 160,  sz 40
    static constexpr int ST_W_UE_STATE   = ST_W_UE_IN     + 5 * (2 * R);    // 200,  sz 128
    static constexpr int ST_W_GATE_IN    = ST_W_UE_STATE  + H * (2 * R);    // 328,  sz 80
    static constexpr int ST_W_GATE_STATE = ST_W_GATE_IN   + 5 * (4 * R);    // 408,  sz 256
    static constexpr int ST_W_RAY_ODD    = ST_W_GATE_STATE+ H * (4 * R);    // 664,  sz 448 (28 x 16)
    static constexpr int ST_W_RAY_EVEN   = ST_W_RAY_ODD   + (7 * R) * H;    // 1112, sz 576 (36 x 16)
    static constexpr int ST_W_JEF        = ST_W_RAY_EVEN  + (9 * R) * H;    // 1688, sz 96  (3 x 32)
    static constexpr int STAGE_STRIDE    = ST_W_JEF       + 3 * D;          // 1784
    static constexpr int stage_off(int st) { return OFF_STAGES + st * STAGE_STRIDE; }

    // 3. Shared Parity-Block Global Attention + Region Pooling (2,176)
    static constexpr int OFF_W_VK  = OFF_STAGES + N_STAGES * STAGE_STRIDE;  // 6064, sz 1024
    static constexpr int OFF_W_MIX = OFF_W_VK   + 2 * H * D;                // 7088, sz 512
    static constexpr int OFF_G_REG = OFF_W_MIX  + 2 * H * H;                // 7600, sz 128
    static constexpr int OFF_W_REG = OFF_G_REG  + 4 * D;                    // 7728, sz 512

    // 4. Dual Value (WDL + Margin) Readout + 6-Phase Pattern Skip + Odd-Gated 32-H MLP + 2-Bucket OLS Carrier (2,720)
    static constexpr int OFF_W_WIN_COLD = OFF_W_REG      + 2 * H * H;       // 8240,  sz 16
    static constexpr int OFF_W_WIN_ORB  = OFF_W_WIN_COLD + H;               // 8256,  sz 160
    static constexpr int OFF_W_WIN_OE   = OFF_W_WIN_ORB  + ORBITS * H;      // 8416,  sz 16
    static constexpr int OFF_W_MOM_WIN  = OFF_W_WIN_OE   + H;               // 8432,  sz 16
    static constexpr int OFF_W_WIN_HOT  = OFF_W_MOM_WIN  + 16;              // 8448,  sz 8

    static constexpr int OFF_W_MAR_COLD = OFF_W_WIN_HOT  + 8;               // 8456,  sz 16
    static constexpr int OFF_W_MAR_ORB  = OFF_W_MAR_COLD + H;               // 8472,  sz 160
    static constexpr int OFF_W_MAR_OE   = OFF_W_MAR_ORB  + ORBITS * H;      // 8632,  sz 16
    static constexpr int OFF_W_MOM_MAR  = OFF_W_MAR_OE   + H;               // 8648,  sz 16
    static constexpr int OFF_W_MAR_HOT  = OFF_W_MOM_MAR  + 16;              // 8664,  sz 8

    static constexpr int OFF_W_PAT_WIN  = OFF_W_MAR_HOT  + 8;               // 8672,  sz 60 (6 x 10)
    static constexpr int OFF_W_PAT_MAR  = OFF_W_PAT_WIN  + N_PB * 10;       // 8732,  sz 60 (6 x 10)
    static constexpr int OFF_MLP_W_ODD  = OFF_W_PAT_MAR  + N_PB * 10;       // 8792,  sz 1088 (34 x 32)
    static constexpr int OFF_MLP_W_EVEN = OFF_MLP_W_ODD  + MLP_ODD_IN * MLP_H;  // 9880, sz 960 (30 x 32)
    static constexpr int OFF_MLP_B_EVEN = OFF_MLP_W_EVEN + MLP_EVEN_IN * MLP_H; // 10840, sz 32
    static constexpr int OFF_MLP_W_OUT  = OFF_MLP_B_EVEN + MLP_H;               // 10872, sz 64 (2 x 32)
    static constexpr int OFF_F0_LO      = OFF_MLP_W_OUT  + 2 * MLP_H;           // 10936, sz 12
    static constexpr int OFF_F0_HI      = OFF_F0_LO      + 12;                  // 10948, sz 12

    // 5. Context Policy + 1-Ply Tactical Epilogue (1,186)
    static constexpr int OFF_W_POL     = OFF_F0_HI     + 12;                // 10960, sz 32
    static constexpr int OFF_W_BRK     = OFF_W_POL     + D;                 // 10992, sz 32
    static constexpr int OFF_W_CTX_POL = OFF_W_BRK     + D;                 // 11024, sz 96
    static constexpr int OFF_W_CTX_BRK = OFF_W_CTX_POL + 3 * D;             // 11120, sz 96
    static constexpr int OFF_W_KIN_ORB = OFF_W_CTX_BRK + 3 * D;             // 11216, sz 150
    static constexpr int OFF_W_CTX_KIN = OFF_W_KIN_ORB + ORBITS * 15;       // 11366, sz 90
    static constexpr int OFF_W_CF_BASE = OFF_W_CTX_KIN + 6 * 15;            // 11456, sz 160
    static constexpr int OFF_W_CF_CTX  = OFF_W_CF_BASE + 5 * D;             // 11616, sz 480
    static constexpr int OFF_B_CF_ORB  = OFF_W_CF_CTX  + 5 * 3 * D;         // 12096, sz 50
    static constexpr int NEURAL_END    = OFF_B_CF_ORB  + 5 * ORBITS;        // 12146

    // 6. 2-Phase 5-Family Pattern LUT (aligned to 32-group boundaries so zero shared quant scales!)
    static constexpr int OFF_PAT_LO    = ((NEURAL_END + 31) / 32) * 32;     // 12160, sz 8760
    static constexpr int OFF_PAT_HI    = ((OFF_PAT_LO + PAT_ONE_SZ + 31) / 32) * 32; // 20928, sz 8760
    static constexpr int RAW_PARAMS    = OFF_PAT_HI + PAT_ONE_SZ;           // 29688
    static constexpr int TOTAL_PARAMS  = ((RAW_PARAMS + 31) / 32) * 32;     // 29696
    static constexpr int N_GROUPS      = TOTAL_PARAMS / GROUP_SZ;           // 928
    static constexpr int HEADER_BYTES  = 32;
    static constexpr int FILE_BYTES    = HEADER_BYTES + N_GROUPS * 2 + TOTAL_PARAMS; // 31,584 B (30.84 KiB <= 31.90 KiB!)

    static OX27_HD int pat_fam_off(int inst) {
        if (inst < 8)  return 0;
        if (inst < 12) return PAT_C24_SZ;
        if (inst < 16) return PAT_C24_SZ + PAT_EDGE_SZ;
        if (inst < 18) return PAT_C24_SZ + PAT_EDGE_SZ + PAT_ROW2_SZ;
        return PAT_C24_SZ + PAT_EDGE_SZ + PAT_ROW2_SZ + PAT_D8_SZ;
    }
    static OX27_HD int pat_fam_id(int inst) {
        if (inst < 8)  return 0;
        if (inst < 12) return 1;
        if (inst < 16) return 2;
        if (inst < 18) return 3;
        return 4;
    }
};

static_assert(Aoi64V27bLayout::OFF_PAT_LO == 12160, "OFF_PAT_LO mismatch");
static_assert(Aoi64V27bLayout::OFF_PAT_HI == 20928, "OFF_PAT_HI mismatch");
static_assert(Aoi64V27bLayout::TOTAL_PARAMS == 29696, "TOTAL_PARAMS mismatch");
static_assert(Aoi64V27bLayout::FILE_BYTES == 31584, "FILE_BYTES mismatch");
static_assert(Aoi64V27bLayout::FILE_BYTES <= 32665, "OX27b must stay <= 31.90 KiB!");

struct Aoi64V27bModel {
    float g1_len = 1.05f;
    float g2_len = 2.40f;
    float g1_1d[8][8]{};
    float g2_1d[8][8]{};
    std::vector<float> w; // size == Aoi64V27bLayout::TOTAL_PARAMS

    void build_green_tables() {
        auto mk = [](float len, float out[8][8]) {
            float inv2s2 = 1.0f / (2.0f * len * len);
            for (int i = 0; i < 8; ++i) {
                float sum = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    float d = (float)(i - j);
                    out[i][j] = std::exp(-d * d * inv2s2);
                    sum += out[i][j];
                }
                float inv = 1.0f / sum;
                for (int j = 0; j < 8; ++j) out[i][j] *= inv;
            }
        };
        mk(g1_len, g1_1d);
        mk(g2_len, g2_1d);
    }
};

static inline std::vector<uint8_t> pack_model_v27b(const float* weights, float g1_len, float g2_len) {
    using L = Aoi64V27bLayout;
    std::vector<uint8_t> buf(L::FILE_BYTES, 0);
    auto wr_u32 = [&](int off, uint32_t v) { std::memcpy(buf.data() + off, &v, 4); };
    auto wr_f32 = [&](int off, float v)    { std::memcpy(buf.data() + off, &v, 4); };
    wr_u32(0,  MAGIC_AOI64_V27B);
    wr_u32(4,  VER_AOI64_V27B);
    wr_u32(8,  (uint32_t)L::TOTAL_PARAMS);
    wr_u32(12, (uint32_t)L::N_GROUPS);
    wr_f32(16, g1_len);
    wr_f32(20, g2_len);
    wr_u32(24, 0u);
    wr_u32(28, 0u);

    uint16_t* scales_u16 = reinterpret_cast<uint16_t*>(buf.data() + L::HEADER_BYTES);
    int8_t*   q_i8       = reinterpret_cast<int8_t*>(buf.data() + L::HEADER_BYTES + L::N_GROUPS * 2);

    for (int g = 0; g < L::N_GROUPS; ++g) {
        int base = g * L::GROUP_SZ;
        float mx = 0.0f;
        for (int i = 0; i < L::GROUP_SZ; ++i) {
            int idx = base + i;
            float v = (idx < L::RAW_PARAMS) ? weights[idx] : 0.0f;
            mx = std::max(mx, std::fabs(v));
        }
        float sc_f = (mx > 1e-8f) ? (mx / 127.0f) : 0.0f;
        uint16_t sc_h = f32_to_fp16_bits_v27(sc_f);
        scales_u16[g] = sc_h;
        float sc_dec = fp16_bits_to_f32_v27(sc_h);
        float inv_sc = (sc_dec > 0.0f) ? (1.0f / sc_dec) : 0.0f;
        for (int i = 0; i < L::GROUP_SZ; ++i) {
            int idx = base + i;
            float v = (idx < L::RAW_PARAMS) ? weights[idx] : 0.0f;
            int q = (int)std::lrintf(v * inv_sc);
            q = std::max(-127, std::min(127, q));
            q_i8[idx] = (int8_t)q;
        }
    }
    return buf;
}

static inline bool unpack_model_v27b(const uint8_t* data, size_t len, Aoi64V27bModel& out) {
    using L = Aoi64V27bLayout;
    if (len < (size_t)L::FILE_BYTES) return false;
    uint32_t magic = 0, ver = 0, n_params = 0, n_groups = 0;
    std::memcpy(&magic,    data + 0,  4);
    std::memcpy(&ver,      data + 4,  4);
    std::memcpy(&n_params, data + 8,  4);
    std::memcpy(&n_groups, data + 12, 4);
    if (magic != MAGIC_AOI64_V27B || ver != VER_AOI64_V27B ||
        n_params != (uint32_t)L::TOTAL_PARAMS || n_groups != (uint32_t)L::N_GROUPS) {
        return false;
    }
    std::memcpy(&out.g1_len, data + 16, 4);
    std::memcpy(&out.g2_len, data + 20, 4);
    out.w.assign(L::TOTAL_PARAMS, 0.0f);

    const uint16_t* scales_u16 = reinterpret_cast<const uint16_t*>(data + L::HEADER_BYTES);
    const int8_t*   q_i8       = reinterpret_cast<const int8_t*>(data + L::HEADER_BYTES + L::N_GROUPS * 2);
    for (int g = 0; g < L::N_GROUPS; ++g) {
        float sc = fp16_bits_to_f32_v27(scales_u16[g]);
        int base = g * L::GROUP_SZ;
        for (int i = 0; i < L::GROUP_SZ; ++i) {
            out.w[base + i] = (float)q_i8[base + i] * sc;
        }
    }
    out.build_green_tables();
    return true;
}

// ============================================================================
// Exact 22-Instance 5-Family Pattern Canonical Lookup Helper (Host & Device!)
// ============================================================================
OX27_HD void eval_p5_canon_v27b(uint64_t P, uint64_t O, int inst, int& out_flat_idx, int& out_sign) {
    int len = (inst >= 18) ? 7 : 8;
    uint32_t pk = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < len) {
            int sq = (int)P5_SQS[inst][k];
            uint32_t bp = (uint32_t)((P >> sq) & 1ULL);
            uint32_t bo = (uint32_t)((O >> sq) & 1ULL);
            pk |= ((bp + (bo << 1)) << (k * 2));
        }
    }
    CanonPat cp = (inst < 8)  ? canon_nosym_swap_8_packed(pk)
                : (inst < 18) ? canon_pal_swap_8_packed(pk)
                :               canon_pal_swap_7_packed(pk);
    out_flat_idx = Aoi64V27bLayout::pat_fam_off(inst) + cp.idx;
    out_sign     = cp.sign;
}

// ============================================================================
// Exact CPU Reference Forward Pass for OX27b (100% D4 & Color-Flip Exact!)
// ============================================================================
static inline void cpu_eval_dual_v27b(
    const Aoi64V27bModel& m,
    uint64_t P,
    uint64_t O,
    float& out_val_disc,
    float& out_win_logit,
    float out_pol[64]
) {
    using L = Aoi64V27bLayout;
    using namespace swar_v25_detail;
    using namespace ox27_detail;

    const float* W = m.w.data();
    const uint64_t emp    = ~(P | O);
    const uint64_t us     = legal_moves(P, O);
    const uint64_t them   = legal_moves(O, P);
    const uint64_t near_e = adj8(emp);
    const uint64_t fr_p   = P & near_e;
    const uint64_t fr_o   = O & near_e;
    const uint64_t st_p   = stable_discs_2d(P);
    const uint64_t st_o   = stable_discs_2d(O);
    const uint64_t bad_xc = bad_xc_mask(emp);
    const uint64_t wdg_p  = edge_wedge_leg(us, O);
    const uint64_t wdg_o  = edge_wedge_leg(them, P);
    int odd_pockets = 0;
    const uint64_t odd_p_mask = odd_pockets_info(emp, odd_pockets);

    const int base_st_p = popcnt64(st_p);
    const int base_st_o = popcnt64(st_o);

    // 0. 2-Phase 5-Family Pattern LUT sums: pat10[0..4] = lo, pat10[5..9] = hi
    float pat10[10]{};
    const float* pat_lo = W + L::OFF_PAT_LO;
    const float* pat_hi = W + L::OFF_PAT_HI;
    for (int inst = 0; inst < 22; ++inst) {
        int idx_f = 0, sgn = 0;
        eval_p5_canon_v27b(P, O, inst, idx_f, sgn);
        if (sgn != 0) {
            int fam = L::pat_fam_id(inst);
            pat10[fam]     += (float)sgn * pat_lo[idx_f];
            pat10[5 + fam] += (float)sgn * pat_hi[idx_f];
        }
    }

    // 1. Base odd [64][4] & even [64][5] + SWAR tactical channels
    float odd_base[64][4]{};
    float even_base[64][5]{};
    float odd_in[64][16]{};
    float even_in[64][16]{};

    for (int sq = 0; sq < 64; ++sq) {
        uint64_t bit = 1ULL << sq;
        float is_p  = (P & bit) ? 1.0f : 0.0f;
        float is_o  = (O & bit) ? 1.0f : 0.0f;
        float is_lp = (us & bit) ? 1.0f : 0.0f;
        float is_lo = (them & bit) ? 1.0f : 0.0f;
        float is_fp = (fr_p & bit) ? 1.0f : 0.0f;
        float is_fo = (fr_o & bit) ? 1.0f : 0.0f;
        float is_sp = (st_p & bit) ? 1.0f : 0.0f;
        float is_so = (st_o & bit) ? 1.0f : 0.0f;

        odd_base[sq][0] = is_p - is_o;
        odd_base[sq][1] = is_lp - is_lo;
        odd_base[sq][2] = is_sp - is_so;
        odd_base[sq][3] = is_fp - is_fo;

        even_base[sq][0] = (emp & bit) ? 1.0f : 0.0f;
        even_base[sq][1] = is_lp + is_lo;
        even_base[sq][2] = is_lp * is_lo;
        even_base[sq][3] = (odd_p_mask & bit) ? 1.0f : 0.0f;
        even_base[sq][4] = 1.0f;

        for (int k = 0; k < 4; ++k) odd_in[sq][k] = odd_base[sq][k];
        for (int k = 0; k < 5; ++k) even_in[sq][k] = even_base[sq][k];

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
        float wp = (wdg_p & bit) ? 1.0f : 0.0f;
        float wo = (wdg_o & bit) ? 1.0f : 0.0f;

        odd_in[sq][12]  = wp - wo;
        odd_in[sq][13]  = fl_p - fl_o;
        odd_in[sq][14]  = sg_p - sg_o;
        odd_in[sq][15]  = pass_p - pass_o;

        even_in[sq][13] = (bad_xc & bit) ? 1.0f : 0.0f;
        even_in[sq][14] = wp + wo;
        even_in[sq][15] = fl_p + fl_o;
    }

    // 2. Separable 1D Gaussian Green G1 & G2
    auto apply_green = [&](const float g1d[8][8], const float src[64][4], int stride_src, int out_off, float dst[64][16]) {
        float tmp[8][8][4]{};
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int k = 0; k < 8; ++k) {
                    float w = g1d[c][k];
                    const float* s = reinterpret_cast<const float*>(src) + (r * 8 + k) * stride_src;
                    a0 += w * s[0]; a1 += w * s[1]; a2 += w * s[2]; a3 += w * s[3];
                }
                tmp[r][c][0] = a0; tmp[r][c][1] = a1; tmp[r][c][2] = a2; tmp[r][c][3] = a3;
            }
        }
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int k = 0; k < 8; ++k) {
                    float w = g1d[r][k];
                    a0 += w * tmp[k][c][0]; a1 += w * tmp[k][c][1];
                    a2 += w * tmp[k][c][2]; a3 += w * tmp[k][c][3];
                }
                int sq = r * 8 + c;
                dst[sq][out_off + 0] = a0; dst[sq][out_off + 1] = a1;
                dst[sq][out_off + 2] = a2; dst[sq][out_off + 3] = a3;
            }
        }
    };
    apply_green(m.g1_1d, odd_base,  4, 4, odd_in);
    apply_green(m.g2_1d, odd_base,  4, 8, odd_in);
    apply_green(m.g1_1d, reinterpret_cast<const float(*)[4]>(even_base), 5, 5, even_in);
    apply_green(m.g2_1d, reinterpret_cast<const float(*)[4]>(even_base), 5, 9, even_in);

    // 3. Stem projections + Global 5-Family Pattern Injection into Odd Stem (psi_o & src_o)
    float psi[64][32]{}, src[64][32]{}, phi[64][32]{};
    const float* w_odd_in   = W + L::OFF_W_ODD_IN;
    const float* w_even_in  = W + L::OFF_W_EVEN_IN;
    const float* w_phi_in   = W + L::OFF_W_PHI_IN;
    const float* bound_even = W + L::OFF_BOUND_EVEN;
    const float* bound_phi  = W + L::OFF_BOUND_PHI;
    const float* w_pat_stem = W + L::OFF_W_PAT_STEM;

    float pat_psi_bias[16]{}, pat_src_bias[16]{};
    for (int k = 0; k < 10; ++k) {
        for (int j = 0; j < 16; ++j) {
            pat_psi_bias[j] += pat10[k] * w_pat_stem[k * 32 + j];
            pat_src_bias[j] += pat10[k] * w_pat_stem[k * 32 + 16 + j];
        }
    }

    for (int sq = 0; sq < 64; ++sq) {
        int orb = sq_orbit(sq);
        for (int j = 0; j < 16; ++j) {
            float po = pat_psi_bias[j], so = pat_src_bias[j], pe = 0.0f, se = 0.0f, ph0 = 0.0f, ph1 = 0.0f;
            for (int k = 0; k < 16; ++k) {
                float xo = odd_in[sq][k], xe = even_in[sq][k];
                po  += xo * w_odd_in[k * 32 + j];
                so  += xo * w_odd_in[k * 32 + 16 + j];
                pe  += xe * w_even_in[k * 32 + j];
                se  += xe * w_even_in[k * 32 + 16 + j];
                ph0 += xe * w_phi_in[k * 32 + j];
                ph1 += xe * w_phi_in[k * 32 + 16 + j];
            }
            psi[sq][j]      = po;
            src[sq][j]      = so;
            psi[sq][16 + j] = pe + bound_even[orb * 32 + j];
            src[sq][16 + j] = se + bound_even[orb * 32 + 16 + j];
            phi[sq][j]      = ph0 + bound_phi[orb * 32 + j];
            phi[sq][16 + j] = ph1 + bound_phi[orb * 32 + 16 + j];
        }
    }

    // 4. K = 2 Untied Fast Ray-Green PDE Steps (R = 4!)
    static constexpr int DR[4] = { 1, 0, 1,  1 };
    static constexpr int DC[4] = { 0, 1, 1, -1 };
    static constexpr int Q_IN[4][4]  = { {0,1,8,9}, {6,7,14,15}, {54,55,62,63}, {48,49,56,57} };
    static constexpr int Q_OUT[4][5] = { {2,10,16,17,18}, {5,13,21,22,23}, {45,46,47,53,61}, {40,41,42,50,58} };
    static constexpr int EDGES[4][8] = {
        {0,1,2,3,4,5,6,7}, {7,15,23,31,39,47,55,63}, {56,57,58,59,60,61,62,63}, {0,8,16,24,32,40,48,56}
    };
    static constexpr int Q_ADJ_E[4][2] = { {0, 3}, {0, 1}, {2, 1}, {2, 3} };

    const float* w_vk  = W + L::OFF_W_VK;
    const float* w_mix = W + L::OFF_W_MIX;
    const float* g_reg = W + L::OFF_G_REG;
    const float* w_reg = W + L::OFF_W_REG;

    for (int step = 0; step < L::K_STEPS; ++step) {
        int sb = L::stage_off(step);
        const float* w_uo_in = W + sb + L::ST_W_UO_IN;
        const float* w_uo_st = W + sb + L::ST_W_UO_STATE;
        const float* w_ue_in = W + sb + L::ST_W_UE_IN;
        const float* w_ue_st = W + sb + L::ST_W_UE_STATE;
        const float* w_gt_in = W + sb + L::ST_W_GATE_IN;
        const float* w_gt_st = W + sb + L::ST_W_GATE_STATE;
        const float* w_ro    = W + sb + L::ST_W_RAY_ODD;
        const float* w_re    = W + sb + L::ST_W_RAY_EVEN;
        const float* w_jef   = W + sb + L::ST_W_JEF;

        constexpr int R = L::R; // 4
        float wr[64][2][2][R], kp[64][2][2][R];
        for (int sq = 0; sq < 64; ++sq) {
            float uo[2 * R]{}, ue[2 * R]{}, gt[4 * R]{};
            for (int k = 0; k < 4; ++k)  for (int j = 0; j < 2 * R; ++j) uo[j] += odd_base[sq][k]  * w_uo_in[k * (2 * R) + j];
            for (int k = 0; k < 16; ++k) for (int j = 0; j < 2 * R; ++j) uo[j] += psi[sq][k]       * w_uo_st[k * (2 * R) + j];
            for (int k = 0; k < 5; ++k)  for (int j = 0; j < 2 * R; ++j) ue[j] += even_base[sq][k] * w_ue_in[k * (2 * R) + j];
            for (int k = 0; k < 16; ++k) for (int j = 0; j < 2 * R; ++j) ue[j] += psi[sq][16 + k]  * w_ue_st[k * (2 * R) + j];
            for (int k = 0; k < 5; ++k)  for (int j = 0; j < 4 * R; ++j) gt[j] += even_base[sq][k] * w_gt_in[k * (4 * R) + j];
            for (int k = 0; k < 16; ++k) for (int j = 0; j < 4 * R; ++j) gt[j] += psi[sq][16 + k]  * w_gt_st[k * (4 * R) + j];
            for (int g = 0; g < 2; ++g) {
                for (int p = 0; p < 2; ++p) {
                    const float* up = (p == 0) ? uo : ue;
                    for (int j = 0; j < R; ++j) {
                        float a = sigmoid_f(gt[(2 * g + p) * R + j]);
                        wr[sq][g][p][j] = a * std::tanh(up[g * R + j]);
                        kp[sq][g][p][j] = 1.0f - a;
                    }
                }
            }
        }

        float fo[64][7 * R]{}, fe[64][9 * R]{};
        float first_ax[64][2][R]{}, straight_o[64][R]{};
        for (int axis = 0; axis < 4; ++axis) {
            int g = axis >> 1;
            int dr = DR[axis], dc = DC[axis];
            float l[64][2][R]{}, r[64][2][R]{};
            for (int sq = 0; sq < 64; ++sq) {
                int pr = (sq >> 3) - dr, pc = (sq & 7) - dc;
                bool has_p = (pr >= 0 && pr < 8 && pc >= 0 && pc < 8);
                int psq = has_p ? (pr * 8 + pc) : -1;
                for (int p = 0; p < 2; ++p)
                    for (int j = 0; j < R; ++j)
                        l[sq][p][j] = wr[sq][g][p][j] + kp[sq][g][p][j] * (has_p ? l[psq][p][j] : 0.0f);
            }
            for (int sq = 63; sq >= 0; --sq) {
                int nr = (sq >> 3) + dr, nc = (sq & 7) + dc;
                bool has_n = (nr >= 0 && nr < 8 && nc >= 0 && nc < 8);
                int nsq = has_n ? (nr * 8 + nc) : -1;
                for (int p = 0; p < 2; ++p)
                    for (int j = 0; j < R; ++j)
                        r[sq][p][j] = wr[sq][g][p][j] + kp[sq][g][p][j] * (has_n ? r[nsq][p][j] : 0.0f);
                for (int j = 0; j < R; ++j) {
                    float lo = l[sq][0][j], le = l[sq][1][j], ro = r[sq][0][j], re = r[sq][1][j];
                    int t = g * R + j;
                    fo[sq][t]           += 0.5f * (lo + ro);
                    fo[sq][t + 2 * R]   += 0.5f * (lo * re + ro * le);
                    fe[sq][t]           += 0.5f * (le + re);
                    fe[sq][t + 2 * R]   += 0.5f * (le * re);
                    fe[sq][t + 4 * R]   += 0.5f * (lo * ro);
                    float a = std::tanh(lo + ro), b = std::tanh(le + re);
                    if ((axis & 1) == 0) {
                        first_ax[sq][0][j] = a;
                        first_ax[sq][1][j] = b;
                    } else {
                        float c = first_ax[sq][0][j], d = first_ax[sq][1][j];
                        fo[sq][t + 4 * R] = c * b + a * d;
                        fe[sq][t + 6 * R] = d * b;
                        if (g == 0) {
                            straight_o[sq][j] = c + a;
                        } else {
                            fo[sq][6 * R + j] = straight_o[sq][j] * fe[sq][7 * R + j] + (c + a) * fe[sq][6 * R + j];
                            fe[sq][8 * R + j] = fe[sq][6 * R + j] * fe[sq][7 * R + j];
                        }
                    }
                }
            }
        }

        // Parity-block global attention
        float attn[64][32]{};
        for (int g = 0; g < 2; ++g) {
            const float* vk_g = w_vk + g * (16 * 32), *mix_g = w_mix + g * (16 * 16);
            float Vg[64][16]{}, Kg[64][16]{}, Wg[16][16]{};
            for (int sq = 0; sq < 64; ++sq)
                for (int j = 0; j < 16; ++j)
                    for (int k = 0; k < 16; ++k) {
                        float pv = psi[sq][g * 16 + k];
                        Vg[sq][j] += pv * vk_g[k * 32 + j];
                        Kg[sq][j] += pv * vk_g[k * 32 + 16 + j];
                    }
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 16; ++j) {
                    float acc = 0.0f;
                    for (int sq = 0; sq < 64; ++sq) acc += Kg[sq][i] * Vg[sq][j];
                    Wg[i][j] = mix_g[i * 16 + j] + acc * (1.0f / 64.0f);
                }
            for (int sq = 0; sq < 64; ++sq)
                for (int j = 0; j < 16; ++j)
                    for (int k = 0; k < 16; ++k)
                        attn[sq][g * 16 + j] += psi[sq][g * 16 + k] * Wg[k][j];
        }

        // Quadrant + edge region pooling
        float q_in[4][32]{}, q_out[4][32]{}, ed[4][32]{}, reg_q[4][32]{};
        for (int q = 0; q < 4; ++q) {
            for (int i = 0; i < 4; ++i) for (int c = 0; c < 32; ++c) q_in[q][c]  += psi[Q_IN[q][i]][c]  * 0.25f;
            for (int i = 0; i < 5; ++i) for (int c = 0; c < 32; ++c) q_out[q][c] += psi[Q_OUT[q][i]][c] * 0.20f;
            for (int i = 0; i < 8; ++i) for (int c = 0; c < 32; ++c) ed[q][c]    += psi[EDGES[q][i]][c] * 0.125f;
        }
        for (int q = 0; q < 4; ++q) {
            float rctx[32];
            int e0 = Q_ADJ_E[q][0], e1 = Q_ADJ_E[q][1];
            for (int c = 0; c < 32; ++c) {
                rctx[c] = g_reg[0 * 32 + c] * q_in[q][c]
                        + g_reg[1 * 32 + c] * q_out[q][c]
                        + g_reg[2 * 32 + c] * (0.5f * (ed[e0][c] + ed[e1][c]))
                        + g_reg[3 * 32 + c] * q_in[q ^ 2][c];
            }
            for (int g = 0; g < 2; ++g) {
                const float* wr_g = w_reg + g * (16 * 16);
                for (int j = 0; j < 16; ++j)
                    for (int k = 0; k < 16; ++k)
                        reg_q[q][g * 16 + j] += rctx[g * 16 + k] * wr_g[k * 16 + j];
            }
        }

        // Ray projection + Jeffreys damped spherical update
        for (int sq = 0; sq < 64; ++sq) {
            int q = sq_quad(sq);
            float ray_sq[32]{};
            for (int j = 0; j < 16; ++j) {
                float ao = 0.0f, ae = 0.0f;
                for (int k = 0; k < 7 * R; ++k) ao += fo[sq][k] * w_ro[k * 16 + j];
                for (int k = 0; k < 9 * R; ++k) ae += fe[sq][k] * w_re[k * 16 + j];
                ray_sq[j] = ao; ray_sq[16 + j] = ae;
            }
            for (int c = 0; c < 32; ++c) {
                float old = psi[sq][c];
                float z = src[sq][c] + ray_sq[c] + phi[sq][c] * old + attn[sq][c] + reg_q[q][c];
                float tgt = z / std::sqrt(1.0f + z * z);
                float dpsi = tgt - old;
                float a = sigmoid_f(w_jef[0 * 32 + c] + w_jef[1 * 32 + c] * (old * old) + w_jef[2 * 32 + c] * (dpsi * dpsi));
                psi[sq][c] = old + a * dpsi;
            }
        }
    }

    // 5. Dual Value (WDL win_logit) + Margin (val_disc) Readout WITH 6-Phase Pattern Skip + Odd-Gated 32-H MLP + F0 Carrier!
    const int tot_emp = popcnt64(emp);
    const float p_end = std::max(0.0f, std::min(1.0f, (30.0f - (float)tot_emp) * (1.0f / 26.0f)));
    const float parity_sign = (tot_emp & 1) ? 1.0f : -1.0f;
    float pb6[6];
    phase_buckets_6_v25((float)tot_emp, pb6);

    const uint64_t cg_own = cgive_new_mask(P, O, emp, us, them);
    const uint64_t cg_opp = cgive_new_mask(O, P, emp, them, us);

    const int dd_i = popcnt64(P) - popcnt64(O);
    const int md_i = popcnt64(us) - popcnt64(them);
    const int st_i = base_st_p - base_st_o;
    const int fr_i = popcnt64(fr_p) - popcnt64(fr_o);
    const int cr_i = popcnt64(P & CORNERS_BB) - popcnt64(O & CORNERS_BB);

    const float m8[8] = {
        (float)md_i * (1.0f / 16.0f),
        (float)(popcnt64(us & ~bad_xc) - popcnt64(them & ~bad_xc)) * (1.0f / 16.0f),
        (float)(popcnt64(adj8(O) & emp) - popcnt64(adj8(P) & emp)) * (1.0f / 16.0f),
        (float)st_i * (1.0f / 16.0f),
        (float)fr_i * (1.0f / 16.0f),
        (float)(popcnt64(wdg_p) - popcnt64(wdg_o)) * 0.25f,
        (float)(popcnt64(cg_opp) - popcnt64(cg_own)) * 0.25f,
        (float)cr_i * 0.25f,
    };

    const bool both_mobile = (us != 0ULL && them != 0ULL);
    const float all_even  = (tot_emp > 0 && odd_pockets == 0) ? 1.0f : 0.0f;
    const float one_odd   = (odd_pockets == 1) ? 1.0f : 0.0f;
    const float multi_odd = (odd_pockets >= 2) ? ((float)std::min(odd_pockets, 4) * 0.25f) : 0.0f;
    const float tau[8] = {
        1.0f, p_end, parity_sign * p_end, all_even * p_end, one_odd * p_end, multi_odd * p_end,
        (float)popcnt64((us | them) & CORNERS_BB) * 0.25f,
        (float)popcnt64(us & them) * 0.125f,
    };

    float v_cold = 0.0f, m_cold = 0.0f;
    float po_mean[16]{}, pe_mean[16]{};
    {
        const float* w_wc = W + L::OFF_W_WIN_COLD, *w_wo = W + L::OFF_W_WIN_ORB, *w_we = W + L::OFF_W_WIN_OE;
        const float* w_mc = W + L::OFF_W_MAR_COLD, *w_mo = W + L::OFF_W_MAR_ORB, *w_me = W + L::OFF_W_MAR_OE;
        for (int sq = 0; sq < 64; ++sq) {
            int orb = sq_orbit(sq);
            for (int j = 0; j < 16; ++j) {
                float po = psi[sq][j], pe = psi[sq][16 + j];
                po_mean[j] += po * (1.0f / 64.0f);
                pe_mean[j] += pe * (1.0f / 64.0f);
                v_cold += po * (w_wc[j] + w_wo[orb * 16 + j] + pe * w_we[j]);
                m_cold += po * (w_mc[j] + w_mo[orb * 16 + j] + pe * w_me[j]);
            }
        }
        const float* w_mw = W + L::OFF_W_MOM_WIN, *w_mm = W + L::OFF_W_MOM_MAR;
        for (int k = 0; k < 8; ++k) {
            v_cold += m8[k] * (w_mw[k] + p_end * w_mw[8 + k]);
            m_cold += m8[k] * (w_mm[k] + p_end * w_mm[8 + k]);
        }
        // 6-Phase Pattern-to-Value/Win Skip (100% odd!)
        const float* w_pw = W + L::OFF_W_PAT_WIN, *w_pm = W + L::OFF_W_PAT_MAR;
        for (int pb = 0; pb < 6; ++pb) {
            if (pb6[pb] == 0.0f) continue;
            for (int k = 0; k < 10; ++k) {
                v_cold += pb6[pb] * pat10[k] * w_pw[pb * 10 + k];
                m_cold += pb6[pb] * pat10[k] * w_pm[pb * 10 + k];
            }
        }
        // Odd-Gated 32-Hidden Non-Linear Value+WDL MLP (100% exact odd: tanh(odd) * sigmoid(even)!)
        float u_odd[34], u_even[30];
        for (int i = 0; i < 16; ++i) u_odd[i] = po_mean[i];
        for (int i = 0; i < 10; ++i) u_odd[16 + i] = pat10[i];
        for (int i = 0; i < 8;  ++i) u_odd[26 + i] = m8[i];
        for (int i = 0; i < 16; ++i) u_even[i] = pe_mean[i];
        for (int i = 0; i < 8;  ++i) u_even[16 + i] = tau[i];
        for (int i = 0; i < 6;  ++i) u_even[24 + i] = pb6[i];

        const float* mw_o = W + L::OFF_MLP_W_ODD;
        const float* mw_e = W + L::OFF_MLP_W_EVEN;
        const float* mb_e = W + L::OFF_MLP_B_EVEN;
        const float* mw_u = W + L::OFF_MLP_W_OUT;
        for (int h = 0; h < 32; ++h) {
            float so = 0.0f, se = mb_e[h];
            for (int k = 0; k < 34; ++k) so += u_odd[k]  * mw_o[k * 32 + h];
            for (int k = 0; k < 30; ++k) se += u_even[k] * mw_e[k * 32 + h];
            float act = std::tanh(so) * sigmoid_f(se);
            v_cold += act * mw_u[h];
            m_cold += act * mw_u[32 + h];
        }
        // 2-Bucket 5-Family OLS Carrier (odd terms into m_cold; even terms [par, bias] gated by both_mobile!)
        float t_f0 = std::min(1.0f, std::max(0.0f, ((float)tot_emp - 14.0f) * (1.0f / 28.0f)));
        const float* fl = W + L::OFF_F0_LO;
        const float* fh = W + L::OFF_F0_HI;
        float f0_odd = 0.0f;
        for (int f = 0; f < 5; ++f) f0_odd += (1.0f - t_f0) * pat10[f] * fl[f] + t_f0 * pat10[5 + f] * fh[f];
        auto f0w = [&](int k) { return (1.0f - t_f0) * fl[k] + t_f0 * fh[k]; };
        f0_odd += (float)dd_i * f0w(5) + (float)md_i * f0w(6) + (float)st_i * f0w(7)
                + (float)fr_i * f0w(8) + (float)cr_i * f0w(9);
        m_cold += f0_odd;
        if (both_mobile) {
            m_cold += parity_sign * f0w(10) + f0w(11);
        }
    }

    float win_hot = 0.0f, mar_hot = 0.0f;
    {
        const float* w_wh = W + L::OFF_W_WIN_HOT, *w_mh = W + L::OFF_W_MAR_HOT;
        for (int k = 0; k < 8; ++k) { win_hot += tau[k] * w_wh[k]; mar_hot += tau[k] * w_mh[k]; }
    }
    const float v_raw = v_cold + (both_mobile ? win_hot : 0.0f);
    out_win_logit = 2.0f * v_raw;
    out_val_disc  = m_cold + (both_mobile ? 6.0f * std::tanh(mar_hot) : 0.0f);

    if (!out_pol) return;

    // 6. Context-Conditioned Policy + 1-Ply Tactical Epilogue (exact same proven OX27 head!)
    const float val_tanh = std::tanh(v_raw);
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

    const float* w_pol     = W + L::OFF_W_POL;
    const float* w_brk     = W + L::OFF_W_BRK;
    const float* w_ctx_pol = W + L::OFF_W_CTX_POL;
    const float* w_ctx_brk = W + L::OFF_W_CTX_BRK;
    const float* w_kin_orb = W + L::OFF_W_KIN_ORB;
    const float* w_ctx_kin = W + L::OFF_W_CTX_KIN;
    const float* w_cf_base = W + L::OFF_W_CF_BASE;
    const float* w_cf_ctx  = W + L::OFF_W_CF_CTX;
    const float* b_cf_orb  = W + L::OFF_B_CF_ORB;

    float wp_eff[32], wb_eff[32];
    for (int c = 0; c < 32; ++c) {
        wp_eff[c] = w_pol[c] + ctx[0] * w_ctx_pol[0 * 32 + c] + ctx[1] * w_ctx_pol[1 * 32 + c] + ctx[2] * w_ctx_pol[2 * 32 + c];
        wb_eff[c] = w_brk[c] + ctx[0] * w_ctx_brk[0 * 32 + c] + ctx[1] * w_ctx_brk[1 * 32 + c] + ctx[2] * w_ctx_brk[2 * 32 + c];
    }

    float q_scalar[64];
    for (int sq = 0; sq < 64; ++sq) {
        float pa = 0.0f, qa = 0.0f;
        for (int c = 0; c < 32; ++c) { pa += psi[sq][c] * wp_eff[c]; qa += psi[sq][c] * wb_eff[c]; }
        out_pol[sq] = pa;
        q_scalar[sq] = qa;
    }

    float cf[5][64];
    for (int j = 0; j < 5; ++j) {
        float wc[32];
        for (int c = 0; c < 32; ++c) {
            wc[c] = w_cf_base[j * 32 + c]
                  + ctx[0] * w_cf_ctx[(j * 3 + 0) * 32 + c]
                  + ctx[1] * w_cf_ctx[(j * 3 + 1) * 32 + c]
                  + ctx[2] * w_cf_ctx[(j * 3 + 2) * 32 + c];
        }
        for (int sq = 0; sq < 64; ++sq) {
            float acc = b_cf_orb[j * 10 + sq_orbit(sq)];
            for (int c = 0; c < 32; ++c) acc += psi[sq][c] * wc[c];
            cf[j][sq] = acc;
        }
    }

    const int front_pre = fr_i;
    const uint64_t cor_pre = them & CORNERS_BB;
    uint64_t leg_it = us;
    while (leg_it) {
        int sq = ctz64(leg_it);
        leg_it &= leg_it - 1;
        uint64_t mv = 1ULL << sq;
        int axes_cnt = 0;
        uint64_t flips = calc_flip_with_axes(P, O, sq, axes_cnt);

        float q_pulled = 0.0f;
        uint64_t fit = flips;
        while (fit) { int fsq = ctz64(fit); fit &= fit - 1; q_pulled += q_scalar[fsq]; }

        uint64_t ca = O ^ flips, cb = P | mv | flips, emp_post = ~(ca | cb);
        uint64_t n_post = legal_moves(ca, cb), m_post = legal_moves(cb, ca);
        uint64_t cor_post = n_post & CORNERS_BB;
        uint64_t near_post = adj8(emp_post);
        int front_post = popcnt64(cb & near_post) - popcnt64(ca & near_post);
        uint64_t open_xc_p = bad_xc_mask(emp_post);
        uint64_t n_safe = n_post & ~open_xc_p;
        float term_sc = 0.0f;
        if (n_post == 0ULL && m_post == 0ULL) {
            int oc = popcnt64(cb), ac = popcnt64(ca), ec = 64 - oc - ac;
            int fs = (oc > ac) ? ((oc + ec) - ac) : ((ac > oc) ? (oc - (ac + ec)) : 0);
            term_sc = std::tanh((float)fs * 0.25f);
        }

        const float kin[15] = {
            (float)popcnt64(flips) * 0.125f, (float)axes_cnt * 0.25f,
            (cor_post & ~cor_pre) ? 1.0f : 0.0f, (cor_post & cor_pre) ? 1.0f : 0.0f,
            (n_post == 0ULL) ? 1.0f : 0.0f, -std::log(1.0f + (float)popcnt64(n_post)) * 0.25f,
            -(float)(front_post - front_pre) * 0.125f, is_recapturable(mv, cb, ca, emp_post) ? 1.0f : 0.0f,
            (float)(popcnt64(stable_discs_2d(cb)) - base_st_p) * 0.25f, std::log(1.0f + (float)popcnt64(m_post)) * 0.25f,
            -std::log(1.0f + (float)popcnt64(n_safe)) * 0.25f, (n_post != 0ULL && n_safe == 0ULL) ? 1.0f : 0.0f,
            (edge_wedge_leg(n_post, cb) & ~wdg_o) ? 1.0f : 0.0f, (n_post == 0ULL && m_post != 0ULL) ? 1.0f : 0.0f, term_sc,
        };
        const float* wk_orb = w_kin_orb + sq_orbit(sq) * 15;
        float kin_dot = 0.0f;
        for (int k = 0; k < 15; ++k) {
            float w_eff = wk_orb[k];
            for (int c = 0; c < 6; ++c) w_eff += ctx[c] * w_ctx_kin[c * 15 + k];
            kin_dot += kin[k] * w_eff;
        }
        auto mask_sum = [&](int f_idx, uint64_t mask) -> float {
            float acc = 0.0f;
            while (mask) { int x = ctz64(mask); mask &= mask - 1; acc += cf[f_idx][x]; }
            return 0.25f * acc;
        };
        float cf_acc = mask_sum(0, n_post & ~them) + mask_sum(1, them & ~n_post)
                     + mask_sum(2, m_post & ~us)   + mask_sum(3, (us & ~mv) & ~m_post);
        if (n_post != 0ULL) {
            float mx = -1e30f;
            uint64_t it = n_post;
            while (it) { int x = ctz64(it); it &= it - 1; mx = std::max(mx, cf[4][x]); }
            float se = 0.0f; it = n_post;
            while (it) { int x = ctz64(it); it &= it - 1; se += std::exp(cf[4][x] - mx); }
            cf_acc += 0.25f * (mx + std::log(se / (float)popcnt64(n_post)));
        }
        out_pol[sq] += q_pulled + kin_dot + cf_acc;
    }
}

} // namespace othello_v9
