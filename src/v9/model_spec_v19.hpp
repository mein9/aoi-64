#pragma once

#include <cmath>
#include <cstdint>
#include <algorithm>
#include "model_spec_v7g2.hpp"
#include "model_spec_p7l32.hpp"

namespace othello_v9 {

// ============================================================================
// Aoi-64 V19-5Fam-VOnly ("OX19") — Triple-ROI Value+Win-Only CU-LDS Neural Spec
// ============================================================================
// Designed specifically for V19 GPU-Leaf Batched PVS + Calibrated MPC (emp >= 23):
//   - STRICT <= 65,331 B (exact 65,184 B = 63.656 KB, 16B aligned, 0 VGPR spills, 64/80 scales!)
//   - ZERO Runtime Policy Head (reclaims 6.0 KB LDS + 100% of Policy WMMA FLOPs + 32x smaller D2H!)
//     * Auxiliary FP32 Policy + Soft-Q head kept during training ONLY for trunk regularization!
//   - 5-Family 22-Instance Pattern Table (17.52 KB = 8,760 i16, 22 <= 32 single-wave RDNA4 pass!):
//     * C24(8), Edge(4), Row2(4) at IDENTICAL OFF_PAT_*/SC_PAT_* to V7-G2/V17!
//     * PLUS Diag8(2, 1640 i16) + Diag7(4, 560 i16) -> kills trunk diagonal blindness,
//       sharpens GPU-PVS CPU move ordering & frontier filter, AND cuts Path A solve_mpc OLS!
//   - 4 UNTIED C=32 ConvNeXt-DiagAxial Blocks: PW_HS = {64, 64, 48, 48} (224 total PW, -30% vs V17!)
//     * 4-Axis Pure-DPP Diagonal Axial Mixing (row + col + diag1 + diag2 + global)
//     * Phase-Conditioned Mid-Trunk D4-Orbit PE (mid_pos_b[2, 10, 32]) fused after Tick 1
//     * Rank-4 Bounded SE-FiLM (se_r=4, 0.5*tanh) on Ticks 1, 2, 3
//   - Upgraded 6-Phase-Bucket Full-Wave32 Value+Win Head (VAL_H=32, VAL_IN=129, N_PB=6):
//     * 6 dedicated phase buckets centered at emp = {52, 43, 35, 29, 23, 14}
//     * Bounded 64.0 * tanh(vv) disc output + calibrated win_logit
// ============================================================================

static constexpr uint32_t MAGIC_AOI64_V19 = 0x3931584Fu;  // "OX19" little-endian
static constexpr uint32_t VER_AOI64_V19   = 19u;

// Exact 22-instance 5-family square table matching P7_SQS / bitboard_v4.hpp!
// 0..7:   C24   (P7_SQS[0..7],   L=8, nosym_swap)
// 8..11:  Edge  (P7_SQS[8..11],  L=8, pal_swap)
// 12..15: Row2  (P7_SQS[12..15], L=8, pal_swap)
// 16..17: Diag8 (P7_SQS[24..25], L=8, pal_swap)
// 18..21: Diag7 (P7_SQS[26..29], L=7, pal_swap)
static constexpr uint8_t P5_SQS[22][8] = {
    // 0..7: C24 (exact PAT4_SQS[0..7])
    { 0,  1,  2,  3,  8,  9, 10, 11},
    { 7,  6,  5,  4, 15, 14, 13, 12},
    {56, 57, 58, 59, 48, 49, 50, 51},
    {63, 62, 61, 60, 55, 54, 53, 52},
    { 0,  8, 16, 24,  1,  9, 17, 25},
    { 7, 15, 23, 31,  6, 14, 22, 30},
    {56, 48, 40, 32, 57, 49, 41, 33},
    {63, 55, 47, 39, 62, 54, 46, 38},
    // 8..11: Edge (exact PAT4_SQS[8..11])
    { 0,  1,  2,  3,  4,  5,  6,  7},
    {56, 57, 58, 59, 60, 61, 62, 63},
    { 0,  8, 16, 24, 32, 40, 48, 56},
    { 7, 15, 23, 31, 39, 47, 55, 63},
    // 12..15: Row2 (exact PAT4_SQS[14..17])
    { 8,  9, 10, 11, 12, 13, 14, 15},
    {48, 49, 50, 51, 52, 53, 54, 55},
    { 1,  9, 17, 25, 33, 41, 49, 57},
    { 6, 14, 22, 30, 38, 46, 54, 62},
    // 16..17: Diag8 (exact PAT4_SQS[12..13] / P7_SQS[24..25])
    { 0,  9, 18, 27, 36, 45, 54, 63},
    { 7, 14, 21, 28, 35, 42, 49, 56},
    // 18..21: Diag7 (exact P7_SQS[26..29], L=7)
    { 1, 10, 19, 28, 37, 46, 55,  0},
    { 8, 17, 26, 35, 44, 53, 62,  0},
    { 6, 13, 20, 27, 34, 41, 48,  0},
    {15, 22, 29, 36, 43, 50, 57,  0}
};

struct Aoi64V19Layout {
    static constexpr int C         = 32;
    static constexpr int CK        = 2;
    static constexpr int N_UNIQ    = 4;
    static constexpr int N_TICKS   = 4;
    static constexpr int PW_H0     = 64;
    static constexpr int PW_H1     = 64;
    static constexpr int PW_H2     = 48;
    static constexpr int PW_H3     = 48;
    static constexpr int N_PB      = 6;    // 6 phase buckets: {52, 43, 35, 29, 23, 14}
    static constexpr int VAL_H     = 32;   // Full Wave32 utilization!
    static constexpr int PAT_FAMS  = 5;    // C24, Edge, Row2, Diag8, Diag7
    static constexpr int VAL_IN    = 3 * C + 33; // 129: xm(32)+xem(32)+xmx(32)+glob24(24)+p_sums(5)+c24_minmax(4)
    static constexpr int G_CTX     = 6;
    static constexpr int SE_R      = 4;
    static constexpr int N_SE      = 3;    // Ticks 1, 2, 3
    static constexpr int SE_IN     = C + 8; // 40: gm(32) + g_ctx(6) + ph + ph2
    static constexpr int HDR_I16   = 104;  // 208 B (8 header + 96 fp16 scales = 80 max)

    static constexpr int blk_pw_h(int b) {
        return (b < 2) ? PW_H0 : PW_H2;
    }

    // Per-block internal int16 offsets (9 tensors/block, exact 4-Axis Diag Axial)
    static constexpr int BO_DW_W   = 0;               // 3*C = 96
    static constexpr int BO_AX_W   = BO_DW_W + 3 * C; // 3*C = 96 ([0..31]=rc, [32..63]=g, [64..95]=diag)
    static constexpr int BO_DW_B   = BO_AX_W + 3 * C; // C   = 32
    static constexpr int BO_PH_W   = BO_DW_B + C;     // 2*C = 64
    static constexpr int BO_FILM_G = BO_PH_W + 2 * C; // 2*C = 64
    static constexpr int BO_PW1_W  = BO_FILM_G + 2 * C; // 352; pw_h * C

    static constexpr int bo_pw1_b(int b) { return BO_PW1_W + blk_pw_h(b) * C; }
    static constexpr int bo_pw2_w(int b) { return bo_pw1_b(b) + blk_pw_h(b); }
    static constexpr int bo_pw2_b(int b) { return bo_pw2_w(b) + blk_pw_h(b) * C; }
    static constexpr int blk_i16(int b)  { return bo_pw2_b(b) + C; }
    static constexpr int BLK_I16_64 = BO_PW1_W + PW_H0 * C + PW_H0 + PW_H0 * C + C; // 4544 i16
    static constexpr int BLK_I16_48 = BO_PW1_W + PW_H2 * C + PW_H2 + PW_H2 * C + C; // 3504 i16

    // Exact 5-Family Pattern Table Offsets (First 3 IDENTICAL to V7-G2 & V17!)
    static constexpr int OFF_PAT_C24     = HDR_I16;                    // 104,  size 3280
    static constexpr int OFF_PAT_EDGE    = OFF_PAT_C24  + 3280;        // 3384, size 1640
    static constexpr int OFF_PAT_ROW2    = OFF_PAT_EDGE + 1640;        // 5024, size 1640
    static constexpr int OFF_PAT_D8      = OFF_PAT_ROW2 + 1640;        // 6664, size 1640
    static constexpr int OFF_PAT_D7      = OFF_PAT_D8   + 1640;        // 8304, size 560

    // Stem (16 -> 32)
    static constexpr int OFF_STEM_W      = OFF_PAT_D7   + 560;         // 8864, size 512
    static constexpr int OFF_STEM_PAT_G  = OFF_STEM_W     + C * AX7_C_IN; // 9376, size 32
    static constexpr int OFF_STEM_POS_B  = OFF_STEM_PAT_G + C;         // 9408, size 320
    static constexpr int OFF_STEM_PH_W   = OFF_STEM_POS_B + AX7_ORBITS * C; // 9728, size 64

    // Exact 32-lane Global Context Bus: [glob24(24), p_sums(5), c24s_max(1), c24s_min(1), ph2(1)] -> g_ctx[6]
    static constexpr int OFF_GLOB_W      = OFF_STEM_PH_W + 2 * C;      // 9792, size 192

    // Per-Tick Specialization (4 ticks) + Phase-Conditioned Mid-Trunk D4-Orbit PE (after tick 1)
    static constexpr int OFF_TICK_RMS_G  = OFF_GLOB_W     + G_CTX * 32; // 9984, size 128
    static constexpr int OFF_TICK_G      = OFF_TICK_RMS_G + N_TICKS * C; // 10112, size 128
    static constexpr int OFF_TICK_B      = OFF_TICK_G     + N_TICKS * C; // 10240, size 128
    static constexpr int OFF_MID_POS_B   = OFF_TICK_B     + N_TICKS * C; // 10368, size 640

    // 4 Untied Blocks: [64, 64, 48, 48] (224 total PW!)
    static constexpr int OFF_BLK0        = OFF_MID_POS_B + 2 * AX7_ORBITS * C; // 11008
    static constexpr int OFF_BLK1        = OFF_BLK0 + BLK_I16_64;      // 15552
    static constexpr int OFF_BLK2        = OFF_BLK1 + BLK_I16_64;      // 20096
    static constexpr int OFF_BLK3        = OFF_BLK2 + BLK_I16_48;      // 23600
    static constexpr int OFF_BLKS_END    = OFF_BLK3 + BLK_I16_48;      // 27104

    static constexpr int blk_off(int b) {
        return (b == 0) ? OFF_BLK0 : ((b == 1) ? OFF_BLK1 : ((b == 2) ? OFF_BLK2 : OFF_BLK3));
    }

    // 3 Rank-4 Bounded SE-FiLM Modules (Ticks 1, 2, 3)
    static constexpr int SE_ONE_I16      = SE_R * SE_IN + C * SE_R;    // 288
    static constexpr int OFF_SE_BASE     = OFF_BLKS_END;               // 27104, size 864
    static constexpr int se_w1_off(int s){ return OFF_SE_BASE + s * SE_ONE_I16; }
    static constexpr int se_w2_off(int s){ return se_w1_off(s) + SE_R * SE_IN; }

    static constexpr int OFF_FINAL_RMS_G = OFF_SE_BASE + N_SE * SE_ONE_I16; // 27968, size 32

    // Upgraded 6-Phase-Bucket Full-Wave32 Value + Win Head (ZERO Runtime Policy Head!)
    static constexpr int OFF_VAL_SKIP    = OFF_FINAL_RMS_G + C;             // 28000, size 30
    static constexpr int OFF_VAL_W1      = OFF_VAL_SKIP    + N_PB * PAT_FAMS; // 28030, size 4128
    static constexpr int OFF_VAL_B1      = OFF_VAL_W1      + VAL_H * VAL_IN; // 32158, size 32
    static constexpr int OFF_VAL_W2      = OFF_VAL_B1      + VAL_H;         // 32190, size 192
    static constexpr int OFF_VAL_B2      = OFF_VAL_W2      + N_PB * VAL_H;  // 32382, size 6
    static constexpr int OFF_WIN_W2      = OFF_VAL_B2      + N_PB;          // 32388, size 192
    static constexpr int OFF_WIN_B2      = OFF_WIN_W2      + N_PB * VAL_H;  // 32580, size 6

    static constexpr int RAW_I16         = OFF_WIN_B2 + N_PB;               // 32586
    static constexpr int TOTAL_I16       = ((RAW_I16 + 7) / 8) * 8;         // 32592 (6 i16 pad)
    static constexpr int TOTAL_BYTES     = TOTAL_I16 * 2;                   // 65,184 B = 63.656 KB!

    // Scale indices (64 scales <= 80; first 3 SC_PAT_* IDENTICAL to V7-G2 & V17!)
    static constexpr int SC_PAT_C24      = 0;
    static constexpr int SC_PAT_EDGE     = 1;
    static constexpr int SC_PAT_ROW2     = 2;
    static constexpr int SC_PAT_D8       = 3;
    static constexpr int SC_PAT_D7       = 4;
    static constexpr int SC_STEM_W       = 5;
    static constexpr int SC_STEM_PAT_G   = 6;
    static constexpr int SC_STEM_POS_B   = 7;
    static constexpr int SC_STEM_PH_W    = 8;
    static constexpr int SC_GLOB_W       = 9;
    static constexpr int SC_TICK_RMS_G   = 10;
    static constexpr int SC_TICK_G       = 11;
    static constexpr int SC_TICK_B       = 12;
    static constexpr int SC_MID_POS_B    = 13;
    static constexpr int SC_BLK_BASE     = 14; // 4 * 9 = 36 -> 14..49
    static constexpr int SC_SE_BASE      = SC_BLK_BASE + N_UNIQ * 9; // 50..55 (3 * 2 = 6)
    static constexpr int sc_se_w1(int s) { return SC_SE_BASE + s * 2; }
    static constexpr int sc_se_w2(int s) { return SC_SE_BASE + s * 2 + 1; }
    static constexpr int SC_FINAL_RMS    = SC_SE_BASE + N_SE * 2;    // 56
    static constexpr int SC_VAL_SKIP     = SC_FINAL_RMS + 1;         // 57
    static constexpr int SC_VAL_W1       = SC_VAL_SKIP  + 1;         // 58
    static constexpr int SC_VAL_B1       = SC_VAL_W1    + 1;         // 59
    static constexpr int SC_VAL_W2       = SC_VAL_B1    + 1;         // 60
    static constexpr int SC_VAL_B2       = SC_VAL_W2    + 1;         // 61
    static constexpr int SC_WIN_W2       = SC_VAL_B2    + 1;         // 62
    static constexpr int SC_WIN_B2       = SC_WIN_W2    + 1;         // 63
    static constexpr int N_SCALES        = SC_WIN_B2    + 1;         // 64 <= 80!
};

static_assert(Aoi64V19Layout::TOTAL_BYTES == 65184, "Aoi64V19Layout byte size check");
static_assert(Aoi64V19Layout::TOTAL_BYTES <= 65331, "Aoi64V19Layout must be <= 63.800 KB");
static_assert(Aoi64V19Layout::TOTAL_BYTES % 16 == 0, "Aoi64V19Layout must be 16-byte aligned");
static_assert(Aoi64V19Layout::N_SCALES == 64 && Aoi64V19Layout::N_SCALES <= 80, "Aoi64V19Layout scale cap");
static_assert(Aoi64V19Layout::OFF_PAT_C24  == Aoi64V7Layout<0>::OFF_PAT_C24,  "C24 offset parity");
static_assert(Aoi64V19Layout::OFF_PAT_EDGE == Aoi64V7Layout<0>::OFF_PAT_EDGE, "Edge offset parity");
static_assert(Aoi64V19Layout::OFF_PAT_ROW2 == Aoi64V7Layout<0>::OFF_PAT_ROW2, "Row2 offset parity");
static_assert(Aoi64V19Layout::SC_PAT_C24   == Aoi64V7Layout<0>::SC_PAT_C24,   "C24 scale parity");
static_assert(Aoi64V19Layout::SC_PAT_EDGE  == Aoi64V7Layout<0>::SC_PAT_EDGE,  "Edge scale parity");
static_assert(Aoi64V19Layout::SC_PAT_ROW2  == Aoi64V7Layout<0>::SC_PAT_ROW2,  "Row2 scale parity");

// 6-bucket piecewise-linear phase weights centered at emp = {52, 43, 35, 29, 23, 14}
#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
void phase_buckets_6_v19(float empties, float pb[6]) {
    constexpr float K[6] = {52.0f, 43.0f, 35.0f, 29.0f, 23.0f, 14.0f};
    pb[0] = pb[1] = pb[2] = pb[3] = pb[4] = pb[5] = 0.0f;
    if (empties >= K[0]) { pb[0] = 1.0f; return; }
    if (empties <= K[5]) { pb[5] = 1.0f; return; }
    if (empties >= K[1]) {
        float w = (K[0] - empties) * (1.0f / (K[0] - K[1]));
        pb[0] = 1.0f - w; pb[1] = w;
    } else if (empties >= K[2]) {
        float w = (K[1] - empties) * (1.0f / (K[1] - K[2]));
        pb[1] = 1.0f - w; pb[2] = w;
    } else if (empties >= K[3]) {
        float w = (K[2] - empties) * (1.0f / (K[2] - K[3]));
        pb[2] = 1.0f - w; pb[3] = w;
    } else if (empties >= K[4]) {
        float w = (K[3] - empties) * (1.0f / (K[3] - K[4]));
        pb[3] = 1.0f - w; pb[4] = w;
    } else {
        float w = (K[4] - empties) * (1.0f / (K[4] - K[5]));
        pb[4] = 1.0f - w; pb[5] = w;
    }
}

// Exact CPU FP32 reference evaluator for Aoi-64 V19-5Fam-VOnly ("OX19")
inline void cpu_eval_single_v19(
    const int16_t* model, uint64_t P, uint64_t O,
    float& out_val_disc, float& out_win_logit
) {
    using L = Aoi64V19Layout;
    constexpr int C = L::C;

    float sc[L::N_SCALES];
    for (int i = 0; i < L::N_SCALES; ++i) sc[i] = get_q115_scale_v7(model, i);
    auto W = [&](int off, int s_idx, int idx) -> float { return (float)model[off + idx] * sc[s_idx]; };

    uint64_t empty    = ~(P | O);
    uint64_t legal_p  = legal_moves(P, O);
    uint64_t legal_o  = legal_moves(O, P);
    uint64_t front_p  = frontier_discs(P, empty);
    uint64_t front_o  = frontier_discs(O, empty);
    uint64_t stable_p = edge_stable_discs(P);
    uint64_t stable_o = edge_stable_discs(O);

    int empties = 64 - popcnt64(P | O);
    float ph  = (float)empties * (1.0f / 60.0f);
    float ph2 = ph * ph;

    // 1. 22-Instance 5-Family Pattern Lookup (C24, Edge, Row2, Diag8, Diag7)
    float pv[22] = {0};
    for (int inst = 0; inst < 22; ++inst) {
        int len = (inst >= 18) ? 7 : 8;
        uint32_t pk = 0u;
        for (int i = 0; i < len; ++i) {
            int sq = (int)P5_SQS[inst][i];
            uint32_t bp = (uint32_t)((P >> sq) & 1ULL);
            uint32_t bo = (uint32_t)((O >> sq) & 1ULL);
            pk |= ((bp + (bo << 1)) << (i * 2));
        }
        CanonPat cp;
        int off, sci;
        if (inst < 8)       { cp = canon_nosym_swap_8_packed(pk); off = L::OFF_PAT_C24;  sci = L::SC_PAT_C24; }
        else if (inst < 12) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_EDGE; sci = L::SC_PAT_EDGE; }
        else if (inst < 16) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_ROW2; sci = L::SC_PAT_ROW2; }
        else if (inst < 18) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_D8;   sci = L::SC_PAT_D8; }
        else                { cp = canon_pal_swap_7_packed(pk);   off = L::OFF_PAT_D7;   sci = L::SC_PAT_D7; }
        if (cp.sign == 0) continue;
        pv[inst] = W(off, sci, cp.idx) * (float)cp.sign;
    }

    float q14[4], q15[4];
    for (int q = 0; q < 4; ++q) {
        q14[q] = pv[q] + pv[q + 4];
        q15[q] = std::max(pv[q], pv[q + 4]);
    }
    float p_sums[5] = {
        q14[0] + q14[1] + q14[2] + q14[3],
        pv[8]  + pv[9]  + pv[10] + pv[11],
        pv[12] + pv[13] + pv[14] + pv[15],
        pv[16] + pv[17],
        pv[18] + pv[19] + pv[20] + pv[21],
    };
    float pat_tot = p_sums[0] + p_sums[1] + p_sums[2] + p_sums[3] + p_sums[4];

    float gl24[24];
    compute_global_scalars_v4(P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o, gl24);

    float c24s_max = std::max(std::max(q14[0], q14[1]), std::max(q14[2], q14[3]));
    float c24s_min = std::min(std::min(q14[0], q14[1]), std::min(q14[2], q14[3]));
    float c24m_max = std::max(std::max(q15[0], q15[1]), std::max(q15[2], q15[3]));
    float c24m_min = std::min(std::min(q15[0], q15[1]), std::min(q15[2], q15[3]));

    float aux32[32];
    for (int i = 0; i < 24; ++i) aux32[i] = gl24[i];
    for (int i = 0; i < 5;  ++i) aux32[24 + i] = p_sums[i];
    aux32[29] = c24s_max;
    aux32[30] = c24s_min;
    aux32[31] = ph2;

    float g_ctx[L::G_CTX];
    for (int j = 0; j < L::G_CTX; ++j) {
        float acc = 0.0f;
        for (int k = 0; k < 32; ++k) acc += W(L::OFF_GLOB_W, L::SC_GLOB_W, j * 32 + k) * aux32[k];
        g_ctx[j] = std::tanh(acc);
    }

    // 2. Stem (16 -> 32)
    float x[64][C];
    for (int sq = 0; sq < 64; ++sq) {
        uint64_t bit = 1ULL << sq;
        uint64_t fp = (legal_p & bit) ? calc_flip(P, O, sq) : 0ULL;
        uint64_t fo = (legal_o & bit) ? calc_flip(O, P, sq) : 0ULL;
        int q = ((sq >> 3) >= 4 ? 2 : 0) + ((sq & 7) >= 4 ? 1 : 0);
        int orb = sq_d4_orbit(sq);
        float in16[16] = {
            (P & bit) ? 1.0f : 0.0f, (O & bit) ? 1.0f : 0.0f, (empty & bit) ? 1.0f : 0.0f,
            (legal_p & bit) ? 1.0f : 0.0f, (legal_o & bit) ? 1.0f : 0.0f,
            (front_p & bit) ? 1.0f : 0.0f, (front_o & bit) ? 1.0f : 0.0f,
            (stable_p & bit) ? 1.0f : ((stable_o & bit) ? -1.0f : 0.0f),
            (float)popcnt64(fp) * (1.0f / 16.0f),
            (float)popcnt64(fp & EDGE_RING_MASK) * 0.125f,
            (float)popcnt64(fo) * (1.0f / 16.0f),
            (float)popcnt64(fo & EDGE_RING_MASK) * 0.125f,
            (float)popcnt64(fp & front_o) * 0.125f,
            (float)popcnt64(fo & front_p) * 0.125f,
            q14[q], q15[q]
        };
        for (int c = 0; c < C; ++c) {
            float acc = pat_tot * W(L::OFF_STEM_PAT_G, L::SC_STEM_PAT_G, c)
                      + W(L::OFF_STEM_POS_B, L::SC_STEM_POS_B, orb * C + c)
                      + ph * W(L::OFF_STEM_PH_W, L::SC_STEM_PH_W, c)
                      + ph2 * W(L::OFF_STEM_PH_W, L::SC_STEM_PH_W, C + c);
            for (int k = 0; k < 16; ++k) acc += W(L::OFF_STEM_W, L::SC_STEM_W, c * 16 + k) * in16[k];
            x[sq][c] = hswish_f32(acc);
        }
    }

    // 3. 4 Untied C=32 Diag-Axial Blocks + Mid-PE (after tick 1) + Rank-4 SE (ticks 1,2,3)
    float xn[64][C];
    for (int t = 0; t < L::N_TICKS; ++t) {
        int pw = L::blk_pw_h(t);
        int bo = L::blk_off(t);
        int sb = L::SC_BLK_BASE + t * 9;

        for (int sq = 0; sq < 64; ++sq) {
            float s2 = 0.0f;
            for (int c = 0; c < C; ++c) s2 += x[sq][c] * x[sq][c];
            float inv = 1.0f / std::sqrt(s2 / (float)C + 1e-5f);
            for (int c = 0; c < C; ++c) xn[sq][c] = x[sq][c] * inv * W(L::OFF_TICK_RMS_G, L::SC_TICK_RMS_G, t * C + c);
        }

        float se_g[C] = {0};
        if (t >= 1) {
            int s = t - 1;
            float se_in[L::SE_IN];
            for (int c = 0; c < C; ++c) {
                float sm = 0.0f;
                for (int sq = 0; sq < 64; ++sq) sm += xn[sq][c];
                se_in[c] = sm * (1.0f / 64.0f);
            }
            for (int j = 0; j < L::G_CTX; ++j) se_in[C + j] = g_ctx[j];
            se_in[C + 6] = ph;
            se_in[C + 7] = ph2;

            float sh[L::SE_R];
            for (int r = 0; r < L::SE_R; ++r) {
                float a = 0.0f;
                for (int k = 0; k < L::SE_IN; ++k) a += W(L::se_w1_off(s), L::sc_se_w1(s), r * L::SE_IN + k) * se_in[k];
                sh[r] = hswish_f32(a);
            }
            for (int c = 0; c < C; ++c) {
                float a = 0.0f;
                for (int r = 0; r < L::SE_R; ++r) a += W(L::se_w2_off(s), L::sc_se_w2(s), c * L::SE_R + r) * sh[r];
                se_g[c] = 0.5f * std::tanh(a);
            }
        }

        float rsum[8][C] = {{0}}, csum[8][C] = {{0}}, d1sum[15][C] = {{0}}, d2sum[15][C] = {{0}}, gsum[C] = {0};
        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, cl = sq & 7;
            int d1 = r - cl + 7, d2 = r + cl;
            for (int c = 0; c < C; ++c) {
                float v = xn[sq][c];
                rsum[r][c] += v; csum[cl][c] += v;
                d1sum[d1][c] += v; d2sum[d2][c] += v;
                gsum[c] += v;
            }
        }

        float u[64][C];
        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, cl = sq & 7;
            int d1 = r - cl + 7, d2 = r + cl;
            for (int c = 0; c < C; ++c) {
                float kc = W(bo + L::BO_DW_W, sb + 0, c * 3 + 0);
                float ko = W(bo + L::BO_DW_W, sb + 0, c * 3 + 1);
                float kd = W(bo + L::BO_DW_W, sb + 0, c * 3 + 2);
                float so = 0.0f, sd = 0.0f;
                if (r > 0) so += xn[(r - 1) * 8 + cl][c];
                if (r < 7) so += xn[(r + 1) * 8 + cl][c];
                if (cl > 0) so += xn[r * 8 + (cl - 1)][c];
                if (cl < 7) so += xn[r * 8 + (cl + 1)][c];
                if (r > 0 && cl > 0) sd += xn[(r - 1) * 8 + (cl - 1)][c];
                if (r > 0 && cl < 7) sd += xn[(r - 1) * 8 + (cl + 1)][c];
                if (r < 7 && cl > 0) sd += xn[(r + 1) * 8 + (cl - 1)][c];
                if (r < 7 && cl < 7) sd += xn[(r + 1) * 8 + (cl + 1)][c];
                float d = xn[sq][c] * kc + so * ko + sd * kd;
                float ax_rc = W(bo + L::BO_AX_W, sb + 1, c) * 0.125f;
                float ax_g  = W(bo + L::BO_AX_W, sb + 1, C + c) * (1.0f / 64.0f);
                float ax_dg = W(bo + L::BO_AX_W, sb + 1, 2 * C + c) * 0.125f;
                d += (rsum[r][c] + csum[cl][c]) * ax_rc + (d1sum[d1][c] + d2sum[d2][c]) * ax_dg + gsum[c] * ax_g + W(bo + L::BO_DW_B, sb + 2, c);
                float gamma = 1.0f + W(L::OFF_TICK_G, L::SC_TICK_G, t * C + c)
                            + ph * W(bo + L::BO_FILM_G, sb + 4, c) + ph2 * W(bo + L::BO_FILM_G, sb + 4, C + c)
                            + se_g[c];
                float beta  = W(L::OFF_TICK_B, L::SC_TICK_B, t * C + c)
                            + ph * W(bo + L::BO_PH_W, sb + 3, c) + ph2 * W(bo + L::BO_PH_W, sb + 3, C + c);
                u[sq][c] = d * gamma + beta;
            }
        }

        for (int sq = 0; sq < 64; ++sq) {
            float h[64];
            for (int m = 0; m < pw; ++m) {
                float a = W(bo + L::bo_pw1_b(t), sb + 6, m);
                for (int c = 0; c < C; ++c) a += W(bo + L::BO_PW1_W, sb + 5, m * C + c) * u[sq][c];
                h[m] = hswish_f32(a);
            }
            for (int c = 0; c < C; ++c) {
                float a = W(bo + L::bo_pw2_b(t), sb + 8, c);
                for (int m = 0; m < pw; ++m) a += W(bo + L::bo_pw2_w(t), sb + 7, m * C + c) * h[m];
                x[sq][c] += a;
            }
            if (t == 1) {
                int orb = sq_d4_orbit(sq);
                for (int c = 0; c < C; ++c) {
                    x[sq][c] += W(L::OFF_MID_POS_B, L::SC_MID_POS_B, orb * C + c)
                              + ph * W(L::OFF_MID_POS_B, L::SC_MID_POS_B, (AX7_ORBITS + orb) * C + c);
                }
            }
        }
    }

    // 4. Final RMSNorm
    for (int sq = 0; sq < 64; ++sq) {
        float s2 = 0.0f;
        for (int c = 0; c < C; ++c) s2 += x[sq][c] * x[sq][c];
        float inv = 1.0f / std::sqrt(s2 / (float)C + 1e-5f);
        for (int c = 0; c < C; ++c) x[sq][c] *= inv * W(L::OFF_FINAL_RMS_G, L::SC_FINAL_RMS, c);
    }

    float pb[L::N_PB];
    phase_buckets_6_v19((float)empties, pb);

    // 5. 6-Phase-Bucket Full-Wave32 Value + Win Head
    float xm[C] = {0}, xem[C] = {0}, xmx[C];
    for (int c = 0; c < C; ++c) xmx[c] = -1e30f;
    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, cl = sq & 7;
        bool is_edge = (r == 0 || r == 7 || cl == 0 || cl == 7);
        for (int c = 0; c < C; ++c) {
            float v = x[sq][c];
            xm[c] += v * (1.0f / 64.0f);
            if (is_edge) xem[c] += v * (1.0f / 28.0f);
            if (v > xmx[c]) xmx[c] = v;
        }
    }

    float vin[L::VAL_IN];
    for (int c = 0; c < C; ++c) {
        vin[c]         = xm[c];
        vin[C + c]     = xem[c];
        vin[2 * C + c] = xmx[c];
    }
    for (int i = 0; i < 24; ++i) vin[3 * C + i] = gl24[i];
    for (int i = 0; i < 5;  ++i) vin[3 * C + 24 + i] = p_sums[i];
    vin[3 * C + 29] = c24s_max;
    vin[3 * C + 30] = c24s_min;
    vin[3 * C + 31] = c24m_max;
    vin[3 * C + 32] = c24m_min;

    float vh[L::VAL_H];
    for (int j = 0; j < L::VAL_H; ++j) {
        float a = W(L::OFF_VAL_B1, L::SC_VAL_B1, j);
        for (int k = 0; k < L::VAL_IN; ++k) a += W(L::OFF_VAL_W1, L::SC_VAL_W1, j * L::VAL_IN + k) * vin[k];
        vh[j] = hswish_f32(a);
    }

    float vv = 0.0f, ww = 0.0f;
    for (int b = 0; b < L::N_PB; ++b) {
        float dv = W(L::OFF_VAL_B2, L::SC_VAL_B2, b);
        float dw = W(L::OFF_WIN_B2, L::SC_WIN_B2, b);
        for (int j = 0; j < L::VAL_H; ++j) {
            dv += W(L::OFF_VAL_W2, L::SC_VAL_W2, b * L::VAL_H + j) * vh[j];
            dw += W(L::OFF_WIN_W2, L::SC_WIN_W2, b * L::VAL_H + j) * vh[j];
        }
        float sk = W(L::OFF_VAL_SKIP, L::SC_VAL_SKIP, b * 5 + 0) * p_sums[0]
                 + W(L::OFF_VAL_SKIP, L::SC_VAL_SKIP, b * 5 + 1) * p_sums[1]
                 + W(L::OFF_VAL_SKIP, L::SC_VAL_SKIP, b * 5 + 2) * p_sums[2]
                 + W(L::OFF_VAL_SKIP, L::SC_VAL_SKIP, b * 5 + 3) * p_sums[3]
                 + W(L::OFF_VAL_SKIP, L::SC_VAL_SKIP, b * 5 + 4) * p_sums[4];
        vv += pb[b] * (dv + sk);
        ww += pb[b] * dw;
    }
    out_val_disc  = 64.0f * std::tanh(vv);
    out_win_logit = ww;
}

} // namespace othello_v9
