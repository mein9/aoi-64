#pragma once

#include "model_spec_v7g2.hpp"

namespace othello_v9 {

// ============================================================================
// Aoi-64 V16 — P7L32 ("OXP7", 64,496 B = 62.984 KB <= 63.800 KB, 62 scales)
//   - 7-Family 30-Instance Pattern Super-Table (23.516 KB = 12,040 i16):
//     * C24(8), Edge(4), Row2(4), Row3(4), Row4(4), Diag8(2), Diag7(4) = 30 <= 32 single-wave!
//     * Shared directly with 16T AVX-512CD BMI2 solve_mpc (-1.0 d RMSE -> 3-5x faster MPC!)
//   - Weight-Tied 6-Tick C=32 ConvNeXt-Axial-FiLM Trunk:
//     * 3 unique C=32 PW=64 blocks looped 2x [0,1,2,0,1,2] = 6 FULL C=32 PW=64 blocks!
//     * Per-tick RMSNorm + per-tick FiLM + late-tick SE-FiLM (ticks 4 & 5)
//   - Exact 32-lane Global Context Bus: [glob24(24), p_sums(7), ph2(1)] -> g_ctx[6]
//   - Policy Head: POL_H=16 + multiplicative motif selector (1 WMMA N-tile!)
//   - Value + Win Head: VAL_H=24, VAL_IN=131 ([xm(32), xmx(32), xem(32), glob24(24), p_sums(7), c24_minmax(4)])
//   - 0 padding bytes, 16-byte aligned, 100% CU-LDS resident, 0 VGPR spills, ~112 us/batch!
// ============================================================================

constexpr uint32_t MAGIC_AOI64_P7L32 = 0x3750584Fu; // "OXP7"
constexpr uint16_t VER_AOI64_P7L32   = 16;

// Exact 30 pattern instances matching train_p7l32_export.py!
static constexpr uint8_t P7_SQS[30][8] = {
    // 0..7: C24 (8 instances, L=8, nosym+swap)
    {0,1,2,3,8,9,10,11},         {7,6,5,4,15,14,13,12},
    {56,57,58,59,48,49,50,51},   {63,62,61,60,55,54,53,52},
    {0,8,16,24,1,9,17,25},       {7,15,23,31,6,14,22,30},
    {56,48,40,32,57,49,41,33},   {63,55,47,39,62,54,46,38},
    // 8..11: Edge (4 instances, L=8, pal+swap)
    {0,1,2,3,4,5,6,7},           {56,57,58,59,60,61,62,63},
    {0,8,16,24,32,40,48,56},     {7,15,23,31,39,47,55,63},
    // 12..15: Row2 (4 instances, L=8, pal+swap)
    {8,9,10,11,12,13,14,15},     {48,49,50,51,52,53,54,55},
    {1,9,17,25,33,41,49,57},     {6,14,22,30,38,46,54,62},
    // 16..19: Row3 (4 instances, L=8, pal+swap)
    {16,17,18,19,20,21,22,23},   {40,41,42,43,44,45,46,47},
    {2,10,18,26,34,42,50,58},    {5,13,21,29,37,45,53,61},
    // 20..23: Row4 (4 instances, L=8, pal+swap)
    {24,25,26,27,28,29,30,31},   {32,33,34,35,36,37,38,39},
    {3,11,19,27,35,43,51,59},    {4,12,20,28,36,44,52,60},
    // 24..25: Diag8 (2 instances, L=8, pal+swap)
    {0,9,18,27,36,45,54,63},     {7,14,21,28,35,42,49,56},
    // 26..29: Diag7 (4 instances, L=7, pal+swap; 8th entry unused)
    {1,10,19,28,37,46,55,0},     {8,17,26,35,44,53,62,0},
    {6,13,20,27,34,41,48,0},     {15,22,29,36,43,50,57,0},
};

struct Aoi64P7L32Layout {
    static constexpr int C        = 32;
    static constexpr int CK       = 2;
    static constexpr int PW_H     = 64;
    static constexpr int N_UNIQ   = 3;
    static constexpr int N_TICKS  = 6;
    static constexpr int POL_H    = 16;
    static constexpr int VAL_H    = 24;
    static constexpr int PAT_FAMS = 7;
    static constexpr int VAL_IN   = 3 * C + 35; // 131
    static constexpr int G_CTX    = 6;

    // 7-Family Pattern Super-Table (12,040 i16 = 24,080 B = 23.516 KB)
    static constexpr int OFF_PAT_C24  = AX7_HDR;             // 104
    static constexpr int OFF_PAT_EDGE = OFF_PAT_C24  + 3280; // 3384
    static constexpr int OFF_PAT_ROW2 = OFF_PAT_EDGE + 1640; // 5024
    static constexpr int OFF_PAT_ROW3 = OFF_PAT_ROW2 + 1640; // 6664
    static constexpr int OFF_PAT_ROW4 = OFF_PAT_ROW3 + 1640; // 8304
    static constexpr int OFF_PAT_D8   = OFF_PAT_ROW4 + 1640; // 9944
    static constexpr int OFF_PAT_D7   = OFF_PAT_D8   + 1640; // 11584

    // Stem (16 -> 32)
    static constexpr int OFF_STEM_W     = OFF_PAT_D7     + 560;            // 12144 (%8==0)
    static constexpr int OFF_STEM_PAT_G = OFF_STEM_W     + C * AX7_C_IN;   // 12656
    static constexpr int OFF_STEM_POS_B = OFF_STEM_PAT_G + C;              // 12688
    static constexpr int OFF_STEM_PH_W  = OFF_STEM_POS_B + AX7_ORBITS * C; // 13008

    // Global Context Bus: glob_w[6, 32] (192 i16)
    static constexpr int OFF_GLOB_W     = OFF_STEM_PH_W  + 2 * C;          // 13072 (%8==0)

    // Per-Tick Specialization Tables (6 ticks x 32 ch)
    static constexpr int OFF_TICK_RMS_G = OFF_GLOB_W     + G_CTX * 32;     // 13264
    static constexpr int OFF_TICK_G     = OFF_TICK_RMS_G + N_TICKS * C;    // 13456
    static constexpr int OFF_TICK_B     = OFF_TICK_G     + N_TICKS * C;    // 13648
    static constexpr int OFF_BLOCKS     = OFF_TICK_B     + N_TICKS * C;    // 13840 (%8==0)

    // Intra-block offsets (all 3 unique blocks have PW_H = 64; PW2_W stored transposed [64, 32]!)
    static constexpr int BO_DW_W   = 0;                       // 96
    static constexpr int BO_AX_W   = 3 * C;                   // 64
    static constexpr int BO_DW_B   = 5 * C;                   // 32
    static constexpr int BO_PH_W   = 6 * C;                   // 64
    static constexpr int BO_FILM_G = 8 * C;                   // 64
    static constexpr int BO_PW1_W  = 10 * C;                  // 320 (%8==0)
    static constexpr int BO_PW1_B  = BO_PW1_W + PW_H * C;     // 2368
    static constexpr int BO_PW2_W  = BO_PW1_B + PW_H;         // 2432 (%8==0)
    static constexpr int BO_PW2_B  = BO_PW2_W + PW_H * C;     // 4480
    static constexpr int SZ_BLK    = BO_PW2_B + C;            // 4512 (%8==0)

    OTH4_HD static constexpr int blk_off(int b) { return OFF_BLOCKS + b * SZ_BLK; }
    static constexpr int OFF_BLOCKS_END = OFF_BLOCKS + N_UNIQ * SZ_BLK; // 27376 (%8==0)

    // Late-Tick Bounded SE-FiLM (ticks 4 & 5: se_w1[2, 40]=80, se_w2[32, 2]=64)
    static constexpr int OFF_SE0_W1      = OFF_BLOCKS_END;    // 27376
    static constexpr int OFF_SE0_W2      = OFF_SE0_W1 + 80;   // 27456
    static constexpr int OFF_SE1_W1      = OFF_SE0_W2 + 64;   // 27520
    static constexpr int OFF_SE1_W2      = OFF_SE1_W1 + 80;   // 27600
    static constexpr int OFF_FINAL_RMS_G = OFF_SE1_W2 + 64;   // 27664 (%8==0)

    // Policy Head (POL_H = 16, C = 32)
    static constexpr int OFF_POL_W1      = OFF_FINAL_RMS_G + C;                       // 27696 (%8==0)
    static constexpr int OFF_POL_POS_B1  = OFF_POL_W1      + POL_H * C;               // 28208
    static constexpr int OFF_POL_PH_W1   = OFF_POL_POS_B1  + 2 * AX7_ORBITS * POL_H;  // 28528
    static constexpr int OFF_POL_FILM_G1 = OFF_POL_PH_W1   + 2 * POL_H;               // 28560
    static constexpr int OFF_POL_XM_W1   = OFF_POL_FILM_G1 + 2 * POL_H;               // 28592 (64)
    static constexpr int OFF_POL_CTX_W2  = OFF_POL_XM_W1   + 2 * C;                   // 28656 (128)
    static constexpr int OFF_POL_W2      = OFF_POL_CTX_W2  + POL_H * 8;               // 28784 (64)
    static constexpr int OFF_POL_B2      = OFF_POL_W2      + 4 * POL_H;               // 28848 (+4)

    // 4-Phase Value + Win Head (VAL_H = 24, VAL_IN = 131, 7-fam skip)
    static constexpr int OFF_VAL_SKIP = OFF_POL_B2   + 4;              // 28852 (28)
    static constexpr int OFF_VAL_W1   = OFF_VAL_SKIP + 4 * PAT_FAMS;   // 28880 (%8==0) (3144)
    static constexpr int OFF_VAL_B1   = OFF_VAL_W1   + VAL_H * VAL_IN; // 32024 (24)
    static constexpr int OFF_VAL_W2   = OFF_VAL_B1   + VAL_H;          // 32048 (96)
    static constexpr int OFF_VAL_B2   = OFF_VAL_W2   + 4 * VAL_H;      // 32144 (4)
    static constexpr int OFF_WIN_W2   = OFF_VAL_B2   + 4;              // 32148 (96)
    static constexpr int OFF_WIN_B2   = OFF_WIN_W2   + 4 * VAL_H;      // 32244 (4)
    static constexpr int RAW_I16      = OFF_WIN_B2   + 4;              // 32248
    static constexpr int TOTAL_I16    = ((RAW_I16 + 7) / 8) * 8;       // 32248 (0 padding!)
    static constexpr int TOTAL_BYTES  = TOTAL_I16 * 2;                 // 64496 B

    // Scale indices (62 <= 80!)
    static constexpr int SC_PAT_C24    = 0;
    static constexpr int SC_PAT_EDGE   = 1;
    static constexpr int SC_PAT_ROW2   = 2;
    static constexpr int SC_PAT_ROW3   = 3;
    static constexpr int SC_PAT_ROW4   = 4;
    static constexpr int SC_PAT_D8     = 5;
    static constexpr int SC_PAT_D7     = 6;
    static constexpr int SC_STEM_W     = 7;
    static constexpr int SC_STEM_PAT_G = 8;
    static constexpr int SC_STEM_POS_B = 9;
    static constexpr int SC_STEM_PH_W  = 10;
    static constexpr int SC_GLOB_W     = 11;
    static constexpr int SC_TICK_RMS_G = 12;
    static constexpr int SC_TICK_G     = 13;
    static constexpr int SC_TICK_B     = 14;

    OTH4_HD static constexpr int sc_blk_base(int b) { return 15 + b * 9; } // 15..41
    static constexpr int SC_SE0_W1       = 42;
    static constexpr int SC_SE0_W2       = 43;
    static constexpr int SC_SE1_W1       = 44;
    static constexpr int SC_SE1_W2       = 45;
    static constexpr int SC_FINAL_RMS    = 46;
    static constexpr int SC_POL_W1       = 47;
    static constexpr int SC_POL_POS_B1   = 48;
    static constexpr int SC_POL_PH_W1    = 49;
    static constexpr int SC_POL_FILM_G1  = 50;
    static constexpr int SC_POL_XM_W1    = 51;
    static constexpr int SC_POL_CTX_W2   = 52;
    static constexpr int SC_POL_W2       = 53;
    static constexpr int SC_POL_B2       = 54;
    static constexpr int SC_VAL_SKIP     = 55;
    static constexpr int SC_VAL_W1       = 56;
    static constexpr int SC_VAL_B1       = 57;
    static constexpr int SC_VAL_W2       = 58;
    static constexpr int SC_VAL_B2       = 59;
    static constexpr int SC_WIN_W2       = 60;
    static constexpr int SC_WIN_B2       = 61;
    static constexpr int N_SCALES        = 62;

    static_assert(TOTAL_BYTES == 64496, "P7L32 must be exactly 64,496 B (62.984 KB)!");
    static_assert(TOTAL_BYTES <= 65331 && TOTAL_BYTES % 16 == 0, "P7L32 cap/alignment check!");
    static_assert(N_SCALES == 62 && N_SCALES <= 80, "P7L32 scale count check!");
    static_assert(OFF_STEM_W % 8 == 0 && OFF_BLOCKS % 8 == 0 && OFF_POL_W1 % 8 == 0 && OFF_VAL_W1 % 8 == 0, "WMMA 16B alignment!");
};

// Exact CPU FP32 reference evaluator for V16 P7L32 ("OXP7")
inline void cpu_eval_single_p7l32(
    const int16_t* model, uint64_t P, uint64_t O,
    float& out_val_disc, float& out_win_logit, float out_pol[64]
) {
    using L = Aoi64P7L32Layout;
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

    // 1. 30-Instance 7-Family Pattern Eval
    float pv[30] = {0};
    for (int inst = 0; inst < 30; ++inst) {
        int len = (inst >= 26) ? 7 : 8;
        uint32_t pk = 0u;
        for (int k = 0; k < len; ++k) {
            int sq = P7_SQS[inst][k];
            uint32_t bp = (uint32_t)((P >> sq) & 1ULL);
            uint32_t bo = (uint32_t)((O >> sq) & 1ULL);
            pk |= ((bp + (bo << 1)) << (k * 2));
        }
        CanonPat cp = (inst < 8)  ? canon_nosym_swap_8_packed(pk)
                    : ((inst < 26) ? canon_pal_swap_8_packed(pk) : canon_pal_swap_7_packed(pk));
        if (cp.sign == 0) continue;
        int off, sci;
        if (inst < 8)       { off = L::OFF_PAT_C24;  sci = L::SC_PAT_C24; }
        else if (inst < 12) { off = L::OFF_PAT_EDGE; sci = L::SC_PAT_EDGE; }
        else if (inst < 16) { off = L::OFF_PAT_ROW2; sci = L::SC_PAT_ROW2; }
        else if (inst < 20) { off = L::OFF_PAT_ROW3; sci = L::SC_PAT_ROW3; }
        else if (inst < 24) { off = L::OFF_PAT_ROW4; sci = L::SC_PAT_ROW4; }
        else if (inst < 26) { off = L::OFF_PAT_D8;   sci = L::SC_PAT_D8; }
        else                { off = L::OFF_PAT_D7;   sci = L::SC_PAT_D7; }
        pv[inst] = W(off, sci, cp.idx) * (float)cp.sign;
    }

    float q14[4], q15[4];
    for (int q = 0; q < 4; ++q) {
        q14[q] = pv[q] + pv[q + 4];
        q15[q] = std::max(pv[q], pv[q + 4]);
    }
    float p_sums[7] = {
        q14[0] + q14[1] + q14[2] + q14[3],
        pv[8]  + pv[9]  + pv[10] + pv[11],
        pv[12] + pv[13] + pv[14] + pv[15],
        pv[16] + pv[17] + pv[18] + pv[19],
        pv[20] + pv[21] + pv[22] + pv[23],
        pv[24] + pv[25],
        pv[26] + pv[27] + pv[28] + pv[29],
    };
    float pat_tot = p_sums[0] + p_sums[1] + p_sums[2] + p_sums[3] + p_sums[4] + p_sums[5] + p_sums[6];

    float gl24[24];
    compute_global_scalars_v4(P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o, gl24);

    // Exact 32-lane Global Context Bus: [glob24(24), p_sums(7), ph2(1)]
    float aux32[32];
    for (int i = 0; i < 24; ++i) aux32[i] = gl24[i];
    for (int i = 0; i < 7; ++i)  aux32[24 + i] = p_sums[i];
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

    // 3. 6-Tick Looped Trunk [0, 1, 2, 0, 1, 2]
    float xn[64][C];
    for (int t = 0; t < L::N_TICKS; ++t) {
        int b  = (t < 3) ? t : (t - 3);
        int bo = L::blk_off(b);
        int sb = L::sc_blk_base(b);

        for (int sq = 0; sq < 64; ++sq) {
            float s2 = 0.0f;
            for (int c = 0; c < C; ++c) s2 += x[sq][c] * x[sq][c];
            float inv = 1.0f / std::sqrt(s2 / (float)C + 1e-5f);
            for (int c = 0; c < C; ++c) xn[sq][c] = x[sq][c] * inv * W(L::OFF_TICK_RMS_G, L::SC_TICK_RMS_G, t * C + c);
        }
        float row_m[8][C] = {{0}}, col_m[8][C] = {{0}}, gm[C] = {0};
        for (int r = 0; r < 8; ++r) {
            for (int cl = 0; cl < 8; ++cl) {
                int sq = r * 8 + cl;
                for (int c = 0; c < C; ++c) {
                    float v = xn[sq][c];
                    row_m[r][c] += v * 0.125f;
                    col_m[cl][c] += v * 0.125f;
                    gm[c] += v * (1.0f / 64.0f);
                }
            }
        }
        float se_d[C] = {0};
        if (t >= 4) {
            int off1 = (t == 4) ? L::OFF_SE0_W1 : L::OFF_SE1_W1;
            int sc1  = (t == 4) ? L::SC_SE0_W1  : L::SC_SE1_W1;
            int off2 = (t == 4) ? L::OFF_SE0_W2 : L::OFF_SE1_W2;
            int sc2  = (t == 4) ? L::SC_SE0_W2  : L::SC_SE1_W2;
            float se_in[40];
            for (int c = 0; c < 32; ++c) se_in[c] = gm[c];
            for (int j = 0; j < 6; ++j)  se_in[32 + j] = g_ctx[j];
            se_in[38] = ph; se_in[39] = ph2;
            float s2v[2];
            for (int r = 0; r < 2; ++r) {
                float a = 0.0f;
                for (int k = 0; k < 40; ++k) a += W(off1, sc1, r * 40 + k) * se_in[k];
                s2v[r] = hswish_f32(a);
            }
            for (int c = 0; c < C; ++c) {
                se_d[c] = 0.5f * std::tanh(W(off2, sc2, c * 2) * s2v[0] + W(off2, sc2, c * 2 + 1) * s2v[1]);
            }
        }
        float gamma[C], beta[C];
        for (int c = 0; c < C; ++c) {
            gamma[c] = 1.0f + W(L::OFF_TICK_G, L::SC_TICK_G, t * C + c)
                     + ph * W(bo + L::BO_FILM_G, sb + 4, c) + ph2 * W(bo + L::BO_FILM_G, sb + 4, C + c)
                     + se_d[c];
            beta[c]  = W(L::OFF_TICK_B, L::SC_TICK_B, t * C + c)
                     + ph * W(bo + L::BO_PH_W, sb + 3, c) + ph2 * W(bo + L::BO_PH_W, sb + 3, C + c);
        }

        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, cl = sq & 7;
            float u[C];
            for (int c = 0; c < C; ++c) {
                float s0 = xn[sq][c], s1 = 0.0f, s2 = 0.0f;
                if (r > 0) s1 += xn[sq - 8][c];
                if (r < 7) s1 += xn[sq + 8][c];
                if (cl > 0) s1 += xn[sq - 1][c];
                if (cl < 7) s1 += xn[sq + 1][c];
                if (r > 0 && cl > 0) s2 += xn[sq - 9][c];
                if (r > 0 && cl < 7) s2 += xn[sq - 7][c];
                if (r < 7 && cl > 0) s2 += xn[sq + 7][c];
                if (r < 7 && cl < 7) s2 += xn[sq + 9][c];
                float dw = s0 * W(bo + L::BO_DW_W, sb + 0, c * 3 + 0)
                         + s1 * W(bo + L::BO_DW_W, sb + 0, c * 3 + 1)
                         + s2 * W(bo + L::BO_DW_W, sb + 0, c * 3 + 2);
                float ax = (row_m[r][c] + col_m[cl][c]) * W(bo + L::BO_AX_W, sb + 1, c)
                         + gm[c] * W(bo + L::BO_AX_W, sb + 1, C + c);
                u[c] = (dw + ax + W(bo + L::BO_DW_B, sb + 2, c)) * gamma[c] + beta[c];
            }
            float h[L::PW_H];
            for (int j = 0; j < L::PW_H; ++j) {
                float a = W(bo + L::BO_PW1_B, sb + 6, j);
                for (int c = 0; c < C; ++c) a += W(bo + L::BO_PW1_W, sb + 5, j * C + c) * u[c];
                h[j] = hswish_f32(a);
            }
            for (int c = 0; c < C; ++c) {
                float a = W(bo + L::BO_PW2_B, sb + 8, c);
                for (int j = 0; j < L::PW_H; ++j) a += W(bo + L::BO_PW2_W, sb + 7, j * C + c) * h[j];
                x[sq][c] += a;
            }
        }
    }

    // 4. Final RMSNorm + pools (xm, xmx, xem)
    float xf[64][C], xm[C] = {0}, xmx[C], xem[C] = {0};
    for (int c = 0; c < C; ++c) xmx[c] = -1e30f;
    for (int sq = 0; sq < 64; ++sq) {
        float s2 = 0.0f;
        for (int c = 0; c < C; ++c) s2 += x[sq][c] * x[sq][c];
        float inv = 1.0f / std::sqrt(s2 / (float)C + 1e-5f);
        bool is_edge = ((EDGE_RING_MASK >> sq) & 1ULL) != 0ULL;
        for (int c = 0; c < C; ++c) {
            float v = x[sq][c] * inv * W(L::OFF_FINAL_RMS_G, L::SC_FINAL_RMS, c);
            xf[sq][c] = v;
            xm[c] += v * (1.0f / 64.0f);
            if (v > xmx[c]) xmx[c] = v;
            if (is_edge) xem[c] += v * (1.0f / 28.0f);
        }
    }

    float tb = std::min(3.0f, std::max(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
    int bi = (int)std::floor(tb);
    float fr = tb - (float)bi;
    int b0 = std::min(3, bi), b1 = std::min(3, bi + 1);
    float pbw[4] = {0, 0, 0, 0};
    pbw[b0] += 1.0f - fr; pbw[b1] += fr;

    // 5. Policy Head (POL_H = 16)
    if (out_pol != nullptr) {
        float p_ctx[8];
        for (int r = 0; r < 2; ++r) {
            float a = 0.0f;
            for (int c = 0; c < C; ++c) a += W(L::OFF_POL_XM_W1, L::SC_POL_XM_W1, r * C + c) * xm[c];
            p_ctx[r] = std::tanh(a);
        }
        for (int j = 0; j < 6; ++j) p_ctx[2 + j] = g_ctx[j];
        float pw2_eff[L::POL_H];
        for (int j = 0; j < L::POL_H; ++j) {
            float a = 0.0f;
            for (int b = 0; b < 4; ++b) a += pbw[b] * W(L::OFF_POL_W2, L::SC_POL_W2, b * L::POL_H + j);
            for (int k = 0; k < 8; ++k) a += W(L::OFF_POL_CTX_W2, L::SC_POL_CTX_W2, j * 8 + k) * p_ctx[k];
            pw2_eff[j] = a;
        }
        float pb2_eff = 0.0f;
        for (int b = 0; b < 4; ++b) pb2_eff += pbw[b] * W(L::OFF_POL_B2, L::SC_POL_B2, b);
        float pg[L::POL_H], pbl[L::POL_H];
        for (int j = 0; j < L::POL_H; ++j) {
            pg[j]  = 1.0f + ph * W(L::OFF_POL_FILM_G1, L::SC_POL_FILM_G1, j) + ph2 * W(L::OFF_POL_FILM_G1, L::SC_POL_FILM_G1, L::POL_H + j);
            pbl[j] = ph * W(L::OFF_POL_PH_W1, L::SC_POL_PH_W1, j) + ph2 * W(L::OFF_POL_PH_W1, L::SC_POL_PH_W1, L::POL_H + j);
        }
        for (int sq = 0; sq < 64; ++sq) {
            int orb = sq_d4_orbit(sq);
            float acc = pb2_eff;
            for (int j = 0; j < L::POL_H; ++j) {
                float a = 0.0f;
                for (int c = 0; c < C; ++c) a += W(L::OFF_POL_W1, L::SC_POL_W1, j * C + c) * xf[sq][c];
                float pos = W(L::OFF_POL_POS_B1, L::SC_POL_POS_B1, orb * L::POL_H + j)
                          + ph * W(L::OFF_POL_POS_B1, L::SC_POL_POS_B1, (AX7_ORBITS + orb) * L::POL_H + j);
                acc += hswish_f32((a + pos) * pg[j] + pbl[j]) * pw2_eff[j];
            }
            out_pol[sq] = acc;
        }
    }

    // 6. Value + Win Head (VAL_IN = 131: [xm(32), xmx(32), xem(32), glob24(24), p_sums(7), c24_minmax(4)])
    float vin[L::VAL_IN];
    for (int c = 0; c < C; ++c) { vin[c] = xm[c]; vin[C + c] = xmx[c]; vin[2 * C + c] = xem[c]; }
    for (int i = 0; i < 24; ++i) vin[3 * C + i] = gl24[i];
    for (int i = 0; i < 7; ++i)  vin[3 * C + 24 + i] = p_sums[i];
    vin[3 * C + 31] = std::max(std::max(q14[0], q14[1]), std::max(q14[2], q14[3]));
    vin[3 * C + 32] = std::min(std::min(q14[0], q14[1]), std::min(q14[2], q14[3]));
    vin[3 * C + 33] = std::max(std::max(q15[0], q15[1]), std::max(q15[2], q15[3]));
    vin[3 * C + 34] = std::min(std::min(q15[0], q15[1]), std::min(q15[2], q15[3]));

    float vh[L::VAL_H];
    for (int j = 0; j < L::VAL_H; ++j) {
        float a = W(L::OFF_VAL_B1, L::SC_VAL_B1, j);
        for (int k = 0; k < L::VAL_IN; ++k) a += W(L::OFF_VAL_W1, L::SC_VAL_W1, j * L::VAL_IN + k) * vin[k];
        vh[j] = hswish_f32(a);
    }
    float v_out = 0.0f, w_out = 0.0f;
    for (int b = 0; b < 4; ++b) {
        v_out += pbw[b] * W(L::OFF_VAL_B2, L::SC_VAL_B2, b);
        w_out += pbw[b] * W(L::OFF_WIN_B2, L::SC_WIN_B2, b);
        for (int j = 0; j < L::VAL_H; ++j) {
            v_out += pbw[b] * W(L::OFF_VAL_W2, L::SC_VAL_W2, b * L::VAL_H + j) * vh[j];
            w_out += pbw[b] * W(L::OFF_WIN_W2, L::SC_WIN_W2, b * L::VAL_H + j) * vh[j];
        }
        for (int f = 0; f < 7; ++f) {
            v_out += pbw[b] * W(L::OFF_VAL_SKIP, L::SC_VAL_SKIP, b * 7 + f) * p_sums[f];
        }
    }
    out_val_disc  = v_out;
    out_win_logit = w_out;
}

} // namespace othello_v9
