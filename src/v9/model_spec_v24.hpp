#pragma once

#include <cmath>
#include <cstdint>
#include <algorithm>
#include "model_spec_v19.hpp"

namespace othello_v9 {

// ============================================================================
// Aoi-64 V24-Carrier-P32 ("OX24") — Carrier-Demodulated Deep-PV Fast-P32 Spec
// ============================================================================
// Upgrades OX23b (all-time record MID=3.377 d, LA=4.220 d, 96.5us @ B=256) with:
//   1. STRICT <= 65,331 B (exact 64,976 B = 63.453 KB, 16B aligned, 72/80 scales, 0 spills!)
//   2. 48 B Frozen OLS5 Carrier Demodulation (f0_lo[12] + f0_hi[12], 2 scales):
//      * Exact linear carrier f0(s) computed in registers from 5-Fam sums + 7 bitboard scalars
//      * Q1.15 trunk predicts ONLY bounded tactical residual delta_v -> V = 64 * tanh((f0 + dV) / 64)!
//   3. Restored Deep-PV Phase Buckets for 22-ply deep MCTS PV leaves (emp=10..22!):
//      * 6 Value+Win buckets centered on {52, 42, 34, 27, 20, 13}
//      * 4 Policy buckets centered on {50, 38, 27, 16}
//   4. Exact same 5-Fam 22-Instance Patterns (OFF_PAT_*/SC_PAT_* identical to OX19/OX20/OX22/OX23 ->
//      plug-and-play CpuPatternOrdererAoi64P5!), 4 untied PW=48 blocks, POL_H=32, VAL_H=32!
//   5. Low-VGPR RDNA4 kernel hygiene (<= 198 VGPRs, 0 spills, 0 scratch, <= 96 us @ B=256!).
// ============================================================================

static constexpr uint32_t MAGIC_AOI64_V24 = 0x3432584Fu;  // "OX24" little-endian
static constexpr uint32_t VER_AOI64_V24   = 24u;

OTH4_HD void phase_buckets_6_v24(float empties, float pb[6]) {
    pb[0] = pb[1] = pb[2] = pb[3] = pb[4] = pb[5] = 0.0f;
    if (empties >= 52.0f) {
        pb[0] = 1.0f;
    } else if (empties >= 42.0f) {
        float t = (52.0f - empties) * 0.1f;
        pb[0] = 1.0f - t; pb[1] = t;
    } else if (empties >= 34.0f) {
        float t = (42.0f - empties) * 0.125f;
        pb[1] = 1.0f - t; pb[2] = t;
    } else if (empties >= 27.0f) {
        float t = (34.0f - empties) * (1.0f / 7.0f);
        pb[2] = 1.0f - t; pb[3] = t;
    } else if (empties >= 20.0f) {
        float t = (27.0f - empties) * (1.0f / 7.0f);
        pb[3] = 1.0f - t; pb[4] = t;
    } else if (empties >= 13.0f) {
        float t = (20.0f - empties) * (1.0f / 7.0f);
        pb[4] = 1.0f - t; pb[5] = t;
    } else {
        pb[5] = 1.0f;
    }
}

OTH4_HD void phase_buckets_4_v24(float empties, float pb4[4]) {
    pb4[0] = pb4[1] = pb4[2] = pb4[3] = 0.0f;
    if (empties >= 50.0f) {
        pb4[0] = 1.0f;
    } else if (empties >= 38.0f) {
        float t = (50.0f - empties) * (1.0f / 12.0f);
        pb4[0] = 1.0f - t; pb4[1] = t;
    } else if (empties >= 27.0f) {
        float t = (38.0f - empties) * (1.0f / 11.0f);
        pb4[1] = 1.0f - t; pb4[2] = t;
    } else if (empties >= 16.0f) {
        float t = (27.0f - empties) * (1.0f / 11.0f);
        pb4[2] = 1.0f - t; pb4[3] = t;
    } else {
        pb4[3] = 1.0f;
    }
}

struct Aoi64V24Layout {
    static constexpr int C         = 32;
    static constexpr int CK        = 2;
    static constexpr int N_UNIQ    = 4;
    static constexpr int N_TICKS   = 4;
    static constexpr int PW_H      = 48;   // Uniform PW=48 across all 4 untied blocks (n_ht=3!)
    static constexpr int POL_H     = 32;   // Exact 2 WMMA N-tiles!
    static constexpr int N_PB      = 6;    // 6 Deep-PV buckets: {52, 42, 34, 27, 20, 13}
    static constexpr int VAL_H     = 32;   // Full Wave32 utilization!
    static constexpr int PAT_FAMS  = 5;    // C24, Edge, Row2, Diag8, Diag7
    static constexpr int VAL_IN    = 3 * C + 33; // 129
    static constexpr int G_CTX     = 6;
    static constexpr int SE_R      = 4;
    static constexpr int N_SE      = 2;    // Deep ticks 2 & 3
    static constexpr int SE_IN     = C + 8; // 40
    static constexpr int F0_DIM    = 12;   // 5 pattern sums + [dd, md, st, frd, cor, par, 1]
    static constexpr int HDR_I16   = 104;  // 208 B

    // Per-block internal int16 offsets (9 tensors/block, uniform PW_H = 48)
    static constexpr int BO_DW_W   = 0;               // 96
    static constexpr int BO_AX_W   = BO_DW_W + 3 * C; // 96
    static constexpr int BO_DW_B   = BO_AX_W + 3 * C; // 32
    static constexpr int BO_PH_W   = BO_DW_B + C;     // 64
    static constexpr int BO_FILM_G = BO_PH_W + 2 * C; // 64
    static constexpr int BO_PW1_W  = BO_FILM_G + 2 * C; // 352 (%8==0)
    static constexpr int BO_PW1_B  = BO_PW1_W + PW_H * C; // 1888
    static constexpr int BO_PW2_W  = BO_PW1_B + PW_H;     // 1936 (%8==0)
    static constexpr int BO_PW2_B  = BO_PW2_W + PW_H * C; // 3472
    static constexpr int BLK_I16   = BO_PW2_B + C;        // 3504 (%8==0)

    // Exact 5-Family Pattern Table Offsets (IDENTICAL to OX19/OX20/OX22/OX23!)
    static constexpr int OFF_PAT_C24     = HDR_I16;                    // 104,  size 3280
    static constexpr int OFF_PAT_EDGE    = OFF_PAT_C24  + 3280;        // 3384, size 1640
    static constexpr int OFF_PAT_ROW2    = OFF_PAT_EDGE + 1640;        // 5024, size 1640
    static constexpr int OFF_PAT_D8      = OFF_PAT_ROW2 + 1640;        // 6664, size 1640
    static constexpr int OFF_PAT_D7      = OFF_PAT_D8   + 1640;        // 8304, size 560

    // Stem (16 -> 32)
    static constexpr int OFF_STEM_W      = OFF_PAT_D7   + 560;         // 8864 (%8==0), size 512
    static constexpr int OFF_STEM_PAT_G  = OFF_STEM_W     + C * AX7_C_IN; // 9376, size 32
    static constexpr int OFF_STEM_POS_B  = OFF_STEM_PAT_G + C;         // 9408, size 320
    static constexpr int OFF_STEM_PH_W   = OFF_STEM_POS_B + AX7_ORBITS * C; // 9728, size 64

    // Global Context Bus (aux32 -> g_ctx[6])
    static constexpr int OFF_GLOB_W      = OFF_STEM_PH_W + 2 * C;      // 9792 (%8==0), size 192

    // Per-Tick Specialization (4 ticks) + Mid-Trunk PE (after tick 1)
    static constexpr int OFF_TICK_RMS_G  = OFF_GLOB_W     + G_CTX * 32;  // 9984,  size 128
    static constexpr int OFF_TICK_G      = OFF_TICK_RMS_G + N_TICKS * C; // 10112, size 128
    static constexpr int OFF_TICK_B      = OFF_TICK_G     + N_TICKS * C; // 10240, size 128
    static constexpr int OFF_MID_POS_B   = OFF_TICK_B     + N_TICKS * C; // 10368, size 640

    // 4 Untied Uniform PW=48 Blocks (192 total PW!)
    static constexpr int OFF_BLK0        = OFF_MID_POS_B + 2 * AX7_ORBITS * C; // 11008 (%8==0)
    static constexpr int OFF_BLK1        = OFF_BLK0 + BLK_I16;         // 14512 (%8==0)
    static constexpr int OFF_BLK2        = OFF_BLK1 + BLK_I16;         // 18016 (%8==0)
    static constexpr int OFF_BLK3        = OFF_BLK2 + BLK_I16;         // 21520 (%8==0)
    static constexpr int OFF_BLKS_END    = OFF_BLK3 + BLK_I16;         // 25024 (%8==0)

    static constexpr int blk_off(int b) { return OFF_BLK0 + b * BLK_I16; }

    // 2 Rank-4 Bounded SE-FiLM Modules (Ticks 2 & 3)
    static constexpr int SE_ONE_I16      = SE_R * SE_IN + C * SE_R;    // 288 (%8==0)
    static constexpr int OFF_SE_BASE     = OFF_BLKS_END;               // 25024, size 576
    static constexpr int se_w1_off(int s){ return OFF_SE_BASE + s * SE_ONE_I16; }
    static constexpr int se_w2_off(int s){ return se_w1_off(s) + SE_R * SE_IN; }

    static constexpr int OFF_FINAL_RMS_G = OFF_SE_BASE + N_SE * SE_ONE_I16; // 25600 (%8==0), size 32

    // 2x Upgraded 2-WMMA-Tile Policy Head (POL_H = 32, Deep-PV buckets {50, 38, 27, 16}!)
    static constexpr int OFF_POL_W1      = OFF_FINAL_RMS_G + C;             // 25632 (%8==0), size 1024
    static constexpr int OFF_POL_POS_B1  = OFF_POL_W1      + POL_H * C;     // 26656, size 640
    static constexpr int OFF_POL_PH_W1   = OFF_POL_POS_B1  + 2 * AX7_ORBITS * POL_H; // 27296, size 64
    static constexpr int OFF_POL_FILM_G1 = OFF_POL_PH_W1   + 2 * POL_H;     // 27360, size 64
    static constexpr int OFF_POL_XM_W1   = OFF_POL_FILM_G1 + 2 * POL_H;     // 27424, size 64
    static constexpr int OFF_POL_CTX_W2  = OFF_POL_XM_W1   + 2 * C;         // 27488, size 256
    static constexpr int OFF_POL_W2      = OFF_POL_CTX_W2  + POL_H * 8;     // 27744, size 128
    static constexpr int OFF_POL_B2      = OFF_POL_W2      + 4 * POL_H;     // 27872, size 4

    // 6-Phase-Bucket Full-Wave32 Value + Win Head (Deep-PV buckets {52, 42, 34, 27, 20, 13}!)
    static constexpr int OFF_VAL_SKIP    = OFF_POL_B2      + 4;             // 27876, size 30
    static constexpr int OFF_VAL_W1      = OFF_VAL_SKIP    + N_PB * PAT_FAMS; // 27906, size 4128
    static constexpr int OFF_VAL_B1      = OFF_VAL_W1      + VAL_H * VAL_IN; // 32034, size 32
    static constexpr int OFF_VAL_W2      = OFF_VAL_B1      + VAL_H;         // 32066, size 192
    static constexpr int OFF_VAL_B2      = OFF_VAL_W2      + N_PB * VAL_H;  // 32258, size 6
    static constexpr int OFF_WIN_W2      = OFF_VAL_B2      + N_PB;          // 32264, size 192
    static constexpr int OFF_WIN_B2      = OFF_WIN_W2      + N_PB * VAL_H;  // 32456, size 6

    // 48 B Frozen OLS5 Carrier Demodulation (f0_lo[12] + f0_hi[12], emp knots 14..42!)
    static constexpr int OFF_F0_LO       = OFF_WIN_B2      + N_PB;          // 32462, size 12
    static constexpr int OFF_F0_HI       = OFF_F0_LO       + F0_DIM;        // 32474, size 12

    static constexpr int RAW_I16         = OFF_F0_HI       + F0_DIM;        // 32486
    static constexpr int TOTAL_I16       = ((RAW_I16 + 7) / 8) * 8;         // 32488 (2 i16 pad)
    static constexpr int TOTAL_BYTES     = TOTAL_I16 * 2;                   // 64,976 B = 63.453 KB!

    // Scale indices (72 scales <= 80; 5-Fam SC_PAT_* IDENTICAL to OX19/OX20/OX22/OX23!)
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
    static constexpr int SC_SE_BASE      = SC_BLK_BASE + N_UNIQ * 9; // 50..53 (2 * 2 = 4)
    static constexpr int sc_se_w1(int s) { return SC_SE_BASE + s * 2; }
    static constexpr int sc_se_w2(int s) { return SC_SE_BASE + s * 2 + 1; }
    static constexpr int SC_FINAL_RMS    = SC_SE_BASE + N_SE * 2;    // 54
    static constexpr int SC_POL_W1       = SC_FINAL_RMS    + 1;      // 55
    static constexpr int SC_POL_POS_B1   = SC_POL_W1       + 1;      // 56
    static constexpr int SC_POL_PH_W1    = SC_POL_POS_B1   + 1;      // 57
    static constexpr int SC_POL_FILM_G1  = SC_POL_PH_W1    + 1;      // 58
    static constexpr int SC_POL_XM_W1    = SC_POL_FILM_G1  + 1;      // 59
    static constexpr int SC_POL_CTX_W2   = SC_POL_XM_W1    + 1;      // 60
    static constexpr int SC_POL_W2       = SC_POL_CTX_W2   + 1;      // 61
    static constexpr int SC_POL_B2       = SC_POL_W2       + 1;      // 62
    static constexpr int SC_VAL_SKIP     = SC_POL_B2       + 1;      // 63
    static constexpr int SC_VAL_W1       = SC_VAL_SKIP     + 1;      // 64
    static constexpr int SC_VAL_B1       = SC_VAL_W1       + 1;      // 65
    static constexpr int SC_VAL_W2       = SC_VAL_B1       + 1;      // 66
    static constexpr int SC_VAL_B2       = SC_VAL_W2       + 1;      // 67
    static constexpr int SC_WIN_W2       = SC_VAL_B2       + 1;      // 68
    static constexpr int SC_WIN_B2       = SC_WIN_W2       + 1;      // 69
    static constexpr int SC_F0_LO        = SC_WIN_B2       + 1;      // 70
    static constexpr int SC_F0_HI        = SC_F0_LO        + 1;      // 71
    static constexpr int N_SCALES        = SC_F0_HI        + 1;      // 72 <= 80!
};

static_assert(Aoi64V24Layout::TOTAL_BYTES == 64976, "Aoi64V24Layout byte size check");
static_assert(Aoi64V24Layout::TOTAL_BYTES <= 65331, "Aoi64V24Layout must be <= 63.800 KB");
static_assert(Aoi64V24Layout::TOTAL_BYTES % 16 == 0, "Aoi64V24Layout must be 16-byte aligned");
static_assert(Aoi64V24Layout::N_SCALES == 72 && Aoi64V24Layout::N_SCALES <= 80, "Aoi64V24Layout scale cap");
static_assert(Aoi64V24Layout::OFF_STEM_W % 8 == 0 && Aoi64V24Layout::OFF_BLK0 % 8 == 0 && Aoi64V24Layout::OFF_POL_W1 % 8 == 0, "16B WMMA align");
static_assert(Aoi64V24Layout::OFF_PAT_C24  == Aoi64V19Layout::OFF_PAT_C24,  "C24 offset parity w/ OX19");
static_assert(Aoi64V24Layout::OFF_PAT_EDGE == Aoi64V19Layout::OFF_PAT_EDGE, "Edge offset parity w/ OX19");
static_assert(Aoi64V24Layout::OFF_PAT_ROW2 == Aoi64V19Layout::OFF_PAT_ROW2, "Row2 offset parity w/ OX19");
static_assert(Aoi64V24Layout::OFF_PAT_D8   == Aoi64V19Layout::OFF_PAT_D8,   "D8 offset parity w/ OX19");
static_assert(Aoi64V24Layout::OFF_PAT_D7   == Aoi64V19Layout::OFF_PAT_D7,   "D7 offset parity w/ OX19");
static_assert(Aoi64V24Layout::SC_PAT_C24   == Aoi64V19Layout::SC_PAT_C24,   "C24 scale parity w/ OX19");
static_assert(Aoi64V24Layout::SC_PAT_EDGE  == Aoi64V19Layout::SC_PAT_EDGE,  "Edge scale parity w/ OX19");
static_assert(Aoi64V24Layout::SC_PAT_ROW2  == Aoi64V19Layout::SC_PAT_ROW2,  "Row2 scale parity w/ OX19");
static_assert(Aoi64V24Layout::SC_PAT_D8    == Aoi64V19Layout::SC_PAT_D8,    "D8 scale parity w/ OX19");
static_assert(Aoi64V24Layout::SC_PAT_D7    == Aoi64V19Layout::SC_PAT_D7,    "D7 scale parity w/ OX19");

// Exact CPU FP32 reference evaluator for Aoi-64 V24-Carrier-P32 ("OX24")
inline void cpu_eval_single_v24(
    const int16_t* model, uint64_t P, uint64_t O,
    float& out_val_disc, float& out_win_logit, float out_pol[64]
) {
    using L = Aoi64V24Layout;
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

    // 3. 4 Untied Uniform PW=48 C=32 Diag-Axial Blocks + Mid-PE (after tick 1) + 2x SE (ticks 2 & 3)
    float xn[64][C];
    for (int t = 0; t < L::N_TICKS; ++t) {
        int bo = L::blk_off(t);
        int sb = L::SC_BLK_BASE + t * 9;

        for (int sq = 0; sq < 64; ++sq) {
            float s2 = 0.0f;
            for (int c = 0; c < C; ++c) s2 += x[sq][c] * x[sq][c];
            float inv = 1.0f / std::sqrt(s2 / (float)C + 1e-5f);
            for (int c = 0; c < C; ++c) xn[sq][c] = x[sq][c] * inv * W(L::OFF_TICK_RMS_G, L::SC_TICK_RMS_G, t * C + c);
        }

        float se_g[C] = {0};
        if (t >= 2) {
            int s = t - 2;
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
            float h[L::PW_H];
            for (int m = 0; m < L::PW_H; ++m) {
                float a = W(bo + L::BO_PW1_B, sb + 6, m);
                for (int c = 0; c < C; ++c) a += W(bo + L::BO_PW1_W, sb + 5, m * C + c) * u[sq][c];
                h[m] = hswish_f32(a);
            }
            for (int c = 0; c < C; ++c) {
                float a = W(bo + L::BO_PW2_B, sb + 8, c);
                for (int m = 0; m < L::PW_H; ++m) a += W(bo + L::BO_PW2_W, sb + 7, m * C + c) * h[m];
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

    // Spatial pooling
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

    // 5. 2x Upgraded Policy Head (POL_H = 32, Deep-PV buckets {50, 38, 27, 16}!)
    if (out_pol != nullptr) {
        float pb4[4];
        phase_buckets_4_v24((float)empties, pb4);
        float w_early = pb4[0] + pb4[1];
        float w_late  = pb4[2] + pb4[3];

        float sp[2] = {0.0f, 0.0f};
        for (int k = 0; k < 2; ++k) {
            float a = 0.0f;
            for (int c = 0; c < C; ++c) a += W(L::OFF_POL_XM_W1, L::SC_POL_XM_W1, k * C + c) * xm[c];
            sp[k] = std::tanh(a);
        }
        float pctx8[8] = {sp[0], sp[1], g_ctx[0], g_ctx[1], g_ctx[2], g_ctx[3], g_ctx[4], g_ctx[5]};
        float pw2_eff[L::POL_H];
        for (int m = 0; m < L::POL_H; ++m) {
            float bw = 0.0f;
            for (int b = 0; b < 4; ++b) bw += pb4[b] * W(L::OFF_POL_W2, L::SC_POL_W2, b * L::POL_H + m);
            float dw = 0.0f;
            for (int k = 0; k < 8; ++k) dw += W(L::OFF_POL_CTX_W2, L::SC_POL_CTX_W2, m * 8 + k) * pctx8[k];
            pw2_eff[m] = bw + dw;
        }
        float pb2_v = 0.0f;
        for (int b = 0; b < 4; ++b) pb2_v += pb4[b] * W(L::OFF_POL_B2, L::SC_POL_B2, b);

        for (int sq = 0; sq < 64; ++sq) {
            int orb = sq_d4_orbit(sq);
            float lg = pb2_v;
            for (int m = 0; m < L::POL_H; ++m) {
                float a = 0.0f;
                for (int c = 0; c < C; ++c) a += W(L::OFF_POL_W1, L::SC_POL_W1, m * C + c) * x[sq][c];
                float g = 1.0f + ph * W(L::OFF_POL_FILM_G1, L::SC_POL_FILM_G1, m)
                               + ph2 * W(L::OFF_POL_FILM_G1, L::SC_POL_FILM_G1, L::POL_H + m);
                float b = ph * W(L::OFF_POL_PH_W1, L::SC_POL_PH_W1, m)
                        + ph2 * W(L::OFF_POL_PH_W1, L::SC_POL_PH_W1, L::POL_H + m)
                        + w_early * W(L::OFF_POL_POS_B1, L::SC_POL_POS_B1, orb * L::POL_H + m)
                        + w_late  * W(L::OFF_POL_POS_B1, L::SC_POL_POS_B1, (AX7_ORBITS + orb) * L::POL_H + m);
                lg += hswish_f32(a * g + b) * pw2_eff[m];
            }
            out_pol[sq] = lg;
        }
    }

    // 6. 6-Phase-Bucket Deep-PV Value + Win Head + 48 B Frozen OLS5 Carrier Demodulation!
    float pb[L::N_PB];
    phase_buckets_6_v24((float)empties, pb);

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

    // Frozen OLS5 Carrier f0(s) (12 features matching fit_ols_v19 / CpuPatternOrdererAoi64P5, knots emp=14..42!)
    constexpr uint64_t CORNER_MASK = 0x8100000000000081ULL;
    float eg12[L::F0_DIM] = {
        p_sums[0], p_sums[1], p_sums[2], p_sums[3], p_sums[4],
        (float)(popcnt64(P) - popcnt64(O)),
        (float)(popcnt64(legal_p) - popcnt64(legal_o)),
        (float)(popcnt64(stable_p) - popcnt64(stable_o)),
        (float)(popcnt64(front_p) - popcnt64(front_o)),
        (float)(popcnt64(P & CORNER_MASK) - popcnt64(O & CORNER_MASK)),
        (empties & 1) ? 1.0f : -1.0f,
        1.0f
    };
    float t_f0 = std::min(1.0f, std::max(0.0f, ((float)empties - 14.0f) * (1.0f / 28.0f)));
    float f0_lo_v = 0.0f, f0_hi_v = 0.0f;
    for (int k = 0; k < L::F0_DIM; ++k) {
        f0_lo_v += W(L::OFF_F0_LO, L::SC_F0_LO, k) * eg12[k];
        f0_hi_v += W(L::OFF_F0_HI, L::SC_F0_HI, k) * eg12[k];
    }
    float f0 = (1.0f - t_f0) * f0_lo_v + t_f0 * f0_hi_v;
    out_val_disc  = 64.0f * std::tanh(f0 * (1.0f / 64.0f) + vv);
    out_win_logit = ww;
}

} // namespace othello_v9
