#pragma once

#include "model_spec_v7g2.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace othello_v9 {

// ============================================================================
// Aoi-64 V17-L32D ("OX17", 65,216 B = 63.688 KB <= 63.800 KB, 70 <= 80 scales)
//   - Fast Proven 3-Family Core Patterns (12.81 KB = 6,560 i16, exact half-wave!):
//     * C24(8), Edge(4), Row2(4) = 16 instances (clean OLS ~5.85-5.92 d, 0 branch divergence!)
//   - Hybrid 6-Tick C=32 Trunk (4 Unique Blocks: 2 Untied Early + 2 Recurrent Late!):
//     * PW_HS = {64, 64, 48, 48}, SCHEDULE = {0, 1, 2, 3, 2, 3} -> 6 FULL blocks, only 320 PW!
//     * Per-tick RMSNorm + per-tick FiLM (gamma/beta) across all 6 ticks
//     * NEW 4-Axis Full-Board Mixing: D4-3 DW3x3 + Row+Col Axial + Global + Diagonal Axial (diag1+diag2)!
//     * NEW Phase-Conditioned Mid-Trunk D4-Orbit Positional Re-Injection (mid_pos_b[2,10,32]) after Tick 2!
//     * Rank-4 Bounded SE-FiLM (se_r=4, 0.5*tanh) on all deep ticks (3, 4, 5)
//   - 2x Policy Head: POL_H = 32 (exact 2 WMMA N-tiles!) + Multiplicative Motif Selector
//   - 1.6x Value+Win Head: VAL_H = 32 (exact Wave32 full utilization, 0.0 us extra!),
//     VAL_IN = 127 ([xm(32), xem(32), xmx(32), gl31(31)]), RESTORED bounded 64.0*tanh(vv)!
//   - Exact 65,216 B (32,608 int16), 0 padding, 16-byte aligned, 100% CU-LDS resident!
// ============================================================================

constexpr uint32_t MAGIC_AOI64_V17 = 0x3731584Fu; // "OX17"
constexpr uint16_t VER_AOI64_V17   = 17;

struct Aoi64V17Layout {
    static constexpr int C        = 32;
    static constexpr int CK       = 2;
    static constexpr int N_UNIQ   = 4;
    static constexpr int N_TICKS  = 6;
    static constexpr int POL_H    = 32;
    static constexpr int VAL_H    = 32;
    static constexpr int PAT_FAMS = 3;
    static constexpr int VAL_IN   = 3 * C + 31; // 127
    static constexpr int G_CTX    = 6;
    static constexpr int SE_R     = 4;
    static constexpr int SE_IN    = C + 8;      // 40
    static constexpr int N_SE     = 3;          // Ticks 3, 4, 5

    // 3 Core Patterns (6,560 i16 = 13,120 B) — identical offsets & scales 0..2 to V7-B / V7-G2!
    static constexpr int OFF_PAT_C24  = AX7_HDR;             // 104
    static constexpr int OFF_PAT_EDGE = OFF_PAT_C24  + 3280; // 3384
    static constexpr int OFF_PAT_ROW2 = OFF_PAT_EDGE + 1640; // 5024

    // Stem (16 -> 32)
    static constexpr int OFF_STEM_W     = OFF_PAT_ROW2   + 1640;           // 6664 (%8==0)
    static constexpr int OFF_STEM_PAT_G = OFF_STEM_W     + C * AX7_C_IN;   // 7176
    static constexpr int OFF_STEM_POS_B = OFF_STEM_PAT_G + C;              // 7208
    static constexpr int OFF_STEM_PH_W  = OFF_STEM_POS_B + AX7_ORBITS * C; // 7528

    // Global Context Bus: glob_w[6, 32] (192 i16)
    static constexpr int OFF_GLOB_W     = OFF_STEM_PH_W  + 2 * C;          // 7592 (%8==0)

    // Per-Tick Specialization Tables (6 ticks x 32 ch) + Phase-Conditioned Mid-Trunk D4-Orbit PE
    static constexpr int OFF_TICK_RMS_G = OFF_GLOB_W     + G_CTX * 32;     // 7784
    static constexpr int OFF_TICK_G     = OFF_TICK_RMS_G + N_TICKS * C;    // 7976
    static constexpr int OFF_TICK_B     = OFF_TICK_G     + N_TICKS * C;    // 8168
    static constexpr int OFF_MID_POS_B  = OFF_TICK_B     + N_TICKS * C;    // 8360 (2*10*32 = 640)
    static constexpr int OFF_BLOCKS     = OFF_MID_POS_B  + 2 * AX7_ORBITS * C; // 9000 (%8==0)

    // Intra-block offsets (with Diagonal Axial ax_w[3, 32] = 96 i16!)
    // Spatial header = 352 i16 (%8==0 -> PW1_W and PW2_W are exact 16B aligned!)
    static constexpr int BO_DW_W   = 0;        // 3*C = 96
    static constexpr int BO_AX_W   = 3 * C;    // 3*C = 96 (row+col, global, diag1+diag2)
    static constexpr int BO_DW_B   = 6 * C;    // 1*C = 32
    static constexpr int BO_PH_W   = 7 * C;    // 2*C = 64
    static constexpr int BO_FILM_G = 9 * C;    // 2*C = 64
    static constexpr int BO_PW1_W  = 11 * C;   // 352 (%8==0)

    OTH4_HD static constexpr int blk_pw_h(int b) { return (b < 2) ? 64 : 48; }
    OTH4_HD static constexpr int tick_blk(int t) {
        return (t == 0) ? 0 : ((t == 1) ? 1 : ((t == 2 || t == 4) ? 2 : 3));
    }
    OTH4_HD static constexpr int bo_pw1_b(int b) { return BO_PW1_W + blk_pw_h(b) * C; }
    OTH4_HD static constexpr int bo_pw2_w(int b) { return bo_pw1_b(b) + blk_pw_h(b); }
    OTH4_HD static constexpr int bo_pw2_b(int b) { return bo_pw2_w(b) + blk_pw_h(b) * C; }

    static constexpr int SZ_BLK_64 = BO_PW1_W + (2 * C + 1) * 64 + C; // 4544 (%8==0)
    static constexpr int SZ_BLK_48 = BO_PW1_W + (2 * C + 1) * 48 + C; // 3504 (%8==0)

    OTH4_HD static constexpr int blk_off(int b) {
        return OFF_BLOCKS + ((b <= 2) ? (b * SZ_BLK_64) : (2 * SZ_BLK_64 + (b - 2) * SZ_BLK_48));
    }
    static constexpr int OFF_BLOCKS_END = OFF_BLOCKS + 2 * SZ_BLK_64 + 2 * SZ_BLK_48; // 25096 (%8==0)

    // Rank-4 Bounded SE-FiLM on Ticks 3, 4, 5: each = se_w1[4,40](160) + se_w2[32,4](128) = 288 i16
    static constexpr int SZ_SE_PAIR      = SE_R * SE_IN + C * SE_R; // 288 (%8==0)
    static constexpr int OFF_SE_BASE     = OFF_BLOCKS_END;          // 25096
    OTH4_HD static constexpr int se_w1_off(int s) { return OFF_SE_BASE + s * SZ_SE_PAIR; }
    OTH4_HD static constexpr int se_w2_off(int s) { return OFF_SE_BASE + s * SZ_SE_PAIR + SE_R * SE_IN; }
    static constexpr int OFF_FINAL_RMS_G = OFF_SE_BASE + N_SE * SZ_SE_PAIR; // 25960 (%8==0)

    // Policy Head (POL_H = 32, exact 2 WMMA N-tiles, C = 32)
    static constexpr int OFF_POL_W1      = OFF_FINAL_RMS_G + C;                       // 25992 (%8==0)
    static constexpr int OFF_POL_POS_B1  = OFF_POL_W1      + POL_H * C;               // 27016
    static constexpr int OFF_POL_PH_W1   = OFF_POL_POS_B1  + 2 * AX7_ORBITS * POL_H;  // 27656
    static constexpr int OFF_POL_FILM_G1 = OFF_POL_PH_W1   + 2 * POL_H;               // 27720
    static constexpr int OFF_POL_XM_W1   = OFF_POL_FILM_G1 + 2 * POL_H;               // 27784 (64)
    static constexpr int OFF_POL_CTX_W2  = OFF_POL_XM_W1   + 2 * C;                   // 27848 (256)
    static constexpr int OFF_POL_W2      = OFF_POL_CTX_W2  + POL_H * 8;               // 28104 (128)
    static constexpr int OFF_POL_B2      = OFF_POL_W2      + 4 * POL_H;               // 28232 (+4)

    // 4-Phase Value + Win Head (VAL_H = 32, exact Wave32 width, VAL_IN = 127)
    static constexpr int OFF_VAL_SKIP = OFF_POL_B2   + 4;              // 28236 (12)
    static constexpr int OFF_VAL_W1   = OFF_VAL_SKIP + 4 * PAT_FAMS;   // 28248 (%8==0) (4064)
    static constexpr int OFF_VAL_B1   = OFF_VAL_W1   + VAL_H * VAL_IN; // 32312 (32)
    static constexpr int OFF_VAL_W2   = OFF_VAL_B1   + VAL_H;          // 32344 (128)
    static constexpr int OFF_VAL_B2   = OFF_VAL_W2   + 4 * VAL_H;      // 32472 (4)
    static constexpr int OFF_WIN_W2   = OFF_VAL_B2   + 4;              // 32476 (128)
    static constexpr int OFF_WIN_B2   = OFF_WIN_W2   + 4 * VAL_H;      // 32604 (4)
    static constexpr int RAW_I16      = OFF_WIN_B2   + 4;              // 32608
    static constexpr int TOTAL_I16    = ((RAW_I16 + 7) / 8) * 8;       // 32608 (0 padding!)
    static constexpr int TOTAL_BYTES  = TOTAL_I16 * 2;                 // 65216 B

    // Scale indices (70 <= 80!)
    static constexpr int SC_PAT_C24    = 0;
    static constexpr int SC_PAT_EDGE   = 1;
    static constexpr int SC_PAT_ROW2   = 2;
    static constexpr int SC_STEM_W     = 3;
    static constexpr int SC_STEM_PAT_G = 4;
    static constexpr int SC_STEM_POS_B = 5;
    static constexpr int SC_STEM_PH_W  = 6;
    static constexpr int SC_GLOB_W     = 7;
    static constexpr int SC_TICK_RMS_G = 8;
    static constexpr int SC_TICK_G     = 9;
    static constexpr int SC_TICK_B     = 10;
    static constexpr int SC_MID_POS_B  = 11;

    OTH4_HD static constexpr int sc_blk_base(int b) { return 12 + b * 9; } // 12..47
    OTH4_HD static constexpr int sc_se_w1(int s)    { return 48 + s * 2; } // 48, 50, 52
    OTH4_HD static constexpr int sc_se_w2(int s)    { return 49 + s * 2; } // 49, 51, 53

    static constexpr int SC_FINAL_RMS    = 54;
    static constexpr int SC_POL_W1       = 55;
    static constexpr int SC_POL_POS_B1   = 56;
    static constexpr int SC_POL_PH_W1    = 57;
    static constexpr int SC_POL_FILM_G1  = 58;
    static constexpr int SC_POL_XM_W1    = 59;
    static constexpr int SC_POL_CTX_W2   = 60;
    static constexpr int SC_POL_W2       = 61;
    static constexpr int SC_POL_B2       = 62;
    static constexpr int SC_VAL_SKIP     = 63;
    static constexpr int SC_VAL_W1       = 64;
    static constexpr int SC_VAL_B1       = 65;
    static constexpr int SC_VAL_W2       = 66;
    static constexpr int SC_VAL_B2       = 67;
    static constexpr int SC_WIN_W2       = 68;
    static constexpr int SC_WIN_B2       = 69;
    static constexpr int N_SCALES        = 70;

    static_assert(TOTAL_BYTES == 65216, "V17-L32D must be exactly 65,216 B (63.688 KB)!");
    static_assert(TOTAL_BYTES <= 65331 && TOTAL_BYTES % 16 == 0, "V17 cap/alignment check!");
    static_assert(N_SCALES == 70 && N_SCALES <= 80, "V17 scale count check!");
    static_assert(OFF_STEM_W % 8 == 0 && OFF_BLOCKS % 8 == 0 && OFF_POL_W1 % 8 == 0 && OFF_VAL_W1 % 8 == 0, "WMMA 16B alignment!");
};

inline std::vector<int16_t> load_model_file_v17(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Failed to open V17 model: " + path);
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz != Aoi64V17Layout::TOTAL_BYTES) {
        std::fclose(f);
        throw std::runtime_error("Invalid V17 model size: " + std::to_string(sz));
    }
    std::vector<int16_t> data((size_t)sz / 2);
    if (std::fread(data.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fclose(f);
        throw std::runtime_error("Short read on V17 model: " + path);
    }
    std::fclose(f);
    uint32_t magic = (uint32_t)(uint16_t)data[0] | ((uint32_t)(uint16_t)data[1] << 16);
    if (magic != MAGIC_AOI64_V17) {
        throw std::runtime_error("Invalid V17 magic (expected OX17)");
    }
    return data;
}

// Exact CPU FP32 reference evaluator for Aoi-64 V17-L32D ("OX17")
inline void cpu_eval_single_v17(
    const int16_t* model, uint64_t P, uint64_t O,
    float& out_val_disc, float& out_win_logit, float out_pol[64]
) {
    using L = Aoi64V17Layout;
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

    // 1. 16-Instance 3-Core Pattern Lookup ({C24, Edge, Row2})
    float pv[16] = {0};
    for (int inst = 0; inst < 16; ++inst) {
        int p4 = v7_inst_to_pat4(inst);
        uint32_t pk = 0u;
        for (int i = 0; i < 8; ++i) {
            int sq = PAT4_SQS[p4][i];
            uint32_t bp = (uint32_t)((P >> sq) & 1ULL);
            uint32_t bo = (uint32_t)((O >> sq) & 1ULL);
            pk |= ((bp + (bo << 1)) << (i * 2));
        }
        CanonPat cp = (inst < 8) ? canon_nosym_swap_8_packed(pk) : canon_pal_swap_8_packed(pk);
        if (cp.sign == 0) continue;
        int off = (inst < 8) ? L::OFF_PAT_C24 : ((inst < 12) ? L::OFF_PAT_EDGE : L::OFF_PAT_ROW2);
        int sci = (inst < 8) ? L::SC_PAT_C24  : ((inst < 12) ? L::SC_PAT_EDGE  : L::SC_PAT_ROW2);
        pv[inst] = W(off, sci, cp.idx) * (float)cp.sign;
    }

    float q14[4], q15[4];
    for (int q = 0; q < 4; ++q) {
        q14[q] = pv[q] + pv[q + 4];
        q15[q] = std::max(pv[q], pv[q + 4]);
    }
    float p_sums[3] = {
        q14[0] + q14[1] + q14[2] + q14[3],
        pv[8] + pv[9] + pv[10] + pv[11],
        pv[12] + pv[13] + pv[14] + pv[15],
    };
    float pat_tot = p_sums[0] + p_sums[1] + p_sums[2];

    float gl24[24];
    compute_global_scalars_v4(P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o, gl24);

    float aux32[32];
    for (int i = 0; i < 24; ++i) aux32[i] = gl24[i];
    aux32[24] = p_sums[0]; aux32[25] = p_sums[1]; aux32[26] = p_sums[2];
    aux32[27] = std::max(std::max(q14[0], q14[1]), std::max(q14[2], q14[3]));
    aux32[28] = std::min(std::min(q14[0], q14[1]), std::min(q14[2], q14[3]));
    aux32[29] = std::max(std::max(q15[0], q15[1]), std::max(q15[2], q15[3]));
    aux32[30] = std::min(std::min(q15[0], q15[1]), std::min(q15[2], q15[3]));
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

    // 3. 6-Tick Hybrid Looped Trunk: [0, 1, 2, 3, 2, 3] with 4-Axis Diagonal Axial + Mid-Trunk PE + Rank-4 SE
    float xn[64][C];
    for (int t = 0; t < L::N_TICKS; ++t) {
        int b  = L::tick_blk(t);
        int pw = L::blk_pw_h(b);
        int bo = L::blk_off(b);
        int sb = L::sc_blk_base(b);

        for (int sq = 0; sq < 64; ++sq) {
            float s2 = 0.0f;
            for (int c = 0; c < C; ++c) s2 += x[sq][c] * x[sq][c];
            float inv = 1.0f / std::sqrt(s2 / (float)C + 1e-5f);
            for (int c = 0; c < C; ++c) xn[sq][c] = x[sq][c] * inv * W(L::OFF_TICK_RMS_G, L::SC_TICK_RMS_G, t * C + c);
        }

        float row_m[8][C] = {{0}}, col_m[8][C] = {{0}}, gm[C] = {0};
        float diag1_m[15][C] = {{0}}, diag2_m[15][C] = {{0}};
        for (int r = 0; r < 8; ++r) {
            for (int cl = 0; cl < 8; ++cl) {
                int sq = r * 8 + cl;
                int d1 = r - cl + 7;
                int d2 = r + cl;
                for (int c = 0; c < C; ++c) {
                    float v = xn[sq][c];
                    row_m[r][c]    += v * 0.125f;
                    col_m[cl][c]   += v * 0.125f;
                    diag1_m[d1][c] += v * 0.125f;
                    diag2_m[d2][c] += v * 0.125f;
                    gm[c]          += v * (1.0f / 64.0f);
                }
            }
        }

        float se_d[C] = {0};
        if (t >= 3) {
            int s = t - 3;
            int off1 = L::se_w1_off(s), sc1 = L::sc_se_w1(s);
            int off2 = L::se_w2_off(s), sc2 = L::sc_se_w2(s);
            float se_in[L::SE_IN];
            for (int c = 0; c < 32; ++c) se_in[c] = gm[c];
            for (int j = 0; j < 6; ++j)  se_in[32 + j] = g_ctx[j];
            se_in[38] = ph; se_in[39] = ph2;
            float sv[L::SE_R];
            for (int r = 0; r < L::SE_R; ++r) {
                float a = 0.0f;
                for (int k = 0; k < L::SE_IN; ++k) a += W(off1, sc1, r * L::SE_IN + k) * se_in[k];
                sv[r] = hswish_f32(a);
            }
            for (int c = 0; c < C; ++c) {
                float a = 0.0f;
                for (int r = 0; r < L::SE_R; ++r) a += W(off2, sc2, c * L::SE_R + r) * sv[r];
                se_d[c] = 0.5f * std::tanh(a);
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

        int off_p1w = bo + L::BO_PW1_W;
        int off_p1b = bo + L::bo_pw1_b(b);
        int off_p2w = bo + L::bo_pw2_w(b);
        int off_p2b = bo + L::bo_pw2_b(b);
        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, cl = sq & 7;
            int d1 = r - cl + 7, d2 = r + cl;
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
                         + gm[c] * W(bo + L::BO_AX_W, sb + 1, C + c)
                         + (diag1_m[d1][c] + diag2_m[d2][c]) * W(bo + L::BO_AX_W, sb + 1, 2 * C + c);
                u[c] = (dw + ax + W(bo + L::BO_DW_B, sb + 2, c)) * gamma[c] + beta[c];
            }
            float h[64];
            for (int j = 0; j < pw; ++j) {
                float a = W(off_p1b, sb + 6, j);
                for (int c = 0; c < C; ++c) a += W(off_p1w, sb + 5, j * C + c) * u[c];
                h[j] = hswish_f32(a);
            }
            for (int c = 0; c < C; ++c) {
                float a = W(off_p2b, sb + 8, c);
                for (int j = 0; j < pw; ++j) a += W(off_p2w, sb + 7, j * C + c) * h[j];
                x[sq][c] += a;
            }
        }

        // Mid-Trunk Phase-Conditioned D4-Orbit Positional Re-Injection right after Tick 2!
        if (t == 2) {
            for (int sq = 0; sq < 64; ++sq) {
                int orb = sq_d4_orbit(sq);
                for (int c = 0; c < C; ++c) {
                    x[sq][c] += W(L::OFF_MID_POS_B, L::SC_MID_POS_B, orb * C + c)
                              + ph * W(L::OFF_MID_POS_B, L::SC_MID_POS_B, (AX7_ORBITS + orb) * C + c);
                }
            }
        }
    }

    // 4. Final RMSNorm + pools (V7-G2 order: [xm, xem, xmx])
    float xf[64][C], xm[C] = {0}, xem[C] = {0}, xmx[C];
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
            if (is_edge) xem[c] += v * (1.0f / 28.0f);
            if (v > xmx[c]) xmx[c] = v;
        }
    }

    float tb = std::min(3.0f, std::max(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
    int bi = (int)std::floor(tb);
    float fr = tb - (float)bi;
    int b0 = std::min(3, bi), b1 = std::min(3, bi + 1);
    float pbw[4] = {0, 0, 0, 0};
    pbw[b0] += 1.0f - fr; pbw[b1] += fr;
    float w_early = pbw[0] + pbw[1];
    float w_late  = pbw[2] + pbw[3];

    // 5. Policy Head (POL_H = 32, exact V7-G2 multiplicative motif selector!)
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
                float pos = w_early * W(L::OFF_POL_POS_B1, L::SC_POL_POS_B1, orb * L::POL_H + j)
                          + w_late  * W(L::OFF_POL_POS_B1, L::SC_POL_POS_B1, (AX7_ORBITS + orb) * L::POL_H + j);
                acc += hswish_f32(a * pg[j] + pbl[j] + pos) * pw2_eff[j];
            }
            out_pol[sq] = acc;
        }
    }

    // 6. Value + Win Head (VAL_IN = 127: [xm(32), xem(32), xmx(32), gl31(31)], VAL_H = 32, BOUNDED 64*tanh!)
    float vin[L::VAL_IN];
    for (int c = 0; c < C; ++c) { vin[c] = xm[c]; vin[C + c] = xem[c]; vin[2 * C + c] = xmx[c]; }
    for (int i = 0; i < 31; ++i) vin[3 * C + i] = aux32[i];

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
        for (int f = 0; f < 3; ++f) {
            v_out += pbw[b] * W(L::OFF_VAL_SKIP, L::SC_VAL_SKIP, b * 3 + f) * p_sums[f];
        }
    }
    out_val_disc  = 64.0f * std::tanh(v_out);
    out_win_logit = w_out;
}

} // namespace othello_v9
