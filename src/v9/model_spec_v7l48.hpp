#pragma once

#include "model_spec_v7g2.hpp"

namespace othello_v9 {

// ============================================================================
// Aoi-64 V14 — V7-L48P ("OXL8", 64,992 B = 63.469 KB <= 63.800 KB, 58 scales)
//   - Per-Tick FiLM Weight-Tied Wider & Deeper Architecture:
//     * C = 48 (exact 3x16 RDNA4 WMMA!), 3 unique ConvNeXt-Axial blocks
//       PW=[64, 48, 48] looped 2x [0,1,2,0,1,2] = 6 FULL C=48 blocks!
//     * Per-tick RMSNorm + per-tick FiLM (gamma_t, beta_t) + late-tick SE-FiLM (ticks 4,5)
//     * Upgraded Policy Head: POL_H = 24 (+50% over V7-G2) + multiplicative motif selector
//     * Full 4-Phase Value + Win Head: VAL_H = 20, VAL_IN = 3*48 + 31 = 175
//     * 3 Core Patterns (C24, Edge, Row2 = 13,120 B) -> shared with 16T CPU endgame_v9!
//   - Exact 16-byte alignment, 0 padding bytes, 100% CU-LDS resident (64,992 B <= 65,536 B)!
// ============================================================================

constexpr uint32_t MAGIC_AOI64_V7L48 = 0x384C584Fu; // "OXL8"
constexpr uint16_t VER_AOI64_V7L48   = 14;

struct Aoi64V7L48Layout {
    static constexpr int C        = 48;
    static constexpr int CK       = 3;
    static constexpr int N_UNIQ   = 3;
    static constexpr int N_TICKS  = 6;
    static constexpr int POL_H    = 24;
    static constexpr int VAL_H    = 20;
    static constexpr int PAT_FAMS = 3;
    static constexpr int VAL_IN   = 3 * C + 31; // 175
    static constexpr int G_CTX    = 6;

    // 3 Core Patterns (6,560 i16 = 13,120 B) — identical offsets to V7-G2 / V7-B!
    static constexpr int OFF_PAT_C24  = AX7_HDR;              // 104
    static constexpr int OFF_PAT_EDGE = OFF_PAT_C24  + 3280;  // 3384
    static constexpr int OFF_PAT_ROW2 = OFF_PAT_EDGE + 1640;  // 5024

    // Stem (16 -> 48)
    static constexpr int OFF_STEM_W     = OFF_PAT_ROW2 + 1640;           // 6664 (%8==0)
    static constexpr int OFF_STEM_PAT_G = OFF_STEM_W     + C * AX7_C_IN; // 7432
    static constexpr int OFF_STEM_POS_B = OFF_STEM_PAT_G + C;            // 7480
    static constexpr int OFF_STEM_PH_W  = OFF_STEM_POS_B + AX7_ORBITS * C; // 7960

    // Global Context Bus: glob_w[6, 32] (192 i16)
    static constexpr int OFF_GLOB_W     = OFF_STEM_PH_W  + 2 * C;        // 8056 (%8==0)

    // Per-Tick Specialization Tables (6 ticks x 48 ch)
    static constexpr int OFF_TICK_RMS_G = OFF_GLOB_W     + G_CTX * 32;      // 8248
    static constexpr int OFF_TICK_G     = OFF_TICK_RMS_G + N_TICKS * C;     // 8536
    static constexpr int OFF_TICK_B     = OFF_TICK_G     + N_TICKS * C;     // 8824
    static constexpr int OFF_BLOCKS     = OFF_TICK_B     + N_TICKS * C;     // 9112 (%8==0)

    // Intra-block offsets (PW2_W stored transposed [pw_h, 48] in .bin!)
    static constexpr int BO_DW_W   = 0;       // 3*48 = 144
    static constexpr int BO_AX_W   = 3 * C;   // 2*48 = 96
    static constexpr int BO_DW_B   = 5 * C;   // 48
    static constexpr int BO_PH_W   = 6 * C;   // 2*48 = 96
    static constexpr int BO_FILM_G = 8 * C;   // 2*48 = 96
    static constexpr int BO_PW1_W  = 10 * C;  // 480 (%8==0)

    OTH4_HD static constexpr int blk_pw_h(int b)  { return (b == 0) ? 64 : 48; }
    OTH4_HD static constexpr int bo_pw1_b(int b)  { return BO_PW1_W + blk_pw_h(b) * C; }
    OTH4_HD static constexpr int bo_pw2_w(int b)  { return bo_pw1_b(b) + blk_pw_h(b); }
    OTH4_HD static constexpr int bo_pw2_b(int b)  { return bo_pw2_w(b) + blk_pw_h(b) * C; }

    static constexpr int SZ_BLK_64 = BO_PW1_W + (2 * C + 1) * 64 + C; // 6736 (%8==0)
    static constexpr int SZ_BLK_48 = BO_PW1_W + (2 * C + 1) * 48 + C; // 5184 (%8==0)

    OTH4_HD static constexpr int blk_off(int b) {
        return OFF_BLOCKS + ((b == 0) ? 0 : (SZ_BLK_64 + (b - 1) * SZ_BLK_48));
    }

    static constexpr int OFF_BLOCKS_END = OFF_BLOCKS + SZ_BLK_64 + 2 * SZ_BLK_48; // 26216 (%8==0)

    // Late-Tick Bounded SE-FiLM (ticks 4 & 5: se_w1[2, 56]=112, se_w2[48, 2]=96)
    static constexpr int OFF_SE0_W1      = OFF_BLOCKS_END;    // 26216
    static constexpr int OFF_SE0_W2      = OFF_SE0_W1 + 112;  // 26328
    static constexpr int OFF_SE1_W1      = OFF_SE0_W2 + 96;   // 26424
    static constexpr int OFF_SE1_W2      = OFF_SE1_W1 + 112;  // 26536
    static constexpr int OFF_FINAL_RMS_G = OFF_SE1_W2 + 96;   // 26632 (%8==0)

    // Policy Head (POL_H = 24, C = 48)
    static constexpr int OFF_POL_W1      = OFF_FINAL_RMS_G + C;                       // 26680 (%8==0)
    static constexpr int OFF_POL_POS_B1  = OFF_POL_W1      + POL_H * C;               // 27832
    static constexpr int OFF_POL_PH_W1   = OFF_POL_POS_B1  + 2 * AX7_ORBITS * POL_H;  // 28312
    static constexpr int OFF_POL_FILM_G1 = OFF_POL_PH_W1   + 2 * POL_H;               // 28360
    static constexpr int OFF_POL_XM_W1   = OFF_POL_FILM_G1 + 2 * POL_H;               // 28408 (2*48=96)
    static constexpr int OFF_POL_CTX_W2  = OFF_POL_XM_W1   + 2 * C;                   // 28504 (24*8=192)
    static constexpr int OFF_POL_W2      = OFF_POL_CTX_W2  + POL_H * 8;               // 28696 (4*24=96)
    static constexpr int OFF_POL_B2      = OFF_POL_W2      + 4 * POL_H;               // 28792 (+4)

    // 4-Phase Value + Win Head (VAL_H = 20, VAL_IN = 175)
    static constexpr int OFF_VAL_SKIP = OFF_POL_B2   + 4;              // 28796
    static constexpr int OFF_VAL_W1   = OFF_VAL_SKIP + 4 * PAT_FAMS;   // 28808 (%8==0)
    static constexpr int OFF_VAL_B1   = OFF_VAL_W1   + VAL_H * VAL_IN; // 32308
    static constexpr int OFF_VAL_W2   = OFF_VAL_B1   + VAL_H;          // 32328
    static constexpr int OFF_VAL_B2   = OFF_VAL_W2   + 4 * VAL_H;      // 32408
    static constexpr int OFF_WIN_W2   = OFF_VAL_B2   + 4;              // 32412
    static constexpr int OFF_WIN_B2   = OFF_WIN_W2   + 4 * VAL_H;      // 32492
    static constexpr int RAW_I16      = OFF_WIN_B2   + 4;              // 32496
    static constexpr int TOTAL_I16    = ((RAW_I16 + 7) / 8) * 8;       // 32496 (0 padding!)
    static constexpr int TOTAL_BYTES  = TOTAL_I16 * 2;                 // 64992 B

    // Scale indices (58 <= 80!)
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

    // 3 unique blocks x 9 tensors = 27 scales [11..37]
    OTH4_HD static constexpr int sc_blk_base(int b) { return 11 + b * 9; }
    static constexpr int SC_SE0_W1       = 38;
    static constexpr int SC_SE0_W2       = 39;
    static constexpr int SC_SE1_W1       = 40;
    static constexpr int SC_SE1_W2       = 41;
    static constexpr int SC_FINAL_RMS    = 42;
    static constexpr int SC_POL_W1       = 43;
    static constexpr int SC_POL_POS_B1   = 44;
    static constexpr int SC_POL_PH_W1    = 45;
    static constexpr int SC_POL_FILM_G1  = 46;
    static constexpr int SC_POL_XM_W1    = 47;
    static constexpr int SC_POL_CTX_W2   = 48;
    static constexpr int SC_POL_W2       = 49;
    static constexpr int SC_POL_B2       = 50;
    static constexpr int SC_VAL_SKIP     = 51;
    static constexpr int SC_VAL_W1       = 52;
    static constexpr int SC_VAL_B1       = 53;
    static constexpr int SC_VAL_W2       = 54;
    static constexpr int SC_VAL_B2       = 55;
    static constexpr int SC_WIN_W2       = 56;
    static constexpr int SC_WIN_B2       = 57;
    static constexpr int N_SCALES        = 58;

    static_assert(TOTAL_BYTES == 64992, "V7-L48P must be exactly 64,992 B (63.469 KB)!");
    static_assert(TOTAL_BYTES <= 65331 && TOTAL_BYTES % 16 == 0, "V7-L48P cap/alignment check!");
    static_assert(N_SCALES == 58 && N_SCALES <= 80, "V7-L48P scale count check!");
    static_assert(OFF_STEM_W % 8 == 0 && OFF_BLOCKS % 8 == 0 && OFF_POL_W1 % 8 == 0 && OFF_VAL_W1 % 8 == 0, "WMMA 16B alignment!");
};

// Exact CPU FP32 reference evaluator for V7-L48P ("OXL8") for 64/64 GPU-CPU parity verification!
inline void cpu_eval_single_v7l48(
    const int16_t* model, uint64_t P, uint64_t O,
    float& out_val_disc, float& out_win_logit, float out_pol[64]
) {
    using L = Aoi64V7L48Layout;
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

    // 1. 16 Core Pattern lookups ({C24, Edge, Row2})
    float pv[16] = {0};
    for (int inst = 0; inst < 16; ++inst) {
        int p4 = v7_inst_to_pat4(inst);
        uint32_t pk = 0u;
        for (int k = 0; k < 8; ++k) {
            int sq = PAT4_SQS[p4][k];
            uint32_t bp = (uint32_t)((P >> sq) & 1ULL);
            uint32_t bo = (uint32_t)((O >> sq) & 1ULL);
            pk |= ((bp + (bo << 1)) << (k * 2));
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
        pv[8]  + pv[9]  + pv[10] + pv[11],
        pv[12] + pv[13] + pv[14] + pv[15],
    };
    float pat_tot = p_sums[0] + p_sums[1] + p_sums[2];

    float gl24[24];
    compute_global_scalars_v4(P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o, gl24);

    float gl31[31];
    for (int i = 0; i < 24; ++i) gl31[i] = gl24[i];
    gl31[24] = p_sums[0]; gl31[25] = p_sums[1]; gl31[26] = p_sums[2];
    gl31[27] = std::max(std::max(q14[0], q14[1]), std::max(q14[2], q14[3]));
    gl31[28] = std::min(std::min(q14[0], q14[1]), std::min(q14[2], q14[3]));
    gl31[29] = std::max(std::max(q15[0], q15[1]), std::max(q15[2], q15[3]));
    gl31[30] = std::min(std::min(q15[0], q15[1]), std::min(q15[2], q15[3]));

    float aux32[32];
    for (int i = 0; i < 31; ++i) aux32[i] = gl31[i];
    aux32[31] = ph2;

    float g_ctx[L::G_CTX];
    for (int j = 0; j < L::G_CTX; ++j) {
        float acc = 0.0f;
        for (int k = 0; k < 32; ++k) acc += W(L::OFF_GLOB_W, L::SC_GLOB_W, j * 32 + k) * aux32[k];
        g_ctx[j] = std::tanh(acc);
    }

    // 2. Stem (16 -> 48)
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
    static constexpr int SCHED[6] = {0, 1, 2, 0, 1, 2};
    float xn[64][C];
    for (int t = 0; t < L::N_TICKS; ++t) {
        int b = SCHED[t];
        int bo = L::blk_off(b);
        int sb = L::sc_blk_base(b);
        int pwh = L::blk_pw_h(b);

        for (int sq = 0; sq < 64; ++sq) {
            float s2 = 0.0f;
            for (int c = 0; c < C; ++c) s2 += x[sq][c] * x[sq][c];
            float inv = 1.0f / std::sqrt(s2 / (float)C + 1e-5f);
            for (int c = 0; c < C; ++c) {
                xn[sq][c] = x[sq][c] * inv * W(L::OFF_TICK_RMS_G, L::SC_TICK_RMS_G, t * C + c);
            }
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
            float se_in[56];
            for (int c = 0; c < 48; ++c) se_in[c] = gm[c];
            for (int j = 0; j < 6; ++j)  se_in[48 + j] = g_ctx[j];
            se_in[54] = ph; se_in[55] = ph2;
            float s2v[2];
            for (int r = 0; r < 2; ++r) {
                float a = 0.0f;
                for (int k = 0; k < 56; ++k) a += W(off1, sc1, r * 56 + k) * se_in[k];
                s2v[r] = hswish_f32(a);
            }
            for (int c = 0; c < C; ++c) {
                float a = W(off2, sc2, c * 2) * s2v[0] + W(off2, sc2, c * 2 + 1) * s2v[1];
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
                float pre = dw + ax + W(bo + L::BO_DW_B, sb + 2, c);
                u[c] = pre * gamma[c] + beta[c];
            }
            float h[64];
            for (int j = 0; j < pwh; ++j) {
                float a = W(bo + L::bo_pw1_b(b), sb + 6, j);
                for (int c = 0; c < C; ++c) a += W(bo + L::BO_PW1_W, sb + 5, j * C + c) * u[c];
                h[j] = hswish_f32(a);
            }
            for (int c = 0; c < C; ++c) {
                float a = W(bo + L::bo_pw2_b(b), sb + 8, c);
                // pw2_w is stored transposed [pwh, C]!
                for (int j = 0; j < pwh; ++j) a += W(bo + L::bo_pw2_w(b), sb + 7, j * C + c) * h[j];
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

    // 4-phase bucket weights
    float tb = std::min(3.0f, std::max(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
    int bi = (int)std::floor(tb);
    float fr = tb - (float)bi;
    int b0 = std::min(3, bi), b1 = std::min(3, bi + 1);
    float pbw[4] = {0, 0, 0, 0};
    pbw[b0] += 1.0f - fr;
    pbw[b1] += fr;

    // 5. Policy head (POL_H = 24)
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

    // 6. Value + Win head (vin = [xm, xmx, xem, gl31], linear pred_v!)
    float vin[L::VAL_IN];
    for (int c = 0; c < C; ++c) { vin[c] = xm[c]; vin[C + c] = xmx[c]; vin[2 * C + c] = xem[c]; }
    for (int i = 0; i < 31; ++i) vin[3 * C + i] = gl31[i];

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
    out_val_disc  = v_out;
    out_win_logit = w_out;
}

} // namespace othello_v9
