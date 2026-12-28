#pragma once

#include "../v4/bitboard_v4.hpp"
#include "../v4/model_spec_v4.hpp"
#include "../v5/model_spec_v5_axial.hpp"
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>

namespace othello_v7 {

using namespace othello_v4;
using namespace othello_v5;

// ============================================================================
// Aoi-64 v7 SVD-Compressed Models (Strictly <= 65,331 B / 63.80 KB Q1.15!)
//   Shared V7 SVD compressions (from S4.5 SVD X-Ray #256):
//     - 3 Core Patterns {C24, Edge, Row2} = 13,120 B (16 instances = exact half-wave; drops 53%-dead Diag7)
//     - 0%-Loss D4-3 dw_w[C, 3] ([center, ortho4_sum, diag4_sum]) -> 3x fewer DW FMAs
//     - 0%-Loss R=C ax_w[2, C] ([row+col, global])
//     - Compact 4-Phase Policy Head (POL_H = 16 -> 1 single 16x16x16 WMMA tile!)
//     - 2-Basis Phase FiLM ([ph, ph^2])
//   Candidates:
//     - V7_ARCH 0 (V7-B, "OX7B"): 5 Blks C=32 PW=[64,64,64,48,48], POL_H=16, VAL_H=24 -> 65,024 B (63.500 KB)
//     - V7_ARCH 1 (V7-A, "OX7A"): 3 Blks C=48 PW=[64,64,64],       POL_H=16, VAL_H=16 -> 65,280 B (63.750 KB)
// ============================================================================

constexpr uint32_t MAGIC_AOI64_V7B = 0x4237584Fu; // "OX7B" (V7_ARCH = 0)
constexpr uint32_t MAGIC_AOI64_V7A = 0x4137584Fu; // "OX7A" (V7_ARCH = 1)
constexpr uint16_t VER_AOI64_V7    = 7;

constexpr int AX7_HDR      = 104;
constexpr int AX7_C_IN     = 16;
constexpr int AX7_POL_H    = 16;
constexpr int AX7_ORBITS   = 10;
constexpr int AX7_PAT_FAMS = 3; // {C24, Edge, Row2} -> 16 instances total!

// 16 selected pattern instances from PAT4_SQS:
//   0..7:  C24  (PAT4_SQS 0..7)
//   8..11: Edge (PAT4_SQS 8..11)
//  12..15: Row2 (PAT4_SQS 14..17)
OTH4_HD constexpr int v7_inst_to_pat4(int inst) {
    return (inst < 12) ? inst : (inst + 2);
}

template <int V7_ARCH>
struct Aoi64V7Layout {
    static constexpr int C        = (V7_ARCH == 0) ? 32 : 48;
    static constexpr int CK       = C / 16; // 2 (V7-B) or 3 (V7-A)
    static constexpr int N_BLOCKS = (V7_ARCH == 0) ? 5 : 3;
    static constexpr int POL_H    = AX7_POL_H; // 16
    static constexpr int VAL_H    = (V7_ARCH == 0) ? 24 : 16;
    static constexpr int PAT_FAMS = AX7_PAT_FAMS; // 3
    static constexpr int VAL_IN   = 3 * C + 24 + PAT_FAMS + 4; // 127 (V7-B) or 175 (V7-A)

    // 3 Core Patterns (6,560 int16 = 13,120 B)
    static constexpr int OFF_PAT_C24  = AX7_HDR;              // 104
    static constexpr int OFF_PAT_EDGE = OFF_PAT_C24  + 3280;  // 3384
    static constexpr int OFF_PAT_ROW2 = OFF_PAT_EDGE + 1640;  // 5024

    // Stem (16 -> C)
    static constexpr int OFF_STEM_W     = OFF_PAT_ROW2 + 1640; // 6664 (%8==0)
    static constexpr int OFF_STEM_PAT_G = OFF_STEM_W    + C * AX7_C_IN;
    static constexpr int OFF_STEM_POS_B = OFF_STEM_PAT_G + C;
    static constexpr int OFF_STEM_PH_W  = OFF_STEM_POS_B + AX7_ORBITS * C;
    static constexpr int OFF_BLOCKS     = OFF_STEM_PH_W  + 2 * C; // 7592 (V7-B) or 8056 (V7-A), both %8==0!

    // Per-block intra-block offsets (D4-3 dw_w[C,3] + R=C ax_w[2,C])
    static constexpr int BO_RMS_G  = 0;
    static constexpr int BO_DW_W   = C;       // C * 3: [c*3 + 0]=center, +1=ortho4, +2=diag4
    static constexpr int BO_AX_W   = 4 * C;   // 2 * C: [0..C-1]=row+col, [C..2C-1]=global
    static constexpr int BO_DW_B   = 6 * C;   // C
    static constexpr int BO_PH_W   = 7 * C;   // 2 * C
    static constexpr int BO_FILM_G = 9 * C;   // 2 * C
    static constexpr int BO_PW1_W  = 11 * C;  // PW_H * C (11*32=352 %8==0, 11*48=528 %8==0!)

    OTH4_HD static constexpr int bo_pw1_b(int pw_h) { return BO_PW1_W + pw_h * C; }
    OTH4_HD static constexpr int bo_pw2_w(int pw_h) { return BO_PW1_W + pw_h * C + pw_h; }
    OTH4_HD static constexpr int bo_pw2_b(int pw_h) { return BO_PW1_W + 2 * pw_h * C + pw_h; }
    OTH4_HD static constexpr int blk_size(int pw_h) { return 12 * C + (2 * C + 1) * pw_h; }

    static constexpr int SZ_BLK_64 = blk_size(64); // 4544 (C=32) or 6784 (C=48)
    static constexpr int SZ_BLK_48 = blk_size(48); // 3504 (C=32) or 5232 (C=48)

    OTH4_HD static constexpr int blk_pw_h(int blk) {
        if constexpr (V7_ARCH == 0) return (blk < 3) ? 64 : 48; // [64, 64, 64, 48, 48]
        else                        return 64;                  // [64, 64, 64]
    }
    OTH4_HD static constexpr int blk_off(int blk) {
        if constexpr (V7_ARCH == 0) {
            return OFF_BLOCKS + ((blk <= 3) ? blk * SZ_BLK_64 : (3 * SZ_BLK_64 + (blk - 3) * SZ_BLK_48));
        } else {
            return OFF_BLOCKS + blk * SZ_BLK_64;
        }
    }

    static constexpr int OFF_BLOCKS_END  = (V7_ARCH == 0) ? (OFF_BLOCKS + 3 * SZ_BLK_64 + 2 * SZ_BLK_48)
                                                          : (OFF_BLOCKS + 3 * SZ_BLK_64);
    static constexpr int OFF_FINAL_RMS_G = OFF_BLOCKS_END;

    // Compact 4-Phase Policy Head (POL_H = 16 -> 1 WMMA output tile!)
    static constexpr int OFF_POL_W1      = OFF_FINAL_RMS_G + C;
    static constexpr int OFF_POL_POS_B1  = OFF_POL_W1      + POL_H * C;
    static constexpr int OFF_POL_PH_W1   = OFF_POL_POS_B1  + 2 * AX7_ORBITS * POL_H;
    static constexpr int OFF_POL_FILM_G1 = OFF_POL_PH_W1   + 2 * POL_H;
    static constexpr int OFF_POL_W2      = OFF_POL_FILM_G1 + 2 * POL_H;
    static constexpr int OFF_POL_B2      = OFF_POL_W2      + 4 * POL_H;

    // 4-Phase Value + Win Head
    static constexpr int OFF_VAL_SKIP = OFF_POL_B2   + 4;
    static constexpr int OFF_VAL_W1   = OFF_VAL_SKIP + 4 * PAT_FAMS;
    static constexpr int OFF_VAL_B1   = OFF_VAL_W1   + VAL_H * VAL_IN;
    static constexpr int OFF_VAL_W2   = OFF_VAL_B1   + VAL_H;
    static constexpr int OFF_VAL_B2   = OFF_VAL_W2   + 4 * VAL_H;
    static constexpr int OFF_WIN_W2   = OFF_VAL_B2   + 4;
    static constexpr int OFF_WIN_B2   = OFF_WIN_W2   + 4 * VAL_H;
    static constexpr int RAW_I16      = OFF_WIN_B2   + 4;
    static constexpr int TOTAL_I16    = ((RAW_I16 + 7) / 8) * 8;
    static constexpr int TOTAL_BYTES  = TOTAL_I16 * 2;

    // Scale indices (stored at header[16 + sc], max 80 slots: 71 for V7-B, 51 for V7-A)
    static constexpr int SC_PAT_C24  = 0;
    static constexpr int SC_PAT_EDGE = 1;
    static constexpr int SC_PAT_ROW2 = 2;

    static constexpr int SC_STEM_W     = 3;
    static constexpr int SC_STEM_PAT_G = 4;
    static constexpr int SC_STEM_POS_B = 5;
    static constexpr int SC_STEM_PH_W  = 6;

    static constexpr int SC_BLK_BASE  = 7; // 10 scales per block
    static constexpr int SC_FINAL_RMS = SC_BLK_BASE + N_BLOCKS * 10;

    static constexpr int SC_POL_W1      = SC_FINAL_RMS + 1;
    static constexpr int SC_POL_POS_B1  = SC_POL_W1 + 1;
    static constexpr int SC_POL_PH_W1   = SC_POL_W1 + 2;
    static constexpr int SC_POL_FILM_G1 = SC_POL_W1 + 3;
    static constexpr int SC_POL_W2      = SC_POL_W1 + 4;
    static constexpr int SC_POL_B2      = SC_POL_W1 + 5;

    static constexpr int SC_VAL_SKIP = SC_POL_W1 + 6;
    static constexpr int SC_VAL_W1   = SC_POL_W1 + 7;
    static constexpr int SC_VAL_B1   = SC_POL_W1 + 8;
    static constexpr int SC_VAL_W2   = SC_POL_W1 + 9;
    static constexpr int SC_VAL_B2   = SC_POL_W1 + 10;
    static constexpr int SC_WIN_W2   = SC_POL_W1 + 11;
    static constexpr int SC_WIN_B2   = SC_POL_W1 + 12;
    static constexpr int N_SCALES    = SC_WIN_B2 + 1; // 71 (V7-B) or 51 (V7-A)

    static_assert(TOTAL_BYTES <= 65331, "Aoi64V7 exceeds 63.80 KB (65,331 B) cap!");
    static_assert(TOTAL_BYTES % 16 == 0, "Aoi64V7 must be 16-byte aligned!");
    static_assert(N_SCALES <= 80, "Scale count exceeds header scale slots [16..95]!");
    static_assert(OFF_STEM_W % 8 == 0 && OFF_BLOCKS % 8 == 0 && OFF_POL_W1 % 8 == 0, "WMMA matrices must be 16B aligned!");
};

static_assert(Aoi64V7Layout<0>::TOTAL_BYTES == 65024, "V7-B byte size mismatch (expected 65,024 B = 63.500 KB)!");
static_assert(Aoi64V7Layout<1>::TOTAL_BYTES == 65280, "V7-A byte size mismatch (expected 65,280 B = 63.750 KB)!");
static_assert(Aoi64V7Layout<0>::N_SCALES == 71 && Aoi64V7Layout<1>::N_SCALES == 51, "Scale count mismatch!");

OTH4_HD float get_q115_scale_v7(const int16_t* model, int sc) {
    return fp16_bits_to_f32_v4((uint16_t)model[16 + sc]) * (1.0f / 32768.0f);
}

inline std::vector<int16_t> load_model_file_v7(const std::string& path, int& out_v7_arch) {
    // out_v7_arch: 0 -> V7-B ("OX7B"), 1 -> V7-A ("OX7A")
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Failed to open V7 model: " + path);
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 65331 || (sz % 16) != 0) {
        std::fclose(f);
        throw std::runtime_error("Invalid V7 model size: " + std::to_string(sz));
    }
    std::vector<int16_t> data((size_t)sz / 2);
    if (std::fread(data.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fclose(f);
        throw std::runtime_error("Short read on V7 model: " + path);
    }
    std::fclose(f);
    uint32_t magic = (uint32_t)(uint16_t)data[0] | ((uint32_t)(uint16_t)data[1] << 16);
    if (magic == MAGIC_AOI64_V7B)      out_v7_arch = 0;
    else if (magic == MAGIC_AOI64_V7A) out_v7_arch = 1;
    else throw std::runtime_error("Unknown V7 model magic (expected OX7B or OX7A)");
    int expected = (out_v7_arch == 0) ? Aoi64V7Layout<0>::TOTAL_BYTES : Aoi64V7Layout<1>::TOTAL_BYTES;
    if ((int)sz != expected) throw std::runtime_error("V7 model byte size mismatch");
    return data;
}

// Exact CPU Reference Evaluator for Aoi-64 v7 (for 64/64 GPU-CPU parity verification!)
template <int V7_ARCH>
inline void cpu_eval_single_v7(
    const int16_t* model, uint64_t P, uint64_t O,
    float& out_val_disc, float& out_win_logit, float out_pol[64]
) {
    using L = Aoi64V7Layout<V7_ARCH>;
    constexpr int C = L::C;
    uint64_t empty    = ~(P | O);
    uint64_t legal_p  = legal_moves(P, O);
    uint64_t legal_o  = legal_moves(O, P);
    uint64_t front_p  = frontier_discs(P, empty);
    uint64_t front_o  = frontier_discs(O, empty);
    uint64_t stable_p = edge_stable_discs(P);
    uint64_t stable_o = edge_stable_discs(O);

    int empties = 64 - popcnt64(P | O);
    float phase  = (float)empties * (1.0f / 60.0f);
    float phase2 = phase * phase;

    // 1. 16 Core Pattern lookups ({C24, Edge, Row2})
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
        int sc  = (inst < 8) ? L::SC_PAT_C24  : ((inst < 12) ? L::SC_PAT_EDGE  : L::SC_PAT_ROW2);
        pv[inst] = (float)model[off + cp.idx] * get_q115_scale_v7(model, sc) * (float)cp.sign;
    }

    float q24_sum[4], q24_max[4];
    for (int q = 0; q < 4; ++q) {
        q24_sum[q] = pv[q] + pv[q + 4];
        q24_max[q] = std::max(pv[q], pv[q + 4]);
    }
    float ps[3] = {
        q24_sum[0] + q24_sum[1] + q24_sum[2] + q24_sum[3],
        pv[8] + pv[9] + pv[10] + pv[11],
        pv[12] + pv[13] + pv[14] + pv[15],
    };
    float pat_tot = ps[0] + ps[1] + ps[2];

    float gl24[24];
    compute_global_scalars_v4(P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o, gl24);

    // 2. 16-plane input + Stem (16 -> C)
    float x[C][64];
    float sc_sw  = get_q115_scale_v7(model, L::SC_STEM_W);
    float sc_spg = get_q115_scale_v7(model, L::SC_STEM_PAT_G);
    float sc_spb = get_q115_scale_v7(model, L::SC_STEM_POS_B);
    float sc_sph = get_q115_scale_v7(model, L::SC_STEM_PH_W);
    for (int sq = 0; sq < 64; ++sq) {
        uint64_t bit = 1ULL << sq;
        uint64_t fp = (legal_p & bit) ? calc_flip(P, O, sq) : 0ULL;
        uint64_t fo = (legal_o & bit) ? calc_flip(O, P, sq) : 0ULL;
        int q = ((sq >> 3) >= 4 ? 2 : 0) + ((sq & 7) >= 4 ? 1 : 0);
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
            q24_sum[q], q24_max[q]
        };
        int orb = sq_d4_orbit(sq);
        for (int c = 0; c < C; ++c) {
            float a = pat_tot * ((float)model[L::OFF_STEM_PAT_G + c] * sc_spg)
                    + (float)model[L::OFF_STEM_POS_B + orb * C + c] * sc_spb
                    + ((float)model[L::OFF_STEM_PH_W + c] * phase + (float)model[L::OFF_STEM_PH_W + C + c] * phase2) * sc_sph;
            const int16_t* sw = model + L::OFF_STEM_W + c * AX7_C_IN;
            for (int k = 0; k < AX7_C_IN; ++k) a += ((float)sw[k] * sc_sw) * in16[k];
            x[c][sq] = hswish_f32(a);
        }
    }

    // 3. N_BLOCKS SVD-Compressed Axial-FiLM Blocks (D4-3 dw_w + R=C ax_w!)
    for (int blk = 0; blk < L::N_BLOCKS; ++blk) {
        int boff = L::blk_off(blk);
        int pw_h = L::blk_pw_h(blk);
        int off_pw1_b = L::bo_pw1_b(pw_h);
        int off_pw2_w = L::bo_pw2_w(pw_h);
        int off_pw2_b = L::bo_pw2_b(pw_h);
        int sb = L::SC_BLK_BASE + blk * 10;
        float sc_rg = get_q115_scale_v7(model, sb + 0);
        float sc_dw = get_q115_scale_v7(model, sb + 1);
        float sc_ax = get_q115_scale_v7(model, sb + 2);
        float sc_db = get_q115_scale_v7(model, sb + 3);
        float sc_ph = get_q115_scale_v7(model, sb + 4);
        float sc_fg = get_q115_scale_v7(model, sb + 5);
        float sc_p1 = get_q115_scale_v7(model, sb + 6);
        float sc_b1 = get_q115_scale_v7(model, sb + 7);
        float sc_p2 = get_q115_scale_v7(model, sb + 8);
        float sc_b2 = get_q115_scale_v7(model, sb + 9);

        float xn[C][64];
        for (int sq = 0; sq < 64; ++sq) {
            float ss = 0.0f;
            for (int c = 0; c < C; ++c) ss += x[c][sq] * x[c][sq];
            float inv = 1.0f / std::sqrt(ss / (float)C + 1e-5f);
            for (int c = 0; c < C; ++c) xn[c][sq] = x[c][sq] * inv * ((float)model[boff + L::BO_RMS_G + c] * sc_rg);
        }

        float u[C][64];
        for (int c = 0; c < C; ++c) {
            float rs[8] = {0}, cs[8] = {0}, gs = 0.0f;
            for (int r = 0; r < 8; ++r) for (int co = 0; co < 8; ++co) {
                float v = xn[c][r * 8 + co]; rs[r] += v; cs[co] += v; gs += v;
            }
            float kc = (float)model[boff + L::BO_DW_W + c * 3 + 0] * sc_dw;
            float ko = (float)model[boff + L::BO_DW_W + c * 3 + 1] * sc_dw;
            float kd = (float)model[boff + L::BO_DW_W + c * 3 + 2] * sc_dw;
            float aw_rc = (float)model[boff + L::BO_AX_W + c] * sc_ax * 0.125f;
            float aw_g  = (float)model[boff + L::BO_AX_W + C + c] * sc_ax * (1.0f / 64.0f);
            float dw_b  = (float)model[boff + L::BO_DW_B + c] * sc_db;
            float gamma = 1.0f + ((float)model[boff + L::BO_FILM_G + c] * phase
                                + (float)model[boff + L::BO_FILM_G + C + c] * phase2) * sc_fg;
            float beta  = ((float)model[boff + L::BO_PH_W + c] * phase
                         + (float)model[boff + L::BO_PH_W + C + c] * phase2) * sc_ph;
            auto at = [&](int r, int co) -> float {
                return (r >= 0 && r < 8 && co >= 0 && co < 8) ? xn[c][r * 8 + co] : 0.0f;
            };
            for (int r = 0; r < 8; ++r) {
                for (int co = 0; co < 8; ++co) {
                    float vc = at(r, co);
                    float vo = at(r - 1, co) + at(r + 1, co) + at(r, co - 1) + at(r, co + 1);
                    float vd = at(r - 1, co - 1) + at(r - 1, co + 1) + at(r + 1, co - 1) + at(r + 1, co + 1);
                    float pre = vc * kc + vo * ko + vd * kd + (rs[r] + cs[co]) * aw_rc + gs * aw_g + dw_b;
                    u[c][r * 8 + co] = pre * gamma + beta;
                }
            }
        }

        // PW1 + HardSwish + PW2 + Residual
        for (int sq = 0; sq < 64; ++sq) {
            float h[64];
            for (int m = 0; m < pw_h; ++m) {
                float a = (float)model[boff + off_pw1_b + m] * sc_b1;
                const int16_t* w1 = model + boff + L::BO_PW1_W + m * C;
                for (int c = 0; c < C; ++c) a += ((float)w1[c] * sc_p1) * u[c][sq];
                h[m] = hswish_f32(a);
            }
            for (int c = 0; c < C; ++c) {
                float a = x[c][sq] + (float)model[boff + off_pw2_b + c] * sc_b2;
                for (int m = 0; m < pw_h; ++m) {
                    a += ((float)model[boff + off_pw2_w + m * C + c] * sc_p2) * h[m];
                }
                x[c][sq] = a;
            }
        }
    }

    // 4. Final RMSNorm
    float sc_frg = get_q115_scale_v7(model, L::SC_FINAL_RMS);
    for (int sq = 0; sq < 64; ++sq) {
        float ss = 0.0f;
        for (int c = 0; c < C; ++c) ss += x[c][sq] * x[c][sq];
        float inv = 1.0f / std::sqrt(ss / (float)C + 1e-5f);
        for (int c = 0; c < C; ++c) x[c][sq] *= inv * ((float)model[L::OFF_FINAL_RMS_G + c] * sc_frg);
    }

    // Shared 4-phase buckets
    float t = std::min(3.0f, std::max(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
    int bi = (int)std::floor(t);
    float fr = t - (float)bi;
    int b0 = std::min(3, bi), b1 = std::min(3, bi + 1);
    float pb[4] = {0, 0, 0, 0};
    pb[b0] += 1.0f - fr;
    pb[b1] += fr;
    float w_early = pb[0] + pb[1], w_late = pb[2] + pb[3];

    // 5. Compact 4-Phase Policy Head (POL_H = 16)
    if (out_pol != nullptr) {
        float sc_pw1 = get_q115_scale_v7(model, L::SC_POL_W1);
        float sc_ppb = get_q115_scale_v7(model, L::SC_POL_POS_B1);
        float sc_pph = get_q115_scale_v7(model, L::SC_POL_PH_W1);
        float sc_pfg = get_q115_scale_v7(model, L::SC_POL_FILM_G1);
        float sc_pw2 = get_q115_scale_v7(model, L::SC_POL_W2);
        float sc_pb2 = get_q115_scale_v7(model, L::SC_POL_B2);
        float pb2_v = 0.0f;
        for (int b = 0; b < 4; ++b) pb2_v += pb[b] * ((float)model[L::OFF_POL_B2 + b] * sc_pb2);

        for (int sq = 0; sq < 64; ++sq) {
            int orb = sq_d4_orbit(sq);
            float logit = pb2_v;
            for (int m = 0; m < L::POL_H; ++m) {
                float p1 = 0.0f;
                const int16_t* w1 = model + L::OFF_POL_W1 + m * C;
                for (int c = 0; c < C; ++c) p1 += ((float)w1[c] * sc_pw1) * x[c][sq];
                float gp = 1.0f + ((float)model[L::OFF_POL_FILM_G1 + m] * phase
                                 + (float)model[L::OFF_POL_FILM_G1 + L::POL_H + m] * phase2) * sc_pfg;
                float bp = ((float)model[L::OFF_POL_PH_W1 + m] * phase
                          + (float)model[L::OFF_POL_PH_W1 + L::POL_H + m] * phase2) * sc_pph
                         + (w_early * (float)model[L::OFF_POL_POS_B1 + orb * L::POL_H + m]
                          + w_late  * (float)model[L::OFF_POL_POS_B1 + (AX7_ORBITS + orb) * L::POL_H + m]) * sc_ppb;
                float h = hswish_f32(p1 * gp + bp);
                float w2 = 0.0f;
                for (int b = 0; b < 4; ++b) w2 += pb[b] * ((float)model[L::OFF_POL_W2 + b * L::POL_H + m] * sc_pw2);
                logit += h * w2;
            }
            out_pol[sq] = logit;
        }
    }

    // 6. 4-Phase Value + Win Head (VAL_IN = 3*C + 31 -> VAL_H -> 4+4)
    float vin[L::VAL_IN];
    for (int c = 0; c < C; ++c) {
        float sm = 0.0f, se = 0.0f, sx = -1e30f;
        for (int sq = 0; sq < 64; ++sq) {
            float v = x[c][sq];
            sm += v;
            if ((EDGE_RING_MASK >> sq) & 1ULL) se += v;
            sx = std::max(sx, v);
        }
        vin[c]         = sm * (1.0f / 64.0f);
        vin[C + c]     = se * (1.0f / 28.0f);
        vin[2 * C + c] = sx;
    }
    for (int k = 0; k < 24; ++k) vin[3 * C + k] = gl24[k];
    vin[3 * C + 24] = ps[0];
    vin[3 * C + 25] = ps[1];
    vin[3 * C + 26] = ps[2];
    vin[3 * C + 27] = std::max(std::max(q24_sum[0], q24_sum[1]), std::max(q24_sum[2], q24_sum[3]));
    vin[3 * C + 28] = std::min(std::min(q24_sum[0], q24_sum[1]), std::min(q24_sum[2], q24_sum[3]));
    vin[3 * C + 29] = std::max(std::max(q24_max[0], q24_max[1]), std::max(q24_max[2], q24_max[3]));
    vin[3 * C + 30] = std::min(std::min(q24_max[0], q24_max[1]), std::min(q24_max[2], q24_max[3]));

    float sc_vw1 = get_q115_scale_v7(model, L::SC_VAL_W1);
    float sc_vb1 = get_q115_scale_v7(model, L::SC_VAL_B1);
    float vh[L::VAL_H];
    for (int h = 0; h < L::VAL_H; ++h) {
        float a = (float)model[L::OFF_VAL_B1 + h] * sc_vb1;
        const int16_t* w1 = model + L::OFF_VAL_W1 + h * L::VAL_IN;
        for (int k = 0; k < L::VAL_IN; ++k) a += ((float)w1[k] * sc_vw1) * vin[k];
        vh[h] = hswish_f32(a);
    }

    float sc_vs  = get_q115_scale_v7(model, L::SC_VAL_SKIP);
    float sc_vw2 = get_q115_scale_v7(model, L::SC_VAL_W2);
    float sc_vb2 = get_q115_scale_v7(model, L::SC_VAL_B2);
    float sc_ww2 = get_q115_scale_v7(model, L::SC_WIN_W2);
    float sc_wb2 = get_q115_scale_v7(model, L::SC_WIN_B2);
    float vv = 0.0f, ww = 0.0f;
    for (int b = 0; b < 4; ++b) {
        if (pb[b] <= 0.0f) continue;
        float dv = (float)model[L::OFF_VAL_B2 + b] * sc_vb2;
        float dw = (float)model[L::OFF_WIN_B2 + b] * sc_wb2;
        for (int h = 0; h < L::VAL_H; ++h) {
            dv += vh[h] * ((float)model[L::OFF_VAL_W2 + b * L::VAL_H + h] * sc_vw2);
            dw += vh[h] * ((float)model[L::OFF_WIN_W2 + b * L::VAL_H + h] * sc_ww2);
        }
        float sk = ((float)model[L::OFF_VAL_SKIP + b * 3 + 0] * ps[0]
                  + (float)model[L::OFF_VAL_SKIP + b * 3 + 1] * ps[1]
                  + (float)model[L::OFF_VAL_SKIP + b * 3 + 2] * ps[2]) * sc_vs;
        vv += pb[b] * (dv + sk);
        ww += pb[b] * dw;
    }
    out_val_disc  = 64.0f * std::tanh(vv);
    out_win_logit = ww;
}

} // namespace othello_v7
