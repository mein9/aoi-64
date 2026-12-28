#pragma once

#include "../v7/model_spec_v7.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace othello_v9 {

using namespace othello_v4;
using namespace othello_v5;
using namespace othello_v7;

// ============================================================================
// Aoi-64 V7-G2 ("OX7G"): Carbon Global-Board + Late-Block Bounded SE-FiLM +
// Multiplicative Policy Motif Selector (65,280 B = 63.750 KB <= 63.800 KB!)
//   - 5 Blks C=32 PW=[64,64,64,48,48], POL_H=16, VAL_H=20, 78 <= 80 scales
//   - Blocks 0..2: 100% pure local/axial spatial (zero early-channel value hijack!)
//   - Global Bus:  g_ctx[6] = tanh(glob_w[6,32] @ aux32) (aux32[31] = phase^2)
//   - Blocks 3..4: Bounded zero-init SE-FiLM gamma += 0.5*tanh(se_w2[32,2] @ hswish(se_w1[2,40] @ [gm,g_ctx,ph,ph2]))
//   - Policy Head: Multiplicative motif selector pw2_eff = pbw @ pol_w2 + pol_ctx_w2[16,8] @ [tanh(pol_xm_w1[2,32]@xm), g_ctx]
//   - Exact 16B alignment, 0 padding bytes, 100% CU-LDS resident!
// ============================================================================

constexpr uint32_t MAGIC_AOI64_V7G2 = 0x4737584Fu; // "OX7G"
constexpr uint16_t VER_AOI64_V7G2   = 9;

struct Aoi64V7G2Layout {
    static constexpr int C        = 32;
    static constexpr int CK       = 2;
    static constexpr int N_BLOCKS = 5;
    static constexpr int POL_H    = 16;
    static constexpr int VAL_H    = 20;
    static constexpr int PAT_FAMS = 3;
    static constexpr int VAL_IN   = 3 * C + 31; // 127
    static constexpr int G_CTX    = 6;

    // 3 Core Patterns (6,560 i16 = 13,120 B)
    static constexpr int OFF_PAT_C24  = AX7_HDR;              // 104
    static constexpr int OFF_PAT_EDGE = OFF_PAT_C24  + 3280;  // 3384
    static constexpr int OFF_PAT_ROW2 = OFF_PAT_EDGE + 1640;  // 5024

    // Stem (16 -> 32)
    static constexpr int OFF_STEM_W     = OFF_PAT_ROW2 + 1640; // 6664 (%8==0)
    static constexpr int OFF_STEM_PAT_G = OFF_STEM_W     + C * AX7_C_IN; // 7176
    static constexpr int OFF_STEM_POS_B = OFF_STEM_PAT_G + C;            // 7208
    static constexpr int OFF_STEM_PH_W  = OFF_STEM_POS_B + AX7_ORBITS * C; // 7528

    // Global Context Bus: glob_w[6, 32] (192 i16)
    static constexpr int OFF_GLOB_W     = OFF_STEM_PH_W  + 2 * C;        // 7592 (%8==0)
    static constexpr int OFF_BLOCKS     = OFF_GLOB_W     + G_CTX * 32;   // 7784 (%8==0)

    // Intra-block offsets
    static constexpr int BO_RMS_G  = 0;
    static constexpr int BO_DW_W   = C;       // 3*C = 96
    static constexpr int BO_AX_W   = 4 * C;   // 2*C = 64
    static constexpr int BO_DW_B   = 6 * C;   // C   = 32
    static constexpr int BO_PH_W   = 7 * C;   // 2*C = 64
    static constexpr int BO_FILM_G = 9 * C;   // 2*C = 64

    // Blocks 0..2 (no SE): PW1 starts at 11*C = 352 (%8==0)
    static constexpr int BO_PW1_W_NOSE = 11 * C; // 352
    // Blocks 3..4 (with SE): se_w1[2,40] (80) + se_w2[32,2] (64) -> PW1 starts at 496 (%8==0)
    static constexpr int BO_SE_W1      = 11 * C;      // 352
    static constexpr int BO_SE_W2      = 11 * C + 80; // 432
    static constexpr int BO_PW1_W_SE   = 11 * C + 144;// 496 (%8==0)

    OTH4_HD static constexpr bool blk_has_se(int blk) { return blk >= 3; }
    OTH4_HD static constexpr int  blk_pw_h(int blk)   { return (blk < 3) ? 64 : 48; }
    OTH4_HD static constexpr int  bo_pw1_w(int blk)   { return blk_has_se(blk) ? BO_PW1_W_SE : BO_PW1_W_NOSE; }
    OTH4_HD static constexpr int  bo_pw1_b(int blk)   { return bo_pw1_w(blk) + blk_pw_h(blk) * C; }
    OTH4_HD static constexpr int  bo_pw2_w(int blk)   { return bo_pw1_b(blk) + blk_pw_h(blk); }
    OTH4_HD static constexpr int  bo_pw2_b(int blk)   { return bo_pw2_w(blk) + blk_pw_h(blk) * C; }

    static constexpr int SZ_BLK_64_NOSE = BO_PW1_W_NOSE + (2 * C + 1) * 64 + C; // 4544 (%8==0)
    static constexpr int SZ_BLK_48_SE   = BO_PW1_W_SE   + (2 * C + 1) * 48 + C; // 3648 (%8==0)

    OTH4_HD static constexpr int blk_off(int blk) {
        return OFF_BLOCKS + ((blk <= 3) ? (blk * SZ_BLK_64_NOSE)
                                        : (3 * SZ_BLK_64_NOSE + (blk - 3) * SZ_BLK_48_SE));
    }

    static constexpr int OFF_BLOCKS_END  = OFF_BLOCKS + 3 * SZ_BLK_64_NOSE + 2 * SZ_BLK_48_SE; // 28712 (%8==0)
    static constexpr int OFF_FINAL_RMS_G = OFF_BLOCKS_END; // 28712

    // Policy Head (with Multiplicative Motif Selector)
    static constexpr int OFF_POL_W1      = OFF_FINAL_RMS_G + C;                     // 28744 (%8==0)
    static constexpr int OFF_POL_POS_B1  = OFF_POL_W1      + POL_H * C;             // 29256
    static constexpr int OFF_POL_PH_W1   = OFF_POL_POS_B1  + 2 * AX7_ORBITS * POL_H;// 29576
    static constexpr int OFF_POL_FILM_G1 = OFF_POL_PH_W1   + 2 * POL_H;             // 29608
    static constexpr int OFF_POL_XM_W1   = OFF_POL_FILM_G1 + 2 * POL_H;             // 29640 (2*32=64)
    static constexpr int OFF_POL_CTX_W2  = OFF_POL_XM_W1   + 2 * C;                 // 29704 (16*8=128)
    static constexpr int OFF_POL_W2      = OFF_POL_CTX_W2  + POL_H * 8;             // 29832 (4*16=64)
    static constexpr int OFF_POL_B2      = OFF_POL_W2      + 4 * POL_H;             // 29896 (+4)

    // 4-Phase Value + Win Head (VAL_H = 20)
    static constexpr int OFF_VAL_SKIP = OFF_POL_B2   + 4;              // 29900
    static constexpr int OFF_VAL_W1   = OFF_VAL_SKIP + 4 * PAT_FAMS;   // 29912
    static constexpr int OFF_VAL_B1   = OFF_VAL_W1   + VAL_H * VAL_IN; // 32452
    static constexpr int OFF_VAL_W2   = OFF_VAL_B1   + VAL_H;          // 32472
    static constexpr int OFF_VAL_B2   = OFF_VAL_W2   + 4 * VAL_H;      // 32552
    static constexpr int OFF_WIN_W2   = OFF_VAL_B2   + 4;              // 32556
    static constexpr int OFF_WIN_B2   = OFF_WIN_W2   + 4 * VAL_H;      // 32636
    static constexpr int RAW_I16      = OFF_WIN_B2   + 4;              // 32640
    static constexpr int TOTAL_I16    = ((RAW_I16 + 7) / 8) * 8;       // 32640
    static constexpr int TOTAL_BYTES  = TOTAL_I16 * 2;                 // 65280 B

    // Scale indices (78 <= 80!)
    static constexpr int SC_PAT_C24    = 0;
    static constexpr int SC_PAT_EDGE   = 1;
    static constexpr int SC_PAT_ROW2   = 2;
    static constexpr int SC_STEM_W     = 3;
    static constexpr int SC_STEM_PAT_G = 4;
    static constexpr int SC_STEM_POS_B = 5;
    static constexpr int SC_STEM_PH_W  = 6;
    static constexpr int SC_GLOB_W     = 7;

    OTH4_HD static constexpr int sc_blk_base(int blk) {
        return (blk <= 3) ? (8 + blk * 10) : (8 + 3 * 10 + (blk - 3) * 12);
    }
    static constexpr int SC_FINAL_RMS    = 8 + 3 * 10 + 2 * 12; // 62
    static constexpr int SC_POL_W1       = SC_FINAL_RMS + 1;    // 63
    static constexpr int SC_POL_POS_B1   = SC_POL_W1 + 1;       // 64
    static constexpr int SC_POL_PH_W1    = SC_POL_W1 + 2;       // 65
    static constexpr int SC_POL_FILM_G1  = SC_POL_W1 + 3;       // 66
    static constexpr int SC_POL_XM_W1    = SC_POL_W1 + 4;       // 67
    static constexpr int SC_POL_CTX_W2   = SC_POL_W1 + 5;       // 68
    static constexpr int SC_POL_W2       = SC_POL_W1 + 6;       // 69
    static constexpr int SC_POL_B2       = SC_POL_W1 + 7;       // 70
    static constexpr int SC_VAL_SKIP     = SC_POL_W1 + 8;       // 71
    static constexpr int SC_VAL_W1       = SC_POL_W1 + 9;       // 72
    static constexpr int SC_VAL_B1       = SC_POL_W1 + 10;      // 73
    static constexpr int SC_VAL_W2       = SC_POL_W1 + 11;      // 74
    static constexpr int SC_VAL_B2       = SC_POL_W1 + 12;      // 75
    static constexpr int SC_WIN_W2       = SC_POL_W1 + 13;      // 76
    static constexpr int SC_WIN_B2       = SC_POL_W1 + 14;      // 77
    static constexpr int N_SCALES        = SC_WIN_B2 + 1;       // 78

    static_assert(TOTAL_BYTES == 65280, "V7-G2 must be exactly 65,280 B (63.750 KB)!");
    static_assert(TOTAL_BYTES <= 65331 && TOTAL_BYTES % 16 == 0, "V7-G2 cap/alignment check!");
    static_assert(N_SCALES == 78 && N_SCALES <= 80, "V7-G2 scale count check!");
    static_assert(OFF_STEM_W % 8 == 0 && OFF_BLOCKS % 8 == 0 && OFF_POL_W1 % 8 == 0, "WMMA 16B alignment!");
};

// Unified loader supporting V7-B (arch=0), V7-A (arch=1), and V7-G2 (arch=2)
inline std::vector<int16_t> load_model_file_v9(const std::string& path, int& out_arch) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Failed to open model: " + path);
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 65331 || (sz % 16) != 0) {
        std::fclose(f);
        throw std::runtime_error("Invalid model size: " + std::to_string(sz));
    }
    std::vector<int16_t> data((size_t)sz / 2);
    if (std::fread(data.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fclose(f);
        throw std::runtime_error("Short read on model: " + path);
    }
    std::fclose(f);
    uint32_t magic = (uint32_t)(uint16_t)data[0] | ((uint32_t)(uint16_t)data[1] << 16);
    if (magic == MAGIC_AOI64_V7B)         out_arch = 0;
    else if (magic == MAGIC_AOI64_V7A)    out_arch = 1;
    else if (magic == MAGIC_AOI64_V7G2)   out_arch = 2;
    else if (magic == 0x384C584Fu)        out_arch = 3; // "OXL8" (Aoi-64 V7-L48P)
    else if (magic == 0x3750584Fu)        out_arch = 4; // "OXP7" (Aoi-64 V16 P7L32)
    else throw std::runtime_error("Unknown model magic (expected OX7B, OX7A, OX7G, OXL8, or OXP7)");
    int expected = (out_arch == 0) ? Aoi64V7Layout<0>::TOTAL_BYTES
                 : ((out_arch == 1) ? Aoi64V7Layout<1>::TOTAL_BYTES
                 : ((out_arch == 2) ? Aoi64V7G2Layout::TOTAL_BYTES
                 : ((out_arch == 3) ? 64992 : 64496)));
    if ((int)sz != expected) throw std::runtime_error("Model byte size mismatch");
    return data;
}

// Exact CPU Reference Evaluator for V7-G2 (for 64/64 GPU-CPU parity verification!)
inline void cpu_eval_single_v7g2(
    const int16_t* model, uint64_t P, uint64_t O,
    float& out_val_disc, float& out_win_logit, float out_pol[64]
) {
    using L = Aoi64V7G2Layout;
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

    float aux32[32];
    for (int k = 0; k < 24; ++k) aux32[k] = gl24[k];
    aux32[24] = ps[0]; aux32[25] = ps[1]; aux32[26] = ps[2];
    aux32[27] = std::max(std::max(q24_sum[0], q24_sum[1]), std::max(q24_sum[2], q24_sum[3]));
    aux32[28] = std::min(std::min(q24_sum[0], q24_sum[1]), std::min(q24_sum[2], q24_sum[3]));
    aux32[29] = std::max(std::max(q24_max[0], q24_max[1]), std::max(q24_max[2], q24_max[3]));
    aux32[30] = std::min(std::min(q24_max[0], q24_max[1]), std::min(q24_max[2], q24_max[3]));
    aux32[31] = phase2;

    // Global Context Bus: g_ctx[6] = tanh(glob_w[6,32] @ aux32)
    float g_ctx[6];
    float sc_gw = get_q115_scale_v7(model, L::SC_GLOB_W);
    for (int k = 0; k < 6; ++k) {
        float s = 0.0f;
        const int16_t* gw = model + L::OFF_GLOB_W + k * 32;
        for (int j = 0; j < 32; ++j) s += ((float)gw[j] * sc_gw) * aux32[j];
        g_ctx[k] = std::tanh(s);
    }

    // 2. Stem (16 -> 32)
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

    // 3. 5 Axial-FiLM Blocks (Blocks 3..4 have bounded zero-init SE-FiLM!)
    for (int blk = 0; blk < L::N_BLOCKS; ++blk) {
        int boff = L::blk_off(blk);
        int pw_h = L::blk_pw_h(blk);
        bool has_se = L::blk_has_se(blk);
        int off_pw1_w = L::bo_pw1_w(blk);
        int off_pw1_b = L::bo_pw1_b(blk);
        int off_pw2_w = L::bo_pw2_w(blk);
        int off_pw2_b = L::bo_pw2_b(blk);
        int sb = L::sc_blk_base(blk);
        float sc_rg = get_q115_scale_v7(model, sb + 0);
        float sc_dw = get_q115_scale_v7(model, sb + 1);
        float sc_ax = get_q115_scale_v7(model, sb + 2);
        float sc_db = get_q115_scale_v7(model, sb + 3);
        float sc_ph = get_q115_scale_v7(model, sb + 4);
        float sc_fg = get_q115_scale_v7(model, sb + 5);
        int pw_sb = has_se ? (sb + 8) : (sb + 6);
        float sc_p1 = get_q115_scale_v7(model, pw_sb + 0);
        float sc_b1 = get_q115_scale_v7(model, pw_sb + 1);
        float sc_p2 = get_q115_scale_v7(model, pw_sb + 2);
        float sc_b2 = get_q115_scale_v7(model, pw_sb + 3);

        float xn[C][64];
        for (int sq = 0; sq < 64; ++sq) {
            float ss = 0.0f;
            for (int c = 0; c < C; ++c) ss += x[c][sq] * x[c][sq];
            float inv = 1.0f / std::sqrt(ss / (float)C + 1e-5f);
            for (int c = 0; c < C; ++c) xn[c][sq] = x[c][sq] * inv * ((float)model[boff + L::BO_RMS_G + c] * sc_rg);
        }

        float d_gamma[C] = {0};
        if (has_se) {
            float sc_se1 = get_q115_scale_v7(model, sb + 6);
            float sc_se2 = get_q115_scale_v7(model, sb + 7);
            float se_in[40];
            for (int c = 0; c < C; ++c) {
                float gs = 0.0f;
                for (int sq = 0; sq < 64; ++sq) gs += xn[c][sq];
                se_in[c] = gs * (1.0f / 64.0f);
            }
            for (int k = 0; k < 6; ++k) se_in[32 + k] = g_ctx[k];
            se_in[38] = phase; se_in[39] = phase2;
            float s_se[2];
            for (int r = 0; r < 2; ++r) {
                float a = 0.0f;
                const int16_t* w1 = model + boff + L::BO_SE_W1 + r * 40;
                for (int j = 0; j < 40; ++j) a += ((float)w1[j] * sc_se1) * se_in[j];
                s_se[r] = hswish_f32(a);
            }
            const int16_t* w2 = model + boff + L::BO_SE_W2;
            for (int c = 0; c < C; ++c) {
                float a = ((float)w2[c * 2 + 0] * s_se[0] + (float)w2[c * 2 + 1] * s_se[1]) * sc_se2;
                d_gamma[c] = 0.5f * std::tanh(a);
            }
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
                                + (float)model[boff + L::BO_FILM_G + C + c] * phase2) * sc_fg + d_gamma[c];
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

        for (int sq = 0; sq < 64; ++sq) {
            float h[64];
            for (int m = 0; m < pw_h; ++m) {
                float a = (float)model[boff + off_pw1_b + m] * sc_b1;
                const int16_t* w1 = model + boff + off_pw1_w + m * C;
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

    float t = std::min(3.0f, std::max(0.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
    int bi = (int)std::floor(t);
    float fr = t - (float)bi;
    int b0 = std::min(3, bi), b1 = std::min(3, bi + 1);
    float pb[4] = {0, 0, 0, 0};
    pb[b0] += 1.0f - fr;
    pb[b1] += fr;
    float w_early = pb[0] + pb[1], w_late = pb[2] + pb[3];

    // 5. Policy Head with Multiplicative Motif Selector
    if (out_pol != nullptr) {
        float sc_pw1  = get_q115_scale_v7(model, L::SC_POL_W1);
        float sc_ppb  = get_q115_scale_v7(model, L::SC_POL_POS_B1);
        float sc_pph  = get_q115_scale_v7(model, L::SC_POL_PH_W1);
        float sc_pfg  = get_q115_scale_v7(model, L::SC_POL_FILM_G1);
        float sc_pxm  = get_q115_scale_v7(model, L::SC_POL_XM_W1);
        float sc_pctx = get_q115_scale_v7(model, L::SC_POL_CTX_W2);
        float sc_pw2  = get_q115_scale_v7(model, L::SC_POL_W2);
        float sc_pb2  = get_q115_scale_v7(model, L::SC_POL_B2);

        float xm[C];
        for (int c = 0; c < C; ++c) {
            float sm = 0.0f;
            for (int sq = 0; sq < 64; ++sq) sm += x[c][sq];
            xm[c] = sm * (1.0f / 64.0f);
        }
        float p_ctx_in[8];
        for (int r = 0; r < 2; ++r) {
            float a = 0.0f;
            const int16_t* w = model + L::OFF_POL_XM_W1 + r * C;
            for (int c = 0; c < C; ++c) a += ((float)w[c] * sc_pxm) * xm[c];
            p_ctx_in[r] = std::tanh(a);
        }
        for (int k = 0; k < 6; ++k) p_ctx_in[2 + k] = g_ctx[k];

        float w2_eff[L::POL_H];
        for (int m = 0; m < L::POL_H; ++m) {
            float w2 = 0.0f;
            for (int b = 0; b < 4; ++b) w2 += pb[b] * ((float)model[L::OFF_POL_W2 + b * L::POL_H + m] * sc_pw2);
            float dw = 0.0f;
            const int16_t* wc = model + L::OFF_POL_CTX_W2 + m * 8;
            for (int j = 0; j < 8; ++j) dw += ((float)wc[j] * sc_pctx) * p_ctx_in[j];
            w2_eff[m] = w2 + dw;
        }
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
                logit += hswish_f32(p1 * gp + bp) * w2_eff[m];
            }
            out_pol[sq] = logit;
        }
    }

    // 6. 4-Phase Value + Win Head (VAL_H = 20)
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
    for (int k = 0; k < 31; ++k) vin[3 * C + k] = aux32[k];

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

} // namespace othello_v9
