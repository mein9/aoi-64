#pragma once

#include "../v4/bitboard_v4.hpp"
#include "../v4/model_spec_v4.hpp"
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>

namespace othello_v5 {

using namespace othello_v4;

// ============================================================================
// OthelloSuperAxial-v5 (V5-A, V5-B, V5-C): Strictly <= 65,331 B (63.80 KB) Q1.15!
// Keeps ALL 3 proven v4 pillars (6 calc_flip planes, 32-ch DW3x3+Axial, full
// x.amax ValH=32) + SiLU + Multiplicative Phase FiLM:
//   - Arch 0 (V5-A, "OX5A"): 3 Blks (C=32, PW_H=48), 26 pats (6 fam, no Row3), 63,952 B
//   - Arch 1 (V5-B, "OX5B"): 2 Blks (C=32, PW_H=48), 1P C33 + 2P {C24,Edge8,Diag8}, 65,072 B
//   - Arch 2 (V5-C, "OX5C"): 2 Blks (C=32, PW_H=64), 30 pats (7 fam, v4 skel), 64,000 B
// ============================================================================

constexpr uint32_t MAGIC_AX5A = 0x4135584Fu; // "OX5A"
constexpr uint32_t MAGIC_AX5B = 0x4235584Fu; // "OX5B"
constexpr uint32_t MAGIC_AX5C = 0x4335584Fu; // "OX5C"
constexpr uint32_t MAGIC_AX5D = 0x4435584Fu; // "OX5D" (Zero-SFU HardSwish + FiLM!)
constexpr uint32_t MAGIC_AX5E = 0x4535584Fu; // "OX5E" (V5-E-PhasePol, 65,024 B = 63.500 KB!)
constexpr uint16_t VER_AX5    = 5;

constexpr int AX5_C_IN   = 16;
constexpr int AX5_C      = 32;
constexpr int AX5_POL_H  = 32;
constexpr int AX5_VAL_H  = 32;
constexpr int AX5_ORBITS = 10;
constexpr int AX5_HDR    = 80;

// Internal block offsets (relative to block start)
constexpr int AX5_BLK_RMS_G  = 0;                       // len 32
constexpr int AX5_BLK_DW_W   = AX5_BLK_RMS_G  + 32;     // len 288 [32, 9]
constexpr int AX5_BLK_AX_W   = AX5_BLK_DW_W   + 288;    // len 96  [3, 32]
constexpr int AX5_BLK_DW_B   = AX5_BLK_AX_W   + 96;     // len 32
constexpr int AX5_BLK_PH_W   = AX5_BLK_DW_B   + 32;     // len 64  [2, 32]
constexpr int AX5_BLK_FILM_G = AX5_BLK_PH_W   + 64;     // len 64  [2, 32]
constexpr int AX5_BLK_PW1_W  = AX5_BLK_FILM_G + 64;     // 576 (%8=0), len PW_H * 32

template <int ARCH>
struct Ax5Layout {
    static constexpr int N_BLOCKS = (ARCH == 0) ? 3 : 2;
    static constexpr int PW_H     = (ARCH >= 2) ? 64 : 48;
    static constexpr int PAT_FAMS = (ARCH == 0) ? 6 : ((ARCH == 1) ? 4 : 7);
    static constexpr bool IS_2P        = (ARCH == 1);
    static constexpr bool USE_HSW      = (ARCH >= 3);
    static constexpr bool IS_PHASE_POL = (ARCH == 4);
    static constexpr int VAL_IN   = 3 * AX5_C + 24 + PAT_FAMS + 4; // A:130, B:128, C/D/E:131

    // Pattern offsets (after 80-int16 header)
    static constexpr int OFF_PAT_C33   = AX5_HDR;                                        // 80 (%8=0)
    static constexpr int OFF_PAT_C24   = OFF_PAT_C33   + 5096;                           // 5176
    static constexpr int SZ_PAT_C24    = IS_2P ? 6560 : 3280;
    static constexpr int OFF_PAT_EDGE  = OFF_PAT_C24   + SZ_PAT_C24;
    static constexpr int SZ_PAT_EDGE   = IS_2P ? 3280 : 1640;
    static constexpr int OFF_PAT_DIAG8 = OFF_PAT_EDGE  + SZ_PAT_EDGE;
    static constexpr int SZ_PAT_DIAG8  = IS_2P ? 3280 : 1640;
    static constexpr int OFF_PAT_ROW2  = OFF_PAT_DIAG8 + SZ_PAT_DIAG8;
    static constexpr int SZ_PAT_ROW2   = IS_2P ? 0 : 1640;
    static constexpr int OFF_PAT_ROW3  = OFF_PAT_ROW2  + SZ_PAT_ROW2;
    static constexpr int SZ_PAT_ROW3   = (ARCH >= 2) ? 1640 : 0;
    static constexpr int OFF_PAT_DIAG7 = OFF_PAT_ROW3  + SZ_PAT_ROW3;
    static constexpr int SZ_PAT_DIAG7  = IS_2P ? 0 : 560;

    // Stem (16 -> 32)
    static constexpr int OFF_STEM_W     = OFF_PAT_DIAG7 + SZ_PAT_DIAG7;                  // (%8=0)
    static constexpr int OFF_STEM_PAT_G = OFF_STEM_W    + AX5_C * AX5_C_IN;
    static constexpr int OFF_STEM_POS_B = OFF_STEM_PAT_G+ AX5_C;
    static constexpr int OFF_STEM_PH_W  = OFF_STEM_POS_B+ AX5_ORBITS * AX5_C;

    // Blocks
    static constexpr int OFF_BLOCKS = OFF_STEM_PH_W + 2 * AX5_C;                         // (%8=0)
    static constexpr int BLK_PW1_B  = AX5_BLK_PW1_W + PW_H * AX5_C;
    static constexpr int BLK_PW2_W  = BLK_PW1_B     + PW_H;                              // (%8=0)
    static constexpr int BLK_PW2_B  = BLK_PW2_W     + PW_H * AX5_C;
    static constexpr int SZ_BLOCK   = BLK_PW2_B     + AX5_C;                             // (%8=0)

    static constexpr int OFF_FINAL_RMS_G = OFF_BLOCKS + N_BLOCKS * SZ_BLOCK;             // (%8=0)

    // Policy Head (32 -> 32 -> 1, or Phase-Aware 32 -> 32 -> 4-phase for ARCH==4!)
    static constexpr int OFF_POL_W1      = OFF_FINAL_RMS_G + AX5_C;                      // (%8=0)
    static constexpr int OFF_POL_POS_B1  = OFF_POL_W1      + AX5_POL_H * AX5_C;
    static constexpr int SZ_POL_POS_B1   = IS_PHASE_POL ? (2 * AX5_ORBITS * AX5_POL_H) : (AX5_ORBITS * AX5_POL_H);
    static constexpr int OFF_POL_PH_W1   = OFF_POL_POS_B1  + SZ_POL_POS_B1;
    static constexpr int SZ_POL_PH_W1    = IS_PHASE_POL ? (2 * AX5_POL_H) : AX5_POL_H;
    static constexpr int OFF_POL_FILM_G1 = OFF_POL_PH_W1   + SZ_POL_PH_W1;
    static constexpr int SZ_POL_FILM_G1  = IS_PHASE_POL ? (2 * AX5_POL_H) : 0;
    static constexpr int OFF_POL_W2      = OFF_POL_FILM_G1 + SZ_POL_FILM_G1;
    static constexpr int SZ_POL_W2       = IS_PHASE_POL ? (4 * AX5_POL_H) : AX5_POL_H;
    static constexpr int OFF_POL_B2      = OFF_POL_W2      + SZ_POL_W2;
    static constexpr int SZ_POL_B2       = IS_PHASE_POL ? 4 : 1;

    // Value Head (VAL_IN -> 32 -> 4+4)
    static constexpr int OFF_VAL_SKIP = OFF_POL_B2  + SZ_POL_B2;
    static constexpr int OFF_VAL_W1   = OFF_VAL_SKIP+ 4 * PAT_FAMS;
    static constexpr int OFF_VAL_B1   = OFF_VAL_W1  + AX5_VAL_H * VAL_IN;
    static constexpr int OFF_VAL_W2   = OFF_VAL_B1  + AX5_VAL_H;
    static constexpr int OFF_VAL_B2   = OFF_VAL_W2  + 4 * AX5_VAL_H;
    static constexpr int OFF_WIN_W2   = OFF_VAL_B2  + 4;
    static constexpr int OFF_WIN_B2   = OFF_WIN_W2  + 4 * AX5_VAL_H;
    static constexpr int RAW_I16      = OFF_WIN_B2  + 4;
    static constexpr int TOTAL_I16    = ((RAW_I16 + 7) / 8) * 8;
    static constexpr int TOTAL_BYTES  = TOTAL_I16 * 2;

    // Scale indices (stored at header[12 + sc])
    static constexpr int SC_PAT_C33   = 0;
    static constexpr int SC_PAT_C24   = 1;
    static constexpr int SC_PAT_EDGE  = 2;
    static constexpr int SC_PAT_DIAG8 = 3;
    static constexpr int SC_PAT_ROW2  = 4;                      // valid if ARCH != 1
    static constexpr int SC_PAT_ROW3  = (ARCH >= 2) ? 5 : -1;   // valid if ARCH >= 2
    static constexpr int SC_PAT_DIAG7 = (ARCH == 0) ? 5 : ((ARCH >= 2) ? 6 : -1);

    static constexpr int SC_STEM_W     = PAT_FAMS;
    static constexpr int SC_STEM_PAT_G = SC_STEM_W + 1;
    static constexpr int SC_STEM_POS_B = SC_STEM_W + 2;
    static constexpr int SC_STEM_PH_W  = SC_STEM_W + 3;

    static constexpr int SC_BLK_BASE   = SC_STEM_W + 4;         // 10 scales per block!
    static constexpr int SC_FINAL_RMS  = SC_BLK_BASE + N_BLOCKS * 10;

    static constexpr int SC_POL_W1      = SC_FINAL_RMS + 1;
    static constexpr int SC_POL_POS_B1  = SC_POL_W1 + 1;
    static constexpr int SC_POL_PH_W1   = SC_POL_W1 + 2;
    static constexpr int SC_POL_FILM_G1 = IS_PHASE_POL ? (SC_POL_W1 + 3) : -1;
    static constexpr int POL_SC_EX      = IS_PHASE_POL ? 1 : 0;
    static constexpr int SC_POL_W2      = SC_POL_W1 + 3 + POL_SC_EX;
    static constexpr int SC_POL_B2      = SC_POL_W1 + 4 + POL_SC_EX;

    static constexpr int SC_VAL_SKIP   = SC_POL_W1 + 5 + POL_SC_EX;
    static constexpr int SC_VAL_W1     = SC_POL_W1 + 6 + POL_SC_EX;
    static constexpr int SC_VAL_B1     = SC_POL_W1 + 7 + POL_SC_EX;
    static constexpr int SC_VAL_W2     = SC_POL_W1 + 8 + POL_SC_EX;
    static constexpr int SC_VAL_B2     = SC_POL_W1 + 9 + POL_SC_EX;
    static constexpr int SC_WIN_W2     = SC_POL_W1 + 10 + POL_SC_EX;
    static constexpr int SC_WIN_B2     = SC_POL_W1 + 11 + POL_SC_EX;

    static_assert(TOTAL_BYTES <= 65331, "Ax5 exceeds 63.80 KB (65,331 B) cap!");
    static_assert(TOTAL_BYTES % 16 == 0, "Ax5 must be 16-byte aligned!");
    static_assert(OFF_STEM_W % 8 == 0 && OFF_BLOCKS % 8 == 0 && BLK_PW2_W % 8 == 0 && SZ_BLOCK % 8 == 0 && OFF_POL_W1 % 8 == 0,
                  "Ax5 WMMA matrices must be 16-byte aligned!");
};

static_assert(Ax5Layout<0>::TOTAL_BYTES == 63952, "V5-A byte mismatch!");
static_assert(Ax5Layout<1>::TOTAL_BYTES == 65072, "V5-B byte mismatch!");
static_assert(Ax5Layout<2>::TOTAL_BYTES == 64000, "V5-C byte mismatch!");
static_assert(Ax5Layout<4>::TOTAL_BYTES == 65024, "V5-E-PhasePol byte mismatch!");

OTH4_HD float get_q115_scale_ax5(const int16_t* model, int sc) {
    return fp16_bits_to_f32_v4((uint16_t)model[12 + sc]) * (1.0f / 32768.0f);
}

OTH4_HD float silu_f32(float x) {
#ifdef __HIP_DEVICE_COMPILE__
    return x / (1.0f + __expf(-x));
#else
    return x / (1.0f + std::exp(-x));
#endif
}

// H7.3 Zero-SFU HardSwish: 3 full-rate VALU instructions (0 v_exp / 0 v_rcp!)
OTH4_HD float hswish_f32(float x) {
    float g = fminf(1.0f, fmaxf(0.0f, fmaf(x, 0.1666666716f, 0.5f)));
    return x * g;
}

template <int ARCH>
OTH4_HD float act_ax5_f32(float x) {
    if constexpr (ARCH >= 3) return hswish_f32(x);
    else                     return silu_f32(x);
}

inline std::vector<int16_t> load_model_file_ax5(const std::string& path, int& out_arch) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Failed to open Ax5 model: " + path);
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 65331 || (sz % 16) != 0) {
        std::fclose(f);
        throw std::runtime_error("Invalid Ax5 model size: " + std::to_string(sz));
    }
    std::vector<int16_t> data((size_t)sz / 2);
    if (std::fread(data.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fclose(f);
        throw std::runtime_error("Short read on Ax5 model: " + path);
    }
    std::fclose(f);
    uint32_t magic = (uint32_t)(uint16_t)data[0] | ((uint32_t)(uint16_t)data[1] << 16);
    if (magic == MAGIC_AX5A) out_arch = 0;
    else if (magic == MAGIC_AX5B) out_arch = 1;
    else if (magic == MAGIC_AX5C) out_arch = 2;
    else if (magic == MAGIC_AX5D) out_arch = 3;
    else if (magic == MAGIC_AX5E) out_arch = 4;
    else throw std::runtime_error("Bad Ax5 magic");
    int expected = (out_arch == 0) ? Ax5Layout<0>::TOTAL_BYTES
                 : ((out_arch == 1) ? Ax5Layout<1>::TOTAL_BYTES
                 : ((out_arch == 4) ? Ax5Layout<4>::TOTAL_BYTES : Ax5Layout<2>::TOTAL_BYTES));
    if ((int)sz != expected) throw std::runtime_error("Ax5 byte size mismatch");
    return data;
}

// Fast CPU Endgame Pattern Orderer for V5-A/B/C (implements IPatternOrdererV4!)
template <int ARCH>
class CpuPatternOrdererAx5 : public IPatternOrdererV4 {
public:
    using L = Ax5Layout<ARCH>;
    void init(const int16_t* model) {
        bool has_ols = ((uint16_t)model[69] == 0x4F4Cu);
        float fw[7] = {1,1,1,1,1,1,1};
        for (int f = 0; f < L::PAT_FAMS; ++f) {
            fw[f] = has_ols ? fp16_bits_to_f32_v4((uint16_t)model[70 + f]) : 1.0f;
        }
        auto build8 = [&](const int16_t* tbl, float sc, bool is_pal, bool is_2p, std::vector<int16_t>& out) {
            out.resize(6561);
            for (int r = 0; r < 6561; ++r) {
                uint32_t pk = 0u; int tmp = r;
                for (int k = 7; k >= 0; --k) { pk |= ((uint32_t)(tmp % 3) << (k * 2)); tmp /= 3; }
                CanonPat cp = is_pal ? canon_pal_swap_8_packed(pk) : canon_nosym_swap_8_packed(pk);
                float v = 0.0f;
                if (cp.sign) {
                    if (is_2p) {
                        // Endgame ordering uses late-phase weight (w_late ~ 0.90)
                        float e = (float)tbl[cp.idx * 2 + 0];
                        float l = (float)tbl[cp.idx * 2 + 1];
                        v = (0.10f * e + 0.90f * l) * sc * (float)cp.sign;
                    } else {
                        v = (float)tbl[cp.idx] * sc * (float)cp.sign;
                    }
                }
                out[r] = (int16_t)std::lround(v * 256.0f);
            }
        };
        // Family indices in p_sums:
        //   ARCH 0 (v5a): [0:C24, 1:Edge, 2:Diag8, 3:Row2, 4:Diag7, 5:C33]
        //   ARCH 1 (v5b): [0:C24, 1:Edge, 2:Diag8, 3:C33]
        //   ARCH 2 (v5c): [0:C24, 1:Edge, 2:Diag8, 3:Row2, 4:Diag7, 5:Row3, 6:C33]
        build8(model + L::OFF_PAT_C24,   get_q115_scale_ax5(model, L::SC_PAT_C24)   * fw[0], false, L::IS_2P, lut_c24_);
        build8(model + L::OFF_PAT_EDGE,  get_q115_scale_ax5(model, L::SC_PAT_EDGE)  * fw[1], true,  L::IS_2P, lut_edge_);
        build8(model + L::OFF_PAT_DIAG8, get_q115_scale_ax5(model, L::SC_PAT_DIAG8) * fw[2], true,  L::IS_2P, lut_diag8_);

        if constexpr (!L::IS_2P) {
            build8(model + L::OFF_PAT_ROW2, get_q115_scale_ax5(model, L::SC_PAT_ROW2) * fw[3], true, false, lut_row2_);
            lut_diag7_.resize(2187);
            float sc7 = get_q115_scale_ax5(model, L::SC_PAT_DIAG7) * fw[4];
            for (int r = 0; r < 2187; ++r) {
                uint32_t pk = 0u; int tmp = r;
                for (int k = 6; k >= 0; --k) { pk |= ((uint32_t)(tmp % 3) << (k * 2)); tmp /= 3; }
                CanonPat cp = canon_pal_swap_7_packed(pk);
                float v = cp.sign ? ((float)model[L::OFF_PAT_DIAG7 + cp.idx] * sc7 * (float)cp.sign) : 0.0f;
                lut_diag7_[r] = (int16_t)std::lround(v * 256.0f);
            }
        }
        if constexpr (ARCH >= 2) {
            build8(model + L::OFF_PAT_ROW3, get_q115_scale_ax5(model, L::SC_PAT_ROW3) * fw[5], true, false, lut_row3_);
        }
        lut_c33_.resize(19683);
        int c33_fw_idx = L::PAT_FAMS - 1;
        float sc33 = get_q115_scale_ax5(model, L::SC_PAT_C33) * fw[c33_fw_idx];
        for (int r = 0; r < 19683; ++r) {
            uint32_t pk = 0u; int tmp = r;
            for (int k = 8; k >= 0; --k) { pk |= ((uint32_t)(tmp % 3) << (k * 2)); tmp /= 3; }
            CanonPat cp = canon_c3x3_swap_packed(pk);
            float v = cp.sign ? ((float)model[L::OFF_PAT_C33 + cp.idx] * sc33 * (float)cp.sign) : 0.0f;
            lut_c33_[r] = (int16_t)std::lround(v * 256.0f);
        }
        ready_ = true;
    }

    int score_fast(uint64_t P, uint64_t O) const override {
        if (!ready_) return 0;
        auto raw_pat = [&](int id, int len) -> int {
            int r = 0;
            for (int k = 0; k < len; ++k) {
                int sq = PAT4_SQS[id][k];
                int t = (int)((P >> sq) & 1ULL) + 2 * (int)((O >> sq) & 1ULL);
                r = r * 3 + t;
            }
            return r;
        };
        int sum = 0;
        for (int i = 0;  i < 8;  ++i) sum += lut_c24_[raw_pat(i, 8)];
        for (int i = 8;  i < 12; ++i) sum += lut_edge_[raw_pat(i, 8)];
        for (int i = 12; i < 14; ++i) sum += lut_diag8_[raw_pat(i, 8)];
        if constexpr (!L::IS_2P) {
            for (int i = 14; i < 18; ++i) sum += lut_row2_[raw_pat(i, 8)];
            for (int i = 18; i < 22; ++i) sum += lut_diag7_[raw_pat(i, 7)];
        }
        if constexpr (ARCH >= 2) {
            for (int i = 22; i < 26; ++i) sum += lut_row3_[raw_pat(i, 8)];
        }
        for (int i = 26; i < 30; ++i) sum += lut_c33_[raw_pat(i, 9)];
        return sum >> 8;
    }

private:
    bool ready_ = false;
    std::vector<int16_t> lut_c33_, lut_c24_, lut_edge_, lut_diag8_, lut_row2_, lut_row3_, lut_diag7_;
};

// Exact CPU Reference Evaluator for V5-A/B/C (parity verification!)
template <int ARCH>
inline void cpu_eval_single_ax5(
    const int16_t* model, uint64_t P, uint64_t O,
    float& out_val_disc, float& out_win_logit, float out_pol[64]
) {
    using L = Ax5Layout<ARCH>;
    uint64_t empty = ~(P | O);
    uint64_t lp = legal_moves(P, O), lo = legal_moves(O, P);
    uint64_t fp = frontier_discs(P, empty), fo = frontier_discs(O, empty);
    uint64_t sp = edge_stable_discs(P), so = edge_stable_discs(O);
    float gl24[24];
    compute_global_scalars_v4(P, O, lp, lo, fp, fo, sp, so, gl24);
    float phase = gl24[1], phase2 = phase * phase;
    int empties = 64 - popcnt64(P | O);
    float w_late = std::max(0.0f, std::min(1.0f, (48.0f - (float)empties) * (1.0f / 36.0f)));
    float w_early = 1.0f - w_late;

    float pv[30] = {0};
    for (int id = 0; id < 30; ++id) {
        if constexpr (L::IS_2P) {
            if (id >= 14 && id < 26) continue;
        } else if constexpr (ARCH == 0) {
            if (id >= 22 && id < 26) continue;
        }
        uint32_t pk = 0u;
        int len = (id >= 26) ? 9 : ((id >= 18 && id < 22) ? 7 : 8);
        for (int k = 0; k < len; ++k) {
            int sq = PAT4_SQS[id][k];
            pk |= ((uint32_t)(((P >> sq) & 1ULL) + 2ULL * ((O >> sq) & 1ULL)) << (k * 2));
        }
        CanonPat cp{0, 0}; int off = 0, sc = 0; bool is2p = false;
        if (id < 8)       { cp = canon_nosym_swap_8_packed(pk); off = L::OFF_PAT_C24;   sc = L::SC_PAT_C24;   is2p = L::IS_2P; }
        else if (id < 12) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_EDGE;  sc = L::SC_PAT_EDGE;  is2p = L::IS_2P; }
        else if (id < 14) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_DIAG8; sc = L::SC_PAT_DIAG8; is2p = L::IS_2P; }
        else if (id < 18) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_ROW2;  sc = L::SC_PAT_ROW2; }
        else if (id < 22) { cp = canon_pal_swap_7_packed(pk);   off = L::OFF_PAT_DIAG7; sc = L::SC_PAT_DIAG7; }
        else if (id < 26) { cp = canon_pal_swap_8_packed(pk);   off = L::OFF_PAT_ROW3;  sc = L::SC_PAT_ROW3; }
        else              { cp = canon_c3x3_swap_packed(pk);    off = L::OFF_PAT_C33;   sc = L::SC_PAT_C33; }
        if (cp.sign) {
            float raw_v = is2p ? (w_early * (float)model[off + cp.idx * 2] + w_late * (float)model[off + cp.idx * 2 + 1])
                               : (float)model[off + cp.idx];
            pv[id] = raw_v * get_q115_scale_ax5(model, sc) * (float)cp.sign;
        }
    }
    float q24[4] = { pv[0]+pv[4], pv[1]+pv[5], pv[2]+pv[6], pv[3]+pv[7] };
    float q33[4] = { pv[26], pv[27], pv[28], pv[29] };
    float ps[7] = {0};
    if constexpr (ARCH == 1) {
        ps[0] = q24[0]+q24[1]+q24[2]+q24[3];
        ps[1] = pv[8]+pv[9]+pv[10]+pv[11];
        ps[2] = pv[12]+pv[13];
        ps[3] = q33[0]+q33[1]+q33[2]+q33[3];
    } else if constexpr (ARCH == 0) {
        ps[0] = q24[0]+q24[1]+q24[2]+q24[3];
        ps[1] = pv[8]+pv[9]+pv[10]+pv[11];
        ps[2] = pv[12]+pv[13];
        ps[3] = pv[14]+pv[15]+pv[16]+pv[17];
        ps[4] = pv[18]+pv[19]+pv[20]+pv[21];
        ps[5] = q33[0]+q33[1]+q33[2]+q33[3];
    } else {
        ps[0] = q24[0]+q24[1]+q24[2]+q24[3];
        ps[1] = pv[8]+pv[9]+pv[10]+pv[11];
        ps[2] = pv[12]+pv[13];
        ps[3] = pv[14]+pv[15]+pv[16]+pv[17];
        ps[4] = pv[18]+pv[19]+pv[20]+pv[21];
        ps[5] = pv[22]+pv[23]+pv[24]+pv[25];
        ps[6] = q33[0]+q33[1]+q33[2]+q33[3];
    }
    float pat_tot = 0.0f;
    for (int f = 0; f < L::PAT_FAMS; ++f) pat_tot += ps[f];

    // 16 exact input planes + Stem (16 -> 32)
    float x16[16][64];
    for (int sq = 0; sq < 64; ++sq) {
        uint64_t b = 1ULL << sq;
        x16[0][sq] = (P & b) ? 1.0f : 0.0f;
        x16[1][sq] = (O & b) ? 1.0f : 0.0f;
        x16[2][sq] = (empty & b) ? 1.0f : 0.0f;
        x16[3][sq] = (lp & b) ? 1.0f : 0.0f;
        x16[4][sq] = (lo & b) ? 1.0f : 0.0f;
        x16[5][sq] = (fp & b) ? 1.0f : 0.0f;
        x16[6][sq] = (fo & b) ? 1.0f : 0.0f;
        x16[7][sq] = (sp & b) ? 1.0f : ((so & b) ? -1.0f : 0.0f);
        uint64_t flp = (lp & b) ? calc_flip(P, O, sq) : 0ULL;
        uint64_t flo = (lo & b) ? calc_flip(O, P, sq) : 0ULL;
        x16[8][sq]  = (float)popcnt64(flp) * (1.0f / 16.0f);
        x16[9][sq]  = (float)popcnt64(flp & EDGE_RING_MASK) * 0.125f;
        x16[10][sq] = (float)popcnt64(flo) * (1.0f / 16.0f);
        x16[11][sq] = (float)popcnt64(flo & EDGE_RING_MASK) * 0.125f;
        x16[12][sq] = (float)popcnt64(flp & fo) * 0.125f;
        x16[13][sq] = (float)popcnt64(flo & fp) * 0.125f;
        int q = ((sq >> 3) >= 4 ? 2 : 0) + ((sq & 7) >= 4 ? 1 : 0);
        x16[14][sq] = q24[q];
        x16[15][sq] = q33[q];
    }

    float x[AX5_C][64];
    float sc_sw = get_q115_scale_ax5(model, L::SC_STEM_W);
    float sc_spg = get_q115_scale_ax5(model, L::SC_STEM_PAT_G);
    float sc_spb = get_q115_scale_ax5(model, L::SC_STEM_POS_B);
    float sc_sph = get_q115_scale_ax5(model, L::SC_STEM_PH_W);
    for (int c = 0; c < AX5_C; ++c) {
        float bb = pat_tot * ((float)model[L::OFF_STEM_PAT_G + c] * sc_spg)
                 + ((float)model[L::OFF_STEM_PH_W + c] * phase + (float)model[L::OFF_STEM_PH_W + AX5_C + c] * phase2) * sc_sph;
        for (int sq = 0; sq < 64; ++sq) {
            float acc = 0.0f;
            for (int k = 0; k < AX5_C_IN; ++k) acc += ((float)model[L::OFF_STEM_W + c * AX5_C_IN + k] * sc_sw) * x16[k][sq];
            x[c][sq] = act_ax5_f32<ARCH>(acc + bb + (float)model[L::OFF_STEM_POS_B + sq_d4_orbit(sq) * AX5_C + c] * sc_spb);
        }
    }

    // Blocks
    for (int blk = 0; blk < L::N_BLOCKS; ++blk) {
        int boff = L::OFF_BLOCKS + blk * L::SZ_BLOCK;
        int sb = L::SC_BLK_BASE + blk * 10;
        float sc_rg = get_q115_scale_ax5(model, sb + 0);
        float sc_dw = get_q115_scale_ax5(model, sb + 1);
        float sc_ax = get_q115_scale_ax5(model, sb + 2);
        float sc_db = get_q115_scale_ax5(model, sb + 3);
        float sc_ph = get_q115_scale_ax5(model, sb + 4);
        float sc_fg = get_q115_scale_ax5(model, sb + 5);
        float sc_p1 = get_q115_scale_ax5(model, sb + 6);
        float sc_b1 = get_q115_scale_ax5(model, sb + 7);
        float sc_p2 = get_q115_scale_ax5(model, sb + 8);
        float sc_b2 = get_q115_scale_ax5(model, sb + 9);

        float xn[AX5_C][64];
        for (int sq = 0; sq < 64; ++sq) {
            float ss = 0.0f;
            for (int c = 0; c < AX5_C; ++c) ss += x[c][sq] * x[c][sq];
            float inv = 1.0f / std::sqrt(ss / (float)AX5_C + 1e-5f);
            for (int c = 0; c < AX5_C; ++c) xn[c][sq] = x[c][sq] * inv * ((float)model[boff + AX5_BLK_RMS_G + c] * sc_rg);
        }

        float u[AX5_C][64];
        for (int c = 0; c < AX5_C; ++c) {
            float rs[8] = {0}, cs[8] = {0}, gs = 0.0f;
            for (int r = 0; r < 8; ++r) for (int co = 0; co < 8; ++co) {
                float v = xn[c][r * 8 + co]; rs[r] += v; cs[co] += v; gs += v;
            }
            float awr = (float)model[boff + AX5_BLK_AX_W + c] * sc_ax * 0.125f;
            float awc = (float)model[boff + AX5_BLK_AX_W + AX5_C + c] * sc_ax * 0.125f;
            float awg = (float)model[boff + AX5_BLK_AX_W + 2 * AX5_C + c] * sc_ax * (1.0f / 64.0f);
            float db  = (float)model[boff + AX5_BLK_DW_B + c] * sc_db;
            float beta = ((float)model[boff + AX5_BLK_PH_W + c] * phase + (float)model[boff + AX5_BLK_PH_W + AX5_C + c] * phase2) * sc_ph;
            float gamma = 1.0f + ((float)model[boff + AX5_BLK_FILM_G + c] * phase + (float)model[boff + AX5_BLK_FILM_G + AX5_C + c] * phase2) * sc_fg;
            const int16_t* kw = model + boff + AX5_BLK_DW_W + c * 9;
            for (int r = 0; r < 8; ++r) for (int co = 0; co < 8; ++co) {
                float dw = 0.0f;
                for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
                    int nr = r + dr, nc = co + dc;
                    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8)
                        dw += xn[c][nr * 8 + nc] * ((float)kw[(dr + 1) * 3 + (dc + 1)] * sc_dw);
                }
                float uv = dw + rs[r] * awr + cs[co] * awc + gs * awg + db;
                u[c][r * 8 + co] = uv * gamma + beta;
            }
        }

        float h[L::PW_H];
        for (int sq = 0; sq < 64; ++sq) {
            for (int m = 0; m < L::PW_H; ++m) {
                float a = (float)model[boff + L::BLK_PW1_B + m] * sc_b1;
                const int16_t* w1 = model + boff + AX5_BLK_PW1_W + m * AX5_C;
                for (int c = 0; c < AX5_C; ++c) a += ((float)w1[c] * sc_p1) * u[c][sq];
                h[m] = act_ax5_f32<ARCH>(a);
            }
            for (int c = 0; c < AX5_C; ++c) {
                float a = (float)model[boff + L::BLK_PW2_B + c] * sc_b2;
                for (int m = 0; m < L::PW_H; ++m) a += ((float)model[boff + L::BLK_PW2_W + m * AX5_C + c] * sc_p2) * h[m];
                x[c][sq] += a;
            }
        }
    }

    // Final RMSNorm
    float sc_frg = get_q115_scale_ax5(model, L::SC_FINAL_RMS);
    for (int sq = 0; sq < 64; ++sq) {
        float ss = 0.0f;
        for (int c = 0; c < AX5_C; ++c) ss += x[c][sq] * x[c][sq];
        float inv = 1.0f / std::sqrt(ss / (float)AX5_C + 1e-5f);
        for (int c = 0; c < AX5_C; ++c) x[c][sq] *= inv * ((float)model[L::OFF_FINAL_RMS_G + c] * sc_frg);
    }

    // Policy Head
    float sc_pw1 = get_q115_scale_ax5(model, L::SC_POL_W1);
    float sc_ppb = get_q115_scale_ax5(model, L::SC_POL_POS_B1);
    float sc_pph = get_q115_scale_ax5(model, L::SC_POL_PH_W1);
    float sc_pw2 = get_q115_scale_ax5(model, L::SC_POL_W2);
    float sc_pb2 = get_q115_scale_ax5(model, L::SC_POL_B2);
    if constexpr (ARCH == 4) {
        float pbw_p[4] = {0,0,0,0};
        float tp = std::max(0.0f, std::min(3.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
        int bip = (int)std::floor(tp); float frp = tp - (float)bip;
        pbw_p[std::min(3, bip)] += 1.0f - frp; pbw_p[std::min(3, bip + 1)] += frp;
        float w_early = pbw_p[0] + pbw_p[1], w_late = pbw_p[2] + pbw_p[3];
        float sc_pfg = get_q115_scale_ax5(model, L::SC_POL_FILM_G1);
        float b2 = 0.0f;
        for (int b = 0; b < 4; ++b) b2 += pbw_p[b] * ((float)model[L::OFF_POL_B2 + b] * sc_pb2);
        float pw2_eff[AX5_POL_H];
        for (int m = 0; m < AX5_POL_H; ++m) {
            float s = 0.0f;
            for (int b = 0; b < 4; ++b) s += pbw_p[b] * (float)model[L::OFF_POL_W2 + b * AX5_POL_H + m];
            pw2_eff[m] = s * sc_pw2;
        }
        for (int sq = 0; sq < 64; ++sq) {
            int orb = sq_d4_orbit(sq);
            float out = b2;
            for (int m = 0; m < AX5_POL_H; ++m) {
                float a = 0.0f;
                const int16_t* w1 = model + L::OFF_POL_W1 + m * AX5_C;
                for (int c = 0; c < AX5_C; ++c) a += ((float)w1[c] * sc_pw1) * x[c][sq];
                float gamma = 1.0f + ((float)model[L::OFF_POL_FILM_G1 + m] * phase + (float)model[L::OFF_POL_FILM_G1 + AX5_POL_H + m] * phase2) * sc_pfg;
                float beta  = ((float)model[L::OFF_POL_PH_W1 + m] * phase + (float)model[L::OFF_POL_PH_W1 + AX5_POL_H + m] * phase2) * sc_pph;
                float pos   = (w_early * (float)model[L::OFF_POL_POS_B1 + orb * AX5_POL_H + m]
                            +  w_late  * (float)model[L::OFF_POL_POS_B1 + (AX5_ORBITS + orb) * AX5_POL_H + m]) * sc_ppb;
                out += act_ax5_f32<ARCH>(a * gamma + pos + beta) * pw2_eff[m];
            }
            out_pol[sq] = out;
        }
    } else {
        float b2 = (float)model[L::OFF_POL_B2] * sc_pb2;
        for (int sq = 0; sq < 64; ++sq) {
            int orb = sq_d4_orbit(sq);
            float out = b2;
            for (int m = 0; m < AX5_POL_H; ++m) {
                float a = (float)model[L::OFF_POL_POS_B1 + orb * AX5_POL_H + m] * sc_ppb
                        + (float)model[L::OFF_POL_PH_W1 + m] * sc_pph * phase;
                const int16_t* w1 = model + L::OFF_POL_W1 + m * AX5_C;
                for (int c = 0; c < AX5_C; ++c) a += ((float)w1[c] * sc_pw1) * x[c][sq];
                out += act_ax5_f32<ARCH>(a) * ((float)model[L::OFF_POL_W2 + m] * sc_pw2);
            }
            out_pol[sq] = out;
        }
    }

    // Value Head (full mean + edge_mean + max_pool + glob24 + ps + 4 corner minmax -> 32 -> 4+4)
    float vin[L::VAL_IN];
    for (int c = 0; c < AX5_C; ++c) {
        float sm = 0.0f, se = 0.0f, mx = -1e30f;
        for (int sq = 0; sq < 64; ++sq) {
            float v = x[c][sq];
            sm += v;
            if ((EDGE_RING_MASK >> sq) & 1ULL) se += v;
            if (v > mx) mx = v;
        }
        vin[c] = sm * (1.0f / 64.0f);
        vin[32 + c] = se * (1.0f / 28.0f);
        vin[64 + c] = mx;
    }
    for (int i = 0; i < 24; ++i) vin[96 + i] = gl24[i];
    for (int f = 0; f < L::PAT_FAMS; ++f) vin[120 + f] = ps[f];
    vin[120 + L::PAT_FAMS + 0] = std::max({q24[0], q24[1], q24[2], q24[3]});
    vin[120 + L::PAT_FAMS + 1] = std::min({q24[0], q24[1], q24[2], q24[3]});
    vin[120 + L::PAT_FAMS + 2] = std::max({q33[0], q33[1], q33[2], q33[3]});
    vin[120 + L::PAT_FAMS + 3] = std::min({q33[0], q33[1], q33[2], q33[3]});

    float sc_vw1 = get_q115_scale_ax5(model, L::SC_VAL_W1);
    float sc_vb1 = get_q115_scale_ax5(model, L::SC_VAL_B1);
    float vh[AX5_VAL_H];
    for (int h = 0; h < AX5_VAL_H; ++h) {
        float a = (float)model[L::OFF_VAL_B1 + h] * sc_vb1;
        const int16_t* w = model + L::OFF_VAL_W1 + h * L::VAL_IN;
        for (int i = 0; i < L::VAL_IN; ++i) a += ((float)w[i] * sc_vw1) * vin[i];
        vh[h] = act_ax5_f32<ARCH>(a);
    }

    float pbw[4] = {0,0,0,0};
    float t = std::max(0.0f, std::min(3.0f, (52.0f - (float)empties) * (1.0f / 16.0f)));
    int bi = (int)std::floor(t);
    float fr = t - (float)bi;
    pbw[std::min(3, bi)] += 1.0f - fr;
    pbw[std::min(3, bi + 1)] += fr;

    float sc_vs  = get_q115_scale_ax5(model, L::SC_VAL_SKIP);
    float sc_vw2 = get_q115_scale_ax5(model, L::SC_VAL_W2);
    float sc_vb2 = get_q115_scale_ax5(model, L::SC_VAL_B2);
    float sc_ww2 = get_q115_scale_ax5(model, L::SC_WIN_W2);
    float sc_wb2 = get_q115_scale_ax5(model, L::SC_WIN_B2);
    float vv = 0.0f, ww = 0.0f;
    for (int b = 0; b < 4; ++b) {
        float vb = (float)model[L::OFF_VAL_B2 + b] * sc_vb2;
        float wb = (float)model[L::OFF_WIN_B2 + b] * sc_wb2;
        for (int h = 0; h < AX5_VAL_H; ++h) {
            vb += ((float)model[L::OFF_VAL_W2 + b * AX5_VAL_H + h] * sc_vw2) * vh[h];
            wb += ((float)model[L::OFF_WIN_W2 + b * AX5_VAL_H + h] * sc_ww2) * vh[h];
        }
        for (int f = 0; f < L::PAT_FAMS; ++f) vb += ((float)model[L::OFF_VAL_SKIP + b * L::PAT_FAMS + f] * sc_vs) * ps[f];
        vv += vb * pbw[b];
        ww += wb * pbw[b];
    }
    out_val_disc = 64.0f * std::tanh(vv);
    out_win_logit = ww;
}

} // namespace othello_v5
