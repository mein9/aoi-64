#pragma once
// ============================================================================
// Aoi-64 V28 ("O28C" & "O28A") — Double-Capacity Per-Row + Per-(Phase,Family)
// FP16-Scaled INT8 CU-LDS Model Specification (strictly <= 65,331 B = 63.800 KiB!)
//
// Parameterized `Aoi64V28Layout<PW_H, N_PAT_PH, VAL_H>` supporting BOTH:
//   - OX28c (arch=16, magic "O28C"): C=48, PW_H=96, 4-blk, 1-phase 5-Fam LUT, VAL_H=32 -> 63,760 B (62.266 KiB)
//   - OX28a (arch=17, magic "O28A"): C=48, PW_H=64, 4-blk, 2-phase 5-Fam LUT, VAL_H=48 -> 62,928 B (61.453 KiB)
//
// Matches `src/v9/screen_v28_int8_double.py` (`Aoi64V28Int8Double` + `q8_per_row_ste_soft`)
// 1:1 bit-for-bit:
//   - 0-Byte Layer-0 SWAR-16 1-Ply Tactical/Parity features (`swar_feats_v25.hpp`)
//   - Multi-phase 5-Family 22-instance D4-canonical Pattern LUTs (1-phase or 2-phase emp=16..44)
//   - 4 untied D4-3 DW3x3 + Row/Col + Global + Diagonal-Axial + Phase-FiLM + HardSwish + PW1/PW2
//     + Post-PW2 Rank-4 SE-FiLM (ticks 2 & 3) + Mid-Trunk PE (after tick 1)
//   - Deep-PV Policy Head (POL_H=32, {50,38,27,16}) + Dual Value/Win Head (VAL_H=32/48, {52,42,34,27,20,13})
//   - Frozen 2-Bucket 5-Fam OLS Carrier (f0_lo[12] + f0_hi[12], emp=14..42)
//   - Every 2D WMMA weight matrix is 8-byte aligned in LDS for single `ds_read_b64` loads!
//   - `pw2_w` is stored in `[C, PW_H]` row-major order (exact dim=0 per-output-row FP16 scales, 0 transpose!).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "model_spec_v19.hpp"
#include "model_spec_v25.hpp"
#include "swar_feats_v25.hpp"

namespace othello_v9 {

static constexpr uint32_t MAGIC_AOI64_V28C = 0x4338324Fu; // "O28C" (C=48, PW=96, 1-ph, VAL_H=32)
static constexpr uint32_t MAGIC_AOI64_V28A = 0x4138324Fu; // "O28A" (C=48, PW=64, 2-ph, VAL_H=48)
static constexpr uint16_t VER_AOI64_V28    = 28;

static constexpr int v28_align8(int x)  { return ((x + 7) / 8) * 8; }
static constexpr int v28_align16(int x) { return ((x + 15) / 16) * 16; }

#pragma pack(push, 1)
struct Aoi64V28Header {
    uint32_t magic;       // MAGIC_AOI64_V28C or MAGIC_AOI64_V28A
    uint16_t version;     // 28
    uint16_t c_dim;       // 48
    uint16_t pw_h;        // 96 (O28C) or 64 (O28A)
    uint16_t n_ticks;     // 4
    uint16_t n_pat_ph;    // 1 (O28C) or 2 (O28A)
    uint16_t val_h;       // 32 (O28C) or 48 (O28A)
    uint16_t pol_h;       // 32
    uint16_t reserved0;   // 0
    uint32_t total_bytes; // Exact 16B-aligned file/LDS size <= 65,331 B
    uint32_t n_scales;    // Total FP16 scales
    uint32_t off_scales;  // 64
    uint32_t off_weights; // 16B-aligned start of int8 weights
    uint8_t  pad[28];     // Pad header to exact 64 bytes
};
#pragma pack(pop)
static_assert(sizeof(Aoi64V28Header) == 64, "Aoi64V28Header must be 64 bytes");

inline float v28_fp16_to_f32_host(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline uint16_t v28_f32_to_fp16_host(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t res = mant >> shift;
        if ((mant & ((1u << shift) - 1u)) > half_bit ||
            ((mant & ((1u << shift) - 1u)) == half_bit && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t res = (mant + 0x0FFFu + ((mant >> 13) & 1u)) >> 13;
    if (res & 0x400u) { res = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | res);
}

template <int PW_H_T, int N_PAT_PH_T, int VAL_H_T>
struct Aoi64V28Layout {
    static constexpr int C         = 48;
    static constexpr int CK        = 3;  // 48 / 16
    static constexpr int PW_H      = PW_H_T;
    static constexpr int PW_TILES  = PW_H / 16;
    static constexpr int N_TICKS   = 4;
    static constexpr int N_PAT_PH  = N_PAT_PH_T;
    static constexpr int POL_H     = 32;
    static constexpr int VAL_H     = VAL_H_T;
    static constexpr int N_PB      = 6;
    static constexpr int PAT_FAMS  = 5;
    static constexpr int ORBITS    = 10;
    static constexpr int G_CTX     = 6;
    static constexpr int SE_R      = 4;
    static constexpr int N_SE      = 2;
    static constexpr int SE_IN     = C + 8;       // 56
    static constexpr int VAL_IN    = 3 * C + 33;  // 177
    static constexpr int F0_DIM    = 12;
    static constexpr int C_IN      = 16;

    static constexpr uint32_t MAGIC =
        (PW_H == 96 && N_PAT_PH == 1 && VAL_H == 32) ? MAGIC_AOI64_V28C : MAGIC_AOI64_V28A;

    // ------------------------------------------------------------------------
    // Per-Output-Row / Per-(Phase,Family) FP16 Scale Indices (exact 1:1 with q8_per_row_ste_soft)
    // ------------------------------------------------------------------------
    static constexpr int SC_PAT_C24     = 0;                                // N_PAT_PH
    static constexpr int SC_PAT_EDGE    = SC_PAT_C24     + N_PAT_PH;        // N_PAT_PH
    static constexpr int SC_PAT_ROW2    = SC_PAT_EDGE    + N_PAT_PH;        // N_PAT_PH
    static constexpr int SC_PAT_D8      = SC_PAT_ROW2    + N_PAT_PH;        // N_PAT_PH
    static constexpr int SC_PAT_D7      = SC_PAT_D8      + N_PAT_PH;        // N_PAT_PH

    static constexpr int SC_STEM_W      = SC_PAT_D7      + N_PAT_PH;        // C (48)
    static constexpr int SC_STEM_PAT_G  = SC_STEM_W      + C;               // 1
    static constexpr int SC_STEM_POS_B  = SC_STEM_PAT_G  + 1;               // ORBITS (10)
    static constexpr int SC_STEM_PH_W   = SC_STEM_POS_B  + ORBITS;          // 2
    static constexpr int SC_STEM_Q_G    = SC_STEM_PH_W   + 2;               // 2
    static constexpr int SC_GLOB_W      = SC_STEM_Q_G    + 2;               // G_CTX (6)

    static constexpr int SC_TICK_RMS_G  = SC_GLOB_W      + G_CTX;           // N_TICKS (4)
    static constexpr int SC_TICK_G      = SC_TICK_RMS_G  + N_TICKS;         // N_TICKS (4)
    static constexpr int SC_TICK_B      = SC_TICK_G      + N_TICKS;         // N_TICKS (4)
    static constexpr int SC_MID_POS_B   = SC_TICK_B      + N_TICKS;         // 2 * ORBITS (20)

    // Per-block scale offsets (relative to blk_sc_base(b)):
    static constexpr int BSC_DW_W       = 0;                                // C (48)
    static constexpr int BSC_AX_W       = BSC_DW_W       + C;               // 3
    static constexpr int BSC_DW_B       = BSC_AX_W       + 3;               // 1
    static constexpr int BSC_PH_W       = BSC_DW_B       + 1;               // 2
    static constexpr int BSC_FILM_G     = BSC_PH_W       + 2;               // 2
    static constexpr int BSC_PW1_W      = BSC_FILM_G     + 2;               // PW_H
    static constexpr int BSC_PW1_B      = BSC_PW1_W      + PW_H;            // 1
    static constexpr int BSC_PW2_W      = BSC_PW1_B      + 1;               // C (48)
    static constexpr int BSC_PW2_B      = BSC_PW2_W      + C;               // 1
    static constexpr int BLK_N_SC       = BSC_PW2_B      + 1;               // 106 + PW_H

    static constexpr int SC_BLK_BASE    = SC_MID_POS_B   + 2 * ORBITS;
    static constexpr int blk_sc_base(int b) { return SC_BLK_BASE + b * BLK_N_SC; }

    static constexpr int SE_ONE_N_SC    = SE_R + C;                         // 4 + 48 = 52
    static constexpr int SC_SE_BASE     = SC_BLK_BASE    + N_TICKS * BLK_N_SC;
    static constexpr int se_sc_w1(int s) { return SC_SE_BASE + s * SE_ONE_N_SC; }
    static constexpr int se_sc_w2(int s) { return SC_SE_BASE + s * SE_ONE_N_SC + SE_R; }

    static constexpr int SC_FINAL_RMS   = SC_SE_BASE     + N_SE * SE_ONE_N_SC; // 1
    static constexpr int SC_POL_W1      = SC_FINAL_RMS   + 1;                  // POL_H (32)
    static constexpr int SC_POL_POS_B1  = SC_POL_W1      + POL_H;              // 2 * ORBITS (20)
    static constexpr int SC_POL_PH_W1   = SC_POL_POS_B1  + 2 * ORBITS;         // 2
    static constexpr int SC_POL_FILM_G1 = SC_POL_PH_W1   + 2;                  // 2
    static constexpr int SC_POL_XM_W1   = SC_POL_FILM_G1 + 2;                  // 2
    static constexpr int SC_POL_CTX_W2  = SC_POL_XM_W1   + 2;                  // POL_H (32)
    static constexpr int SC_POL_W2      = SC_POL_CTX_W2  + POL_H;              // 4
    static constexpr int SC_POL_B2      = SC_POL_W2      + 4;                  // 1

    static constexpr int SC_VAL_SKIP    = SC_POL_B2      + 1;                  // N_PB (6)
    static constexpr int SC_VAL_W1      = SC_VAL_SKIP    + N_PB;               // VAL_H
    static constexpr int SC_VAL_B1      = SC_VAL_W1      + VAL_H;              // 1
    static constexpr int SC_VAL_W2      = SC_VAL_B1      + 1;                  // N_PB (6)
    static constexpr int SC_VAL_B2      = SC_VAL_W2      + N_PB;               // 1
    static constexpr int SC_WIN_W2      = SC_VAL_B2      + 1;                  // N_PB (6)
    static constexpr int SC_WIN_B2      = SC_WIN_W2      + N_PB;               // 1

    static constexpr int SC_F0_LO       = SC_WIN_B2      + 1;                  // 1
    static constexpr int SC_F0_HI       = SC_F0_LO       + 1;                  // 1
    static constexpr int N_SCALES       = SC_F0_HI       + 1;

    // ------------------------------------------------------------------------
    // Exact Byte Offsets inside Packed File / LDS Blob (all WMMA matrices 8B-aligned!)
    // ------------------------------------------------------------------------
    static constexpr int OFF_SCALES     = 64;
    static constexpr int OFF_WEIGHTS    = v28_align16(OFF_SCALES + N_SCALES * 2);

    static constexpr int OFF_PAT_C24    = OFF_WEIGHTS;                                    // N_PAT_PH * 3280
    static constexpr int OFF_PAT_EDGE   = OFF_PAT_C24    + N_PAT_PH * 3280;               // N_PAT_PH * 1640
    static constexpr int OFF_PAT_ROW2   = OFF_PAT_EDGE   + N_PAT_PH * 1640;               // N_PAT_PH * 1640
    static constexpr int OFF_PAT_D8     = OFF_PAT_ROW2   + N_PAT_PH * 1640;               // N_PAT_PH * 1640
    static constexpr int OFF_PAT_D7     = OFF_PAT_D8     + N_PAT_PH * 1640;               // N_PAT_PH * 560

    static constexpr int OFF_STEM_W     = v28_align8(OFF_PAT_D7 + N_PAT_PH * 560);        // C * 16 (8B-aligned!)
    static constexpr int OFF_STEM_PAT_G = OFF_STEM_W     + C * C_IN;                      // C
    static constexpr int OFF_STEM_POS_B = OFF_STEM_PAT_G + C;                             // ORBITS * C
    static constexpr int OFF_STEM_PH_W  = OFF_STEM_POS_B + ORBITS * C;                    // 2 * C
    static constexpr int OFF_STEM_Q_G   = OFF_STEM_PH_W  + 2 * C;                         // 2 * C
    static constexpr int OFF_GLOB_W     = v28_align8(OFF_STEM_Q_G + 2 * C);               // G_CTX * 32 (8B-aligned!)

    static constexpr int OFF_TICK_RMS_G = OFF_GLOB_W     + G_CTX * 32;                    // N_TICKS * C
    static constexpr int OFF_TICK_G     = OFF_TICK_RMS_G + N_TICKS * C;                   // N_TICKS * C
    static constexpr int OFF_TICK_B     = OFF_TICK_G     + N_TICKS * C;                   // N_TICKS * C
    static constexpr int OFF_MID_POS_B  = OFF_TICK_B     + N_TICKS * C;                   // 2 * ORBITS * C

    // Block internal byte offsets (each block starts 8B-aligned; PW1_W & PW2_W are 8B-aligned!):
    static constexpr int BO_DW_W        = 0;                                              // C * 3 (144)
    static constexpr int BO_AX_W        = BO_DW_W        + C * 3;                         // 3 * C (144)
    static constexpr int BO_DW_B        = BO_AX_W        + 3 * C;                         // C (48)
    static constexpr int BO_PH_W        = BO_DW_B        + C;                             // 2 * C (96)
    static constexpr int BO_FILM_G      = BO_PH_W        + 2 * C;                         // 2 * C (96)
    static constexpr int BO_PW1_W       = v28_align8(BO_FILM_G + 2 * C);                  // PW_H * C (8B-aligned!)
    static constexpr int BO_PW1_B       = BO_PW1_W       + PW_H * C;                      // PW_H
    static constexpr int BO_PW2_W       = v28_align8(BO_PW1_B + PW_H);                    // C * PW_H (row-major [C, PW_H], 8B-aligned!)
    static constexpr int BO_PW2_B       = BO_PW2_W       + C * PW_H;                      // C
    static constexpr int BLK_BYTES      = v28_align8(BO_PW2_B + C);

    static constexpr int OFF_BLK_BASE   = v28_align8(OFF_MID_POS_B + 2 * ORBITS * C);
    static constexpr int blk_off(int b) { return OFF_BLK_BASE + b * BLK_BYTES; }

    static constexpr int SE_ONE_BYTES   = SE_R * SE_IN + C * SE_R;                        // 224 + 192 = 416 (div by 8)
    static constexpr int OFF_SE_BASE    = OFF_BLK_BASE   + N_TICKS * BLK_BYTES;
    static constexpr int se_w1_off(int s) { return OFF_SE_BASE + s * SE_ONE_BYTES; }
    static constexpr int se_w2_off(int s) { return OFF_SE_BASE + s * SE_ONE_BYTES + SE_R * SE_IN; }

    static constexpr int OFF_FINAL_RMS  = OFF_SE_BASE    + N_SE * SE_ONE_BYTES;           // C (48)
    static constexpr int OFF_POL_W1     = v28_align8(OFF_FINAL_RMS + C);                  // POL_H * C (8B-aligned!)
    static constexpr int OFF_POL_POS_B1 = OFF_POL_W1     + POL_H * C;                     // 2 * ORBITS * POL_H
    static constexpr int OFF_POL_PH_W1  = OFF_POL_POS_B1 + 2 * ORBITS * POL_H;            // 2 * POL_H
    static constexpr int OFF_POL_FILM_G1= OFF_POL_PH_W1  + 2 * POL_H;                     // 2 * POL_H
    static constexpr int OFF_POL_XM_W1  = OFF_POL_FILM_G1+ 2 * POL_H;                     // 2 * C
    static constexpr int OFF_POL_CTX_W2 = v28_align8(OFF_POL_XM_W1 + 2 * C);              // POL_H * 8 (8B-aligned!)
    static constexpr int OFF_POL_W2     = OFF_POL_CTX_W2 + POL_H * 8;                     // 4 * POL_H
    static constexpr int OFF_POL_B2     = OFF_POL_W2     + 4 * POL_H;                     // 4

    static constexpr int OFF_VAL_SKIP   = OFF_POL_B2     + 4;                             // N_PB * 5 (30)
    static constexpr int OFF_VAL_W1     = OFF_VAL_SKIP   + N_PB * PAT_FAMS;               // VAL_H * VAL_IN
    static constexpr int OFF_VAL_B1     = OFF_VAL_W1     + VAL_H * VAL_IN;                // VAL_H
    static constexpr int OFF_VAL_W2     = OFF_VAL_B1     + VAL_H;                         // N_PB * VAL_H
    static constexpr int OFF_VAL_B2     = OFF_VAL_W2     + N_PB * VAL_H;                  // N_PB
    static constexpr int OFF_WIN_W2     = OFF_VAL_B2     + N_PB;                          // N_PB * VAL_H
    static constexpr int OFF_WIN_B2     = OFF_WIN_W2     + N_PB * VAL_H;                  // N_PB

    static constexpr int OFF_F0_LO      = OFF_WIN_B2     + N_PB;                          // 12
    static constexpr int OFF_F0_HI      = OFF_F0_LO      + F0_DIM;                        // 12
    static constexpr int RAW_BYTES      = OFF_F0_HI      + F0_DIM;
    static constexpr int TOTAL_BYTES    = v28_align16(RAW_BYTES);

    static_assert(TOTAL_BYTES <= 65331, "OX28 blob must fit <= 65,331 B (63.800 KiB)!");
    static_assert((TOTAL_BYTES % 16) == 0, "OX28 blob must be 16-byte aligned!");
    static_assert((OFF_STEM_W % 8) == 0 && (OFF_GLOB_W % 8) == 0 && (OFF_BLK_BASE % 8) == 0, "Align8 check");
    static_assert((BO_PW1_W % 8) == 0 && (BO_PW2_W % 8) == 0 && (BLK_BYTES % 8) == 0, "Block align8 check");
    static_assert((OFF_POL_W1 % 8) == 0 && (OFF_POL_CTX_W2 % 8) == 0, "Pol align8 check");
};

using Aoi64V28CLayout = Aoi64V28Layout<96, 1, 32>; // 63,760 B (62.266 KiB)
using Aoi64V28ALayout = Aoi64V28Layout<64, 2, 48>; // 62,928 B (61.453 KiB)

// Exact byte-size checks matching Python layout verification
static_assert(Aoi64V28CLayout::TOTAL_BYTES == 63760, "O28C exact size mismatch");
static_assert(Aoi64V28ALayout::TOTAL_BYTES == 62928, "O28A exact size mismatch");

// ============================================================================
// Host Validation Helper
// ============================================================================
template <int PW_H, int N_PAT_PH, int VAL_H>
inline bool validate_v28_blob(const uint8_t* bytes, size_t nbytes) {
    using L = Aoi64V28Layout<PW_H, N_PAT_PH, VAL_H>;
    if (!bytes || nbytes < (size_t)L::TOTAL_BYTES) return false;
    Aoi64V28Header hdr;
    std::memcpy(&hdr, bytes, sizeof(hdr));
    return hdr.magic == L::MAGIC && hdr.version == VER_AOI64_V28 &&
           hdr.c_dim == L::C && hdr.pw_h == L::PW_H && hdr.n_ticks == L::N_TICKS &&
           hdr.n_pat_ph == L::N_PAT_PH && hdr.val_h == L::VAL_H && hdr.pol_h == L::POL_H &&
           hdr.total_bytes == (uint32_t)L::TOTAL_BYTES &&
           hdr.n_scales == (uint32_t)L::N_SCALES &&
           hdr.off_scales == (uint32_t)L::OFF_SCALES &&
           hdr.off_weights == (uint32_t)L::OFF_WEIGHTS;
}

// ============================================================================
// Exact CPU Reference Evaluator (Bit-Exact with Aoi64V28Int8Double qat=True!)
// ============================================================================
template <int PW_H, int N_PAT_PH, int VAL_H>
inline void cpu_eval_dual_v28(
    const uint8_t* blob,
    uint64_t P,
    uint64_t O,
    float& out_val_disc,
    float& out_win_logit,
    float* out_pol
) {
    using L = Aoi64V28Layout<PW_H, N_PAT_PH, VAL_H>;
    constexpr int C = L::C;
    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(blob + L::OFF_SCALES);
    const int8_t*   wb     = reinterpret_cast<const int8_t*>(blob);
    auto sc = [&](int idx) -> float { return v28_fp16_to_f32_host(sc_u16[idx]); };
    auto hswish = [](float z) -> float {
        float t = std::max(0.0f, std::min(6.0f, z + 3.0f));
        return z * t * (1.0f / 6.0f);
    };

    uint64_t empty    = ~(P | O);
    uint64_t legal_p  = swar_v25_detail::legal_moves(P, O);
    uint64_t legal_o  = swar_v25_detail::legal_moves(O, P);
    uint64_t front_p  = othello_v4::frontier_discs(P, empty);
    uint64_t front_o  = othello_v4::frontier_discs(O, empty);
    uint64_t stable_p = othello_v4::edge_stable_discs(P);
    uint64_t stable_o = othello_v4::edge_stable_discs(O);
    int empties = 64 - swar_v25_detail::popcnt64(P | O);
    float phase = (float)empties * (1.0f / 60.0f);
    float phase2 = phase * phase;

    // 1. Multi-phase 5-Family 22-instance Pattern Eval
    float pw_ph[N_PAT_PH];
    if constexpr (N_PAT_PH == 1) {
        pw_ph[0] = 1.0f;
    } else {
        float t = std::max(0.0f, std::min(1.0f, ((float)empties - 16.0f) * (1.0f / 28.0f)));
        pw_ph[0] = 1.0f - t;
        pw_ph[1] = t;
    }

    static constexpr int FAM_STRIDE[5] = {3280, 1640, 1640, 1640, 560};
    static constexpr int FAM_OFF[5]    = {L::OFF_PAT_C24, L::OFF_PAT_EDGE, L::OFF_PAT_ROW2, L::OFF_PAT_D8, L::OFF_PAT_D7};
    static constexpr int FAM_SC[5]     = {L::SC_PAT_C24,  L::SC_PAT_EDGE,  L::SC_PAT_ROW2,  L::SC_PAT_D8,  L::SC_PAT_D7};

    float pv22[22] = {0.0f};
    for (int inst = 0; inst < 22; ++inst) {
        int len = (inst >= 18) ? 7 : 8;
        uint32_t pk = 0u;
        for (int i = 0; i < len; ++i) {
            int sq = (int)P5_SQS[inst][i];
            uint32_t tr = ((P >> sq) & 1ULL) ? 1u : (((O >> sq) & 1ULL) ? 2u : 0u);
            pk |= (tr << (i * 2));
        }
        int fam = (inst < 8) ? 0 : ((inst < 12) ? 1 : ((inst < 16) ? 2 : ((inst < 18) ? 3 : 4)));
        CanonPat cp = (fam == 0) ? canon_nosym_swap_8_packed(pk)
                    : ((fam < 4) ? canon_pal_swap_8_packed(pk) : canon_pal_swap_7_packed(pk));
        if (cp.sign == 0) { pv22[inst] = 0.0f; continue; }
        float acc = 0.0f;
        for (int p = 0; p < N_PAT_PH; ++p) {
            float v = (float)wb[FAM_OFF[fam] + p * FAM_STRIDE[fam] + cp.idx] * sc(FAM_SC[fam] + p) * (float)cp.sign;
            acc += pw_ph[p] * v;
        }
        pv22[inst] = acc;
    }

    float q24s[4], q24m[4];
    for (int q = 0; q < 4; ++q) {
        q24s[q] = pv22[q] + pv22[4 + q];
        q24m[q] = std::max(pv22[q], pv22[4 + q]);
    }
    float ps[5] = {
        q24s[0] + q24s[1] + q24s[2] + q24s[3],
        pv22[8]  + pv22[9]  + pv22[10] + pv22[11],
        pv22[12] + pv22[13] + pv22[14] + pv22[15],
        pv22[16] + pv22[17],
        pv22[18] + pv22[19] + pv22[20] + pv22[21]
    };
    float pat_tot = ps[0] + ps[1] + ps[2] + ps[3] + ps[4];
    float c24s_max = std::max({q24s[0], q24s[1], q24s[2], q24s[3]});
    float c24s_min = std::min({q24s[0], q24s[1], q24s[2], q24s[3]});
    float c24m_max = std::max({q24m[0], q24m[1], q24m[2], q24m[3]});
    float c24m_min = std::min({q24m[0], q24m[1], q24m[2], q24m[3]});

    // Global 24 features + aux32 -> g_ctx[6]
    float gl24[24];
    compute_global_scalars_v4(P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o, gl24);
    float aux32[32];
    for (int i = 0; i < 24; ++i) aux32[i] = gl24[i];
    for (int i = 0; i < 5; ++i) aux32[24 + i] = ps[i];
    aux32[29] = c24s_max; aux32[30] = c24s_min; aux32[31] = phase2;

    float g_ctx[L::G_CTX];
    for (int g = 0; g < L::G_CTX; ++g) {
        float s = 0.0f;
        const int8_t* row = wb + L::OFF_GLOB_W + g * 32;
        for (int k = 0; k < 32; ++k) s += aux32[k] * (float)row[k];
        g_ctx[g] = std::tanh(s * sc(L::SC_GLOB_W + g));
    }

    // 2. SWAR-16 Stem -> x[64][48]
    SwarV25BoardCtx sctx = swar_v25_precompute_board(P, O);
    uint64_t odd_mask = swar_v25_detail::empty_odd_parity_mask(sctx.empty);
    float x[64][C];
    float sc_spg  = sc(L::SC_STEM_PAT_G);
    float sc_sph0 = sc(L::SC_STEM_PH_W + 0), sc_sph1 = sc(L::SC_STEM_PH_W + 1);
    float sc_sqg0 = sc(L::SC_STEM_Q_G  + 0), sc_sqg1 = sc(L::SC_STEM_Q_G  + 1);
    for (int sq = 0; sq < 64; ++sq) {
        float f16[16];
        swar_v25_square_feats(sctx, sq, f16, true, odd_mask);
        int q = ((sq >> 3) >= 4 ? 2 : 0) + ((sq & 7) >= 4 ? 1 : 0);
        int orb = sq_d4_orbit(sq);
        float sc_spb = sc(L::SC_STEM_POS_B + orb);
        for (int c = 0; c < C; ++c) {
            float s = 0.0f;
            const int8_t* sw = wb + L::OFF_STEM_W + c * 16;
            for (int k = 0; k < 16; ++k) s += f16[k] * (float)sw[k];
            float v = s * sc(L::SC_STEM_W + c)
                    + pat_tot * (float)wb[L::OFF_STEM_PAT_G + c] * sc_spg
                    + q24s[q] * (float)wb[L::OFF_STEM_Q_G + c] * sc_sqg0
                    + q24m[q] * (float)wb[L::OFF_STEM_Q_G + C + c] * sc_sqg1
                    + (float)wb[L::OFF_STEM_POS_B + orb * C + c] * sc_spb
                    + phase  * (float)wb[L::OFF_STEM_PH_W + c] * sc_sph0
                    + phase2 * (float)wb[L::OFF_STEM_PH_W + C + c] * sc_sph1;
            x[sq][c] = hswish(v);
        }
    }

    // 3. 4 Untied Axial+Diag+SE Blocks
    float xn[64][C], u[64][C], y[64][C];
    for (int tick = 0; tick < L::N_TICKS; ++tick) {
        int boff  = L::blk_off(tick);
        int bsc   = L::blk_sc_base(tick);
        float sc_trg = sc(L::SC_TICK_RMS_G + tick);
        float sc_tg  = sc(L::SC_TICK_G + tick);
        float sc_tb  = sc(L::SC_TICK_B + tick);
        for (int sq = 0; sq < 64; ++sq) {
            float ss = 0.0f;
            for (int c = 0; c < C; ++c) ss += x[sq][c] * x[sq][c];
            float inv = 1.0f / std::sqrt(ss * (1.0f / (float)C) + 1e-5f);
            for (int c = 0; c < C; ++c) {
                xn[sq][c] = x[sq][c] * inv * ((float)wb[L::OFF_TICK_RMS_G + tick * C + c] * sc_trg);
            }
        }

        // Row, col, global, and main/anti diagonal sums
        float rsum[8][C] = {{0}}, csum[8][C] = {{0}}, gsum[C] = {0};
        float d1sum[15][C] = {{0}}, d2sum[15][C] = {{0}};
        for (int r = 0; r < 8; ++r) {
            for (int col = 0; col < 8; ++col) {
                int sq = r * 8 + col;
                int d1 = r - col + 7;
                int d2 = r + col;
                for (int c = 0; c < C; ++c) {
                    float v = xn[sq][c];
                    rsum[r][c]    += v;
                    csum[col][c]  += v;
                    gsum[c]       += v;
                    d1sum[d1][c]  += v;
                    d2sum[d2][c]  += v;
                }
            }
        }

        float sc_ax0 = sc(bsc + L::BSC_AX_W + 0) * 0.125f;
        float sc_ax1 = sc(bsc + L::BSC_AX_W + 1) * (1.0f / 64.0f);
        float sc_ax2 = sc(bsc + L::BSC_AX_W + 2) * 0.125f;
        float sc_db  = sc(bsc + L::BSC_DW_B);
        float sc_ph0 = sc(bsc + L::BSC_PH_W + 0), sc_ph1 = sc(bsc + L::BSC_PH_W + 1);
        float sc_fg0 = sc(bsc + L::BSC_FILM_G + 0), sc_fg1 = sc(bsc + L::BSC_FILM_G + 1);

        const int8_t* dw_w  = wb + boff + L::BO_DW_W;
        const int8_t* ax_w  = wb + boff + L::BO_AX_W;
        const int8_t* dw_b  = wb + boff + L::BO_DW_B;
        const int8_t* ph_w  = wb + boff + L::BO_PH_W;
        const int8_t* fg_w  = wb + boff + L::BO_FILM_G;

        for (int c = 0; c < C; ++c) {
            float sc_dw = sc(bsc + L::BSC_DW_W + c);
            float kc = (float)dw_w[c * 3 + 0] * sc_dw;
            float ko = (float)dw_w[c * 3 + 1] * sc_dw;
            float kd = (float)dw_w[c * 3 + 2] * sc_dw;
            float a_rc = (float)ax_w[0 * C + c] * sc_ax0;
            float a_g  = (float)ax_w[1 * C + c] * sc_ax1;
            float a_dg = (float)ax_w[2 * C + c] * sc_ax2;
            float dbv  = (float)dw_b[c] * sc_db;
            float gam  = 1.0f + phase * ((float)fg_w[c] * sc_fg0) + phase2 * ((float)fg_w[C + c] * sc_fg1)
                       + (float)wb[L::OFF_TICK_G + tick * C + c] * sc_tg;
            float bet  = phase * ((float)ph_w[c] * sc_ph0) + phase2 * ((float)ph_w[C + c] * sc_ph1)
                       + (float)wb[L::OFF_TICK_B + tick * C + c] * sc_tb;

            for (int r = 0; r < 8; ++r) {
                for (int col = 0; col < 8; ++col) {
                    int sq = r * 8 + col;
                    float ctr = xn[sq][c];
                    float ortho = 0.0f, diag = 0.0f;
                    if (r > 0) ortho += xn[sq - 8][c];
                    if (r < 7) ortho += xn[sq + 8][c];
                    if (col > 0) ortho += xn[sq - 1][c];
                    if (col < 7) ortho += xn[sq + 1][c];
                    if (r > 0 && col > 0) diag += xn[sq - 9][c];
                    if (r > 0 && col < 7) diag += xn[sq - 7][c];
                    if (r < 7 && col > 0) diag += xn[sq + 7][c];
                    if (r < 7 && col < 7) diag += xn[sq + 9][c];
                    float d_ax = (d1sum[r - col + 7][c] + d2sum[r + col][c]) * a_dg;
                    float pre = ctr * kc + ortho * ko + diag * kd + d_ax
                              + (rsum[r][c] + csum[col][c]) * a_rc + gsum[c] * a_g + dbv;
                    u[sq][c] = hswish(pre * gam + bet);
                }
            }
        }

        // PW1 + HardSwish + PW2
        float sc_b1 = sc(bsc + L::BSC_PW1_B);
        float sc_b2 = sc(bsc + L::BSC_PW2_B);
        const int8_t* pw1_w = wb + boff + L::BO_PW1_W;
        const int8_t* pw1_b = wb + boff + L::BO_PW1_B;
        const int8_t* pw2_w = wb + boff + L::BO_PW2_W;
        const int8_t* pw2_b = wb + boff + L::BO_PW2_B;
        float h_buf[PW_H];
        for (int sq = 0; sq < 64; ++sq) {
            for (int m = 0; m < PW_H; ++m) {
                float s = 0.0f;
                const int8_t* row = pw1_w + m * C;
                for (int c = 0; c < C; ++c) s += u[sq][c] * (float)row[c];
                h_buf[m] = hswish(s * sc(bsc + L::BSC_PW1_W + m) + (float)pw1_b[m] * sc_b1);
            }
            for (int c = 0; c < C; ++c) {
                float s = 0.0f;
                const int8_t* row = pw2_w + c * PW_H;
                for (int m = 0; m < PW_H; ++m) s += h_buf[m] * (float)row[m];
                y[sq][c] = s * sc(bsc + L::BSC_PW2_W + c) + (float)pw2_b[c] * sc_b2;
            }
        }

        // Post-PW2 SE on ticks 2 & 3 (exact V28AxialDiagBlockQ8 order: [ym, ph, ph2, g_ctx])
        if (tick >= 2) {
            int s_idx = tick - 2;
            float se_in[L::SE_IN];
            for (int c = 0; c < C; ++c) {
                float sm = 0.0f;
                for (int sq = 0; sq < 64; ++sq) sm += y[sq][c];
                se_in[c] = sm * (1.0f / 64.0f);
            }
            se_in[C + 0] = phase;
            se_in[C + 1] = phase2;
            for (int g = 0; g < L::G_CTX; ++g) se_in[C + 2 + g] = g_ctx[g];

            const int8_t* sw1 = wb + L::se_w1_off(s_idx);
            const int8_t* sw2 = wb + L::se_w2_off(s_idx);
            float sh[L::SE_R];
            for (int r = 0; r < L::SE_R; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < L::SE_IN; ++k) acc += se_in[k] * (float)sw1[r * L::SE_IN + k];
                sh[r] = hswish(acc * sc(L::se_sc_w1(s_idx) + r));
            }
            for (int c = 0; c < C; ++c) {
                float acc = 0.0f;
                for (int r = 0; r < L::SE_R; ++r) acc += sh[r] * (float)sw2[c * L::SE_R + r];
                float z = acc * sc(L::se_sc_w2(s_idx) + c);
                float gate = 2.0f / (1.0f + std::exp(-z));
                for (int sq = 0; sq < 64; ++sq) y[sq][c] *= gate;
            }
        }

        // Residual + Mid-Trunk PE after tick 1
        for (int sq = 0; sq < 64; ++sq) {
            for (int c = 0; c < C; ++c) x[sq][c] += y[sq][c];
        }
        if (tick == 1) {
            for (int sq = 0; sq < 64; ++sq) {
                int orb = sq_d4_orbit(sq);
                float sc_m0 = sc(L::SC_MID_POS_B + orb);
                float sc_m1 = sc(L::SC_MID_POS_B + L::ORBITS + orb);
                const int8_t* mp0 = wb + L::OFF_MID_POS_B + orb * C;
                const int8_t* mp1 = wb + L::OFF_MID_POS_B + (L::ORBITS + orb) * C;
                for (int c = 0; c < C; ++c) {
                    x[sq][c] += (float)mp0[c] * sc_m0 + phase * (float)mp1[c] * sc_m1;
                }
            }
        }
    }

    // 4. Final RMSNorm -> xf
    float sc_frg = sc(L::SC_FINAL_RMS);
    const int8_t* frg = wb + L::OFF_FINAL_RMS;
    float xm[C] = {0}, xem[C] = {0}, xmx[C];
    for (int c = 0; c < C; ++c) xmx[c] = -1e30f;
    for (int sq = 0; sq < 64; ++sq) {
        float ss = 0.0f;
        for (int c = 0; c < C; ++c) ss += x[sq][c] * x[sq][c];
        float inv = 1.0f / std::sqrt(ss * (1.0f / (float)C) + 1e-5f);
        int r = sq >> 3, col = sq & 7;
        bool is_edge = (r == 0 || r == 7 || col == 0 || col == 7);
        for (int c = 0; c < C; ++c) {
            float v = x[sq][c] * inv * ((float)frg[c] * sc_frg);
            x[sq][c] = v;
            xm[c] += v;
            if (is_edge) xem[c] += v;
            if (v > xmx[c]) xmx[c] = v;
        }
    }
    for (int c = 0; c < C; ++c) { xm[c] *= (1.0f / 64.0f); xem[c] *= (1.0f / 28.0f); }

    // 5. Policy Head (POL_H = 32)
    if (out_pol != nullptr) {
        float pb4[4];
        phase_buckets_4_v25((float)empties, pb4);
        float w_early = pb4[0] + pb4[1], w_late = pb4[2] + pb4[3];

        float sp[2];
        for (int k = 0; k < 2; ++k) {
            float s = 0.0f;
            const int8_t* row = wb + L::OFF_POL_XM_W1 + k * C;
            for (int c = 0; c < C; ++c) s += xm[c] * (float)row[c];
            sp[k] = std::tanh(s * sc(L::SC_POL_XM_W1 + k));
        }
        float pctx_in[8] = {sp[0], sp[1], g_ctx[0], g_ctx[1], g_ctx[2], g_ctx[3], g_ctx[4], g_ctx[5]};

        float pw2_eff[L::POL_H];
        for (int m = 0; m < L::POL_H; ++m) {
            float bw = 0.0f;
            for (int b = 0; b < 4; ++b) bw += pb4[b] * (float)wb[L::OFF_POL_W2 + b * L::POL_H + m] * sc(L::SC_POL_W2 + b);
            float dc = 0.0f;
            const int8_t* wc = wb + L::OFF_POL_CTX_W2 + m * 8;
            for (int k = 0; k < 8; ++k) dc += pctx_in[k] * (float)wc[k];
            pw2_eff[m] = bw + dc * sc(L::SC_POL_CTX_W2 + m);
        }
        float sc_pb2 = sc(L::SC_POL_B2);
        float pb2_eff = 0.0f;
        for (int b = 0; b < 4; ++b) pb2_eff += pb4[b] * (float)wb[L::OFF_POL_B2 + b] * sc_pb2;

        float sc_pfg0 = sc(L::SC_POL_FILM_G1 + 0), sc_pfg1 = sc(L::SC_POL_FILM_G1 + 1);
        float sc_pph0 = sc(L::SC_POL_PH_W1   + 0), sc_pph1 = sc(L::SC_POL_PH_W1   + 1);
        for (int sq = 0; sq < 64; ++sq) {
            int orb = sq_d4_orbit(sq);
            float sc_pe = sc(L::SC_POL_POS_B1 + orb);
            float sc_pl = sc(L::SC_POL_POS_B1 + L::ORBITS + orb);
            const int8_t* ppb_e = wb + L::OFF_POL_POS_B1 + orb * L::POL_H;
            const int8_t* ppb_l = wb + L::OFF_POL_POS_B1 + (L::ORBITS + orb) * L::POL_H;
            float lg = pb2_eff;
            for (int m = 0; m < L::POL_H; ++m) {
                float s = 0.0f;
                const int8_t* pw1 = wb + L::OFF_POL_W1 + m * C;
                for (int c = 0; c < C; ++c) s += x[sq][c] * (float)pw1[c];
                float g0 = 1.0f + phase * ((float)wb[L::OFF_POL_FILM_G1 + m] * sc_pfg0)
                                + phase2 * ((float)wb[L::OFF_POL_FILM_G1 + L::POL_H + m] * sc_pfg1);
                float b0 = phase * ((float)wb[L::OFF_POL_PH_W1 + m] * sc_pph0)
                         + phase2 * ((float)wb[L::OFF_POL_PH_W1 + L::POL_H + m] * sc_pph1)
                         + w_early * ((float)ppb_e[m] * sc_pe) + w_late * ((float)ppb_l[m] * sc_pl);
                float phid = hswish((s * sc(L::SC_POL_W1 + m)) * g0 + b0);
                lg += phid * pw2_eff[m];
            }
            out_pol[sq] = lg;
        }
    }

    // 6. Value + Win Head + Frozen 2-Bucket OLS5 Carrier
    float vin[L::VAL_IN];
    for (int c = 0; c < C; ++c) { vin[c] = xm[c]; vin[C + c] = xem[c]; vin[2 * C + c] = xmx[c]; }
    for (int k = 0; k < 24; ++k) vin[3 * C + k] = gl24[k];
    for (int k = 0; k < 5; ++k)  vin[3 * C + 24 + k] = ps[k];
    vin[3 * C + 29] = c24s_max; vin[3 * C + 30] = c24s_min;
    vin[3 * C + 31] = c24m_max; vin[3 * C + 32] = c24m_min;

    float vh[VAL_H];
    float sc_vb1 = sc(L::SC_VAL_B1);
    for (int k = 0; k < VAL_H; ++k) {
        float s = 0.0f;
        const int8_t* row = wb + L::OFF_VAL_W1 + k * L::VAL_IN;
        for (int j = 0; j < L::VAL_IN; ++j) s += vin[j] * (float)row[j];
        vh[k] = hswish(s * sc(L::SC_VAL_W1 + k) + (float)wb[L::OFF_VAL_B1 + k] * sc_vb1);
    }

    float pb6[L::N_PB];
    phase_buckets_6_v25((float)empties, pb6);
    float sc_vb2 = sc(L::SC_VAL_B2), sc_wb2 = sc(L::SC_WIN_B2);
    float vv_delta = 0.0f, ww = 0.0f;
    for (int b = 0; b < L::N_PB; ++b) {
        float dv = 0.0f, dw = 0.0f, sk = 0.0f;
        const int8_t* vw2 = wb + L::OFF_VAL_W2 + b * VAL_H;
        const int8_t* ww2 = wb + L::OFF_WIN_W2 + b * VAL_H;
        const int8_t* vsk = wb + L::OFF_VAL_SKIP + b * 5;
        for (int k = 0; k < VAL_H; ++k) { dv += vh[k] * (float)vw2[k]; dw += vh[k] * (float)ww2[k]; }
        for (int f = 0; f < 5; ++f) sk += ps[f] * (float)vsk[f];
        vv_delta += pb6[b] * (dv * sc(L::SC_VAL_W2 + b) + (float)wb[L::OFF_VAL_B2 + b] * sc_vb2 + sk * sc(L::SC_VAL_SKIP + b));
        ww       += pb6[b] * (dw * sc(L::SC_WIN_W2 + b) + (float)wb[L::OFF_WIN_B2 + b] * sc_wb2);
    }

    constexpr uint64_t CORNER_MASK = 0x8100000000000081ULL;
    float eg12[12] = {
        ps[0], ps[1], ps[2], ps[3], ps[4],
        (float)(swar_v25_detail::popcnt64(P) - swar_v25_detail::popcnt64(O)),
        (float)(swar_v25_detail::popcnt64(legal_p) - swar_v25_detail::popcnt64(legal_o)),
        (float)(swar_v25_detail::popcnt64(stable_p) - swar_v25_detail::popcnt64(stable_o)),
        (float)(swar_v25_detail::popcnt64(front_p) - swar_v25_detail::popcnt64(front_o)),
        (float)(swar_v25_detail::popcnt64(P & CORNER_MASK) - swar_v25_detail::popcnt64(O & CORNER_MASK)),
        (empties & 1) ? 1.0f : -1.0f,
        1.0f
    };
    float t_f0 = std::max(0.0f, std::min(1.0f, ((float)empties - 14.0f) * (1.0f / 28.0f)));
    float sc_lo = sc(L::SC_F0_LO) * (1.0f - t_f0);
    float sc_hi = sc(L::SC_F0_HI) * t_f0;
    float f0 = 0.0f;
    for (int k = 0; k < 12; ++k) {
        f0 += eg12[k] * ((float)wb[L::OFF_F0_LO + k] * sc_lo + (float)wb[L::OFF_F0_HI + k] * sc_hi);
    }
    out_val_disc  = 64.0f * std::tanh(f0 * (1.0f / 64.0f) + vv_delta);
    out_win_logit = ww;
}

} // namespace othello_v9
