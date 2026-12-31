#pragma once
// ============================================================================
// Aoi-64 V29 ("O29B": O29b-6B-SE6-Q4) — Mixed-Precision LSQ-INT4 PW1/PW2 +
// Per-Row FP16-Scaled INT8 CU-LDS Model Specification (59,280 B <= 65,331 B!)
//
// Exact 1:1 match with `src/v9/screen_v29_int4.py` / `train_v29_int4_export.py`:
//   - C=48 (CK=3 -> 239..244 VGPRs, 0 spills/scratch on RDNA4 gfx1201!)
//   - PW_H=96, N_TICKS=6 untied D4-3 DW3x3+DiagAxial blocks, N_SE=6 (SE on ALL 6 ticks!)
//   - Mid-Trunk D4-Orbit PE after tick == 2 (N_TICKS/2 - 1)
//   - PW1/PW2 quantized to Per-Row Symmetric LSQ-INT4 ([-7..+7]), packed in
//     de-interleaved offset-8 4-byte chunks (byte[k] = (w[k]+8) | ((w[k+4]+8)<<4))
//     for single 4B `ds_load_b32` + branchless 11-insn FP16 magic-bias unpack!
//   - 1-phase 5-Family 22-instance D4-canonical Pattern LUTs (INT8, Pair16 113.7 KB L2 CPU!)
//   - 6-Phase Deep-PV Policy Head (POL_H=32, POL_PB=6) + Val-Head Phase FiLM (VAL_H=32, N_VP=1)
//   - Frozen 2-Bucket 5-Fam OLS Carrier (f0_lo[12] + f0_hi[12], emp=14..42)
//   - Total size: 59,280 B = 57.891 KiB (6,051 B under 63.800 KiB CU-LDS cap!)
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "model_spec_v28.hpp"

namespace othello_v9 {

static constexpr uint32_t MAGIC_AOI64_V29B = 0x4239324Fu; // "O29B" (C=48, PW=96, 6B, SE6, INT4 PW, 59,280 B)
static constexpr uint32_t MAGIC_AOI64_V29C = 0x4339324Fu; // "O29C" (C=48, PW=96, 6B, SE6, B0..4 INT4 + B5 INT8, 63,888 B)
static constexpr uint32_t MAGIC_AOI64_V29N = 0x4E39324Fu; // "O29N" (C=48, PW=96, 6B, SE6, B0..4 QLoRA NF4 + B5 INT8, 63,888 B)
static constexpr uint32_t MAGIC_AOI64_V29P = 0x5039324Fu; // "O29P" (O29P+: Base-INT8 + C24/D7 NF4-Delta + PAT-FiLM + LeanSc++ w/ Q8_ROW val_w2/se_w1 & Q8_1D pol_w1, 64,288 B)
static constexpr uint16_t VER_AOI64_V29    = 29;

// Exact IEEE-754 FP16 values of Dettmers/HexODE QLoRA NF4 16-level codebook
// (bit-exact match across PyTorch QAT, C++ CPU ref, and RDNA4 gfx1201 FP16 Pair-LUT!)
static constexpr float K_QLORA_NF4_LUT[16] = {
    -1.0f,
    -0.6962890625f,
    -0.52490234375f,
    -0.39501953125f,
    -0.284423828125f,
    -0.184814453125f,
    -0.091064453125f,
     0.0f,
     0.07958984375f,
     0.160888671875f,
     0.24609375f,
     0.337890625f,
     0.440673828125f,
     0.5625f,
     0.72314453125f,
     1.0f,
};

#pragma pack(push, 1)
struct Aoi64V29Header {
    uint32_t magic;       // MAGIC_AOI64_V29B ("O29B")
    uint16_t version;     // 29
    uint16_t c_dim;       // 48
    uint16_t pw_h;        // 96
    uint16_t n_ticks;     // 6
    uint16_t n_pat_ph;    // 1
    uint16_t val_h;       // 32
    uint16_t pol_h;       // 32
    uint16_t n_se;        // 6
    uint32_t total_bytes; // 59,280 B (16B-aligned <= 65,331 B)
    uint32_t n_scales;    // 1,793 FP16 scales
    uint32_t off_scales;  // 64
    uint32_t off_weights; // 3,664 (16B-aligned start of packed weights)
    uint8_t  pad[28];     // Pad header to exact 64 bytes
};
#pragma pack(pop)
static_assert(sizeof(Aoi64V29Header) == 64, "Aoi64V29Header must be 64 bytes");

// Host helper: unpack single signed INT4 weight [-8..+7] from de-interleaved offset-8 4B chunk
inline int v29_unpack_i4_elem(const uint8_t* row_bytes, int col) {
    int g = col >> 3;
    int r = col & 7;
    uint8_t b = row_bytes[g * 4 + (r & 3)];
    int u = (r < 4) ? (int)(b & 0x0Fu) : (int)(b >> 4);
    return u - 8;
}

// Host helper: pack 8 signed INT4 weights [-8..+7] into de-interleaved offset-8 4B chunk
inline void v29_pack8_i4_deinterleaved(const int8_t w8[8], uint8_t out4[4]) {
    for (int k = 0; k < 4; ++k) {
        int u_lo = std::max(0, std::min(15, (int)w8[k] + 8));
        int u_hi = std::max(0, std::min(15, (int)w8[k + 4] + 8));
        out4[k] = (uint8_t)((u_lo & 0x0F) | ((u_hi & 0x0F) << 4));
    }
}

// Host helper: unpack single QLoRA NF4 weight from sequential pair-packed row (byte[k] = u[2k] | (u[2k+1] << 4))
inline float v29_unpack_nf4_elem(const uint8_t* row_bytes, int col) {
    uint8_t b = row_bytes[col >> 1];
    int u = (col & 1) ? (int)(b >> 4) : (int)(b & 0x0Fu);
    return K_QLORA_NF4_LUT[u];
}

// Host helper: pack 8 QLoRA NF4 indices u8[0..7] in [0..15] sequentially into 4 bytes
inline void v29_pack8_nf4_seq(const uint8_t u8[8], uint8_t out4[4]) {
    for (int k = 0; k < 4; ++k) {
        out4[k] = (uint8_t)((u8[2 * k] & 0x0F) | ((u8[2 * k + 1] & 0x0F) << 4));
    }
}

template <bool LAST_BLK_Q8 = false, bool USE_NF4 = false, bool USE_P2 = false>
struct Aoi64V29LayoutT {
    static constexpr bool HAS_LAST_BLK_Q8 = LAST_BLK_Q8;
    static constexpr bool HAS_NF4         = USE_NF4;
    static constexpr bool HAS_P2          = USE_P2;
    static constexpr int C          = 48;
    static constexpr int CK         = 3;   // 48 / 16
    static constexpr int PW_H       = 96;
    static constexpr int PW_TILES   = 6;   // 96 / 16
    static constexpr int N_TICKS    = 6;
    static constexpr int MID_TICK   = 2;   // (N_TICKS / 2) - 1
    static constexpr int N_PAT_PH   = 1;
    static constexpr int POL_H      = 32;
    static constexpr int POL_PB     = 6;
    static constexpr int VAL_H      = 32;
    static constexpr int N_PB       = 6;
    static constexpr int PAT_FAMS   = 5;
    static constexpr int ORBITS     = 10;
    static constexpr int G_CTX      = 6;
    static constexpr int SE_R       = 4;
    static constexpr int N_SE       = 6;
    static constexpr int SE_START   = 0;   // N_TICKS - N_SE
    static constexpr int SE_IN      = C + 8;       // 56
    static constexpr int VAL_IN     = 3 * C + 33;  // 177
    static constexpr int F0_DIM     = 12;
    static constexpr int C_IN       = 16;
    static constexpr int PW_BITS    = 4;
    static constexpr int PW1_STRIDE = C / 2;       // 24 B (INT4, div by 8 & 4)
    static constexpr int PW2_STRIDE = PW_H / 2;    // 48 B (INT4, div by 8 & 4)

    static constexpr uint32_t MAGIC = USE_P2 ? MAGIC_AOI64_V29P
                                    : (USE_NF4 ? MAGIC_AOI64_V29N : (LAST_BLK_Q8 ? MAGIC_AOI64_V29C : MAGIC_AOI64_V29B));

    // ------------------------------------------------------------------------
    // Per-Output-Row / Per-Family FP16 Scale Indices
    // (O29B/C/N: 1,793 scales | O29P+ LeanSc++ + P2: 1,029 scales, exact 1:1 with #714/#715!)
    // ------------------------------------------------------------------------
    static constexpr int SC_PAT_C24       = 0;                                // 1
    static constexpr int SC_PAT_EDGE      = SC_PAT_C24       + N_PAT_PH;      // 1
    static constexpr int SC_PAT_ROW2      = SC_PAT_EDGE      + N_PAT_PH;      // 1
    static constexpr int SC_PAT_D8        = SC_PAT_ROW2      + N_PAT_PH;      // 1
    static constexpr int SC_PAT_D7        = SC_PAT_D8        + N_PAT_PH;      // 1
    static constexpr int SC_PAT_C24_DELTA = SC_PAT_D7        + N_PAT_PH;      // 1 (P2 only)
    static constexpr int SC_PAT_D7_DELTA  = SC_PAT_C24_DELTA + (USE_P2 ? 1 : 0); // 1 (P2 only)
    static constexpr int SC_PAT_FILM      = SC_PAT_D7_DELTA  + (USE_P2 ? 1 : 0); // 1 (P2 only)

    static constexpr int SC_STEM_W      = SC_PAT_FILM    + (USE_P2 ? 1 : 0);           // 1 (P2) or 48
    static constexpr int SC_STEM_PAT_G  = SC_STEM_W      + (USE_P2 ? 1 : C);           // 1
    static constexpr int SC_STEM_POS_B  = SC_STEM_PAT_G  + 1;                          // 1 (P2) or 10
    static constexpr int SC_STEM_PH_W   = SC_STEM_POS_B  + (USE_P2 ? 1 : ORBITS);      // 2
    static constexpr int SC_STEM_Q_G    = SC_STEM_PH_W   + 2;                          // 2
    static constexpr int SC_GLOB_W      = SC_STEM_Q_G    + 2;                          // 1 (P2) or 6

    static constexpr int SC_TICK_RMS_G  = SC_GLOB_W      + (USE_P2 ? 1 : G_CTX);       // 1 (P2) or 6
    static constexpr int SC_TICK_G      = SC_TICK_RMS_G  + (USE_P2 ? 1 : N_TICKS);     // 1 (P2) or 6
    static constexpr int SC_TICK_B      = SC_TICK_G      + (USE_P2 ? 1 : N_TICKS);     // 1 (P2) or 6
    static constexpr int SC_MID_POS_B   = SC_TICK_B      + (USE_P2 ? 1 : N_TICKS);     // 1 (P2) or 20

    // Per-block scale offsets (relative to blk_sc_base(b)):
    static constexpr int BSC_DW_W       = 0;                                           // 3 per-orbit (P2) or 48 per-row
    static constexpr int BSC_AX_W       = BSC_DW_W       + (USE_P2 ? 3 : C);           // 1 (P2) or 3
    static constexpr int BSC_DW_B       = BSC_AX_W       + (USE_P2 ? 1 : 3);           // 1
    static constexpr int BSC_PH_W       = BSC_DW_B       + 1;                          // 1 (P2) or 2
    static constexpr int BSC_FILM_G     = BSC_PH_W       + (USE_P2 ? 1 : 2);           // 1 (P2) or 2
    static constexpr int BSC_PW1_W      = BSC_FILM_G     + (USE_P2 ? 1 : 2);           // 96 (LSQ-NF4/INT8 per-row!)
    static constexpr int BSC_PW1_B      = BSC_PW1_W      + PW_H;                       // 1
    static constexpr int BSC_PW2_W      = BSC_PW1_B      + 1;                          // 48 (LSQ-NF4/INT8 per-row!)
    static constexpr int BSC_PW2_B      = BSC_PW2_W      + C;                          // 1
    static constexpr int BLK_N_SC       = BSC_PW2_B      + 1;                          // 153 (P2) or 202

    static constexpr int SC_BLK_BASE    = SC_MID_POS_B   + (USE_P2 ? 1 : 2 * ORBITS);
    static constexpr int blk_sc_base(int b) { return SC_BLK_BASE + b * BLK_N_SC; }

    static constexpr int SE_ONE_N_SC    = SE_R + (USE_P2 ? 1 : C);                     // 5 (P2+: Q8_ROW se_w1 + Q8_1D se_w2) or 52
    static constexpr int SC_SE_BASE     = SC_BLK_BASE    + N_TICKS * BLK_N_SC;
    static constexpr int se_sc_w1(int s) { return SC_SE_BASE + s * SE_ONE_N_SC; }
    static constexpr int se_sc_w2(int s) { return SC_SE_BASE + s * SE_ONE_N_SC + SE_R; }

    static constexpr int SC_FINAL_RMS   = SC_SE_BASE     + N_SE * SE_ONE_N_SC;         // 1
    static constexpr int SC_POL_W1      = SC_FINAL_RMS   + 1;                          // 1 (P2+: Q8_1D) or 32 (per-row)
    static constexpr int SC_POL_POS_B1  = SC_POL_W1      + (USE_P2 ? 1 : POL_H);       // 1 (P2) or 20
    static constexpr int SC_POL_PH_W1   = SC_POL_POS_B1  + (USE_P2 ? 1 : 2 * ORBITS);  // 2
    static constexpr int SC_POL_FILM_G1 = SC_POL_PH_W1   + 2;                          // 2
    static constexpr int SC_POL_XM_W1   = SC_POL_FILM_G1 + 2;                          // 2
    static constexpr int SC_POL_CTX_W2  = SC_POL_XM_W1   + 2;                          // 1 (P2) or 32
    static constexpr int SC_POL_W2      = SC_POL_CTX_W2  + (USE_P2 ? 1 : POL_H);       // 1 (P2) or 6
    static constexpr int SC_POL_B2      = SC_POL_W2      + (USE_P2 ? 1 : POL_PB);      // 1

    static constexpr int SC_VAL_SKIP    = SC_POL_B2      + 1;                          // 1 (P2) or 6
    static constexpr int SC_VAL_W1      = SC_VAL_SKIP    + (USE_P2 ? 1 : N_PB);        // 32 (per-row!)
    static constexpr int SC_VAL_B1      = SC_VAL_W1      + VAL_H;                      // 1
    static constexpr int SC_VAL_FILM_G  = SC_VAL_B1      + 1;                          // 2
    static constexpr int SC_VAL_PH_B    = SC_VAL_FILM_G  + 2;                          // 2
    static constexpr int SC_VAL_W2      = SC_VAL_PH_B    + 2;                          // 6 (Q8_ROW on ALL variants incl. P2+!)
    static constexpr int SC_VAL_B2      = SC_VAL_W2      + N_PB;                       // 1
    static constexpr int SC_WIN_W2      = SC_VAL_B2      + 1;                          // 1 (P2) or 6
    static constexpr int SC_WIN_B2      = SC_WIN_W2      + (USE_P2 ? 1 : N_PB);        // 1

    static constexpr int SC_F0_LO       = SC_WIN_B2      + 1;                          // 1
    static constexpr int SC_F0_HI       = SC_F0_LO       + 1;                          // 1
    static constexpr int N_SCALES       = SC_F0_HI       + 1;                          // 1,029 (P2+) or 1,793

    // Compile-time LeanSc++ / FullSc scale index helpers (zero runtime overhead!)
    static constexpr int sc_stem_w(int c)             { return SC_STEM_W      + (USE_P2 ? 0 : c); }
    static constexpr int sc_stem_pos_b(int orb)       { return SC_STEM_POS_B  + (USE_P2 ? 0 : orb); }
    static constexpr int sc_glob_w(int g)             { return SC_GLOB_W      + (USE_P2 ? 0 : g); }
    static constexpr int sc_tick_rms_g(int t)         { return SC_TICK_RMS_G  + (USE_P2 ? 0 : t); }
    static constexpr int sc_tick_g(int t)             { return SC_TICK_G      + (USE_P2 ? 0 : t); }
    static constexpr int sc_tick_b(int t)             { return SC_TICK_B      + (USE_P2 ? 0 : t); }
    static constexpr int sc_mid_pos_b(int ph_i, int orb) { return SC_MID_POS_B + (USE_P2 ? 0 : (ph_i * ORBITS + orb)); }
    static constexpr int bsc_ax_w(int r)              { return BSC_AX_W       + (USE_P2 ? 0 : r); }
    static constexpr int bsc_ph_w(int r)              { return BSC_PH_W       + (USE_P2 ? 0 : r); }
    static constexpr int bsc_film_g(int r)            { return BSC_FILM_G     + (USE_P2 ? 0 : r); }
    static constexpr int se_sc_w1_row(int s, int r)   { return se_sc_w1(s)    + r; }
    static constexpr int se_sc_w2_row(int s, int c)   { return se_sc_w2(s)    + (USE_P2 ? 0 : c); }
    static constexpr int sc_pol_w1(int m)             { return SC_POL_W1      + (USE_P2 ? 0 : m); }
    static constexpr int sc_pol_pos_b1(int ph_i, int orb) { return SC_POL_POS_B1 + (USE_P2 ? 0 : (ph_i * ORBITS + orb)); }
    static constexpr int sc_pol_ctx_w2(int m)         { return SC_POL_CTX_W2  + (USE_P2 ? 0 : m); }
    static constexpr int sc_pol_w2(int b)             { return SC_POL_W2      + (USE_P2 ? 0 : b); }
    static constexpr int sc_val_skip(int b)           { return SC_VAL_SKIP    + (USE_P2 ? 0 : b); }
    static constexpr int sc_val_w2(int b)             { return SC_VAL_W2      + b; }
    static constexpr int sc_win_w2(int b)             { return SC_WIN_W2      + (USE_P2 ? 0 : b); }

    // ------------------------------------------------------------------------
    // Exact Byte Offsets inside Packed File / LDS Blob (8B-WMMA / 16B-Total!)
    // ------------------------------------------------------------------------
    static constexpr int OFF_SCALES        = 64;
    static constexpr int OFF_WEIGHTS       = v28_align16(OFF_SCALES + N_SCALES * 2);      // 2,144 (P2) or 3,664

    static constexpr int OFF_PAT_C24       = OFF_WEIGHTS;                                 // 3,280
    static constexpr int OFF_PAT_EDGE      = OFF_PAT_C24    + N_PAT_PH * 3280;            // 1,640
    static constexpr int OFF_PAT_ROW2      = OFF_PAT_EDGE   + N_PAT_PH * 1640;            // 1,640
    static constexpr int OFF_PAT_D8        = OFF_PAT_ROW2   + N_PAT_PH * 1640;            // 1,640
    static constexpr int OFF_PAT_D7        = OFF_PAT_D8     + N_PAT_PH * 1640;            // 560
    static constexpr int OFF_PAT_C24_DELTA = OFF_PAT_D7     + N_PAT_PH * 560;             // 1,640 B NF4 (P2 only)
    static constexpr int OFF_PAT_D7_DELTA  = OFF_PAT_C24_DELTA + (USE_P2 ? 1640 : 0);     //   280 B NF4 (P2 only)
    static constexpr int OFF_PAT_FILM      = OFF_PAT_D7_DELTA  + (USE_P2 ?  280 : 0);     //    10 B INT8 [2,5] (P2 only)

    static constexpr int OFF_STEM_W     = v28_align8(OFF_PAT_FILM + (USE_P2 ? 10 : 0));   // 48 * 16 (8B-aligned)
    static constexpr int OFF_STEM_PAT_G = OFF_STEM_W     + C * C_IN;                      // 48
    static constexpr int OFF_STEM_POS_B = OFF_STEM_PAT_G + C;                             // 480
    static constexpr int OFF_STEM_PH_W  = OFF_STEM_POS_B + ORBITS * C;                    // 96
    static constexpr int OFF_STEM_Q_G   = OFF_STEM_PH_W  + 2 * C;                         // 96
    static constexpr int OFF_GLOB_W     = v28_align8(OFF_STEM_Q_G + 2 * C);               // 6 * 32 (8B-aligned)

    static constexpr int OFF_TICK_RMS_G = OFF_GLOB_W     + G_CTX * 32;                    // 6 * 48
    static constexpr int OFF_TICK_G     = OFF_TICK_RMS_G + N_TICKS * C;                   // 6 * 48
    static constexpr int OFF_TICK_B     = OFF_TICK_G     + N_TICKS * C;                   // 6 * 48
    static constexpr int OFF_MID_POS_B  = OFF_TICK_B     + N_TICKS * C;                   // 20 * 48

    // Block internal byte offsets (each block 8B-aligned; INT4 PW1_W & PW2_W 8B-aligned!):
    static constexpr int BO_DW_W        = 0;                                              // 144
    static constexpr int BO_AX_W        = BO_DW_W        + C * 3;                         // 144
    static constexpr int BO_DW_B        = BO_AX_W        + 3 * C;                         // 48
    static constexpr int BO_PH_W        = BO_DW_B        + C;                             // 96
    static constexpr int BO_FILM_G      = BO_PH_W        + 2 * C;                         // 96
    static constexpr int BO_PW1_W       = v28_align8(BO_FILM_G + 2 * C);                  // 528; Q4: 96*24=2,304 B | Q8: 96*48=4,608 B
    static constexpr int BO_PW1_B       = BO_PW1_W       + PW_H * PW1_STRIDE;             // 2,832; 96 B (Q4)
    static constexpr int BO_PW2_W       = v28_align8(BO_PW1_B + PW_H);                    // 2,928; 48*48=2,304 B (Q4)
    static constexpr int BO_PW2_B       = BO_PW2_W       + C * PW2_STRIDE;                // 5,232; 48 B (Q4)
    static constexpr int BLK_BYTES      = v28_align8(BO_PW2_B + C);                       // 5,280 B (Q4)

    // Last-Block INT8 offsets (used ONLY on tick == N_TICKS - 1 when LAST_BLK_Q8 == true; +4,608 B exact!)
    static constexpr int BO_PW1_B_Q8    = BO_PW1_W       + PW_H * C;                      // 5,136; 96 B (Q8)
    static constexpr int BO_PW2_W_Q8    = v28_align8(BO_PW1_B_Q8 + PW_H);                 // 5,232; 48*96=4,608 B (Q8)
    static constexpr int BO_PW2_B_Q8    = BO_PW2_W_Q8    + C * PW_H;                      // 9,840; 48 B (Q8)
    static constexpr int BLK_BYTES_Q8   = v28_align8(BO_PW2_B_Q8 + C);                    // 9,888 B (+4,608 B!)
    static constexpr int BLK_EXTRA      = LAST_BLK_Q8 ? (BLK_BYTES_Q8 - BLK_BYTES) : 0;   // 0 or 4,608 B

    static constexpr int OFF_BLK_BASE   = v28_align8(OFF_MID_POS_B + 2 * ORBITS * C);
    static constexpr int blk_off(int b) { return OFF_BLK_BASE + b * BLK_BYTES; }          // Valid for all b=0..5 (only b==5 is Q8!)

    static constexpr int SE_ONE_BYTES   = SE_R * SE_IN + C * SE_R;                        // 224 + 192 = 416 (div by 8)
    static constexpr int OFF_SE_BASE    = OFF_BLK_BASE   + N_TICKS * BLK_BYTES + BLK_EXTRA; // 47,608 (O29B) / 52,216 (O29C)
    static constexpr int se_w1_off(int s) { return OFF_SE_BASE + s * SE_ONE_BYTES; }
    static constexpr int se_w2_off(int s) { return OFF_SE_BASE + s * SE_ONE_BYTES + SE_R * SE_IN; }

    static constexpr int OFF_FINAL_RMS  = OFF_SE_BASE    + N_SE * SE_ONE_BYTES;           // 48
    static constexpr int OFF_POL_W1     = v28_align8(OFF_FINAL_RMS + C);                  // 32 * 48 (8B-aligned)
    static constexpr int OFF_POL_POS_B1 = OFF_POL_W1     + POL_H * C;                     // 20 * 32
    static constexpr int OFF_POL_PH_W1  = OFF_POL_POS_B1 + 2 * ORBITS * POL_H;            // 2 * 32
    static constexpr int OFF_POL_FILM_G1= OFF_POL_PH_W1  + 2 * POL_H;                     // 2 * 32
    static constexpr int OFF_POL_XM_W1  = OFF_POL_FILM_G1+ 2 * POL_H;                     // 2 * 48
    static constexpr int OFF_POL_CTX_W2 = v28_align8(OFF_POL_XM_W1 + 2 * C);              // 32 * 8 (8B-aligned)
    static constexpr int OFF_POL_W2     = OFF_POL_CTX_W2 + POL_H * 8;                     // 6 * 32
    static constexpr int OFF_POL_B2     = OFF_POL_W2     + POL_PB * POL_H;                // 6

    static constexpr int OFF_VAL_SKIP   = OFF_POL_B2     + POL_PB;                        // 30
    static constexpr int OFF_VAL_W1     = OFF_VAL_SKIP   + N_PB * PAT_FAMS;               // 32 * 177
    static constexpr int OFF_VAL_B1     = OFF_VAL_W1     + VAL_H * VAL_IN;                // 32
    static constexpr int OFF_VAL_FILM_G = OFF_VAL_B1     + VAL_H;                         // 2 * 32
    static constexpr int OFF_VAL_PH_B   = OFF_VAL_FILM_G + 2 * VAL_H;                     // 2 * 32
    static constexpr int OFF_VAL_W2     = OFF_VAL_PH_B   + 2 * VAL_H;                     // 6 * 32
    static constexpr int OFF_VAL_B2     = OFF_VAL_W2     + N_PB * VAL_H;                  // 6
    static constexpr int OFF_WIN_W2     = OFF_VAL_B2     + N_PB;                          // 6 * 32
    static constexpr int OFF_WIN_B2     = OFF_WIN_W2     + N_PB * VAL_H;                  // 6

    static constexpr int OFF_F0_LO      = OFF_WIN_B2     + N_PB;                          // 12
    static constexpr int OFF_F0_HI      = OFF_F0_LO      + F0_DIM;                        // 12
    static constexpr int RAW_BYTES      = OFF_F0_HI      + F0_DIM;
    static constexpr int TOTAL_BYTES    = v28_align16(RAW_BYTES);

    static_assert(N_SCALES == (USE_P2 ? 1029 : 1793), "O29 exact scale count mismatch");
    static_assert(TOTAL_BYTES == (USE_P2 ? 64288 : (LAST_BLK_Q8 ? 63888 : 59280)), "O29 exact byte size mismatch");
    static_assert(USE_P2 ? (OFF_WEIGHTS == 2128 && OFF_PAT_C24_DELTA == 10888 && OFF_PAT_D7_DELTA == 12528 && OFF_PAT_FILM == 12808 && OFF_STEM_W == 12824 && OFF_GLOB_W == 14312)
                         : (OFF_WEIGHTS == 3664 && OFF_STEM_W == 12424 && OFF_GLOB_W == 13912), "O29 stem/glob off mismatch");
    static_assert(USE_P2 ? (OFF_BLK_BASE == 16328 && OFF_SE_BASE == 52616 && OFF_FINAL_RMS == 55112 && OFF_POL_W2 == 57816 && OFF_VAL_FILM_G == 63740 && OFF_F0_LO == 64264)
                         : (OFF_BLK_BASE == 15928 && OFF_SE_BASE == 47608 + BLK_EXTRA && OFF_FINAL_RMS == 50104 + BLK_EXTRA && OFF_POL_W2 == 52808 + BLK_EXTRA && OFF_VAL_FILM_G == 58732 + BLK_EXTRA && OFF_F0_LO == 59256 + BLK_EXTRA), "O29 blk/head off mismatch");
    static_assert(BLK_BYTES == 5280 && BLK_BYTES_Q8 == 9888, "O29 blk size mismatch");
    static_assert(USE_P2 ? (SC_BLK_BASE == 20 && BLK_N_SC == 153 && SC_SE_BASE == 938 && SC_POL_W1 == 969 && SC_VAL_W1 == 981 && SC_VAL_W2 == 1018 && SC_F0_LO == 1027)
                         : (SC_BLK_BASE == 112 && SC_SE_BASE == 1324 && SC_VAL_FILM_G == 1773 && SC_F0_LO == 1791), "O29 sc mismatch");
    static_assert(TOTAL_BYTES + (USE_NF4 ? 1024 : 0) <= 65331, "O29 total CU-LDS (blob + NF4 LUT) must fit <= 65,331 B (63.800 KiB)!");
    static_assert((TOTAL_BYTES % 16) == 0, "O29 blob must be 16B aligned!");
    static_assert((OFF_STEM_W % 8) == 0 && (OFF_GLOB_W % 8) == 0 && (OFF_BLK_BASE % 8) == 0, "Align8 check");
    static_assert((BO_PW1_W % 8) == 0 && (BO_PW2_W % 8) == 0 && (BO_PW2_W_Q8 % 8) == 0 && (BLK_BYTES % 8) == 0 && (BLK_BYTES_Q8 % 8) == 0, "Block align8 check");
    static_assert((OFF_SE_BASE % 8) == 0 && (OFF_POL_W1 % 8) == 0 && (OFF_POL_CTX_W2 % 8) == 0, "SE/Pol align8 check");
};

using Aoi64V29BLayout = Aoi64V29LayoutT<false, false, false>;
using Aoi64V29CLayout = Aoi64V29LayoutT<true,  false, false>;
using Aoi64V29NLayout = Aoi64V29LayoutT<true,  true,  false>;
using Aoi64V29PLayout = Aoi64V29LayoutT<true,  true,  true>;

// ============================================================================
// Host Validation Helper
// ============================================================================
template <bool LAST_BLK_Q8 = false, bool USE_NF4 = false, bool USE_P2 = false>
inline bool validate_v29_blob(const uint8_t* bytes, size_t nbytes) {
    using L = Aoi64V29LayoutT<LAST_BLK_Q8, USE_NF4, USE_P2>;
    if (!bytes || nbytes < (size_t)L::TOTAL_BYTES) return false;
    Aoi64V29Header hdr;
    std::memcpy(&hdr, bytes, sizeof(hdr));
    return hdr.magic == L::MAGIC && hdr.version == VER_AOI64_V29 &&
           hdr.c_dim == L::C && hdr.pw_h == L::PW_H && hdr.n_ticks == L::N_TICKS &&
           hdr.n_pat_ph == L::N_PAT_PH && hdr.val_h == L::VAL_H && hdr.pol_h == L::POL_H &&
           hdr.n_se == L::N_SE &&
           hdr.total_bytes == (uint32_t)L::TOTAL_BYTES &&
           hdr.n_scales == (uint32_t)L::N_SCALES &&
           hdr.off_scales == (uint32_t)L::OFF_SCALES &&
           hdr.off_weights == (uint32_t)L::OFF_WEIGHTS;
}

inline bool validate_v29b_blob(const uint8_t* bytes, size_t nbytes) { return validate_v29_blob<false, false, false>(bytes, nbytes); }
inline bool validate_v29c_blob(const uint8_t* bytes, size_t nbytes) { return validate_v29_blob<true,  false, false>(bytes, nbytes); }
inline bool validate_v29n_blob(const uint8_t* bytes, size_t nbytes) { return validate_v29_blob<true,  true,  false>(bytes, nbytes); }
inline bool validate_v29p_blob(const uint8_t* bytes, size_t nbytes) { return validate_v29_blob<true,  true,  true>(bytes, nbytes); }

// ============================================================================
// Exact CPU Reference Evaluator (Bit-Exact with O29B Q4, O29C LastBlk-Q8, & O29N NF4!)
// ============================================================================
template <bool LAST_BLK_Q8 = false, bool USE_NF4 = false, bool USE_P2 = false>
inline void cpu_eval_dual_v29(
    const uint8_t* blob,
    uint64_t P,
    uint64_t O,
    float& out_val_disc,
    float& out_win_logit,
    float* out_pol
) {
    using L = Aoi64V29LayoutT<LAST_BLK_Q8, USE_NF4, USE_P2>;
    constexpr int C = L::C;
    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(blob + L::OFF_SCALES);
    const int8_t*   wb     = reinterpret_cast<const int8_t*>(blob);
    const uint8_t*  ub     = blob;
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

    // 1. 1-Phase 5-Family 22-instance Pattern Eval (+ O29P Base-INT8 + (t-0.5)*Delta(NF4) + 5-Fam PAT Phase-FiLM!)
    static constexpr int FAM_OFF[5] = {L::OFF_PAT_C24, L::OFF_PAT_EDGE, L::OFF_PAT_ROW2, L::OFF_PAT_D8, L::OFF_PAT_D7};
    static constexpr int FAM_SC[5]  = {L::SC_PAT_C24,  L::SC_PAT_EDGE,  L::SC_PAT_ROW2,  L::SC_PAT_D8,  L::SC_PAT_D7};
    const float dt_ph = std::max(0.0f, std::min(1.0f, ((float)empties - 14.0f) * (1.0f / 34.0f))) - 0.5f;
    float pat_film_mul[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    if constexpr (USE_P2) {
        float sc_pf = sc(L::SC_PAT_FILM);
        for (int f = 0; f < 5; ++f) {
            float pf0 = (float)wb[L::OFF_PAT_FILM + f] * sc_pf;
            float pf1 = (float)wb[L::OFF_PAT_FILM + 5 + f] * sc_pf;
            pat_film_mul[f] = 1.0f + phase * pf0 + phase2 * pf1;
        }
    }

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
        float v = (float)wb[FAM_OFF[fam] + cp.idx] * sc(FAM_SC[fam]) * (float)cp.sign;
        if constexpr (USE_P2) {
            if (fam == 0) {
                float dv = v29_unpack_nf4_elem(ub + L::OFF_PAT_C24_DELTA, cp.idx) * sc(L::SC_PAT_C24_DELTA) * (float)cp.sign;
                v += dt_ph * dv;
            } else if (fam == 4) {
                float dv = v29_unpack_nf4_elem(ub + L::OFF_PAT_D7_DELTA, cp.idx) * sc(L::SC_PAT_D7_DELTA) * (float)cp.sign;
                v += dt_ph * dv;
            }
            v *= pat_film_mul[fam];
        }
        pv22[inst] = v;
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
        g_ctx[g] = std::tanh(s * sc(L::sc_glob_w(g)));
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
        float sc_spb = sc(L::sc_stem_pos_b(orb));
        for (int c = 0; c < C; ++c) {
            float s = 0.0f;
            const int8_t* sw = wb + L::OFF_STEM_W + c * 16;
            for (int k = 0; k < 16; ++k) s += f16[k] * (float)sw[k];
            float v = s * sc(L::sc_stem_w(c))
                    + pat_tot * (float)wb[L::OFF_STEM_PAT_G + c] * sc_spg
                    + q24s[q] * (float)wb[L::OFF_STEM_Q_G + c] * sc_sqg0
                    + q24m[q] * (float)wb[L::OFF_STEM_Q_G + C + c] * sc_sqg1
                    + (float)wb[L::OFF_STEM_POS_B + orb * C + c] * sc_spb
                    + phase  * (float)wb[L::OFF_STEM_PH_W + c] * sc_sph0
                    + phase2 * (float)wb[L::OFF_STEM_PH_W + C + c] * sc_sph1;
            x[sq][c] = hswish(v);
        }
    }

    // 3. 6 Untied Axial+Diag+INT4-PW+SE Blocks (SE on ALL 6 ticks, Mid-PE after tick == 2!)
    float xn[64][C], u[64][C], y[64][C];
    for (int tick = 0; tick < L::N_TICKS; ++tick) {
        int boff = L::blk_off(tick);
        int bsc  = L::blk_sc_base(tick);
        float sc_trg = sc(L::sc_tick_rms_g(tick));
        float sc_tg  = sc(L::sc_tick_g(tick));
        float sc_tb  = sc(L::sc_tick_b(tick));
        for (int sq = 0; sq < 64; ++sq) {
            float ss = 0.0f;
            for (int c = 0; c < C; ++c) ss += x[sq][c] * x[sq][c];
            float inv = 1.0f / std::sqrt(ss * (1.0f / (float)C) + 1e-5f);
            for (int c = 0; c < C; ++c) {
                xn[sq][c] = x[sq][c] * inv * ((float)wb[L::OFF_TICK_RMS_G + tick * C + c] * sc_trg);
            }
        }

        float rsum[8][C] = {{0}}, csum[8][C] = {{0}}, gsum[C] = {0};
        float d1sum[15][C] = {{0}}, d2sum[15][C] = {{0}};
        for (int r = 0; r < 8; ++r) {
            for (int col = 0; col < 8; ++col) {
                int sq = r * 8 + col;
                int d1 = r - col + 7;
                int d2 = r + col;
                for (int c = 0; c < C; ++c) {
                    float v = xn[sq][c];
                    rsum[r][c]   += v;
                    csum[col][c] += v;
                    gsum[c]      += v;
                    d1sum[d1][c] += v;
                    d2sum[d2][c] += v;
                }
            }
        }

        float sc_ax0 = sc(bsc + L::bsc_ax_w(0)) * 0.125f;
        float sc_ax1 = sc(bsc + L::bsc_ax_w(1)) * (1.0f / 64.0f);
        float sc_ax2 = sc(bsc + L::bsc_ax_w(2)) * 0.125f;
        float sc_db  = sc(bsc + L::BSC_DW_B);
        float sc_ph0 = sc(bsc + L::bsc_ph_w(0)), sc_ph1 = sc(bsc + L::bsc_ph_w(1));
        float sc_fg0 = sc(bsc + L::bsc_film_g(0)), sc_fg1 = sc(bsc + L::bsc_film_g(1));

        const int8_t* dw_w = wb + boff + L::BO_DW_W;
        const int8_t* ax_w = wb + boff + L::BO_AX_W;
        const int8_t* dw_b = wb + boff + L::BO_DW_B;
        const int8_t* ph_w = wb + boff + L::BO_PH_W;
        const int8_t* fg_w = wb + boff + L::BO_FILM_G;

        for (int c = 0; c < C; ++c) {
            float kc, ko, kd;
            if constexpr (USE_P2) {
                kc = (float)dw_w[c * 3 + 0] * sc(bsc + L::BSC_DW_W + 0);
                ko = (float)dw_w[c * 3 + 1] * sc(bsc + L::BSC_DW_W + 1);
                kd = (float)dw_w[c * 3 + 2] * sc(bsc + L::BSC_DW_W + 2);
            } else {
                float sc_dw = sc(bsc + L::BSC_DW_W + c);
                kc = (float)dw_w[c * 3 + 0] * sc_dw;
                ko = (float)dw_w[c * 3 + 1] * sc_dw;
                kd = (float)dw_w[c * 3 + 2] * sc_dw;
            }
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

        // INT4 (or tick==5 INT8 for O29C!) PW1 + HardSwish + PW2
        const bool is_q8 = LAST_BLK_Q8 && (tick == L::N_TICKS - 1);
        float sc_b1 = sc(bsc + L::BSC_PW1_B);
        float sc_b2 = sc(bsc + L::BSC_PW2_B);
        const uint8_t* pw1_u = ub + boff + L::BO_PW1_W;
        const int8_t*  pw1_s = wb + boff + L::BO_PW1_W;
        const int8_t*  pw1_b = wb + boff + (is_q8 ? L::BO_PW1_B_Q8 : L::BO_PW1_B);
        const uint8_t* pw2_u = ub + boff + L::BO_PW2_W;
        const int8_t*  pw2_s = wb + boff + L::BO_PW2_W_Q8;
        const int8_t*  pw2_b = wb + boff + (is_q8 ? L::BO_PW2_B_Q8 : L::BO_PW2_B);
        float h_buf[L::PW_H];
        for (int sq = 0; sq < 64; ++sq) {
            for (int m = 0; m < L::PW_H; ++m) {
                float s = 0.0f;
                if (is_q8) {
                    const int8_t* row = pw1_s + m * C;
                    for (int c = 0; c < C; ++c) s += u[sq][c] * (float)row[c];
                } else if constexpr (USE_NF4) {
                    const uint8_t* row = pw1_u + m * L::PW1_STRIDE;
                    for (int c = 0; c < C; ++c) s += u[sq][c] * v29_unpack_nf4_elem(row, c);
                } else {
                    const uint8_t* row = pw1_u + m * L::PW1_STRIDE;
                    for (int c = 0; c < C; ++c) s += u[sq][c] * (float)v29_unpack_i4_elem(row, c);
                }
                h_buf[m] = hswish(s * sc(bsc + L::BSC_PW1_W + m) + (float)pw1_b[m] * sc_b1);
            }
            for (int c = 0; c < C; ++c) {
                float s = 0.0f;
                if (is_q8) {
                    const int8_t* row = pw2_s + c * L::PW_H;
                    for (int m = 0; m < L::PW_H; ++m) s += h_buf[m] * (float)row[m];
                } else if constexpr (USE_NF4) {
                    const uint8_t* row = pw2_u + c * L::PW2_STRIDE;
                    for (int m = 0; m < L::PW_H; ++m) s += h_buf[m] * v29_unpack_nf4_elem(row, m);
                } else {
                    const uint8_t* row = pw2_u + c * L::PW2_STRIDE;
                    for (int m = 0; m < L::PW_H; ++m) s += h_buf[m] * (float)v29_unpack_i4_elem(row, m);
                }
                y[sq][c] = s * sc(bsc + L::BSC_PW2_W + c) + (float)pw2_b[c] * sc_b2;
            }
        }

        // Post-PW2 Rank-4 SE on ALL 6 ticks (s_idx = tick!)
        {
            int s_idx = tick;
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
                sh[r] = hswish(acc * sc(L::se_sc_w1_row(s_idx, r)));
            }
            for (int c = 0; c < C; ++c) {
                float acc = 0.0f;
                for (int r = 0; r < L::SE_R; ++r) acc += sh[r] * (float)sw2[c * L::SE_R + r];
                float z = acc * sc(L::se_sc_w2_row(s_idx, c));
                float gate = 2.0f / (1.0f + std::exp(-z));
                for (int sq = 0; sq < 64; ++sq) y[sq][c] *= gate;
            }
        }

        for (int sq = 0; sq < 64; ++sq) {
            for (int c = 0; c < C; ++c) x[sq][c] += y[sq][c];
        }
        if (tick == L::MID_TICK) {
            for (int sq = 0; sq < 64; ++sq) {
                int orb = sq_d4_orbit(sq);
                float sc_m0 = sc(L::sc_mid_pos_b(0, orb));
                float sc_m1 = sc(L::sc_mid_pos_b(1, orb));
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

    float pb6[L::N_PB];
    phase_buckets_6_v25((float)empties, pb6);

    // 5. 6-Phase Policy Head (POL_H = 32, POL_PB = 6)
    if (out_pol != nullptr) {
        float w_early = pb6[0] + pb6[1] + pb6[2];
        float w_late  = pb6[3] + pb6[4] + pb6[5];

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
            for (int b = 0; b < L::POL_PB; ++b) {
                bw += pb6[b] * (float)wb[L::OFF_POL_W2 + b * L::POL_H + m] * sc(L::sc_pol_w2(b));
            }
            float dc = 0.0f;
            const int8_t* wc = wb + L::OFF_POL_CTX_W2 + m * 8;
            for (int k = 0; k < 8; ++k) dc += pctx_in[k] * (float)wc[k];
            pw2_eff[m] = bw + dc * sc(L::sc_pol_ctx_w2(m));
        }
        float sc_pb2 = sc(L::SC_POL_B2);
        float pb2_eff = 0.0f;
        for (int b = 0; b < L::POL_PB; ++b) pb2_eff += pb6[b] * (float)wb[L::OFF_POL_B2 + b] * sc_pb2;

        float sc_pfg0 = sc(L::SC_POL_FILM_G1 + 0), sc_pfg1 = sc(L::SC_POL_FILM_G1 + 1);
        float sc_pph0 = sc(L::SC_POL_PH_W1   + 0), sc_pph1 = sc(L::SC_POL_PH_W1   + 1);
        for (int sq = 0; sq < 64; ++sq) {
            int orb = sq_d4_orbit(sq);
            float sc_pe = sc(L::sc_pol_pos_b1(0, orb));
            float sc_pl = sc(L::sc_pol_pos_b1(1, orb));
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
                float phid = hswish((s * sc(L::sc_pol_w1(m))) * g0 + b0);
                lg += phid * pw2_eff[m];
            }
            out_pol[sq] = lg;
        }
    }

    // 6. 6-Phase Value + Win Head + Val-Head Phase FiLM + Frozen 2-Bucket OLS5 Carrier
    float vin[L::VAL_IN];
    for (int c = 0; c < C; ++c) { vin[c] = xm[c]; vin[C + c] = xem[c]; vin[2 * C + c] = xmx[c]; }
    for (int k = 0; k < 24; ++k) vin[3 * C + k] = gl24[k];
    for (int k = 0; k < 5; ++k)  vin[3 * C + 24 + k] = ps[k];
    vin[3 * C + 29] = c24s_max; vin[3 * C + 30] = c24s_min;
    vin[3 * C + 31] = c24m_max; vin[3 * C + 32] = c24m_min;

    float vh[L::VAL_H];
    float sc_vb1  = sc(L::SC_VAL_B1);
    float sc_vfg0 = sc(L::SC_VAL_FILM_G + 0), sc_vfg1 = sc(L::SC_VAL_FILM_G + 1);
    float sc_vpb0 = sc(L::SC_VAL_PH_B   + 0), sc_vpb1 = sc(L::SC_VAL_PH_B   + 1);
    for (int k = 0; k < L::VAL_H; ++k) {
        float s = 0.0f;
        const int8_t* row = wb + L::OFF_VAL_W1 + k * L::VAL_IN;
        for (int j = 0; j < L::VAL_IN; ++j) s += vin[j] * (float)row[j];
        float vpre = s * sc(L::SC_VAL_W1 + k) + (float)wb[L::OFF_VAL_B1 + k] * sc_vb1;
        float vg = 1.0f + phase * ((float)wb[L::OFF_VAL_FILM_G + k] * sc_vfg0)
                        + phase2 * ((float)wb[L::OFF_VAL_FILM_G + L::VAL_H + k] * sc_vfg1);
        float vb_ph = phase * ((float)wb[L::OFF_VAL_PH_B + k] * sc_vpb0)
                    + phase2 * ((float)wb[L::OFF_VAL_PH_B + L::VAL_H + k] * sc_vpb1);
        vh[k] = hswish(vpre * vg + vb_ph);
    }

    float sc_vb2 = sc(L::SC_VAL_B2), sc_wb2 = sc(L::SC_WIN_B2);
    float vv_delta = 0.0f, ww = 0.0f;
    for (int b = 0; b < L::N_PB; ++b) {
        float dv = 0.0f, dw = 0.0f, sk = 0.0f;
        const int8_t* vw2 = wb + L::OFF_VAL_W2 + b * L::VAL_H;
        const int8_t* ww2 = wb + L::OFF_WIN_W2 + b * L::VAL_H;
        const int8_t* vsk = wb + L::OFF_VAL_SKIP + b * 5;
        for (int k = 0; k < L::VAL_H; ++k) { dv += vh[k] * (float)vw2[k]; dw += vh[k] * (float)ww2[k]; }
        for (int f = 0; f < 5; ++f) sk += ps[f] * (float)vsk[f];
        vv_delta += pb6[b] * (dv * sc(L::sc_val_w2(b)) + (float)wb[L::OFF_VAL_B2 + b] * sc_vb2 + sk * sc(L::sc_val_skip(b)));
        ww       += pb6[b] * (dw * sc(L::sc_win_w2(b)) + (float)wb[L::OFF_WIN_B2 + b] * sc_wb2);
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

inline void cpu_eval_dual_v29b(const uint8_t* blob, uint64_t P, uint64_t O, float& v, float& w, float* p) {
    cpu_eval_dual_v29<false, false, false>(blob, P, O, v, w, p);
}
inline void cpu_eval_dual_v29c(const uint8_t* blob, uint64_t P, uint64_t O, float& v, float& w, float* p) {
    cpu_eval_dual_v29<true, false, false>(blob, P, O, v, w, p);
}
inline void cpu_eval_dual_v29n(const uint8_t* blob, uint64_t P, uint64_t O, float& v, float& w, float* p) {
    cpu_eval_dual_v29<true, true, false>(blob, P, O, v, w, p);
}
inline void cpu_eval_dual_v29p(const uint8_t* blob, uint64_t P, uint64_t O, float& v, float& w, float* p) {
    cpu_eval_dual_v29<true, true, true>(blob, P, O, v, w, p);
}

} // namespace othello_v9
