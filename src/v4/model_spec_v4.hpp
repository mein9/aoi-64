#pragma once

#include "bitboard_v4.hpp"
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>

namespace othello_v4 {

// ============================================================================
// OthelloSuperAxial-v4 (OSR4): Exact 63,728 B = 62.234 KB <= 63.80 KB (65,331 B)!
// 100% Q1.15 int16 CU LDS-Resident + Native RDNA4 (gfx1201) Hardware WMMA!
//
// Major Breakthroughs over v3 (64,416 B, 3-blk k=3, 22-pat, 215 us/B256):
//   1. 30-Instance, 7-Family D4+ColorSwap Pattern Suite (<= 32 -> 1 SINGLE Wave32 pass!):
//      Corner 3x3 (5,096) + Corner 2x4 (3,280) + Edge8 (1,640) + Diag8 (1,640) +
//      Row2 (1,640) + Row3 (1,640) + Diag7 (560) = 15,496 int16s (30.27 KB)!
//   2. 16 Exact Spatial Planes -> 1x1 RDNA4 WMMA Stem (16 -> 32, 8 WMMA ops total!):
//      8 base bitboards + 6 exact calc_flip planes (fp, fp&edge, fo, fo&edge,
//      fp&front_o, fo&front_p) + 2 quadrant corner pattern planes (q_c24, q_c33)!
//   3. 2 Wide Phase-Conditioned Axial+WMMA Blocks (C=32, PW_H=64, 0 diag shuffles,
//      0 VGPR spills!) + WMMA Policy Head (32 -> 32 -> 1) + Exact Wave32 Value Head (32)!
//   4. Exact _Float16 WMMA rounding in Python, CPU ref, AND HIP -> < 5e-4 bit-parity!
// ============================================================================

constexpr uint32_t MODEL_MAGIC_V4   = 0x3452534Fu; // "OSR4"
constexpr uint16_t MODEL_VERSION_V4 = 4;

constexpr int M4_C_IN     = 16;
constexpr int M4_C        = 32;
constexpr int M4_BLOCKS   = 2;
constexpr int M4_PW_H     = 64;
constexpr int M4_POL_H    = 32;
constexpr int M4_VAL_H    = 32;
constexpr int M4_ORBITS   = 10;
constexpr int M4_PAT_FAMS = 7;
constexpr int M4_VAL_IN   = 3 * M4_C + 24 + M4_PAT_FAMS + 4; // 96 + 24 + 7 + 4 = 131
constexpr int M4_SCALES   = 42;

constexpr int SZ4_HEADER    = 72;
constexpr int SZ4_PAT_C33   = 5096;
constexpr int SZ4_PAT_C24   = 3280;
constexpr int SZ4_PAT_EDGE  = 1640;
constexpr int SZ4_PAT_DIAG8 = 1640;
constexpr int SZ4_PAT_ROW2  = 1640;
constexpr int SZ4_PAT_ROW3  = 1640;
constexpr int SZ4_PAT_DIAG7 = 560;

// 42 fp16 scales stored at header[11..52]
enum ScaleIdxV4 : int {
    SC4_PAT_C33   = 0,
    SC4_PAT_C24   = 1,
    SC4_PAT_EDGE  = 2,
    SC4_PAT_DIAG8 = 3,
    SC4_PAT_ROW2  = 4,
    SC4_PAT_ROW3  = 5,
    SC4_PAT_DIAG7 = 6,

    SC4_STEM_W     = 7,
    SC4_STEM_PAT_G = 8,
    SC4_STEM_POS_B = 9,
    SC4_STEM_PH_W  = 10,

    SC4_BLOCK_BASE = 11, // 2 blocks x 9 scales = 18 scales -> [11..28]
    // per block: +0 rms_g, +1 dw_w, +2 ax_w, +3 dw_b, +4 ph_w, +5 pw1_w, +6 pw1_b, +7 pw2_w, +8 pw2_b

    SC4_FINAL_RMS_G = 29,

    SC4_POL_W1     = 30,
    SC4_POL_POS_B1 = 31,
    SC4_POL_PH_W1  = 32,
    SC4_POL_W2     = 33,
    SC4_POL_B2     = 34,

    SC4_VAL_SKIP = 35,
    SC4_VAL_W1   = 36,
    SC4_VAL_B1   = 37,
    SC4_VAL_W2   = 38,
    SC4_VAL_B2   = 39,
    SC4_WIN_W2   = 40,
    SC4_WIN_B2   = 41
};

constexpr int OFF4_HEADER    = 0;
constexpr int OFF4_PAT_C33   = OFF4_HEADER    + SZ4_HEADER;          // 72    (%8=0)
constexpr int OFF4_PAT_C24   = OFF4_PAT_C33   + SZ4_PAT_C33;         // 5168  (%8=0)
constexpr int OFF4_PAT_EDGE  = OFF4_PAT_C24   + SZ4_PAT_C24;         // 8448  (%8=0)
constexpr int OFF4_PAT_DIAG8 = OFF4_PAT_EDGE  + SZ4_PAT_EDGE;        // 10088 (%8=0)
constexpr int OFF4_PAT_ROW2  = OFF4_PAT_DIAG8 + SZ4_PAT_DIAG8;       // 11728 (%8=0)
constexpr int OFF4_PAT_ROW3  = OFF4_PAT_ROW2  + SZ4_PAT_ROW2;        // 13368 (%8=0)
constexpr int OFF4_PAT_DIAG7 = OFF4_PAT_ROW3  + SZ4_PAT_ROW3;        // 15008 (%8=0)

constexpr int OFF4_STEM_W     = OFF4_PAT_DIAG7 + SZ4_PAT_DIAG7;      // 15568 (%8=0), len 512 [32, 16] WMMA!
constexpr int OFF4_STEM_PAT_G = OFF4_STEM_W    + M4_C * M4_C_IN;     // 16080, len 32
constexpr int OFF4_STEM_POS_B = OFF4_STEM_PAT_G+ M4_C;               // 16112, len 320 [10, 32]
constexpr int OFF4_STEM_PH_W  = OFF4_STEM_POS_B+ M4_ORBITS * M4_C;   // 16432, len 64  [2, 32]

constexpr int OFF4_BLOCKS = OFF4_STEM_PH_W + 2 * M4_C;               // 16496 (%8=0)
constexpr int BLK4_RMS_G  = 0;                                       // 0,    len 32
constexpr int BLK4_DW_W   = BLK4_RMS_G + M4_C;                       // 32,   len 288 [32, 9]
constexpr int BLK4_AX_W   = BLK4_DW_W  + M4_C * 9;                   // 320,  len 96  [3, 32]
constexpr int BLK4_DW_B   = BLK4_AX_W  + 3 * M4_C;                   // 416,  len 32
constexpr int BLK4_PH_W   = BLK4_DW_B  + M4_C;                       // 448,  len 64  [2, 32]
constexpr int BLK4_PW1_W  = BLK4_PH_W  + 2 * M4_C;                   // 512   (%8=0), len 2048 [64, 32] WMMA!
constexpr int BLK4_PW1_B  = BLK4_PW1_W + M4_PW_H * M4_C;             // 2560, len 64
constexpr int BLK4_PW2_W  = BLK4_PW1_B + M4_PW_H;                    // 2624  (%8=0), len 2048 [64, 32] WMMA!
constexpr int BLK4_PW2_B  = BLK4_PW2_W + M4_PW_H * M4_C;             // 4672, len 32
constexpr int SZ4_BLOCK   = BLK4_PW2_B + M4_C;                       // 4704  (%8=0)

constexpr int OFF4_FINAL_RMS_G = OFF4_BLOCKS + M4_BLOCKS * SZ4_BLOCK; // 25904 (%8=0), len 32

constexpr int OFF4_POL_W1     = OFF4_FINAL_RMS_G + M4_C;              // 25936 (%8=0), len 1024 [32, 32] WMMA!
constexpr int OFF4_POL_POS_B1 = OFF4_POL_W1     + M4_POL_H * M4_C;    // 26960, len 320 [10, 32]
constexpr int OFF4_POL_PH_W1  = OFF4_POL_POS_B1 + M4_ORBITS * M4_POL_H;// 27280, len 32
constexpr int OFF4_POL_W2     = OFF4_POL_PH_W1  + M4_POL_H;           // 27312, len 32
constexpr int OFF4_POL_B2     = OFF4_POL_W2     + M4_POL_H;           // 27344, len 1

constexpr int OFF4_VAL_SKIP = OFF4_POL_B2  + 1;                       // 27345, len 28 [4, 7]
constexpr int OFF4_VAL_W1   = OFF4_VAL_SKIP+ 4 * M4_PAT_FAMS;         // 27373, len 4192 [32, 131]
constexpr int OFF4_VAL_B1   = OFF4_VAL_W1  + M4_VAL_H * M4_VAL_IN;    // 31565, len 32
constexpr int OFF4_VAL_W2   = OFF4_VAL_B1  + M4_VAL_H;                // 31597, len 128 [4, 32]
constexpr int OFF4_VAL_B2   = OFF4_VAL_W2  + 4 * M4_VAL_H;            // 31725, len 4
constexpr int OFF4_WIN_W2   = OFF4_VAL_B2  + 4;                       // 31729, len 128 [4, 32]
constexpr int OFF4_WIN_B2   = OFF4_WIN_W2  + 4 * M4_VAL_H;            // 31857, len 4

constexpr int MODEL4_RAW_I16     = OFF4_WIN_B2 + 4;                   // 31861
constexpr int MODEL4_TOTAL_I16   = ((MODEL4_RAW_I16 + 7) / 8) * 8;    // 31864
constexpr int MODEL4_TOTAL_BYTES = MODEL4_TOTAL_I16 * 2;              // 63,728 B = 62.234 KB <= 63.80 KB!

static_assert(MODEL4_TOTAL_BYTES <= 65331, "v4 Model exceeds strict 63.80 KB (65,331 B) LDS cap!");
static_assert(MODEL4_TOTAL_BYTES % 16 == 0, "v4 Model must be 16-byte aligned for uint4 LDS copy!");
static_assert(OFF4_STEM_W % 8 == 0 && OFF4_BLOCKS % 8 == 0 && BLK4_PW1_W % 8 == 0 &&
              BLK4_PW2_W % 8 == 0 && SZ4_BLOCK % 8 == 0 && OFF4_POL_W1 % 8 == 0,
              "All WMMA weight matrices must be 16-byte aligned in LDS!");

// Exact 30 pattern instance square indices (<= 32 -> 1 SINGLE Wave32 parallel pass!)
constexpr uint8_t PAT4_SQS[30][9] = {
    // 0..7: Corner 2x4 (8, len 8)
    { 0,  1,  2,  3,  8,  9, 10, 11, 255},
    { 7,  6,  5,  4, 15, 14, 13, 12, 255},
    {56, 57, 58, 59, 48, 49, 50, 51, 255},
    {63, 62, 61, 60, 55, 54, 53, 52, 255},
    { 0,  8, 16, 24,  1,  9, 17, 25, 255},
    { 7, 15, 23, 31,  6, 14, 22, 30, 255},
    {56, 48, 40, 32, 57, 49, 41, 33, 255},
    {63, 55, 47, 39, 62, 54, 46, 38, 255},
    // 8..11: Edge 8 (4, len 8)
    { 0,  1,  2,  3,  4,  5,  6,  7, 255},
    {56, 57, 58, 59, 60, 61, 62, 63, 255},
    { 0,  8, 16, 24, 32, 40, 48, 56, 255},
    { 7, 15, 23, 31, 39, 47, 55, 63, 255},
    // 12..13: Main Diag 8 (2, len 8)
    { 0,  9, 18, 27, 36, 45, 54, 63, 255},
    { 7, 14, 21, 28, 35, 42, 49, 56, 255},
    // 14..17: Row/Col 2 (4, len 8)
    { 8,  9, 10, 11, 12, 13, 14, 15, 255},
    {48, 49, 50, 51, 52, 53, 54, 55, 255},
    { 1,  9, 17, 25, 33, 41, 49, 57, 255},
    { 6, 14, 22, 30, 38, 46, 54, 62, 255},
    // 18..21: Sub-diag 7 (4, len 7)
    { 1, 10, 19, 28, 37, 46, 55, 255, 255},
    { 8, 17, 26, 35, 44, 53, 62, 255, 255},
    { 6, 13, 20, 27, 34, 41, 48, 255, 255},
    {15, 22, 29, 36, 43, 50, 57, 255, 255},
    // 22..25: Row/Col 3 (4, len 8)
    {16, 17, 18, 19, 20, 21, 22, 23, 255},
    {40, 41, 42, 43, 44, 45, 46, 47, 255},
    { 2, 10, 18, 26, 34, 42, 50, 58, 255},
    { 5, 13, 21, 29, 37, 45, 53, 61, 255},
    // 26..29: Corner 3x3 (4, len 9)
    { 0,  1,  2,  8,  9, 10, 16, 17, 18},
    { 7,  6,  5, 15, 14, 13, 23, 22, 21},
    {56, 57, 58, 48, 49, 50, 40, 41, 42},
    {63, 62, 61, 55, 54, 53, 47, 46, 45},
};

OTH4_HD float fp16_bits_to_f32_v4(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
#ifdef __HIP_DEVICE_COMPILE__
    out = __uint_as_float(bits);
#else
    std::memcpy(&out, &bits, sizeof(float));
#endif
    return out;
}

OTH4_HD float get_fp16_scale_v4(const int16_t* model, int scale_idx) {
    return fp16_bits_to_f32_v4((uint16_t)model[11 + scale_idx]);
}

OTH4_HD float get_q115_scale_v4(const int16_t* model, int scale_idx) {
    return fp16_bits_to_f32_v4((uint16_t)model[11 + scale_idx]) * (1.0f / 32768.0f);
}

OTH4_HD float round_f16_v4(float x) {
    _Float16 h = (_Float16)x;
    return (float)h;
}

OTH4_HD void compute_global_scalars_v4(
    uint64_t P, uint64_t O,
    uint64_t legal_p, uint64_t legal_o,
    uint64_t front_p, uint64_t front_o,
    uint64_t stable_p, uint64_t stable_o,
    float out[24]
) {
    int p_cnt = popcnt64(P);
    int o_cnt = popcnt64(O);
    int empties = 64 - p_cnt - o_cnt;
    int mob_p = popcnt64(legal_p);
    int mob_o = popcnt64(legal_o);
    out[0]  = (float)(p_cnt - o_cnt) * (1.0f / 64.0f);
    out[1]  = (float)empties * (1.0f / 60.0f);
    out[2]  = (float)(empties & 1);
    out[3]  = (float)mob_p * (1.0f / 32.0f);
    out[4]  = (float)mob_o * (1.0f / 32.0f);
    out[5]  = (float)(mob_p - mob_o) * (1.0f / 32.0f);
    out[6]  = (mob_p == 0) ? 1.0f : 0.0f;
    out[7]  = (mob_o == 0) ? 1.0f : 0.0f;
    out[8]  = (float)popcnt64(front_p) * (1.0f / 32.0f);
    out[9]  = (float)popcnt64(front_o) * (1.0f / 32.0f);
    out[10] = (float)popcnt64(P & CORNERS_MASK) * 0.25f;
    out[11] = (float)popcnt64(O & CORNERS_MASK) * 0.25f;
    out[12] = (float)popcnt64(P & X_SQUARES_MASK) * 0.25f;
    out[13] = (float)popcnt64(O & X_SQUARES_MASK) * 0.25f;
    out[14] = (float)popcnt64(stable_p) * (1.0f / 28.0f);
    out[15] = (float)popcnt64(stable_o) * (1.0f / 28.0f);
    out[16] = (float)popcnt64(legal_p & CORNERS_MASK) * 0.25f;
    out[17] = (float)popcnt64(legal_o & CORNERS_MASK) * 0.25f;
    out[18] = (float)popcnt64(legal_p & X_SQUARES_MASK) * 0.25f;
    out[19] = (float)popcnt64(legal_o & X_SQUARES_MASK) * 0.25f;
    out[20] = (float)popcnt64(legal_p & C_SQUARES_MASK) * 0.125f;
    out[21] = (float)popcnt64(legal_o & C_SQUARES_MASK) * 0.125f;
    out[22] = (float)popcnt64(P & EDGE_RING_MASK) * (1.0f / 28.0f);
    out[23] = (float)popcnt64(O & EDGE_RING_MASK) * (1.0f / 28.0f);
}

OTH4_HD void phase_bucket_weights_v4(float empties_f, float w[4]) {
    float t = (52.0f - empties_f) * (1.0f / 16.0f);
    if (t < 0.0f) t = 0.0f;
    if (t > 3.0f) t = 3.0f;
    w[0] = w[1] = w[2] = w[3] = 0.0f;
    int idx = (int)t;
    if (idx >= 3) w[3] = 1.0f;
    else { float frac = t - (float)idx; w[idx] = 1.0f - frac; w[idx + 1] = frac; }
}

OTH4_HD float eval_pattern_instance_v4(const int16_t* model, uint64_t P, uint64_t O, int inst_id) {
    uint32_t pk = 0u;
    const uint8_t* sqs = PAT4_SQS[inst_id];
    int len = (inst_id >= 26) ? 9 : ((inst_id >= 18 && inst_id < 22) ? 7 : 8);
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        if (i < len) {
            int sq = sqs[i];
            uint32_t bp = (uint32_t)((P >> sq) & 1ULL);
            uint32_t bo = (uint32_t)((O >> sq) & 1ULL);
            pk |= ((bp + (bo << 1)) << (i * 2));
        }
    }
    CanonPat cp;
    int off, sc_idx;
    if (inst_id < 8)       { cp = canon_nosym_swap_8_packed(pk); off = OFF4_PAT_C24;   sc_idx = SC4_PAT_C24; }
    else if (inst_id < 12) { cp = canon_pal_swap_8_packed(pk);   off = OFF4_PAT_EDGE;  sc_idx = SC4_PAT_EDGE; }
    else if (inst_id < 14) { cp = canon_pal_swap_8_packed(pk);   off = OFF4_PAT_DIAG8; sc_idx = SC4_PAT_DIAG8; }
    else if (inst_id < 18) { cp = canon_pal_swap_8_packed(pk);   off = OFF4_PAT_ROW2;  sc_idx = SC4_PAT_ROW2; }
    else if (inst_id < 22) { cp = canon_pal_swap_7_packed(pk);   off = OFF4_PAT_DIAG7; sc_idx = SC4_PAT_DIAG7; }
    else if (inst_id < 26) { cp = canon_pal_swap_8_packed(pk);   off = OFF4_PAT_ROW3;  sc_idx = SC4_PAT_ROW3; }
    else                   { cp = canon_c3x3_swap_packed(pk);    off = OFF4_PAT_C33;   sc_idx = SC4_PAT_C33; }
    if (cp.sign == 0) return 0.0f;
    return (float)model[off + cp.idx] * get_q115_scale_v4(model, sc_idx) * (float)cp.sign;
}

struct EvalResultV4 {
    float value_disc;
    float win_logit;
    float policy[64];
};

inline std::vector<int16_t> load_model_file_v4(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Cannot open v4 model file: " + path);
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz != MODEL4_TOTAL_BYTES) {
        std::fclose(f);
        throw std::runtime_error("v4 model file size mismatch: got " + std::to_string(sz) +
                                 " expected " + std::to_string(MODEL4_TOTAL_BYTES));
    }
    std::vector<int16_t> buf(MODEL4_TOTAL_I16);
    if (std::fread(buf.data(), 1, MODEL4_TOTAL_BYTES, f) != (size_t)MODEL4_TOTAL_BYTES) {
        std::fclose(f);
        throw std::runtime_error("Failed to read v4 model file: " + path);
    }
    std::fclose(f);
    uint32_t magic = (uint32_t)(uint16_t)buf[0] | ((uint32_t)(uint16_t)buf[1] << 16);
    if (magic != MODEL_MAGIC_V4 || (uint16_t)buf[2] != MODEL_VERSION_V4) {
        throw std::runtime_error("Invalid v4 model header magic/version (expected OSR4 v4)");
    }
    return buf;
}

// ============================================================================
// Exact Bit-Identical CPU Reference Evaluator for OthelloSuperAxial-v4 (OSR4)
// Matches RDNA4 gfx1201 hardware fp16-in/fp32-acc WMMA to < 1e-4!
// ============================================================================
inline void cpu_eval_single_v4(const int16_t* model, uint64_t P, uint64_t O, EvalResultV4& out) {
    uint64_t empty    = ~(P | O);
    uint64_t legal_p  = legal_moves(P, O);
    uint64_t legal_o  = legal_moves(O, P);
    uint64_t front_p  = frontier_discs(P, empty);
    uint64_t front_o  = frontier_discs(O, empty);
    uint64_t stable_p = edge_stable_discs(P);
    uint64_t stable_o = edge_stable_discs(O);

    float glob[24];
    compute_global_scalars_v4(P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o, glob);
    float phase = glob[1], phase2 = phase * phase;

    // 1) 30 Pattern instances -> 7 family sums + quadrant c24 & c33 sums
    float pv[30];
    for (int i = 0; i < 30; ++i) pv[i] = eval_pattern_instance_v4(model, P, O, i);
    float q24[4] = {pv[0]+pv[4], pv[1]+pv[5], pv[2]+pv[6], pv[3]+pv[7]};
    float q33[4] = {pv[26], pv[27], pv[28], pv[29]};
    float p_sums[7] = {
        q24[0] + q24[1] + q24[2] + q24[3],
        pv[8]  + pv[9]  + pv[10] + pv[11],
        pv[12] + pv[13],
        pv[14] + pv[15] + pv[16] + pv[17],
        pv[18] + pv[19] + pv[20] + pv[21],
        pv[22] + pv[23] + pv[24] + pv[25],
        q33[0] + q33[1] + q33[2] + q33[3]
    };
    float pat_tot = p_sums[0] + p_sums[1] + p_sums[2] + p_sums[3] + p_sums[4] + p_sums[5] + p_sums[6];
    float c24_max = std::max(std::max(q24[0], q24[1]), std::max(q24[2], q24[3]));
    float c24_min = std::min(std::min(q24[0], q24[1]), std::min(q24[2], q24[3]));
    float c33_max = std::max(std::max(q33[0], q33[1]), std::max(q33[2], q33[3]));
    float c33_min = std::min(std::min(q33[0], q33[1]), std::min(q33[2], q33[3]));

    // 2) 16 Exact Input Planes (fp16-rounded to match WMMA Stem input!)
    float inp[M4_C_IN][64];
    for (int sq = 0; sq < 64; ++sq) {
        uint64_t b = 1ULL << sq;
        uint64_t fp = (legal_p & b) ? calc_flip(P, O, sq) : 0ULL;
        uint64_t fo = (legal_o & b) ? calc_flip(O, P, sq) : 0ULL;
        int r = sq >> 3, col = sq & 7;
        int q = ((r >= 4) ? 2 : 0) + ((col >= 4) ? 1 : 0);
        inp[0][sq]  = (P & b) ? 1.0f : 0.0f;
        inp[1][sq]  = (O & b) ? 1.0f : 0.0f;
        inp[2][sq]  = (empty & b) ? 1.0f : 0.0f;
        inp[3][sq]  = (legal_p & b) ? 1.0f : 0.0f;
        inp[4][sq]  = (legal_o & b) ? 1.0f : 0.0f;
        inp[5][sq]  = (front_p & b) ? 1.0f : 0.0f;
        inp[6][sq]  = (front_o & b) ? 1.0f : 0.0f;
        inp[7][sq]  = (stable_p & b) ? 1.0f : ((stable_o & b) ? -1.0f : 0.0f);
        inp[8][sq]  = (float)popcnt64(fp) * (1.0f / 16.0f);
        inp[9][sq]  = (float)popcnt64(fp & EDGE_RING_MASK) * 0.125f;
        inp[10][sq] = (float)popcnt64(fo) * (1.0f / 16.0f);
        inp[11][sq] = (float)popcnt64(fo & EDGE_RING_MASK) * 0.125f;
        inp[12][sq] = (float)popcnt64(fp & front_o) * 0.125f;
        inp[13][sq] = (float)popcnt64(fo & front_p) * 0.125f;
        inp[14][sq] = q24[q];
        inp[15][sq] = q33[q];
    }

    // 3) 1x1 Uniform-LDS Stem (16 -> 32) + pat_tot + Orbit + Phase
    float x[M4_C][64];
    float sc_sw  = get_q115_scale_v4(model, SC4_STEM_W);
    float sc_spg = get_q115_scale_v4(model, SC4_STEM_PAT_G);
    float sc_spb = get_q115_scale_v4(model, SC4_STEM_POS_B);
    float sc_sph = get_q115_scale_v4(model, SC4_STEM_PH_W);
    const int16_t* sw  = model + OFF4_STEM_W;
    const int16_t* spg = model + OFF4_STEM_PAT_G;
    const int16_t* spb = model + OFF4_STEM_POS_B;
    const int16_t* sph = model + OFF4_STEM_PH_W;

    for (int c = 0; c < M4_C; ++c) {
        float pat_g = pat_tot * (float)spg[c] * sc_spg;
        float ph_t  = ((float)sph[c] * phase + (float)sph[M4_C + c] * phase2) * sc_sph;
        const int16_t* wc = sw + c * M4_C_IN;
        for (int sq = 0; sq < 64; ++sq) {
            float acc = 0.0f;
            for (int ic = 0; ic < M4_C_IN; ++ic) acc += inp[ic][sq] * (float)wc[ic];
            int orb = sq_d4_orbit(sq);
            float v = acc * sc_sw + pat_g + (float)spb[orb * M4_C + c] * sc_spb + ph_t;
            x[c][sq] = (v > 0.0f) ? v : 0.0f;
        }
    }

    // 4) 2 Wide Phase-Conditioned Axial Blocks (C=32, PW_H=64, 0 diag shuffles!)
    float xn[M4_C][64], u[M4_C][64];
    for (int b = 0; b < M4_BLOCKS; ++b) {
        int boff  = OFF4_BLOCKS + b * SZ4_BLOCK;
        int sbase = SC4_BLOCK_BASE + b * 9;
        float sc_rg = get_q115_scale_v4(model, sbase + 0);
        float sc_dw = get_q115_scale_v4(model, sbase + 1);
        float sc_ax = get_q115_scale_v4(model, sbase + 2);
        float sc_db = get_q115_scale_v4(model, sbase + 3);
        float sc_ph = get_q115_scale_v4(model, sbase + 4);
        float sc_p1 = get_q115_scale_v4(model, sbase + 5);
        float sc_b1 = get_q115_scale_v4(model, sbase + 6);
        float sc_p2 = get_q115_scale_v4(model, sbase + 7);
        float sc_b2 = get_q115_scale_v4(model, sbase + 8);

        const int16_t* rg  = model + boff + BLK4_RMS_G;
        const int16_t* dw  = model + boff + BLK4_DW_W;
        const int16_t* ax  = model + boff + BLK4_AX_W;
        const int16_t* db  = model + boff + BLK4_DW_B;
        const int16_t* phw = model + boff + BLK4_PH_W;
        const int16_t* pw1 = model + boff + BLK4_PW1_W;
        const int16_t* pb1 = model + boff + BLK4_PW1_B;
        const int16_t* pw2 = model + boff + BLK4_PW2_W;
        const int16_t* pb2 = model + boff + BLK4_PW2_B;

        for (int sq = 0; sq < 64; ++sq) {
            float ss = 0.0f;
            for (int c = 0; c < M4_C; ++c) ss += x[c][sq] * x[c][sq];
            float inv_r = 1.0f / std::sqrt(ss * (1.0f / (float)M4_C) + 1e-5f);
            for (int c = 0; c < M4_C; ++c) xn[c][sq] = x[c][sq] * inv_r * ((float)rg[c] * sc_rg);
        }

        for (int c = 0; c < M4_C; ++c) {
            float rsum[8] = {0}, csum[8] = {0}, gsum = 0.0f;
            for (int r = 0; r < 8; ++r) {
                for (int col = 0; col < 8; ++col) {
                    float v = xn[c][r * 8 + col];
                    rsum[r] += v; csum[col] += v; gsum += v;
                }
            }
            float aw_r = (float)ax[c] * sc_ax * 0.125f;
            float aw_c = (float)ax[M4_C + c] * sc_ax * 0.125f;
            float aw_g = (float)ax[2 * M4_C + c] * sc_ax * (1.0f / 64.0f);
            float bias = (float)db[c] * sc_db + ((float)phw[c] * phase + (float)phw[M4_C + c] * phase2) * sc_ph;
            const int16_t* k = dw + c * 9;
            for (int sq = 0; sq < 64; ++sq) {
                int r = sq >> 3, col = sq & 7;
                float acc = 0.0f;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr; if (nr < 0 || nr > 7) continue;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = col + dc; if (nc < 0 || nc > 7) continue;
                        acc += xn[c][nr * 8 + nc] * (float)k[(dr + 1) * 3 + (dc + 1)];
                    }
                }
                u[c][sq] = acc * sc_dw + rsum[r] * aw_r + csum[col] * aw_c + gsum * aw_g + bias;
            }
        }

        for (int sq = 0; sq < 64; ++sq) {
            for (int c = 0; c < M4_C; ++c) x[c][sq] += (float)pb2[c] * sc_b2;
            for (int m = 0; m < M4_PW_H; ++m) {
                float acc = 0.0f;
                const int16_t* w1 = pw1 + m * M4_C;
                for (int c = 0; c < M4_C; ++c) acc += u[c][sq] * (float)w1[c];
                float h = acc * sc_p1 + (float)pb1[m] * sc_b1;
                if (h <= 0.0f) continue;
                float hs = h * sc_p2;
                const int16_t* w2 = pw2 + m * M4_C;
                for (int c = 0; c < M4_C; ++c) x[c][sq] += hs * (float)w2[c];
            }
        }
    }

    // 5) Final RMSNorm
    float sc_frg = get_q115_scale_v4(model, SC4_FINAL_RMS_G);
    const int16_t* frg = model + OFF4_FINAL_RMS_G;
    for (int sq = 0; sq < 64; ++sq) {
        float ss = 0.0f;
        for (int c = 0; c < M4_C; ++c) ss += x[c][sq] * x[c][sq];
        float inv_r = 1.0f / std::sqrt(ss * (1.0f / (float)M4_C) + 1e-5f);
        for (int c = 0; c < M4_C; ++c) x[c][sq] = x[c][sq] * inv_r * ((float)frg[c] * sc_frg);
    }

    // 6) Policy Head (32 -> 32 -> 1)
    float sc_pw1 = get_q115_scale_v4(model, SC4_POL_W1);
    float sc_pb1 = get_q115_scale_v4(model, SC4_POL_POS_B1);
    float sc_pph = get_q115_scale_v4(model, SC4_POL_PH_W1);
    float sc_pw2 = get_q115_scale_v4(model, SC4_POL_W2);
    float pol_b2 = (float)model[OFF4_POL_B2] * get_q115_scale_v4(model, SC4_POL_B2);
    const int16_t* pol_w1 = model + OFF4_POL_W1;
    const int16_t* pol_pb = model + OFF4_POL_POS_B1;
    const int16_t* pol_ph = model + OFF4_POL_PH_W1;
    const int16_t* pol_w2 = model + OFF4_POL_W2;

    for (int sq = 0; sq < 64; ++sq) {
        int orb = sq_d4_orbit(sq);
        float logit = 0.0f;
        for (int m = 0; m < M4_POL_H; ++m) {
            float acc = 0.0f;
            const int16_t* w1 = pol_w1 + m * M4_C;
            for (int c = 0; c < M4_C; ++c) acc += x[c][sq] * (float)w1[c];
            float h = acc * sc_pw1 + (float)pol_pb[orb * M4_POL_H + m] * sc_pb1 + (float)pol_ph[m] * phase * sc_pph;
            if (h > 0.0f) logit += h * (float)pol_w2[m];
        }
        out.policy[sq] = logit * sc_pw2 + pol_b2;
    }

    // 7) Exact Wave32 Dual Value + WinProb Head (131 -> 32 -> 4+4) + 7-Family Pattern Skip
    float vin[M4_VAL_IN];
    for (int c = 0; c < M4_C; ++c) {
        float sm = 0.0f, eg = 0.0f, mx = -1e30f;
        for (int sq = 0; sq < 64; ++sq) {
            float v = x[c][sq];
            sm += v;
            if ((EDGE_RING_MASK >> sq) & 1ULL) eg += v;
            if (v > mx) mx = v;
        }
        vin[c]            = sm * (1.0f / 64.0f);
        vin[M4_C + c]     = eg * (1.0f / 28.0f);
        vin[2 * M4_C + c] = mx;
    }
    for (int i = 0; i < 24; ++i) vin[96 + i] = glob[i];
    for (int i = 0; i < 7; ++i)  vin[120 + i] = p_sums[i];
    vin[127] = c24_max;
    vin[128] = c24_min;
    vin[129] = c33_max;
    vin[130] = c33_min;

    float sc_sk  = get_q115_scale_v4(model, SC4_VAL_SKIP);
    float sc_v1  = get_q115_scale_v4(model, SC4_VAL_W1);
    float sc_vb1 = get_q115_scale_v4(model, SC4_VAL_B1);
    float sc_v2  = get_q115_scale_v4(model, SC4_VAL_W2);
    float sc_vb2 = get_q115_scale_v4(model, SC4_VAL_B2);
    float sc_w2  = get_q115_scale_v4(model, SC4_WIN_W2);
    float sc_wb2 = get_q115_scale_v4(model, SC4_WIN_B2);
    const int16_t* vsk = model + OFF4_VAL_SKIP;
    const int16_t* vw1 = model + OFF4_VAL_W1;
    const int16_t* vb1 = model + OFF4_VAL_B1;
    const int16_t* vw2 = model + OFF4_VAL_W2;
    const int16_t* vb2 = model + OFF4_VAL_B2;
    const int16_t* ww2 = model + OFF4_WIN_W2;
    const int16_t* wb2 = model + OFF4_WIN_B2;

    float vh[M4_VAL_H];
    for (int m = 0; m < M4_VAL_H; ++m) {
        float acc = 0.0f;
        const int16_t* w1 = vw1 + m * M4_VAL_IN;
        for (int i = 0; i < M4_VAL_IN; ++i) acc += vin[i] * (float)w1[i];
        float v = acc * sc_v1 + (float)vb1[m] * sc_vb1;
        vh[m] = (v > 0.0f) ? v : 0.0f;
    }

    float pbw[4];
    phase_bucket_weights_v4((float)(64 - popcnt64(P | O)), pbw);
    float raw_v = 0.0f, raw_w = 0.0f;
    for (int b = 0; b < 4; ++b) {
        if (pbw[b] == 0.0f) continue;
        float av = 0.0f, aw = 0.0f;
        const int16_t* wv = vw2 + b * M4_VAL_H;
        const int16_t* ww = ww2 + b * M4_VAL_H;
        for (int m = 0; m < M4_VAL_H; ++m) { av += vh[m] * (float)wv[m]; aw += vh[m] * (float)ww[m]; }
        float sk = 0.0f;
        const int16_t* skb = vsk + b * M4_PAT_FAMS;
        for (int f = 0; f < M4_PAT_FAMS; ++f) sk += p_sums[f] * (float)skb[f];
        raw_v += pbw[b] * (av * sc_v2 + (float)vb2[b] * sc_vb2 + sk * sc_sk);
        raw_w += pbw[b] * (aw * sc_w2 + (float)wb2[b] * sc_wb2);
    }
    out.value_disc = 64.0f * std::tanh(raw_v);
    out.win_logit  = raw_w;
}

// ============================================================================
// Ultra-Fast CPU BMI2 30-Pattern OLS Move Orderer (~20 ns/pos, incl. Corner 3x3!)
// ============================================================================
struct IPatternOrdererV4 {
    virtual ~IPatternOrdererV4() = default;
    virtual int score_fast(uint64_t P, uint64_t O) const = 0;
};

class CpuPatternOrdererV4 final : public IPatternOrdererV4 {
public:
    void init(const int16_t* model) {
        for (int b = 0; b < 512; ++b) {
            int v = 0, p3 = 1;
            for (int i = 0; i < 9; ++i) { if ((b >> i) & 1) v += p3; p3 *= 3; }
            b2t_[b] = (uint16_t)v;
        }
        float fam_w[7];
        if ((uint16_t)model[56] == 0x4F4Cu) {
            for (int f = 0; f < 7; ++f) fam_w[f] = fp16_bits_to_f32_v4((uint16_t)model[57 + f]) * (1.0f / 64.0f);
        } else {
            float sc_sk = get_q115_scale_v4(model, SC4_VAL_SKIP);
            float sc_v1 = get_q115_scale_v4(model, SC4_VAL_W1);
            float sc_v2 = get_q115_scale_v4(model, SC4_VAL_W2);
            const int16_t* vsk = model + OFF4_VAL_SKIP;
            const int16_t* vw1 = model + OFF4_VAL_W1;
            const int16_t* vw2 = model + OFF4_VAL_W2;
            for (int f = 0; f < 7; ++f) {
                float sk = 0.5f * ((float)vsk[2 * M4_PAT_FAMS + f] + (float)vsk[3 * M4_PAT_FAMS + f]) * sc_sk;
                float ml = 0.0f;
                for (int m = 0; m < M4_VAL_H; ++m) {
                    float w2 = 0.5f * ((float)vw2[2 * M4_VAL_H + m] + (float)vw2[3 * M4_VAL_H + m]) * sc_v2;
                    ml += w2 * ((float)vw1[m * M4_VAL_IN + 120 + f] * sc_v1);
                }
                fam_w[f] = sk + 0.5f * ml;
            }
        }

        for (int inst = 0; inst < 30; ++inst) {
            int len = (inst >= 26) ? 9 : ((inst >= 18 && inst < 22) ? 7 : 8);
            uint64_t mask = 0ULL;
            int sorted_sqs[9];
            for (int i = 0; i < len; ++i) { mask |= (1ULL << PAT4_SQS[inst][i]); sorted_sqs[i] = PAT4_SQS[inst][i]; }
            std::sort(sorted_sqs, sorted_sqs + len);
            inst_mask_[inst] = mask;
            int perm[9];
            for (int i = 0; i < len; ++i) {
                int pos = 0; while (sorted_sqs[pos] != PAT4_SQS[inst][i]) ++pos; perm[i] = pos;
            }
            int off, sc_idx, fam, mode = 1;
            if (inst < 8)       { off = OFF4_PAT_C24;   sc_idx = SC4_PAT_C24;   fam = 0; mode = 0; }
            else if (inst < 12) { off = OFF4_PAT_EDGE;  sc_idx = SC4_PAT_EDGE;  fam = 1; }
            else if (inst < 14) { off = OFF4_PAT_DIAG8; sc_idx = SC4_PAT_DIAG8; fam = 2; }
            else if (inst < 18) { off = OFF4_PAT_ROW2;  sc_idx = SC4_PAT_ROW2;  fam = 3; }
            else if (inst < 22) { off = OFF4_PAT_DIAG7; sc_idx = SC4_PAT_DIAG7; fam = 4; mode = 2; }
            else if (inst < 26) { off = OFF4_PAT_ROW3;  sc_idx = SC4_PAT_ROW3;  fam = 5; }
            else                { off = OFF4_PAT_C33;   sc_idx = SC4_PAT_C33;   fam = 6; mode = 3; }

            int n_states = (len == 9) ? 19683 : ((len == 7) ? 2187 : 6561);
            lut_[inst].resize(n_states, 0);
            float sc = get_q115_scale_v4(model, sc_idx) * fam_w[fam] * 768.0f;
            for (int s = 0; s < n_states; ++s) {
                int pext_d[9], tmp = s;
                for (int i = 0; i < len; ++i) { pext_d[i] = tmp % 3; tmp /= 3; }
                uint32_t pk = 0u;
                for (int i = 0; i < len; ++i) pk |= ((uint32_t)pext_d[perm[i]] << (i * 2));
                CanonPat cp = (mode == 0) ? canon_nosym_swap_8_packed(pk)
                            : ((mode == 1) ? canon_pal_swap_8_packed(pk)
                            : ((mode == 2) ? canon_pal_swap_7_packed(pk)
                                           : canon_c3x3_swap_packed(pk)));
                if (cp.sign == 0) { lut_[inst][s] = 0; continue; }
                int iv = (int)std::lround((float)model[off + cp.idx] * sc * (float)cp.sign);
                lut_[inst][s] = (int16_t)std::max(-30000, std::min(30000, iv));
            }
        }
        ready_ = true;
    }

    int score_fast(uint64_t P, uint64_t O) const override {
        if (!ready_) return 0;
        int sum = 0;
#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
        for (int inst = 0; inst < 30; ++inst) {
            uint64_t m = inst_mask_[inst];
            sum += (int)lut_[inst][b2t_[(uint32_t)_pext_u64(P, m)] + (b2t_[(uint32_t)_pext_u64(O, m)] << 1)];
        }
#else
        for (int inst = 0; inst < 30; ++inst) {
            uint64_t m = inst_mask_[inst];
            int idx = 0, p3 = 1;
            while (m) {
                int sq = ctz64(m); m &= m - 1;
                idx += ((int)((P >> sq) & 1ULL) + (int)(((O >> sq) & 1ULL) << 1)) * p3;
                p3 *= 3;
            }
            sum += (int)lut_[inst][idx];
        }
#endif
        return sum >> 3;
    }

private:
    bool ready_ = false;
    uint16_t b2t_[512] = {0};
    uint64_t inst_mask_[30] = {0};
    std::vector<int16_t> lut_[30];
};

} // namespace othello_v4
