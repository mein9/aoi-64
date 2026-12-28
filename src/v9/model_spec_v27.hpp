#pragma once
// ============================================================================
// Aoi-64 V27 ("OX27"): Ray-Green PDE + SWAR-16 + Wave32 1-Ply Epilogue
// ============================================================================
// Compact <= 13.45 KiB Group-32 INT8 weights on disk (<= 32,768 B pre-baked
// FP16 + Green1D + Wave scratch in RDNA4 gfx1201 CU-LDS -> 2 WGs/CU!).
//
// Properties:
//   - H = 16 odd + 16 even (D = 32 = exact 2x16 RDNA4 WMMA!)
//   - R = 8 gated 8-ray prefix-scan channels (3-step Hillis-Steele in Wave32!)
//   - K = 4 damped spherical fixed-point PDE steps with 2 untied stages
//   - Exact rank-1 separable 1D Gaussian Green G1/G2 (0 B 64x64 LUT, exact 2D!)
//   - Parity-block global attention W_g = W_mix[g] + (K_g^T V_g) / 64
//   - Quadrant + adjacent-edge region pooling (D4-equivariant!)
//   - Dual WDL (win_logit = logit(P_win)) + Margin (val_disc) readout
//   - Context-conditioned Policy + exact 1-ply tactical epilogue (15 kin + 5 CF)
//   - 100% exact 8-way D4 equivariance AND exact color-flip symmetry!
// ============================================================================

#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>
#include "swar_feats_v25.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define OX27_HD __host__ __device__ __forceinline__
#else
#define OX27_HD static inline
#endif

namespace othello_v9 {

static constexpr uint32_t MAGIC_AOI64_V27 = 0x3732584Fu; // "OX27"

struct Aoi64V27Layout {
    static constexpr int H        = 16;
    static constexpr int D        = 32; // 2 * H (0..15 odd, 16..31 even)
    static constexpr int R        = 8;  // ray channels per parity/axis-group
    static constexpr int K_STEPS  = 4;  // fixed-point iterations
    static constexpr int N_STAGES = 2;  // untied stages: 0 for steps 0..1, 1 for steps 2..3
    static constexpr int IN_ODD   = 16; // 4 base + 4 G1 + 4 G2 + 4 SWAR tactical odd
    static constexpr int IN_EVEN  = 16; // 5 base + 4 G1 + 4 G2 + 3 SWAR tactical even
    static constexpr int RAY_ODD  = 7 * R; // 56
    static constexpr int RAY_EVEN = 9 * R; // 72
    static constexpr int N_ORBITS = 10;
    static constexpr int N_KIN    = 15;
    static constexpr int N_CF     = 5;
    static constexpr int GROUP_SZ = 32;

    // 1. Stem (2,176 params)
    static constexpr int OFF_W_ODD_IN   = 0;                           // [16 x 32] = 512
    static constexpr int OFF_W_EVEN_IN  = OFF_W_ODD_IN   + 16 * 32;    // [16 x 32] = 512
    static constexpr int OFF_W_PHI_IN   = OFF_W_EVEN_IN  + 16 * 32;    // [16 x 32] = 512
    static constexpr int OFF_BOUND_EVEN = OFF_W_PHI_IN   + 16 * 32;    // [10 x 32] = 320
    static constexpr int OFF_BOUND_PHI  = OFF_BOUND_EVEN + 10 * 32;    // [10 x 32] = 320
    static constexpr int OFF_STAGES     = OFF_BOUND_PHI  + 10 * 32;    // 2,176

    // 2. Per-Stage Ray + Jeffreys Weights (3,472 params x 2 = 6,944 params)
    static constexpr int ST_W_UO_IN     = 0;                           // [4 x 16]  = 64
    static constexpr int ST_W_UO_STATE  = ST_W_UO_IN     + 4 * 16;     // [16 x 16] = 256
    static constexpr int ST_W_UE_IN     = ST_W_UO_STATE  + 16 * 16;    // [5 x 16]  = 80
    static constexpr int ST_W_UE_STATE  = ST_W_UE_IN     + 5 * 16;     // [16 x 16] = 256
    static constexpr int ST_W_GATE_IN   = ST_W_UE_STATE  + 16 * 16;    // [5 x 32]  = 160
    static constexpr int ST_W_GATE_STATE= ST_W_GATE_IN   + 5 * 32;     // [16 x 32] = 512
    static constexpr int ST_W_RAY_ODD   = ST_W_GATE_STATE+ 16 * 32;    // [56 x 16] = 896
    static constexpr int ST_W_RAY_EVEN  = ST_W_RAY_ODD   + 56 * 16;    // [72 x 16] = 1,152
    static constexpr int ST_W_JEF       = ST_W_RAY_EVEN  + 72 * 16;    // [3 x 32]  = 96
    static constexpr int STAGE_STRIDE   = ST_W_JEF       + 3 * 32;     // 3,472

    static constexpr int stage_off(int st) { return OFF_STAGES + st * STAGE_STRIDE; }

    // 3. Shared Parity-Block Attention + Quadrant/Edge Region Pooling (2,176 params)
    static constexpr int OFF_W_VK       = OFF_STAGES + N_STAGES * STAGE_STRIDE; // [2 x 16 x 32] = 1,024
    static constexpr int OFF_W_MIX      = OFF_W_VK   + 2 * 16 * 32;             // [2 x 16 x 16] = 512
    static constexpr int OFF_G_REG      = OFF_W_MIX  + 2 * 16 * 16;             // [4 x 32]      = 128
    static constexpr int OFF_W_REG      = OFF_G_REG  + 4 * 32;                  // [2 x 16 x 16] = 512

    // 4. Dual WDL (win_logit) + Margin (val_disc) Readout (432 params)
    static constexpr int OFF_W_WIN_COLD = OFF_W_REG      + 2 * 16 * 16; // [16]      = 16
    static constexpr int OFF_W_WIN_ORB  = OFF_W_WIN_COLD + 16;          // [10 x 16] = 160
    static constexpr int OFF_W_WIN_OE   = OFF_W_WIN_ORB  + 10 * 16;     // [16]      = 16
    static constexpr int OFF_W_MOM_WIN  = OFF_W_WIN_OE   + 16;          // [16]      = 16
    static constexpr int OFF_W_WIN_HOT  = OFF_W_MOM_WIN  + 16;          // [8]       = 8
    static constexpr int OFF_W_MAR_COLD = OFF_W_WIN_HOT  + 8;           // [16]      = 16
    static constexpr int OFF_W_MAR_ORB  = OFF_W_MAR_COLD + 16;          // [10 x 16] = 160
    static constexpr int OFF_W_MAR_OE   = OFF_W_MAR_ORB  + 10 * 16;     // [16]      = 16
    static constexpr int OFF_W_MOM_MAR  = OFF_W_MAR_OE   + 16;          // [16]      = 16
    static constexpr int OFF_W_MAR_HOT  = OFF_W_MOM_MAR  + 16;          // [8]       = 8

    // 5. Context-Conditioned Policy + 1-Ply Tactical Epilogue (1,186 params)
    static constexpr int OFF_W_POL      = OFF_W_MAR_HOT  + 8;           // [32]          = 32
    static constexpr int OFF_W_BRK      = OFF_W_POL      + 32;          // [32]          = 32
    static constexpr int OFF_W_CTX_POL  = OFF_W_BRK      + 32;          // [3 x 32]      = 96
    static constexpr int OFF_W_CTX_BRK  = OFF_W_CTX_POL  + 3 * 32;      // [3 x 32]      = 96
    static constexpr int OFF_W_KIN_ORB  = OFF_W_CTX_BRK  + 3 * 32;      // [10 x 15]     = 150
    static constexpr int OFF_W_CTX_KIN  = OFF_W_KIN_ORB  + 10 * 15;     // [6 x 15]      = 90
    static constexpr int OFF_W_CF_BASE  = OFF_W_CTX_KIN  + 6 * 15;      // [5 x 32]      = 160
    static constexpr int OFF_W_CF_CTX   = OFF_W_CF_BASE  + 5 * 32;      // [5 x 3 x 32]  = 480
    static constexpr int OFF_B_CF_ORB   = OFF_W_CF_CTX   + 5 * 3 * 32;  // [5 x 10]      = 50
    static constexpr int RAW_PARAMS     = OFF_B_CF_ORB   + 5 * 10;      // 12,914

    static constexpr int TOTAL_PARAMS   = ((RAW_PARAMS + GROUP_SZ - 1) / GROUP_SZ) * GROUP_SZ; // 12,928
    static constexpr int N_GROUPS       = TOTAL_PARAMS / GROUP_SZ;                              // 404
    static constexpr int HEADER_BYTES   = 32;
    static constexpr int FILE_BYTES     = HEADER_BYTES + N_GROUPS * 2 + TOTAL_PARAMS;           // 13,768 B (13.45 KiB!)
    static constexpr int LDS_WEIGHT_BYTES = TOTAL_PARAMS * 2;                                   // 25,856 B pre-baked FP16!
    static constexpr int LDS_GREEN_BYTES  = 2 * 64 * 4;                                         // 512 B (G1_1D + G2_1D FP32)
};

static_assert(Aoi64V27Layout::RAW_PARAMS == 12914, "OX27 RAW_PARAMS mismatch");
static_assert(Aoi64V27Layout::TOTAL_PARAMS == 12928, "OX27 TOTAL_PARAMS mismatch");
static_assert(Aoi64V27Layout::FILE_BYTES == 13768, "OX27 FILE_BYTES mismatch");
static_assert(Aoi64V27Layout::FILE_BYTES < 32665, "OX27 must be <= 31.9 KiB!");

struct Aoi64V27Header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_params;
    uint32_t n_groups;
    float    g1_len;
    float    g2_len;
    uint32_t flags;
    uint32_t reserved;
};
static_assert(sizeof(Aoi64V27Header) == Aoi64V27Layout::HEADER_BYTES, "OX27 header must be 32 B");

// Exact IEEE-754 binary16 <-> binary32 conversion (zero HW dependencies, matches NumPy/PyTorch float16!)
static inline float fp16_bits_to_f32_v27(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t f32_to_fp16_bits_v27(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13);
    return (uint16_t)h;
}

// Separable row-normalized 1D Gaussian Green table G_1D[8][8] (100% D4-equivariant!)
static inline void build_green_1d_v27(float len, float out[8][8]) {
    float inv2l2 = 1.0f / (2.0f * len * len);
    for (int i = 0; i < 8; ++i) {
        float s = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float d = (float)(i - j);
            float w = std::exp(-d * d * inv2l2);
            out[i][j] = w;
            s += w;
        }
        float inv_s = 1.0f / s;
        for (int j = 0; j < 8; ++j) out[i][j] *= inv_s;
    }
}

struct Aoi64V27Model {
    float g1_len = 1.0f;
    float g2_len = 2.5f;
    float g1_1d[8][8]{};
    float g2_1d[8][8]{};
    std::vector<float> w; // exact size TOTAL_PARAMS (12,928)

    void rebuild_green() {
        build_green_1d_v27(g1_len, g1_1d);
        build_green_1d_v27(g2_len, g2_1d);
    }
};

// Group-32 symmetric INT8 quantize + pack to exact 13,768-byte binary buffer
static inline std::vector<uint8_t> pack_model_v27(const float* weights, float g1_len, float g2_len) {
    using L = Aoi64V27Layout;
    std::vector<uint8_t> buf(L::FILE_BYTES, 0);
    Aoi64V27Header hdr{};
    hdr.magic    = MAGIC_AOI64_V27;
    hdr.version  = 1;
    hdr.n_params = L::TOTAL_PARAMS;
    hdr.n_groups = L::N_GROUPS;
    hdr.g1_len   = g1_len;
    hdr.g2_len   = g2_len;
    hdr.flags    = 0;
    hdr.reserved = 0;
    std::memcpy(buf.data(), &hdr, sizeof(hdr));

    uint16_t* scales = reinterpret_cast<uint16_t*>(buf.data() + L::HEADER_BYTES);
    int8_t*   qdata  = reinterpret_cast<int8_t*>(buf.data() + L::HEADER_BYTES + L::N_GROUPS * 2);

    for (int g = 0; g < L::N_GROUPS; ++g) {
        int base = g * L::GROUP_SZ;
        float mx = 0.0f;
        for (int k = 0; k < L::GROUP_SZ; ++k) {
            int idx = base + k;
            float v = (idx < L::RAW_PARAMS) ? weights[idx] : 0.0f;
            float av = std::fabs(v);
            if (av > mx) mx = av;
        }
        float sc_f = (mx > 1e-8f) ? (mx / 127.0f) : 0.0f;
        uint16_t sc_h = f32_to_fp16_bits_v27(sc_f);
        scales[g] = sc_h;
        float sc_dec = fp16_bits_to_f32_v27(sc_h);
        float inv_sc = (sc_dec > 0.0f) ? (1.0f / sc_dec) : 0.0f;
        for (int k = 0; k < L::GROUP_SZ; ++k) {
            int idx = base + k;
            float v = (idx < L::RAW_PARAMS) ? weights[idx] : 0.0f;
            int q = (int)std::lrintf(v * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qdata[base + k] = (int8_t)q;
        }
    }
    return buf;
}

static inline bool unpack_model_v27(const uint8_t* data, size_t nbytes, Aoi64V27Model& out) {
    using L = Aoi64V27Layout;
    if (nbytes < (size_t)L::FILE_BYTES) return false;
    Aoi64V27Header hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.magic != MAGIC_AOI64_V27 || hdr.n_params != (uint32_t)L::TOTAL_PARAMS || hdr.n_groups != (uint32_t)L::N_GROUPS) {
        return false;
    }
    if (!(hdr.g1_len > 0.0f && hdr.g2_len > 0.0f)) return false;
    out.g1_len = hdr.g1_len;
    out.g2_len = hdr.g2_len;
    out.rebuild_green();
    out.w.assign(L::TOTAL_PARAMS, 0.0f);

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(data + L::HEADER_BYTES);
    const int8_t*   qdata  = reinterpret_cast<const int8_t*>(data + L::HEADER_BYTES + L::N_GROUPS * 2);
    for (int g = 0; g < L::N_GROUPS; ++g) {
        float sc = fp16_bits_to_f32_v27(scales[g]);
        int base = g * L::GROUP_SZ;
        for (int k = 0; k < L::GROUP_SZ; ++k) {
            out.w[base + k] = (float)qdata[base + k] * sc;
        }
    }
    return true;
}

static inline bool save_model_file_v27(const std::string& path, const float* weights, float g1_len, float g2_len) {
    auto buf = pack_model_v27(weights, g1_len, g2_len);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(buf.data(), 1, buf.size(), f) == buf.size());
    std::fclose(f);
    return ok;
}

static inline bool load_model_file_v27(const std::string& path, Aoi64V27Model& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < (long)Aoi64V27Layout::FILE_BYTES) { std::fclose(f); return false; }
    std::vector<uint8_t> buf((size_t)sz);
    bool ok = (std::fread(buf.data(), 1, (size_t)sz, f) == (size_t)sz);
    std::fclose(f);
    if (!ok) return false;
    return unpack_model_v27(buf.data(), buf.size(), out);
}

// ============================================================================
// Shared Geometry Tables & Bitboard Helpers (Host + Device)
// ============================================================================
namespace ox27_detail {

// 10 unique D4 orbits on an 8x8 board (100% D4-invariant!)
OX27_HD int sq_orbit(int sq) {
    int r = sq >> 3, c = sq & 7;
    int rr = (r < 7 - r) ? r : (7 - r);
    int cc = (c < 7 - c) ? c : (7 - c);
    int a = (rr < cc) ? rr : cc;
    int b = (rr < cc) ? cc : rr;
    return a * 4 - (a * (a > 0 ? a - 1 : 0)) / 2 + (b - a);
}

// Quadrant index: 0=TL(r<4,c<4), 1=TR(r<4,c>=4), 2=BR(r>=4,c>=4), 3=BL(r>=4,c<4); opp = q ^ 2
OX27_HD int sq_quad(int sq) {
    int r = sq >> 3, c = sq & 7;
    if (r < 4) return (c < 4) ? 0 : 1;
    return (c >= 4) ? 2 : 3;
}

// Exact count of 4-connected odd-sized empty pockets + bitmask of squares in odd pockets
OX27_HD uint64_t odd_pockets_info(uint64_t empty, int& out_odd_count) {
    using namespace swar_v25_detail;
    uint64_t rem = empty;
    uint64_t odd_mask = 0ULL;
    int odd_cnt = 0;
    while (rem) {
        uint64_t comp = rem & (~rem + 1ULL);
        while (true) {
            uint64_t exp = ((comp & NOT_H_BB) << 1) | ((comp & NOT_A_BB) >> 1) | (comp << 8) | (comp >> 8);
            uint64_t nxt = comp | (exp & empty);
            if (nxt == comp) break;
            comp = nxt;
        }
        if (popcnt64(comp) & 1) {
            odd_mask |= comp;
            odd_cnt++;
        }
        rem &= ~comp;
    }
    out_odd_count = odd_cnt;
    return odd_mask;
}

// Edge-wedge legal moves: legal moves on an edge sandwiched between two opponent discs on that edge
OX27_HD uint64_t edge_wedge_leg(uint64_t leg, uint64_t opp) {
    constexpr uint64_t HE_MASK = 0x7E0000000000007EULL;
    constexpr uint64_t VE_MASK = 0x0081818181818100ULL;
    uint64_t he = ((opp << 1) & (opp >> 1)) & HE_MASK;
    uint64_t ve = ((opp << 8) & (opp >> 8)) & VE_MASK;
    return leg & (he | ve);
}

// Corner-giveaway bitmask: legal moves for `mover` that grant `other` a NEW corner move
OX27_HD uint64_t cgive_new_mask(uint64_t mover, uint64_t other, uint64_t emp, uint64_t leg_mover, uint64_t leg_other_now) {
    using namespace swar_v25_detail;
    uint64_t cand_base = emp & CORNERS_BB & ~leg_other_now;
    if (!cand_base) return 0ULL;
    uint64_t out = 0ULL;
    uint64_t it = leg_mover;
    while (it) {
        int sq = ctz64(it);
        it &= it - 1;
        uint64_t mv = 1ULL << sq;
        uint64_t cand = cand_base & ~mv;
        if (!cand) continue;
        uint64_t fl = calc_flip(mover, other, sq);
        uint64_t nm = mover | mv | fl;
        uint64_t no = other ^ fl;
        uint64_t n_other_leg = legal_moves(no, nm);
        if (n_other_leg & cand) out |= mv;
    }
    return out;
}

// Flip bitboard + count of distinct axes (0..4) that flipped
OX27_HD uint64_t calc_flip_with_axes(uint64_t P, uint64_t O, int sq, int& out_axes) {
    const uint64_t bit = 1ULL << sq;
    const uint64_t oh = O & 0x7E7E7E7E7E7E7E7EULL;
    const uint64_t ov = O & 0x00FFFFFFFFFFFF00ULL;
    const uint64_t od = O & 0x007E7E7E7E7E7E00ULL;
    uint64_t fl = 0ULL;
    int ax = 0;

    // Horizontal (+1 / -1)
    {
        uint64_t f = 0ULL, t, o2;
        o2 = oh & (oh << 1);
        t = (bit << 1) & oh; t |= (t << 1) & oh; t |= (t << 2) & o2; t |= (t << 2) & o2;
        if ((t << 1) & P) f |= t;
        o2 = oh & (oh >> 1);
        t = (bit >> 1) & oh; t |= (t >> 1) & oh; t |= (t >> 2) & o2; t |= (t >> 2) & o2;
        if ((t >> 1) & P) f |= t;
        if (f) { fl |= f; ax++; }
    }
    // Vertical (+8 / -8)
    {
        uint64_t f = 0ULL, t, o2;
        o2 = ov & (ov << 8);
        t = (bit << 8) & ov; t |= (t << 8) & ov; t |= (t << 16) & o2; t |= (t << 16) & o2;
        if ((t << 8) & P) f |= t;
        o2 = ov & (ov >> 8);
        t = (bit >> 8) & ov; t |= (t >> 8) & ov; t |= (t >> 16) & o2; t |= (t >> 16) & o2;
        if ((t >> 8) & P) f |= t;
        if (f) { fl |= f; ax++; }
    }
    // Diag1 (+9 / -9)
    {
        uint64_t f = 0ULL, t, o2;
        o2 = od & (od << 9);
        t = (bit << 9) & od; t |= (t << 9) & od; t |= (t << 18) & o2; t |= (t << 18) & o2;
        if ((t << 9) & P) f |= t;
        o2 = od & (od >> 9);
        t = (bit >> 9) & od; t |= (t >> 9) & od; t |= (t >> 18) & o2; t |= (t >> 18) & o2;
        if ((t >> 9) & P) f |= t;
        if (f) { fl |= f; ax++; }
    }
    // Diag2 (+7 / -7)
    {
        uint64_t f = 0ULL, t, o2;
        o2 = od & (od << 7);
        t = (bit << 7) & od; t |= (t << 7) & od; t |= (t << 14) & o2; t |= (t << 14) & o2;
        if ((t << 7) & P) f |= t;
        o2 = od & (od >> 7);
        t = (bit >> 7) & od; t |= (t >> 7) & od; t |= (t >> 14) & o2; t |= (t >> 14) & o2;
        if ((t >> 7) & P) f |= t;
        if (f) { fl |= f; ax++; }
    }
    out_axes = ax;
    return fl;
}

// Check if newly played disc at `mv` can be immediately recaptured by opponent `ca` on any of 4 axes
OX27_HD bool is_recapturable(uint64_t mv, uint64_t cb, uint64_t ca, uint64_t emp_post) {
    using namespace swar_v25_detail;
    const uint64_t lm[4] = { NOT_H_BB, NOT_A_BB, ~0ULL, NOT_H_BB };
    const uint64_t rm[4] = { NOT_A_BB, NOT_H_BB, ~0ULL, NOT_A_BB };
    const int      dl[4] = { 1, 7, 8, 9 };
    for (int d = 0; d < 4; ++d) {
        uint64_t rl = mv, rr = mv;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            rl |= ((rl & lm[d]) << dl[d]) & cb;
            rr |= ((rr & rm[d]) >> dl[d]) & cb;
        }
        uint64_t bl = ((rl & lm[d]) << dl[d]) & ~cb;
        uint64_t br = ((rr & rm[d]) >> dl[d]) & ~cb;
        if (((bl & ca) && (br & emp_post)) || ((bl & emp_post) && (br & ca))) return true;
    }
    return false;
}

OX27_HD float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

} // namespace ox27_detail

// ============================================================================
// Exact CPU Reference Forward Pass (100% D4-equivariant, matches GPU & PyTorch!)
// ============================================================================
static inline void cpu_eval_dual_v27(
    const Aoi64V27Model& m,
    uint64_t P,
    uint64_t O,
    float& out_val_disc,
    float& out_win_logit,
    float out_pol[64]
) {
    using L = Aoi64V27Layout;
    using namespace swar_v25_detail;
    using namespace ox27_detail;

    const float* W = m.w.data();
    const uint64_t emp    = ~(P | O);
    const uint64_t us     = legal_moves(P, O);
    const uint64_t them   = legal_moves(O, P);
    const uint64_t near_e = adj8(emp);
    const uint64_t fr_p   = P & near_e;
    const uint64_t fr_o   = O & near_e;
    const uint64_t st_p   = stable_discs_2d(P);
    const uint64_t st_o   = stable_discs_2d(O);
    const uint64_t bad_xc = bad_xc_mask(emp);
    const uint64_t wdg_p  = edge_wedge_leg(us, O);
    const uint64_t wdg_o  = edge_wedge_leg(them, P);
    int odd_pockets = 0;
    const uint64_t odd_p_mask = odd_pockets_info(emp, odd_pockets);

    const int base_st_p = popcnt64(st_p);
    const int base_st_o = popcnt64(st_o);

    // 1. Base odd [64][4] & even [64][5] + SWAR tactical channels
    float odd_base[64][4]{};
    float even_base[64][5]{};
    float odd_in[64][16]{};
    float even_in[64][16]{};

    for (int sq = 0; sq < 64; ++sq) {
        uint64_t bit = 1ULL << sq;
        float is_p  = (P & bit) ? 1.0f : 0.0f;
        float is_o  = (O & bit) ? 1.0f : 0.0f;
        float is_lp = (us & bit) ? 1.0f : 0.0f;
        float is_lo = (them & bit) ? 1.0f : 0.0f;
        float is_fp = (fr_p & bit) ? 1.0f : 0.0f;
        float is_fo = (fr_o & bit) ? 1.0f : 0.0f;
        float is_sp = (st_p & bit) ? 1.0f : 0.0f;
        float is_so = (st_o & bit) ? 1.0f : 0.0f;

        odd_base[sq][0] = is_p - is_o;
        odd_base[sq][1] = is_lp - is_lo;
        odd_base[sq][2] = is_sp - is_so;
        odd_base[sq][3] = is_fp - is_fo;

        even_base[sq][0] = (emp & bit) ? 1.0f : 0.0f;
        even_base[sq][1] = is_lp + is_lo;
        even_base[sq][2] = is_lp * is_lo;
        even_base[sq][3] = (odd_p_mask & bit) ? 1.0f : 0.0f;
        even_base[sq][4] = 1.0f;

        for (int k = 0; k < 4; ++k) odd_in[sq][k] = odd_base[sq][k];
        for (int k = 0; k < 5; ++k) even_in[sq][k] = even_base[sq][k];

        float fl_p = 0.0f, sg_p = 0.0f, pass_p = 0.0f;
        if (us & bit) {
            uint64_t fl = calc_flip(P, O, sq);
            uint64_t P1 = P | fl | bit, O1 = O ^ fl;
            fl_p   = (float)popcnt64(fl) * (1.0f / 16.0f);
            sg_p   = (float)(popcnt64(stable_discs_2d(P1)) - base_st_p) * (1.0f / 8.0f);
            pass_p = (legal_moves(O1, P1) == 0ULL) ? 1.0f : 0.0f;
        }
        float fl_o = 0.0f, sg_o = 0.0f, pass_o = 0.0f;
        if (them & bit) {
            uint64_t fl = calc_flip(O, P, sq);
            uint64_t O1 = O | fl | bit, P1 = P ^ fl;
            fl_o   = (float)popcnt64(fl) * (1.0f / 16.0f);
            sg_o   = (float)(popcnt64(stable_discs_2d(O1)) - base_st_o) * (1.0f / 8.0f);
            pass_o = (legal_moves(P1, O1) == 0ULL) ? 1.0f : 0.0f;
        }
        float wp = (wdg_p & bit) ? 1.0f : 0.0f;
        float wo = (wdg_o & bit) ? 1.0f : 0.0f;

        odd_in[sq][12]  = wp - wo;
        odd_in[sq][13]  = fl_p - fl_o;
        odd_in[sq][14]  = sg_p - sg_o;
        odd_in[sq][15]  = pass_p - pass_o;

        even_in[sq][13] = (bad_xc & bit) ? 1.0f : 0.0f;
        even_in[sq][14] = wp + wo;
        even_in[sq][15] = fl_p + fl_o;
    }

    // 2. Separable 1D Gaussian Green G1 & G2 on odd_base[0..3] and even_base[0..3]
    auto apply_green = [&](const float g1d[8][8], const float src[64][4], int stride_src, int out_off, float dst[64][16]) {
        float tmp[8][8][4]{};
        // Row pass
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    float w = g1d[c][k];
                    const float* s = reinterpret_cast<const float*>(src) + (r * 8 + k) * stride_src;
                    a0 += w * s[0]; a1 += w * s[1]; a2 += w * s[2]; a3 += w * s[3];
                }
                tmp[r][c][0] = a0; tmp[r][c][1] = a1; tmp[r][c][2] = a2; tmp[r][c][3] = a3;
            }
        }
        // Col pass
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    float w = g1d[r][k];
                    a0 += w * tmp[k][c][0]; a1 += w * tmp[k][c][1];
                    a2 += w * tmp[k][c][2]; a3 += w * tmp[k][c][3];
                }
                int sq = r * 8 + c;
                dst[sq][out_off + 0] = a0; dst[sq][out_off + 1] = a1;
                dst[sq][out_off + 2] = a2; dst[sq][out_off + 3] = a3;
            }
        }
    };
    apply_green(m.g1_1d, odd_base,  4, 4, odd_in);
    apply_green(m.g2_1d, odd_base,  4, 8, odd_in);
    apply_green(m.g1_1d, reinterpret_cast<const float(*)[4]>(even_base), 5, 5, even_in);
    apply_green(m.g2_1d, reinterpret_cast<const float(*)[4]>(even_base), 5, 9, even_in);

    // 3. Stem projections: psi[64][32], source[64][32], phi[64][32]
    float psi[64][32]{};
    float src[64][32]{};
    float phi[64][32]{};

    const float* w_odd_in   = W + L::OFF_W_ODD_IN;
    const float* w_even_in  = W + L::OFF_W_EVEN_IN;
    const float* w_phi_in   = W + L::OFF_W_PHI_IN;
    const float* bound_even = W + L::OFF_BOUND_EVEN;
    const float* bound_phi  = W + L::OFF_BOUND_PHI;

    for (int sq = 0; sq < 64; ++sq) {
        int orb = sq_orbit(sq);
        for (int j = 0; j < 16; ++j) {
            float po = 0.0f, so = 0.0f, pe = 0.0f, se = 0.0f;
            float ph0 = 0.0f, ph1 = 0.0f;
            for (int k = 0; k < 16; ++k) {
                float xo = odd_in[sq][k];
                float xe = even_in[sq][k];
                po  += xo * w_odd_in[k * 32 + j];
                so  += xo * w_odd_in[k * 32 + 16 + j];
                pe  += xe * w_even_in[k * 32 + j];
                se  += xe * w_even_in[k * 32 + 16 + j];
                ph0 += xe * w_phi_in[k * 32 + j];
                ph1 += xe * w_phi_in[k * 32 + 16 + j];
            }
            psi[sq][j]      = po;
            src[sq][j]      = so;
            psi[sq][16 + j] = pe + bound_even[orb * 32 + j];
            src[sq][16 + j] = se + bound_even[orb * 32 + 16 + j];
            phi[sq][j]      = ph0 + bound_phi[orb * 32 + j];
            phi[sq][16 + j] = ph1 + bound_phi[orb * 32 + 16 + j];
        }
    }

    // 4. K = 4 Damped Spherical Fixed-Point PDE Steps (2 untied stages)
    static constexpr int DR[4] = { 1, 0, 1,  1 };
    static constexpr int DC[4] = { 0, 1, 1, -1 };
    static constexpr int Q_IN[4][4]  = { {0,1,8,9}, {6,7,14,15}, {54,55,62,63}, {48,49,56,57} };
    static constexpr int Q_OUT[4][5] = { {2,10,16,17,18}, {5,13,21,22,23}, {45,46,47,53,61}, {40,41,42,50,58} };
    static constexpr int EDGES[4][8] = {
        {0,1,2,3,4,5,6,7}, {7,15,23,31,39,47,55,63}, {56,57,58,59,60,61,62,63}, {0,8,16,24,32,40,48,56}
    };
    static constexpr int Q_ADJ_E[4][2] = { {0, 3}, {0, 1}, {2, 1}, {2, 3} };

    const float* w_vk  = W + L::OFF_W_VK;
    const float* w_mix = W + L::OFF_W_MIX;
    const float* g_reg = W + L::OFF_G_REG;
    const float* w_reg = W + L::OFF_W_REG;

    for (int step = 0; step < L::K_STEPS; ++step) {
        int st = step >> 1; // 0 for steps 0..1, 1 for steps 2..3
        int sb = L::stage_off(st);
        const float* w_uo_in = W + sb + L::ST_W_UO_IN;
        const float* w_uo_st = W + sb + L::ST_W_UO_STATE;
        const float* w_ue_in = W + sb + L::ST_W_UE_IN;
        const float* w_ue_st = W + sb + L::ST_W_UE_STATE;
        const float* w_gt_in = W + sb + L::ST_W_GATE_IN;
        const float* w_gt_st = W + sb + L::ST_W_GATE_STATE;
        const float* w_ro    = W + sb + L::ST_W_RAY_ODD;
        const float* w_re    = W + sb + L::ST_W_RAY_EVEN;
        const float* w_jef   = W + sb + L::ST_W_JEF;

        // 4a. Per-square gated ray write/keep
        float wr[64][2][2][8];
        float kp[64][2][2][8];
        for (int sq = 0; sq < 64; ++sq) {
            float uo[16]{}, ue[16]{}, gt[32]{};
            for (int k = 0; k < 4; ++k) for (int j = 0; j < 16; ++j) uo[j] += odd_base[sq][k]  * w_uo_in[k * 16 + j];
            for (int k = 0; k < 16; ++k) for (int j = 0; j < 16; ++j) uo[j] += psi[sq][k]      * w_uo_st[k * 16 + j];
            for (int k = 0; k < 5; ++k) for (int j = 0; j < 16; ++j) ue[j] += even_base[sq][k] * w_ue_in[k * 16 + j];
            for (int k = 0; k < 16; ++k) for (int j = 0; j < 16; ++j) ue[j] += psi[sq][16 + k] * w_ue_st[k * 16 + j];
            for (int k = 0; k < 5; ++k) for (int j = 0; j < 32; ++j) gt[j] += even_base[sq][k] * w_gt_in[k * 32 + j];
            for (int k = 0; k < 16; ++k) for (int j = 0; j < 32; ++j) gt[j] += psi[sq][16 + k] * w_gt_st[k * 32 + j];
            for (int g = 0; g < 2; ++g) {
                for (int p = 0; p < 2; ++p) {
                    const float* up = (p == 0) ? uo : ue;
                    for (int j = 0; j < 8; ++j) {
                        float a = sigmoid_f(gt[(2 * g + p) * 8 + j]);
                        wr[sq][g][p][j] = a * std::tanh(up[g * 8 + j]);
                        kp[sq][g][p][j] = 1.0f - a;
                    }
                }
            }
        }

        // 4b. 4-Axis (8-Ray) Bidirectional Prefix Scan -> fo[64][56], fe[64][72]
        float fo[64][56]{};
        float fe[64][72]{};
        float first_ax[64][2][8]{};
        float straight_o[64][8]{};

        for (int axis = 0; axis < 4; ++axis) {
            int g = axis >> 1;
            int dr = DR[axis], dc = DC[axis];
            float l[64][2][8]{};
            float r[64][2][8]{};

            // Forward pass (increasing sq)
            for (int sq = 0; sq < 64; ++sq) {
                int pr = (sq >> 3) - dr, pc = (sq & 7) - dc;
                bool has_p = (pr >= 0 && pr < 8 && pc >= 0 && pc < 8);
                int psq = has_p ? (pr * 8 + pc) : -1;
                for (int p = 0; p < 2; ++p) {
                    for (int j = 0; j < 8; ++j) {
                        float prev = has_p ? l[psq][p][j] : 0.0f;
                        l[sq][p][j] = wr[sq][g][p][j] + kp[sq][g][p][j] * prev;
                    }
                }
            }
            // Reverse pass (decreasing sq) + accumulate D4-equivariant bilinear ray features
            for (int sq = 63; sq >= 0; --sq) {
                int nr = (sq >> 3) + dr, nc = (sq & 7) + dc;
                bool has_n = (nr >= 0 && nr < 8 && nc >= 0 && nc < 8);
                int nsq = has_n ? (nr * 8 + nc) : -1;
                for (int p = 0; p < 2; ++p) {
                    for (int j = 0; j < 8; ++j) {
                        float prev = has_n ? r[nsq][p][j] : 0.0f;
                        r[sq][p][j] = wr[sq][g][p][j] + kp[sq][g][p][j] * prev;
                    }
                }
                for (int j = 0; j < 8; ++j) {
                    float lo = l[sq][0][j], le = l[sq][1][j];
                    float ro = r[sq][0][j], re = r[sq][1][j];
                    int t = g * 8 + j;
                    fo[sq][t]      += 0.5f * (lo + ro);
                    fo[sq][t + 16] += 0.5f * (lo * re + ro * le);
                    fe[sq][t]      += 0.5f * (le + re);
                    fe[sq][t + 16] += 0.5f * (le * re);
                    fe[sq][t + 32] += 0.5f * (lo * ro);
                    float a = std::tanh(lo + ro);
                    float b = std::tanh(le + re);
                    if ((axis & 1) == 0) {
                        first_ax[sq][0][j] = a;
                        first_ax[sq][1][j] = b;
                    } else {
                        float c = first_ax[sq][0][j], d = first_ax[sq][1][j];
                        fo[sq][t + 32] = c * b + a * d;
                        fe[sq][t + 48] = d * b;
                        if (g == 0) {
                            straight_o[sq][j] = c + a;
                        } else {
                            fo[sq][48 + j] = straight_o[sq][j] * fe[sq][56 + j] + (c + a) * fe[sq][48 + j];
                            fe[sq][64 + j] = fe[sq][48 + j] * fe[sq][56 + j];
                        }
                    }
                }
            }
        }

        // 4c. Parity-Block Global Attention: W_g = W_mix[g] + (K_g^T V_g) / 64, attn_g = psi_g @ W_g
        float attn[64][32]{};
        for (int g = 0; g < 2; ++g) {
            const float* vk_g  = w_vk  + g * (16 * 32);
            const float* mix_g = w_mix + g * (16 * 16);
            float Vg[64][16]{}, Kg[64][16]{};
            for (int sq = 0; sq < 64; ++sq) {
                for (int j = 0; j < 16; ++j) {
                    float sv = 0.0f, sk = 0.0f;
                    for (int k = 0; k < 16; ++k) {
                        float pv = psi[sq][g * 16 + k];
                        sv += pv * vk_g[k * 32 + j];
                        sk += pv * vk_g[k * 32 + 16 + j];
                    }
                    Vg[sq][j] = sv;
                    Kg[sq][j] = sk;
                }
            }
            float Wg[16][16]{};
            for (int i = 0; i < 16; ++i) {
                for (int j = 0; j < 16; ++j) {
                    float acc = 0.0f;
                    for (int sq = 0; sq < 64; ++sq) acc += Kg[sq][i] * Vg[sq][j];
                    Wg[i][j] = mix_g[i * 16 + j] + acc * (1.0f / 64.0f);
                }
            }
            for (int sq = 0; sq < 64; ++sq) {
                for (int j = 0; j < 16; ++j) {
                    float acc = 0.0f;
                    for (int k = 0; k < 16; ++k) acc += psi[sq][g * 16 + k] * Wg[k][j];
                    attn[sq][g * 16 + j] = acc;
                }
            }
        }

        // 4d. Quadrant + Adjacent-Edge Region Pooling
        float q_in[4][32]{}, q_out[4][32]{}, ed[4][32]{}, reg_q[4][32]{};
        for (int q = 0; q < 4; ++q) {
            for (int i = 0; i < 4; ++i) for (int c = 0; c < 32; ++c) q_in[q][c]  += psi[Q_IN[q][i]][c]  * 0.25f;
            for (int i = 0; i < 5; ++i) for (int c = 0; c < 32; ++c) q_out[q][c] += psi[Q_OUT[q][i]][c] * 0.20f;
            for (int i = 0; i < 8; ++i) for (int c = 0; c < 32; ++c) ed[q][c]    += psi[EDGES[q][i]][c] * 0.125f;
        }
        for (int q = 0; q < 4; ++q) {
            float rctx[32];
            int e0 = Q_ADJ_E[q][0], e1 = Q_ADJ_E[q][1];
            for (int c = 0; c < 32; ++c) {
                rctx[c] = g_reg[0 * 32 + c] * q_in[q][c]
                        + g_reg[1 * 32 + c] * q_out[q][c]
                        + g_reg[2 * 32 + c] * (0.5f * (ed[e0][c] + ed[e1][c]))
                        + g_reg[3 * 32 + c] * q_in[q ^ 2][c];
            }
            for (int g = 0; g < 2; ++g) {
                const float* wr_g = w_reg + g * (16 * 16);
                for (int j = 0; j < 16; ++j) {
                    float acc = 0.0f;
                    for (int k = 0; k < 16; ++k) acc += rctx[g * 16 + k] * wr_g[k * 16 + j];
                    reg_q[q][g * 16 + j] = acc;
                }
            }
        }

        // 4e. Ray projection + Jeffreys damped spherical fixed-point update
        for (int sq = 0; sq < 64; ++sq) {
            int q = sq_quad(sq);
            float ray_sq[32];
            for (int j = 0; j < 16; ++j) {
                float ao = 0.0f, ae = 0.0f;
                for (int k = 0; k < 56; ++k) ao += fo[sq][k] * w_ro[k * 16 + j];
                for (int k = 0; k < 72; ++k) ae += fe[sq][k] * w_re[k * 16 + j];
                ray_sq[j]      = ao;
                ray_sq[16 + j] = ae;
            }
            for (int c = 0; c < 32; ++c) {
                float old = psi[sq][c];
                float z = src[sq][c] + ray_sq[c] + phi[sq][c] * old + attn[sq][c] + reg_q[q][c];
                float tgt = z / std::sqrt(1.0f + z * z);
                float dpsi = tgt - old;
                float a = sigmoid_f(w_jef[0 * 32 + c] + w_jef[1 * 32 + c] * (old * old) + w_jef[2 * 32 + c] * (dpsi * dpsi));
                psi[sq][c] = old + a * dpsi;
            }
        }
    }

    // 5. Dual Value (WDL win_logit) + Margin (val_disc) Readout
    const int tot_emp = popcnt64(emp);
    const float p_end = std::max(0.0f, std::min(1.0f, (30.0f - (float)tot_emp) * (1.0f / 26.0f)));
    const float parity_sign = (tot_emp & 1) ? 1.0f : -1.0f;
    const uint64_t cg_own = cgive_new_mask(P, O, emp, us, them);
    const uint64_t cg_opp = cgive_new_mask(O, P, emp, them, us);

    const float m8[8] = {
        (float)(popcnt64(us) - popcnt64(them)) * (1.0f / 16.0f),
        (float)(popcnt64(us & ~bad_xc) - popcnt64(them & ~bad_xc)) * (1.0f / 16.0f),
        (float)(popcnt64(adj8(O) & emp) - popcnt64(adj8(P) & emp)) * (1.0f / 16.0f),
        (float)(base_st_p - base_st_o) * (1.0f / 16.0f),
        (float)(popcnt64(fr_p) - popcnt64(fr_o)) * (1.0f / 16.0f),
        (float)(popcnt64(wdg_p) - popcnt64(wdg_o)) * 0.25f,
        (float)(popcnt64(cg_opp) - popcnt64(cg_own)) * 0.25f,
        (float)(popcnt64(P & CORNERS_BB) - popcnt64(O & CORNERS_BB)) * 0.25f,
    };

    const float* w_win_cold = W + L::OFF_W_WIN_COLD;
    const float* w_win_orb  = W + L::OFF_W_WIN_ORB;
    const float* w_win_oe   = W + L::OFF_W_WIN_OE;
    const float* w_mom_win  = W + L::OFF_W_MOM_WIN;
    const float* w_win_hot  = W + L::OFF_W_WIN_HOT;

    const float* w_mar_cold = W + L::OFF_W_MAR_COLD;
    const float* w_mar_orb  = W + L::OFF_W_MAR_ORB;
    const float* w_mar_oe   = W + L::OFF_W_MAR_OE;
    const float* w_mom_mar  = W + L::OFF_W_MOM_MAR;
    const float* w_mar_hot  = W + L::OFF_W_MAR_HOT;

    float v_cold = 0.0f, m_cold = 0.0f;
    for (int sq = 0; sq < 64; ++sq) {
        int orb = sq_orbit(sq);
        const float* wo_orb = w_win_orb + orb * 16;
        const float* wm_orb = w_mar_orb + orb * 16;
        for (int j = 0; j < 16; ++j) {
            float po = psi[sq][j];
            float pe = psi[sq][16 + j];
            v_cold += po * (w_win_cold[j] + wo_orb[j] + pe * w_win_oe[j]);
            m_cold += po * (w_mar_cold[j] + wm_orb[j] + pe * w_mar_oe[j]);
        }
    }
    for (int k = 0; k < 8; ++k) {
        v_cold += m8[k] * (w_mom_win[k] + p_end * w_mom_win[8 + k]);
        m_cold += m8[k] * (w_mom_mar[k] + p_end * w_mom_mar[8 + k]);
    }

    const bool both_mobile = (us != 0ULL && them != 0ULL);
    const float all_even  = (tot_emp > 0 && odd_pockets == 0) ? 1.0f : 0.0f;
    const float one_odd   = (odd_pockets == 1) ? 1.0f : 0.0f;
    const float multi_odd = (odd_pockets >= 2) ? ((float)std::min(odd_pockets, 4) * 0.25f) : 0.0f;
    const float tau[8] = {
        1.0f, p_end, parity_sign * p_end, all_even * p_end, one_odd * p_end, multi_odd * p_end,
        (float)popcnt64((us | them) & CORNERS_BB) * 0.25f,
        (float)popcnt64(us & them) * 0.125f,
    };
    float win_hot = 0.0f, mar_hot = 0.0f;
    for (int k = 0; k < 8; ++k) { win_hot += tau[k] * w_win_hot[k]; mar_hot += tau[k] * w_mar_hot[k]; }

    const float v_raw = v_cold + (both_mobile ? win_hot : 0.0f);
    out_win_logit = 2.0f * v_raw; // tanh(0.5 * out_win_logit) == tanh(v_raw)
    out_val_disc  = m_cold + (both_mobile ? 6.0f * std::tanh(mar_hot) : 0.0f);

    if (!out_pol) return;

    // 6. Context-Conditioned Policy + 1-Ply Tactical Epilogue
    const float val_tanh = std::tanh(v_raw);
    const float mob_us = (float)popcnt64(us), mob_them = (float)popcnt64(them);
    const float mob_asym = (mob_us - mob_them) / (mob_us + mob_them + 1.0f);
    const float ctx[6] = {
        2.0f * p_end - 1.0f,
        val_tanh,
        mob_asym,
        1.0f - 2.0f * (val_tanh * val_tanh),
        parity_sign * p_end,
        (all_even - one_odd) * p_end,
    };

    const float* w_pol     = W + L::OFF_W_POL;
    const float* w_brk     = W + L::OFF_W_BRK;
    const float* w_ctx_pol = W + L::OFF_W_CTX_POL;
    const float* w_ctx_brk = W + L::OFF_W_CTX_BRK;
    const float* w_kin_orb = W + L::OFF_W_KIN_ORB;
    const float* w_ctx_kin = W + L::OFF_W_CTX_KIN;
    const float* w_cf_base = W + L::OFF_W_CF_BASE;
    const float* w_cf_ctx  = W + L::OFF_W_CF_CTX;
    const float* b_cf_orb  = W + L::OFF_B_CF_ORB;

    float w_pol_eff[32], w_brk_eff[32];
    for (int j = 0; j < 32; ++j) {
        w_pol_eff[j] = w_pol[j] + ctx[0] * w_ctx_pol[0 * 32 + j] + ctx[1] * w_ctx_pol[1 * 32 + j] + ctx[2] * w_ctx_pol[2 * 32 + j];
        w_brk_eff[j] = w_brk[j] + ctx[0] * w_ctx_brk[0 * 32 + j] + ctx[1] * w_ctx_brk[1 * 32 + j] + ctx[2] * w_ctx_brk[2 * 32 + j];
    }
    float kin_ctx_delta[15]{};
    for (int k = 0; k < 15; ++k) {
        float acc = 0.0f;
        for (int c = 0; c < 6; ++c) acc += ctx[c] * w_ctx_kin[c * 15 + k];
        kin_ctx_delta[k] = acc;
    }

    float q_scalar[64];
    float cf[5][64];
    float w_cf_eff[5][32];
    for (int j = 0; j < 5; ++j) {
        for (int c = 0; c < 32; ++c) {
            w_cf_eff[j][c] = w_cf_base[j * 32 + c]
                + ctx[0] * w_cf_ctx[(j * 3 + 0) * 32 + c]
                + ctx[1] * w_cf_ctx[(j * 3 + 1) * 32 + c]
                + ctx[2] * w_cf_ctx[(j * 3 + 2) * 32 + c];
        }
    }
    for (int sq = 0; sq < 64; ++sq) {
        int orb = sq_orbit(sq);
        float p_acc = 0.0f, q_acc = 0.0f;
        for (int c = 0; c < 32; ++c) {
            p_acc += psi[sq][c] * w_pol_eff[c];
            q_acc += psi[sq][c] * w_brk_eff[c];
        }
        out_pol[sq]  = p_acc;
        q_scalar[sq] = q_acc;
        for (int j = 0; j < 5; ++j) {
            float ca = b_cf_orb[j * 10 + orb];
            for (int c = 0; c < 32; ++c) ca += psi[sq][c] * w_cf_eff[j][c];
            cf[j][sq] = ca;
        }
    }

    if (us != 0ULL) {
        const int front_pre = popcnt64(fr_p) - popcnt64(fr_o);
        const uint64_t cor_pre = them & CORNERS_BB;
        uint64_t m_it = us;
        while (m_it) {
            int sq = ctz64(m_it);
            m_it &= m_it - 1;
            uint64_t mv = 1ULL << sq;
            int axes_cnt = 0;
            uint64_t flips = calc_flip_with_axes(P, O, sq, axes_cnt);

            float q_pulled = 0.0f;
            uint64_t fit = flips;
            while (fit) {
                int fsq = ctz64(fit); fit &= fit - 1;
                q_pulled += q_scalar[fsq];
            }

            uint64_t ca = O ^ flips;
            uint64_t cb = P | mv | flips;
            uint64_t emp_post = ~(ca | cb);
            uint64_t n_post = legal_moves(ca, cb);
            uint64_t m_post = legal_moves(cb, ca);

            uint64_t cor_post = n_post & CORNERS_BB;
            float new_c  = (cor_post & ~cor_pre) ? 1.0f : 0.0f;
            float pers_c = (cor_post &  cor_pre) ? 1.0f : 0.0f;
            float wipe   = (n_post == 0ULL) ? 1.0f : 0.0f;
            float log_mob = -std::log(1.0f + (float)popcnt64(n_post)) * 0.25f;

            uint64_t near_post = adj8(emp_post);
            int front_post = popcnt64(cb & near_post) - popcnt64(ca & near_post);
            float f_delta = -(float)(front_post - front_pre) * 0.125f;

            float recap  = is_recapturable(mv, cb, ca, emp_post) ? 1.0f : 0.0f;
            float s_gain = (float)(popcnt64(stable_discs_2d(cb)) - base_st_p) * 0.25f;

            float own_l_mob = std::log(1.0f + (float)popcnt64(m_post)) * 0.25f;
            uint64_t open_xc_p = bad_xc_mask(emp_post);
            uint64_t n_safe = n_post & ~open_xc_p;
            float opp_s_mob = -std::log(1.0f + (float)popcnt64(n_safe)) * 0.25f;
            float forced_xc = (n_post != 0ULL && n_safe == 0ULL) ? 1.0f : 0.0f;
            float new_wdg   = (edge_wedge_leg(n_post, cb) & ~wdg_o) ? 1.0f : 0.0f;
            float pass_only = (n_post == 0ULL && m_post != 0ULL) ? 1.0f : 0.0f;
            float term_sc   = 0.0f;
            if (n_post == 0ULL && m_post == 0ULL) {
                int oc = popcnt64(cb), ac = popcnt64(ca), ec = 64 - oc - ac;
                int fs = (oc > ac) ? ((oc + ec) - ac) : ((ac > oc) ? (oc - (ac + ec)) : 0);
                term_sc = std::tanh((float)fs * 0.25f);
            }

            const float kin[15] = {
                (float)popcnt64(flips) * 0.125f, (float)axes_cnt * 0.25f,
                new_c, pers_c, wipe, log_mob, f_delta, recap, s_gain,
                own_l_mob, opp_s_mob, forced_xc, new_wdg, pass_only, term_sc
            };
            const float* wk = w_kin_orb + sq_orbit(sq) * 15;
            float kin_dot = 0.0f;
            for (int k = 0; k < 15; ++k) kin_dot += kin[k] * (wk[k] + kin_ctx_delta[k]);

            auto mask_sum = [&](int f_idx, uint64_t mask) -> float {
                float acc = 0.0f;
                while (mask) { int x = ctz64(mask); mask &= mask - 1; acc += cf[f_idx][x]; }
                return 0.25f * acc;
            };
            float cf_acc = mask_sum(0, n_post & ~them)
                         + mask_sum(1, them & ~n_post)
                         + mask_sum(2, m_post & ~us)
                         + mask_sum(3, (us & ~mv) & ~m_post);
            if (n_post != 0ULL) {
                float mx = -1e30f;
                uint64_t it = n_post;
                while (it) { int x = ctz64(it); it &= it - 1; if (cf[4][x] > mx) mx = cf[4][x]; }
                float se = 0.0f;
                it = n_post;
                while (it) { int x = ctz64(it); it &= it - 1; se += std::exp(cf[4][x] - mx); }
                cf_acc += 0.25f * (mx + std::log(se / (float)popcnt64(n_post)));
            }

            out_pol[sq] += q_pulled + kin_dot + cf_acc;
        }
    }
}

} // namespace othello_v9
