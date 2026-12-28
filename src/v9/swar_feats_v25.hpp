#pragma once
// ============================================================================
// Aoi-64 V25b: 0-Byte Layer-0 SWAR 1-Ply Tactical, Spatial & Parity (16 ch/sq)
// ============================================================================
// Zero-dependency __host__ __device__ header (g++, clang++, hipcc gfx1201).
// 100% bit-exact between CPU (PyTorch ctypes) and RDNA4 GPU (eval_lds_v25.hip),
// and 100% 8-way D4-equivariant (max_err == 0.0f across all 16 channels!).
//
// Exact 16 Per-Square Channels (out[sq][0..15]):
//   0: is_my                   (1.0 if P has disc at sq)
//   1: is_opp                  (1.0 if O has disc at sq)
//   2: is_legal_p              (1.0 if sq is a legal move for P)
//   3: is_legal_o              (1.0 if sq is a legal move for O)
//   4: front_diff              (+1.0 if sq in frontier(P,emp), -1.0 if in frontier(O,emp), else 0)
//   5: stab_diff               (+1.0 if sq in stable2d(P), -1.0 if in stable2d(O), else 0)
//   6: flip_count / 16.0f      (exact flips if sq is legal for P, else 0)
//   7: opp_mob_after / 16.0f   (exact 1-ply popcnt(legal(O',P'))/16 if legal_p, else 0)
//   8: opp_corner_after        (1.0 if playing sq gives O an immediate legal corner)
//   9: opp_passes_after        (1.0 if playing sq forces O to pass: legal(O',P')==0)
//  10: my_stab_gain / 8.0f     (4-axis 2D corner/edge stability gain / 8 if legal_p)
//  11: frontier_delta / 8.0f   ((frontier(P',emp') - frontier(P,emp)) / 8 if legal_p)
//  12: pot_mob_delta / 16.0f   ((pot_mob_opp(P',emp') - pot_mob_opp(P,emp)) / 16 if legal_p)
//  13: empty_region_odd_parity (1.0 if sq is empty & its 4-connected empty component has ODD size)
//  14: is_bad_xc               (1.0 if sq is an X-square or C-square adjacent to an EMPTY corner)
//  15: is_edge_wedge           (1.0 if sq is an empty edge square sandwiched by two O discs on that edge)
//
// GPU Usage (1 lane per square or 2 sq/lane in Wave32, < 1 us on RDNA4!):
//   SwarV25BoardCtx ctx = swar_v25_precompute_board(P, O);
//   float f16[16];
//   swar_v25_square_feats(ctx, sq, f16);
// ============================================================================

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define SWAR_V25_HD __host__ __device__ __forceinline__
#else
#define SWAR_V25_HD static inline
#endif

namespace othello_v9 {

static constexpr int SWAR_V25_C_IN = 16;

namespace swar_v25_detail {

static constexpr uint64_t CORNERS_BB = 0x8100000000000081ULL;
static constexpr uint64_t NOT_A_BB   = 0xFEFEFEFEFEFEFEFEULL; // col 1..7
static constexpr uint64_t NOT_H_BB   = 0x7F7F7F7F7F7F7F7FULL; // col 0..6
static constexpr uint64_t COL0_BB    = 0x0101010101010101ULL;
static constexpr uint64_t COL7_BB    = 0x8080808080808080ULL;
static constexpr uint64_t ROW0_BB    = 0x00000000000000FFULL;
static constexpr uint64_t ROW7_BB    = 0xFF00000000000000ULL;

SWAR_V25_HD int popcnt64(uint64_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __popcll(x);
#else
    return __builtin_popcountll(x);
#endif
}

SWAR_V25_HD int ctz64(uint64_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __ffsll((long long)x) - 1;
#else
    return __builtin_ctzll(x);
#endif
}

// 8-neighbor dilation (100% D4-equivariant)
SWAR_V25_HD uint64_t adj8(uint64_t x) {
    uint64_t e = (x & NOT_H_BB) << 1;
    uint64_t w = (x & NOT_A_BB) >> 1;
    uint64_t h = x | e | w;
    return e | w | (h << 8) | (h >> 8);
}

// Frontier discs of X (discs of X with at least one 8-adjacent empty square)
SWAR_V25_HD uint64_t frontier_discs(uint64_t X, uint64_t empty) {
    return X & adj8(empty);
}

// Branchless Kogge-Stone legal moves (100% D4-equivariant, zero LUTs)
SWAR_V25_HD uint64_t legal_moves(uint64_t P, uint64_t O) {
    const uint64_t empty = ~(P | O);
    const uint64_t oh = O & 0x7E7E7E7E7E7E7E7EULL;
    const uint64_t ov = O & 0x00FFFFFFFFFFFF00ULL;
    const uint64_t od = O & 0x007E7E7E7E7E7E00ULL;
    uint64_t m = 0ULL, t;

    // East (+1)
    t = (P << 1) & oh; t |= (t << 1) & oh; t |= (t << 1) & oh; t |= (t << 1) & oh; t |= (t << 1) & oh; t |= (t << 1) & oh;
    m |= (t << 1);
    // West (-1)
    t = (P >> 1) & oh; t |= (t >> 1) & oh; t |= (t >> 1) & oh; t |= (t >> 1) & oh; t |= (t >> 1) & oh; t |= (t >> 1) & oh;
    m |= (t >> 1);
    // South (+8)
    t = (P << 8) & ov; t |= (t << 8) & ov; t |= (t << 8) & ov; t |= (t << 8) & ov; t |= (t << 8) & ov; t |= (t << 8) & ov;
    m |= (t << 8);
    // North (-8)
    t = (P >> 8) & ov; t |= (t >> 8) & ov; t |= (t >> 8) & ov; t |= (t >> 8) & ov; t |= (t >> 8) & ov; t |= (t >> 8) & ov;
    m |= (t >> 8);
    // SE (+9)
    t = (P << 9) & od; t |= (t << 9) & od; t |= (t << 9) & od; t |= (t << 9) & od; t |= (t << 9) & od; t |= (t << 9) & od;
    m |= (t << 9);
    // NW (-9)
    t = (P >> 9) & od; t |= (t >> 9) & od; t |= (t >> 9) & od; t |= (t >> 9) & od; t |= (t >> 9) & od; t |= (t >> 9) & od;
    m |= (t >> 9);
    // SW (+7)
    t = (P << 7) & od; t |= (t << 7) & od; t |= (t << 7) & od; t |= (t << 7) & od; t |= (t << 7) & od; t |= (t << 7) & od;
    m |= (t << 7);
    // NE (-7)
    t = (P >> 7) & od; t |= (t >> 7) & od; t |= (t >> 7) & od; t |= (t >> 7) & od; t |= (t >> 7) & od; t |= (t >> 7) & od;
    m |= (t >> 7);

    return m & empty;
}

// Branchless Kogge-Stone exact flip bitboard for playing sq (zero LUTs, 100% D4-equivariant!)
SWAR_V25_HD uint64_t calc_flip(uint64_t P, uint64_t O, int sq) {
    const uint64_t bit = 1ULL << sq;
    const uint64_t oh = O & 0x7E7E7E7E7E7E7E7EULL;
    const uint64_t ov = O & 0x00FFFFFFFFFFFF00ULL;
    const uint64_t od = O & 0x007E7E7E7E7E7E00ULL;
    uint64_t fl = 0ULL, t, o2;

    // East (+1)
    o2 = oh & (oh << 1);
    t = (bit << 1) & oh; t |= (t << 1) & oh; t |= (t << 2) & o2; t |= (t << 2) & o2;
    if ((t << 1) & P) fl |= t;
    // West (-1)
    o2 = oh & (oh >> 1);
    t = (bit >> 1) & oh; t |= (t >> 1) & oh; t |= (t >> 2) & o2; t |= (t >> 2) & o2;
    if ((t >> 1) & P) fl |= t;
    // South (+8)
    o2 = ov & (ov << 8);
    t = (bit << 8) & ov; t |= (t << 8) & ov; t |= (t << 16) & o2; t |= (t << 16) & o2;
    if ((t << 8) & P) fl |= t;
    // North (-8)
    o2 = ov & (ov >> 8);
    t = (bit >> 8) & ov; t |= (t >> 8) & ov; t |= (t >> 16) & o2; t |= (t >> 16) & o2;
    if ((t >> 8) & P) fl |= t;
    // SE (+9)
    o2 = od & (od << 9);
    t = (bit << 9) & od; t |= (t << 9) & od; t |= (t << 18) & o2; t |= (t << 18) & o2;
    if ((t << 9) & P) fl |= t;
    // NW (-9)
    o2 = od & (od >> 9);
    t = (bit >> 9) & od; t |= (t >> 9) & od; t |= (t >> 18) & o2; t |= (t >> 18) & o2;
    if ((t >> 9) & P) fl |= t;
    // SW (+7)
    o2 = od & (od << 7);
    t = (bit << 7) & od; t |= (t << 7) & od; t |= (t << 14) & o2; t |= (t << 14) & o2;
    if ((t << 7) & P) fl |= t;
    // NE (-7)
    o2 = od & (od >> 7);
    t = (bit >> 7) & od; t |= (t >> 7) & od; t |= (t >> 14) & o2; t |= (t >> 14) & o2;
    if ((t >> 7) & P) fl |= t;

    return fl;
}

// 100% Sound, 100% D4-Equivariant 4-Axis 2D Corner/Edge/Interior Stability
SWAR_V25_HD uint64_t stable_discs_2d(uint64_t X) {
    uint64_t s = X & CORNERS_BB;
    if (!s) return 0ULL;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__clang__)
    #pragma unroll
#endif
    for (int it = 0; it < 7; ++it) {
        uint64_t ok_h  = ((s & NOT_H_BB) << 1) | COL0_BB | ((s & NOT_A_BB) >> 1) | COL7_BB;
        uint64_t ok_v  = (s << 8) | ROW0_BB | (s >> 8) | ROW7_BB;
        uint64_t ok_d1 = ((s & NOT_H_BB) << 9) | ROW0_BB | COL0_BB | ((s & NOT_A_BB) >> 9) | ROW7_BB | COL7_BB;
        uint64_t ok_d2 = ((s & NOT_A_BB) << 7) | ROW0_BB | COL7_BB | ((s & NOT_H_BB) >> 7) | ROW7_BB | COL0_BB;
        uint64_t ns = s | (X & ok_h & ok_v & ok_d1 & ok_d2);
        if (ns == s) break;
        s = ns;
    }
    return s;
}

// Bitmask of X-squares and C-squares adjacent to an EMPTY corner (100% D4-equivariant)
SWAR_V25_HD uint64_t bad_xc_mask(uint64_t empty) {
    const uint64_t ec = empty & CORNERS_BB;
    uint64_t m = 0ULL;
    if (ec & (1ULL << 0))  m |= 0x0000000000000302ULL; // sq 1, 8, 9
    if (ec & (1ULL << 7))  m |= 0x000000000000C040ULL; // sq 6, 14, 15
    if (ec & (1ULL << 56)) m |= 0x0203000000000000ULL; // sq 48, 49, 57
    if (ec & (1ULL << 63)) m |= 0x40C0000000000000ULL; // sq 54, 55, 62
    return m;
}

// Bitmask of empty edge squares sandwiched between two O discs on that edge (100% D4-equivariant)
SWAR_V25_HD uint64_t edge_wedge_mask(uint64_t O, uint64_t empty) {
    uint64_t top = ((O & 0x000000000000007FULL) << 1) & ((O & 0x00000000000000FEULL) >> 1) & 0x000000000000007EULL;
    uint64_t bot = ((O & 0x7F00000000000000ULL) << 1) & ((O & 0xFE00000000000000ULL) >> 1) & 0x7E00000000000000ULL;
    uint64_t lft = ((O & COL0_BB) << 8) & ((O & COL0_BB) >> 8) & 0x0001010101010100ULL;
    uint64_t rgt = ((O & COL7_BB) << 8) & ((O & COL7_BB) >> 8) & 0x0080808080808000ULL;
    return (top | bot | lft | rgt) & empty;
}

// Per-square 4-connected empty component odd-parity check (for GPU 1-lane-per-sq!)
SWAR_V25_HD int empty_region_odd_parity_sq(uint64_t empty, int sq) {
    const uint64_t bit = 1ULL << sq;
    if (!(empty & bit)) return 0;
    uint64_t comp = bit;
    while (true) {
        uint64_t exp = ((comp & NOT_H_BB) << 1) | ((comp & NOT_A_BB) >> 1) | (comp << 8) | (comp >> 8);
        uint64_t nxt = comp | (exp & empty);
        if (nxt == comp) break;
        comp = nxt;
    }
    return popcnt64(comp) & 1;
}

// Whole-board 4-connected empty odd-parity bitmask (exact same result, 1 flood per component!)
SWAR_V25_HD uint64_t empty_odd_parity_mask(uint64_t empty) {
    uint64_t rem = empty;
    uint64_t odd = 0ULL;
    while (rem) {
        uint64_t comp = rem & (~rem + 1ULL);
        while (true) {
            uint64_t exp = ((comp & NOT_H_BB) << 1) | ((comp & NOT_A_BB) >> 1) | (comp << 8) | (comp >> 8);
            uint64_t nxt = comp | (exp & empty);
            if (nxt == comp) break;
            comp = nxt;
        }
        if (popcnt64(comp) & 1) odd |= comp;
        rem &= ~comp;
    }
    return odd;
}

} // namespace swar_v25_detail

// Compact board-level precomputed context (shared across all 64 squares / GPU lanes)
struct SwarV25BoardCtx {
    uint64_t P;
    uint64_t O;
    uint64_t empty;
    uint64_t legal_p;
    uint64_t legal_o;
    uint64_t front_p;
    uint64_t front_o;
    uint64_t stab_p;
    uint64_t stab_o;
    uint64_t bad_xc;
    uint64_t edge_wedge;
    int      base_stab_p;
    int      base_front_p;
    int      base_pot_o;
};

SWAR_V25_HD SwarV25BoardCtx swar_v25_precompute_board(uint64_t P, uint64_t O) {
    using namespace swar_v25_detail;
    SwarV25BoardCtx ctx;
    ctx.P            = P;
    ctx.O            = O;
    ctx.empty        = ~(P | O);
    ctx.legal_p      = legal_moves(P, O);
    ctx.legal_o      = legal_moves(O, P);
    const uint64_t adj_emp = adj8(ctx.empty);
    ctx.front_p      = P & adj_emp;
    ctx.front_o      = O & adj_emp;
    ctx.stab_p       = stable_discs_2d(P);
    ctx.stab_o       = stable_discs_2d(O);
    ctx.bad_xc       = bad_xc_mask(ctx.empty);
    ctx.edge_wedge   = edge_wedge_mask(O, ctx.empty);
    ctx.base_stab_p  = popcnt64(ctx.stab_p);
    ctx.base_front_p = popcnt64(ctx.front_p);
    ctx.base_pot_o   = popcnt64(adj8(P) & ctx.empty);
    return ctx;
}

// Compute all 16 SWAR+Spatial features for ONE square `sq` (GPU 1-lane/sq or 2-sq/lane!)
SWAR_V25_HD void swar_v25_square_feats(
    const SwarV25BoardCtx& ctx,
    int sq,
    float out16[SWAR_V25_C_IN],
    bool has_odd_mask = false,
    uint64_t precomp_odd_mask = 0ULL
) {
    using namespace swar_v25_detail;
    const uint64_t bit = 1ULL << sq;
    const bool is_my   = (ctx.P & bit) != 0ULL;
    const bool is_opp  = (ctx.O & bit) != 0ULL;
    const bool is_emp  = (ctx.empty & bit) != 0ULL;
    const bool is_legp = (ctx.legal_p & bit) != 0ULL;
    const bool is_lego = (ctx.legal_o & bit) != 0ULL;

    out16[0] = is_my   ? 1.0f : 0.0f;
    out16[1] = is_opp  ? 1.0f : 0.0f;
    out16[2] = is_legp ? 1.0f : 0.0f;
    out16[3] = is_lego ? 1.0f : 0.0f;
    out16[4] = ((ctx.front_p & bit) ? 1.0f : 0.0f) - ((ctx.front_o & bit) ? 1.0f : 0.0f);
    out16[5] = ((ctx.stab_p  & bit) ? 1.0f : 0.0f) - ((ctx.stab_o  & bit) ? 1.0f : 0.0f);

    if (is_legp) {
        const uint64_t fl       = calc_flip(ctx.P, ctx.O, sq);
        const uint64_t P1       = ctx.P | fl | bit;
        const uint64_t O1       = ctx.O ^ fl;
        const uint64_t emp1     = ctx.empty ^ bit;
        const uint64_t opp_leg1 = legal_moves(O1, P1);

        out16[6]  = (float)popcnt64(fl) * (1.0f / 16.0f);
        out16[7]  = (float)popcnt64(opp_leg1) * (1.0f / 16.0f);
        out16[8]  = (opp_leg1 & CORNERS_BB) ? 1.0f : 0.0f;
        out16[9]  = (opp_leg1 == 0ULL) ? 1.0f : 0.0f;
        out16[10] = (float)(popcnt64(stable_discs_2d(P1)) - ctx.base_stab_p) * (1.0f / 8.0f);
        out16[11] = (float)(popcnt64(frontier_discs(P1, emp1)) - ctx.base_front_p) * (1.0f / 8.0f);
        out16[12] = (float)(popcnt64(adj8(P1) & emp1) - ctx.base_pot_o) * (1.0f / 16.0f);
    } else {
        out16[6]  = 0.0f;
        out16[7]  = 0.0f;
        out16[8]  = 0.0f;
        out16[9]  = 0.0f;
        out16[10] = 0.0f;
        out16[11] = 0.0f;
        out16[12] = 0.0f;
    }

    int odd_p = has_odd_mask ? (((precomp_odd_mask & bit) != 0ULL) ? 1 : 0)
                             : (is_emp ? empty_region_odd_parity_sq(ctx.empty, sq) : 0);
    out16[13] = odd_p ? 1.0f : 0.0f;
    out16[14] = (ctx.bad_xc & bit) ? 1.0f : 0.0f;
    out16[15] = (ctx.edge_wedge & bit) ? 1.0f : 0.0f;
}

// Full-board CPU/Host helper (bit-exact with GPU swar_v25_square_feats, 1 flood per empty component!)
SWAR_V25_HD void swar_v25_board_feats(uint64_t P, uint64_t O, float out[64][SWAR_V25_C_IN]) {
    const SwarV25BoardCtx ctx = swar_v25_precompute_board(P, O);
    const uint64_t odd_mask = swar_v25_detail::empty_odd_parity_mask(ctx.empty);
    for (int sq = 0; sq < 64; ++sq) {
        swar_v25_square_feats(ctx, sq, out[sq], true, odd_mask);
    }
}

// Flat [64 * 16] row-major helper (out[sq * 16 + ch])
SWAR_V25_HD void swar_v25_board_feats_flat(uint64_t P, uint64_t O, float* out_64_16) {
    const SwarV25BoardCtx ctx = swar_v25_precompute_board(P, O);
    const uint64_t odd_mask = swar_v25_detail::empty_odd_parity_mask(ctx.empty);
    for (int sq = 0; sq < 64; ++sq) {
        swar_v25_square_feats(ctx, sq, out_64_16 + sq * SWAR_V25_C_IN, true, odd_mask);
    }
}

} // namespace othello_v9
