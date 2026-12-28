#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <algorithm>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define OTH4_HD __host__ __device__ __forceinline__
#else
#define OTH4_HD inline
#endif

#if defined(__AVX2__) && !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#define OTH4_HAS_AVX2 1
#else
#define OTH4_HAS_AVX2 0
#endif

namespace othello_v4 {

constexpr uint64_t NOT_A_FILE      = 0xFEFEFEFEFEFEFEFEULL;
constexpr uint64_t NOT_H_FILE      = 0x7F7F7F7F7F7F7F7FULL;
constexpr uint64_t CORNERS_MASK    = 0x8100000000000081ULL;
constexpr uint64_t X_SQUARES_MASK  = 0x0042000000004200ULL;
constexpr uint64_t C_SQUARES_MASK  = 0x4281000000008142ULL;
constexpr uint64_t EDGE_RING_MASK  = 0xFF818181818181FFULL;
constexpr uint64_t TOP_EDGE_MASK   = 0x00000000000000FFULL;
constexpr uint64_t BOT_EDGE_MASK   = 0xFF00000000000000ULL;
constexpr uint64_t LEFT_EDGE_MASK  = 0x0101010101010101ULL;
constexpr uint64_t RIGHT_EDGE_MASK = 0x8080808080808080ULL;

constexpr uint64_t INIT_BLACK = (1ULL << 28) | (1ULL << 35);
constexpr uint64_t INIT_WHITE = (1ULL << 27) | (1ULL << 36);

OTH4_HD int popcnt64(uint64_t x) {
#ifdef __HIP_DEVICE_COMPILE__
    return __popcll(x);
#else
    return __builtin_popcountll(x);
#endif
}

OTH4_HD int ctz64(uint64_t x) {
#ifdef __HIP_DEVICE_COMPILE__
    return __ffsll((long long)x) - 1;
#else
    return __builtin_ctzll(x);
#endif
}

OTH4_HD uint64_t legal_moves(uint64_t P, uint64_t O) {
    uint64_t empty = ~(P | O);
    uint64_t mO = O & 0x7E7E7E7E7E7E7E7EULL;
#if OTH4_HAS_AVX2
    const __m256i sh   = _mm256_set_epi64x(7, 9, 8, 1);
    const __m256i mO_v = _mm256_set_epi64x((long long)mO, (long long)mO, (long long)O, (long long)mO);
    const __m256i P_v  = _mm256_set1_epi64x((long long)P);

    __m256i fl = _mm256_and_si256(mO_v, _mm256_sllv_epi64(P_v, sh));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO_v, _mm256_sllv_epi64(fl, sh)));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO_v, _mm256_sllv_epi64(fl, sh)));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO_v, _mm256_sllv_epi64(fl, sh)));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO_v, _mm256_sllv_epi64(fl, sh)));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO_v, _mm256_sllv_epi64(fl, sh)));
    __m256i ml = _mm256_sllv_epi64(fl, sh);

    __m256i fr = _mm256_and_si256(mO_v, _mm256_srlv_epi64(P_v, sh));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO_v, _mm256_srlv_epi64(fr, sh)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO_v, _mm256_srlv_epi64(fr, sh)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO_v, _mm256_srlv_epi64(fr, sh)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO_v, _mm256_srlv_epi64(fr, sh)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO_v, _mm256_srlv_epi64(fr, sh)));
    __m256i mr = _mm256_srlv_epi64(fr, sh);

    __m256i m256 = _mm256_or_si256(ml, mr);
    __m128i m128 = _mm_or_si128(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
    uint64_t moves = (uint64_t)_mm_cvtsi128_si64(m128) | (uint64_t)_mm_extract_epi64(m128, 1);
    return moves & empty;
#else
    uint64_t moves = 0ULL;
    uint64_t t;
    t = mO & (P << 1); t |= mO & (t << 1); t |= mO & (t << 1); t |= mO & (t << 1); t |= mO & (t << 1); t |= mO & (t << 1);
    moves |= empty & (t << 1);
    t = mO & (P >> 1); t |= mO & (t >> 1); t |= mO & (t >> 1); t |= mO & (t >> 1); t |= mO & (t >> 1); t |= mO & (t >> 1);
    moves |= empty & (t >> 1);
    t = O & (P << 8); t |= O & (t << 8); t |= O & (t << 8); t |= O & (t << 8); t |= O & (t << 8); t |= O & (t << 8);
    moves |= empty & (t << 8);
    t = O & (P >> 8); t |= O & (t >> 8); t |= O & (t >> 8); t |= O & (t >> 8); t |= O & (t >> 8); t |= O & (t >> 8);
    moves |= empty & (t >> 8);
    t = mO & (P << 9); t |= mO & (t << 9); t |= mO & (t << 9); t |= mO & (t << 9); t |= mO & (t << 9); t |= mO & (t << 9);
    moves |= empty & (t << 9);
    t = mO & (P >> 9); t |= mO & (t >> 9); t |= mO & (t >> 9); t |= mO & (t >> 9); t |= mO & (t >> 9); t |= mO & (t >> 9);
    moves |= empty & (t >> 9);
    t = mO & (P << 7); t |= mO & (t << 7); t |= mO & (t << 7); t |= mO & (t << 7); t |= mO & (t << 7); t |= mO & (t << 7);
    moves |= empty & (t << 7);
    t = mO & (P >> 7); t |= mO & (t >> 7); t |= mO & (t >> 7); t |= mO & (t >> 7); t |= mO & (t >> 7); t |= mO & (t >> 7);
    moves |= empty & (t >> 7);
    return moves;
#endif
}

OTH4_HD uint64_t calc_flip(uint64_t P, uint64_t O, int sq) {
    uint64_t m = 1ULL << sq;
    uint64_t mO = O & 0x7E7E7E7E7E7E7E7EULL;
#if OTH4_HAS_AVX2
    const __m256i zero = _mm256_setzero_si256();
    const __m256i sh   = _mm256_set_epi64x(7, 9, 8, 1);
    const __m256i mO_v = _mm256_set_epi64x((long long)mO, (long long)mO, (long long)O, (long long)mO);
    const __m256i m_v  = _mm256_set1_epi64x((long long)m);
    const __m256i P_v  = _mm256_set1_epi64x((long long)P);

    __m256i tl = _mm256_and_si256(mO_v, _mm256_sllv_epi64(m_v, sh));
    tl = _mm256_or_si256(tl, _mm256_and_si256(mO_v, _mm256_sllv_epi64(tl, sh)));
    tl = _mm256_or_si256(tl, _mm256_and_si256(mO_v, _mm256_sllv_epi64(tl, sh)));
    tl = _mm256_or_si256(tl, _mm256_and_si256(mO_v, _mm256_sllv_epi64(tl, sh)));
    tl = _mm256_or_si256(tl, _mm256_and_si256(mO_v, _mm256_sllv_epi64(tl, sh)));
    tl = _mm256_or_si256(tl, _mm256_and_si256(mO_v, _mm256_sllv_epi64(tl, sh)));
    __m256i bl = _mm256_and_si256(P_v, _mm256_sllv_epi64(tl, sh));
    __m256i kl = _mm256_andnot_si256(_mm256_cmpeq_epi64(bl, zero), tl);

    __m256i tr = _mm256_and_si256(mO_v, _mm256_srlv_epi64(m_v, sh));
    tr = _mm256_or_si256(tr, _mm256_and_si256(mO_v, _mm256_srlv_epi64(tr, sh)));
    tr = _mm256_or_si256(tr, _mm256_and_si256(mO_v, _mm256_srlv_epi64(tr, sh)));
    tr = _mm256_or_si256(tr, _mm256_and_si256(mO_v, _mm256_srlv_epi64(tr, sh)));
    tr = _mm256_or_si256(tr, _mm256_and_si256(mO_v, _mm256_srlv_epi64(tr, sh)));
    tr = _mm256_or_si256(tr, _mm256_and_si256(mO_v, _mm256_srlv_epi64(tr, sh)));
    __m256i br = _mm256_and_si256(P_v, _mm256_srlv_epi64(tr, sh));
    __m256i kr = _mm256_andnot_si256(_mm256_cmpeq_epi64(br, zero), tr);

    __m256i f256 = _mm256_or_si256(kl, kr);
    __m128i f128 = _mm_or_si128(_mm256_castsi256_si128(f256), _mm256_extracti128_si256(f256, 1));
    return (uint64_t)_mm_cvtsi128_si64(f128) | (uint64_t)_mm_extract_epi64(f128, 1);
#else
    uint64_t flipped = 0ULL;
    uint64_t t, b;
    t = mO & (m << 1); t |= mO & (t << 1); t |= mO & (t << 1); t |= mO & (t << 1); t |= mO & (t << 1); t |= mO & (t << 1);
    b = P & (t << 1); if (b) flipped |= t;
    t = mO & (m >> 1); t |= mO & (t >> 1); t |= mO & (t >> 1); t |= mO & (t >> 1); t |= mO & (t >> 1); t |= mO & (t >> 1);
    b = P & (t >> 1); if (b) flipped |= t;
    t = O & (m << 8); t |= O & (t << 8); t |= O & (t << 8); t |= O & (t << 8); t |= O & (t << 8); t |= O & (t << 8);
    b = P & (t << 8); if (b) flipped |= t;
    t = O & (m >> 8); t |= O & (t >> 8); t |= O & (t >> 8); t |= O & (t >> 8); t |= O & (t >> 8); t |= O & (t >> 8);
    b = P & (t >> 8); if (b) flipped |= t;
    t = mO & (m << 9); t |= mO & (t << 9); t |= mO & (t << 9); t |= mO & (t << 9); t |= mO & (t << 9); t |= mO & (t << 9);
    b = P & (t << 9); if (b) flipped |= t;
    t = mO & (m >> 9); t |= mO & (t >> 9); t |= mO & (t >> 9); t |= mO & (t >> 9); t |= mO & (t >> 9); t |= mO & (t >> 9);
    b = P & (t >> 9); if (b) flipped |= t;
    t = mO & (m << 7); t |= mO & (t << 7); t |= mO & (t << 7); t |= mO & (t << 7); t |= mO & (t << 7); t |= mO & (t << 7);
    b = P & (t << 7); if (b) flipped |= t;
    t = mO & (m >> 7); t |= mO & (t >> 7); t |= mO & (t >> 7); t |= mO & (t >> 7); t |= mO & (t >> 7); t |= mO & (t >> 7);
    b = P & (t >> 7); if (b) flipped |= t;
    return flipped;
#endif
}

OTH4_HD uint64_t frontier_discs(uint64_t discs, uint64_t empty) {
    uint64_t adj = ((empty & NOT_H_FILE) << 1) |
                   ((empty & NOT_A_FILE) >> 1) |
                   (empty << 8) |
                   (empty >> 8) |
                   ((empty & NOT_H_FILE) << 9) |
                   ((empty & NOT_A_FILE) >> 9) |
                   ((empty & NOT_A_FILE) << 7) |
                   ((empty & NOT_H_FILE) >> 7);
    return discs & adj;
}

OTH4_HD uint64_t edge_stable_discs(uint64_t P) {
    uint64_t c = P & CORNERS_MASK;
    if (!c) return 0ULL;
    uint64_t top = c & TOP_EDGE_MASK;
    uint64_t pt = P & TOP_EDGE_MASK;
    for (int i = 0; i < 6; ++i) top |= pt & (((top & NOT_H_FILE) << 1) | ((top & NOT_A_FILE) >> 1));
    uint64_t bot = c & BOT_EDGE_MASK;
    uint64_t pb = P & BOT_EDGE_MASK;
    for (int i = 0; i < 6; ++i) bot |= pb & (((bot & NOT_H_FILE) << 1) | ((bot & NOT_A_FILE) >> 1));
    uint64_t left = c & LEFT_EDGE_MASK;
    uint64_t pl = P & LEFT_EDGE_MASK;
    for (int i = 0; i < 6; ++i) left |= pl & ((left << 8) | (left >> 8));
    uint64_t right = c & RIGHT_EDGE_MASK;
    uint64_t pr = P & RIGHT_EDGE_MASK;
    for (int i = 0; i < 6; ++i) right |= pr & ((right << 8) | (right >> 8));
    return top | bot | left | right;
}

OTH4_HD int final_score(uint64_t P, uint64_t O) {
    int p = popcnt64(P);
    int o = popcnt64(O);
    int diff = p - o;
    int empties = 64 - p - o;
    if (diff > 0) return diff + empties;
    if (diff < 0) return diff - empties;
    return 0;
}

OTH4_HD int sq_d4_orbit(int sq) {
    int r = sq >> 3;
    int c = sq & 7;
    if (r > 3) r = 7 - r;
    if (c > 3) c = 7 - c;
    if (r > c) { int t = r; r = c; c = t; }
    constexpr int tbl[16] = {
        0, 1, 2, 3,
        1, 4, 5, 6,
        2, 5, 7, 8,
        3, 6, 8, 9
    };
    return tbl[r * 4 + c];
}

OTH4_HD void apply_move(uint64_t P, uint64_t O, int sq, uint64_t& next_P, uint64_t& next_O) {
    uint64_t f = calc_flip(P, O, sq);
    uint64_t new_P = P | f | (1ULL << sq);
    uint64_t new_O = O ^ f;
    next_P = new_O;
    next_O = new_P;
}

// ============================================================================
// Pure-ALU Zero-LUT Base-3 Canonicalizers (0 stack arrays -> 0 scratch on GPU!)
// ============================================================================
struct CanonPat {
    int idx;
    int sign; // -1, 0, +1
};

OTH4_HD int swap_trit(int t) { return t ? (3 - t) : 0; }

// 1) Non-palindrome, Color-Swap Folded, L = 8 (Corner 2x4 -> [0..3279])
OTH4_HD CanonPat canon_nosym_swap_8_packed(uint32_t pk) {
    int k = 8, first_t = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int ti = (int)((pk >> (i * 2)) & 3u);
        if (k == 8 && ti != 0) { k = i; first_t = ti; }
    }
    if (k == 8) return {0, 0};
    int sign = (first_t == 1) ? 1 : -1;
    int rem = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i > k) {
            int ti = (int)((pk >> (i * 2)) & 3u);
            rem = rem * 3 + ((sign > 0) ? ti : swap_trit(ti));
        }
    }
    int off = (k == 0) ? 1093 : ((k == 1) ? 364 : ((k == 2) ? 121 : ((k == 3) ? 40 :
              ((k == 4) ? 13 : ((k == 5) ? 4 : ((k == 6) ? 1 : 0))))));
    return {off + rem, sign};
}

OTH4_HD int rank_rev_mixed_packed(uint32_t out_pk, int n_outer, uint32_t in_pk, int n_inner) {
    int do_rev = 0, first_asym = -1;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (i < n_outer && first_asym < 0) {
            int d = (int)((out_pk >> (i * 2)) & 3u);
            if (d != 0) { first_asym = i; if (d == 2) do_rev = 1; }
        }
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (i < n_inner && first_asym < 0) {
            int p = (int)((in_pk >> (i * 4)) & 15u);
            int a = p / 3, b = p % 3;
            if (a != b) { first_asym = n_outer + i; if (a > b) do_rev = 1; }
        }
    }
    uint32_t od_pk = 0u, ip_pk = 0u;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (i < n_outer) {
            int d = (int)((out_pk >> (i * 2)) & 3u);
            od_pk |= ((uint32_t)((do_rev && d != 0) ? (3 - d) : d) << (i * 2));
        }
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (i < n_inner) {
            int p = (int)((in_pk >> (i * 4)) & 15u);
            int a = p / 3, b = p % 3;
            ip_pk |= ((uint32_t)(do_rev ? (b * 3 + a) : p) << (i * 4));
        }
    }
    auto pow3 = [](int e) -> int { return (e == 0) ? 1 : ((e == 1) ? 3 : ((e == 2) ? 9 : ((e == 3) ? 27 : 81))); };
    auto pow9 = [](int e) -> int { return (e == 0) ? 1 : ((e == 1) ? 9 : ((e == 2) ? 81 : ((e == 3) ? 729 : 6561))); };
    if (first_asym < 0) {
        int idx = 0;
        #pragma unroll
        for (int i = 0; i < 3; ++i) if (i < n_inner) idx = idx * 3 + ((int)((ip_pk >> (i * 4)) & 15u) / 3);
        return idx;
    }
    int base = pow3(n_inner);
    if (first_asym < n_outer) {
        #pragma unroll
        for (int f = 0; f < 3; ++f) if (f < first_asym) base += pow3(n_outer - 1 - f) * pow9(n_inner);
        int rem = 0;
        #pragma unroll
        for (int i = 0; i < 3; ++i) if (i > first_asym && i < n_outer) rem = rem * 3 + (int)((od_pk >> (i * 2)) & 3u);
        #pragma unroll
        for (int i = 0; i < 3; ++i) if (i < n_inner) rem = rem * 9 + (int)((ip_pk >> (i * 4)) & 15u);
        return base + rem;
    } else {
        #pragma unroll
        for (int f = 0; f < 3; ++f) if (f < n_outer) base += pow3(n_outer - 1 - f) * pow9(n_inner);
        int fi = first_asym - n_outer;
        #pragma unroll
        for (int f = 0; f < 3; ++f) if (f < fi) base += pow3(f) * 3 * pow9(n_inner - 1 - f);
        int prefix = 0, fi_p = 0;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int p = (int)((ip_pk >> (i * 4)) & 15u);
            if (i < fi) prefix = prefix * 3 + (p / 3);
            if (i == fi) fi_p = p;
        }
        int a = fi_p / 3, b = fi_p % 3;
        int lt_id = (a == 0 && b == 1) ? 0 : ((a == 0 && b == 2) ? 1 : 2);
        int rem = prefix * 3 + lt_id;
        #pragma unroll
        for (int i = 0; i < 3; ++i) if (i > fi && i < n_inner) rem = rem * 9 + (int)((ip_pk >> (i * 4)) & 15u);
        return base + rem;
    }
}

// 2) Palindrome + Color-Swap Folded, L = 8 (Edge, Diag8, Row2, Row3 -> [0..1639])
OTH4_HD CanonPat canon_pal_swap_8_packed(uint32_t pk) {
    int k = -1, is_type_s = 0, ak = 0, bk = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int ai = (int)((pk >> (i * 2)) & 3u);
        int bi = (int)((pk >> ((7 - i) * 2)) & 3u);
        if (k < 0 && !(ai == 0 && bi == 0) && !((ai == 1 && bi == 2) || (ai == 2 && bi == 1))) {
            k = i; ak = ai; bk = bi; is_type_s = (ai == bi) ? 1 : 0;
        }
    }
    if (k < 0) return {0, 0};
    if (!is_type_s) {
        int do_rev = (bk == 0) ? 1 : 0, do_swap = (ak == 2 || bk == 2) ? 1 : 0;
        int sign = do_swap ? -1 : 1, code = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int ai = (int)((pk >> (i * 2)) & 3u), bi = (int)((pk >> ((7 - i) * 2)) & 3u);
            int x = do_rev ? bi : ai, y = do_rev ? ai : bi;
            if (do_swap) { x = swap_trit(x); y = swap_trit(y); }
            if (i < k) code = code * 3 + ((x == 0) ? 0 : ((x == 1) ? 1 : 2));
            else if (i > k) code = code * 9 + (x * 3 + y);
        }
        int off = (k == 0) ? 0 : ((k == 1) ? 729 : ((k == 2) ? 972 : 1053));
        return {off + code, sign};
    } else {
        int do_swap = (ak == 2) ? 1 : 0, sign = do_swap ? -1 : 1;
        uint32_t out_pk = 0u, in_pk = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int ai = (int)((pk >> (i * 2)) & 3u), bi = (int)((pk >> ((7 - i) * 2)) & 3u);
            int x = do_swap ? swap_trit(ai) : ai, y = do_swap ? swap_trit(bi) : bi;
            if (i < k) out_pk |= ((uint32_t)((x == 0) ? 0 : ((x == 1) ? 1 : 2)) << (i * 2));
            else if (i > k) in_pk |= ((uint32_t)(x * 3 + y) << ((i - k - 1) * 4));
        }
        int off = (k == 0) ? 1080 : ((k == 1) ? 1458 : ((k == 2) ? 1584 : 1626));
        return {off + rank_rev_mixed_packed(out_pk, k, in_pk, 3 - k), sign};
    }
}

// 3) Palindrome + Color-Swap Folded, L = 7 (Diag7 -> [0..559])
OTH4_HD CanonPat canon_pal_swap_7_packed(uint32_t pk) {
    int mid = (int)((pk >> 6) & 3u);
    int k = -1, is_type_s = 0, ak = 0, bk = 0;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int ai = (int)((pk >> (i * 2)) & 3u), bi = (int)((pk >> ((6 - i) * 2)) & 3u);
        if (k < 0 && !(ai == 0 && bi == 0) && !((ai == 1 && bi == 2) || (ai == 2 && bi == 1))) {
            k = i; ak = ai; bk = bi; is_type_s = (ai == bi) ? 1 : 0;
        }
    }
    if (k < 0) {
        if (mid == 0) return {0, 0};
        int do_swap = (mid == 2) ? 1 : 0, sign = do_swap ? -1 : 1;
        uint32_t out_pk = 0u;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int x = do_swap ? swap_trit((int)((pk >> (i * 2)) & 3u)) : (int)((pk >> (i * 2)) & 3u);
            out_pk |= ((uint32_t)((x == 0) ? 0 : ((x == 1) ? 1 : 2)) << (i * 2));
        }
        return {546 + rank_rev_mixed_packed(out_pk, 3, 0u, 0), sign};
    }
    if (!is_type_s) {
        int do_rev = (bk == 0) ? 1 : 0, do_swap = (ak == 2 || bk == 2) ? 1 : 0;
        int sign = do_swap ? -1 : 1, code = 0;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int ai = (int)((pk >> (i * 2)) & 3u), bi = (int)((pk >> ((6 - i) * 2)) & 3u);
            int x = do_rev ? bi : ai, y = do_rev ? ai : bi;
            if (do_swap) { x = swap_trit(x); y = swap_trit(y); }
            if (i < k) code = code * 3 + ((x == 0) ? 0 : ((x == 1) ? 1 : 2));
            else if (i > k) code = code * 9 + (x * 3 + y);
        }
        code = code * 3 + (do_swap ? swap_trit(mid) : mid);
        int off = (k == 0) ? 0 : ((k == 1) ? 243 : 324);
        return {off + code, sign};
    } else {
        int do_swap = (ak == 2) ? 1 : 0, sign = do_swap ? -1 : 1;
        uint32_t out_pk = 0u, in_pk = 0u;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int ai = (int)((pk >> (i * 2)) & 3u), bi = (int)((pk >> ((6 - i) * 2)) & 3u);
            int x = do_swap ? swap_trit(ai) : ai, y = do_swap ? swap_trit(bi) : bi;
            if (i < k) out_pk |= ((uint32_t)((x == 0) ? 0 : ((x == 1) ? 1 : 2)) << (i * 2));
            else if (i > k) in_pk |= ((uint32_t)(x * 3 + y) << ((i - k - 1) * 4));
        }
        int m = do_swap ? swap_trit(mid) : mid;
        int off = (k == 0) ? 351 : ((k == 1) ? 486 : 531);
        return {off + rank_rev_mixed_packed(out_pk, k, in_pk, 2 - k) * 3 + m, sign};
    }
}

// 4) Corner 3x3 Diagonal-Transpose + Color-Swap Folded, L = 9 ([a1,b1,c1,a2,b2,c2,a3,b3,c3] -> [0..5095])
// Exact bijection verified across all 19,683 states (5,096 unique + 27 self-antisymmetric zeros)!
OTH4_HD CanonPat canon_c3x3_swap_packed(uint32_t pk) {
    // Pairs: (1,3), (2,6), (5,7); Fixed: 0, 4, 8
    int a0 = (int)((pk >> 2)  & 3u), b0 = (int)((pk >> 6)  & 3u);
    int a1 = (int)((pk >> 4)  & 3u), b1 = (int)((pk >> 12) & 3u);
    int a2 = (int)((pk >> 10) & 3u), b2 = (int)((pk >> 14) & 3u);
    int f0 = (int)(pk & 3u);
    int f1 = (int)((pk >> 8)  & 3u);
    int f2 = (int)((pk >> 16) & 3u);

    int k = -1, is_s = 0, ak = 0, bk = 0;
    auto chk_pair = [&](int idx, int a, int b) {
        if (k < 0 && !(a == 0 && b == 0) && !((a == 1 && b == 2) || (a == 2 && b == 1))) {
            k = idx; ak = a; bk = b; is_s = (a == b) ? 1 : 0;
        }
    };
    chk_pair(0, a0, b0);
    chk_pair(1, a1, b1);
    chk_pair(2, a2, b2);

    if (k < 0) {
        int kf = (f0 != 0) ? 0 : ((f1 != 0) ? 1 : ((f2 != 0) ? 2 : -1));
        if (kf < 0) return {0, 0};
        int f_lead = (kf == 0) ? f0 : ((kf == 1) ? f1 : f2);
        int do_swap = (f_lead == 2) ? 1 : 0;
        int sign = do_swap ? -1 : 1;
        uint32_t out_pk = 0u;
        out_pk |= ((uint32_t)(do_swap ? swap_trit(a0) : a0) << 0);
        out_pk |= ((uint32_t)(do_swap ? swap_trit(a1) : a1) << 2);
        out_pk |= ((uint32_t)(do_swap ? swap_trit(a2) : a2) << 4);
        int r_out = rank_rev_mixed_packed(out_pk, 3, 0u, 0);
        int sf1 = do_swap ? swap_trit(f1) : f1;
        int sf2 = do_swap ? swap_trit(f2) : f2;
        int f_code = (kf == 0) ? (4 + sf1 * 3 + sf2) : ((kf == 1) ? (1 + sf2) : 0);
        return {4914 + r_out * 13 + f_code, sign};
    }

    if (!is_s) {
        int do_rev = (bk == 0) ? 1 : 0;
        int do_swap = (ak == 2 || bk == 2) ? 1 : 0;
        int sign = do_swap ? -1 : 1;
        int code = 0;
        auto proc_pair = [&](int i, int a, int b) {
            int x = do_rev ? b : a, y = do_rev ? a : b;
            if (do_swap) { x = swap_trit(x); y = swap_trit(y); }
            if (i < k) code = code * 3 + x;
            else if (i > k) code = code * 9 + (x * 3 + y);
        };
        proc_pair(0, a0, b0);
        proc_pair(1, a1, b1);
        proc_pair(2, a2, b2);
        int sf0 = do_swap ? swap_trit(f0) : f0;
        int sf1 = do_swap ? swap_trit(f1) : f1;
        int sf2 = do_swap ? swap_trit(f2) : f2;
        int fcode = (sf0 * 3 + sf1) * 3 + sf2;
        int off = (k == 0) ? 0 : ((k == 1) ? 2187 : 2916);
        return {off + code * 27 + fcode, sign};
    } else {
        int do_swap = (ak == 2) ? 1 : 0;
        int sign = do_swap ? -1 : 1;
        uint32_t out_pk = 0u, in_pk = 0u;
        auto proc_pair = [&](int i, int a, int b) {
            int x = do_swap ? swap_trit(a) : a;
            int y = do_swap ? swap_trit(b) : b;
            if (i < k) out_pk |= ((uint32_t)x << (i * 2));
            else if (i > k) in_pk |= ((uint32_t)(x * 3 + y) << ((i - k - 1) * 4));
        };
        proc_pair(0, a0, b0);
        proc_pair(1, a1, b1);
        proc_pair(2, a2, b2);
        int r = rank_rev_mixed_packed(out_pk, k, in_pk, 2 - k);
        int sf0 = do_swap ? swap_trit(f0) : f0;
        int sf1 = do_swap ? swap_trit(f1) : f1;
        int sf2 = do_swap ? swap_trit(f2) : f2;
        int fcode = (sf0 * 3 + sf1) * 3 + sf2;
        int off = (k == 0) ? 3159 : ((k == 1) ? 4374 : 4779);
        return {off + r * 27 + fcode, sign};
    }
}

inline std::string sq_to_coord(int sq) {
    if (sq < 0 || sq >= 64) return "pass";
    char buf[3];
    buf[0] = (char)('a' + (sq & 7));
    buf[1] = (char)('1' + (sq >> 3));
    buf[2] = '\0';
    return std::string(buf);
}

inline int coord_to_sq(const std::string& s) {
    if (s == "pass" || s == "ps" || s == "--") return -1;
    if (s.size() < 2) return -2;
    char f = s[0];
    if (f >= 'A' && f <= 'H') f = (char)(f - 'A' + 'a');
    int col = f - 'a';
    int row = s[1] - '1';
    if (col < 0 || col > 7 || row < 0 || row > 7) return -2;
    return row * 8 + col;
}

inline bool parse_board64(const std::string& s, char turn_ch, uint64_t& P, uint64_t& O) {
    if (s.size() < 64) return false;
    uint64_t X = 0ULL, W = 0ULL;
    for (int i = 0; i < 64; ++i) {
        char ch = s[i];
        if (ch == 'X' || ch == 'x' || ch == 'B' || ch == 'b' || ch == '*') X |= (1ULL << i);
        else if (ch == 'O' || ch == 'o' || ch == 'W' || ch == 'w') W |= (1ULL << i);
    }
    if (turn_ch == 'X' || turn_ch == 'x' || turn_ch == 'B' || turn_ch == 'b' || turn_ch == '*') { P = X; O = W; }
    else { P = W; O = X; }
    return true;
}

} // namespace othello_v4
