#pragma once

#include "../v4/bitboard_v4.hpp"
#include <cstdint>

#if (defined(__AVX512F__) || defined(__AVX512VL__)) && !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#define OTH6_HAS_AVX512 1
#else
#define OTH6_HAS_AVX512 0
#endif

namespace othello_v6 {

using namespace othello_v4;

// ============================================================================
// S2.1 Zen4 AVX-512VL Kogge-Stone + vpternlogq Bitboard Primitives
// - 3-step Kogge-Stone doubling (half the dependency depth of 6-step AVX2!)
// - Single-cycle vpternlogq (0xF8 = a | (b & c)) + opmask zero-move!
// - 256-entry L1-resident Edge Stability LUT (~4 cycles for all 4 edges!)
// ============================================================================

// 64-entry 8-neighbor adjacency mask: instant 1-cycle pre-filter before calc_flip_v6 in solve_1..solve_6!
inline const uint64_t* sq_adj_mask_lut() {
    static uint64_t lut[64];
    static bool inited = []() {
        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, c = sq & 7;
            uint64_t m = 0ULL;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    int nr = r + dr, nc = c + dc;
                    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) m |= (1ULL << (nr * 8 + nc));
                }
            }
            lut[sq] = m;
        }
        return true;
    }();
    (void)inited;
    return lut;
}

inline const uint8_t* edge_corner_stab_lut() {
    static uint8_t lut[256];
    static bool inited = []() {
        for (int p = 0; p < 256; ++p) {
            uint8_t s = 0;
            // Solid run from bit 0 (corner)
            for (int i = 0; i < 8; ++i) {
                if ((p >> i) & 1) s |= (uint8_t)(1u << i);
                else break;
            }
            // Solid run from bit 7 (corner)
            for (int i = 7; i >= 0; --i) {
                if ((p >> i) & 1) s |= (uint8_t)(1u << i);
                else break;
            }
            lut[p] = s;
        }
        return true;
    }();
    (void)inited;
    return lut;
}

// Instant ~4-cycle 100%-sound Edge Stability disc count (exact subset of true stable discs!)
OTH4_HD int fast_edge_stable_count(uint64_t P, uint64_t O) {
    const uint8_t* lut = edge_corner_stab_lut();
    uint64_t occ = P | O;

    uint8_t tp = (uint8_t)(P & 0xFFULL);
    uint8_t to = (uint8_t)(occ & 0xFFULL);
    uint8_t ts = (to == 0xFFu) ? tp : lut[tp];

    uint8_t bp = (uint8_t)(P >> 56);
    uint8_t bo = (uint8_t)(occ >> 56);
    uint8_t bs = (bo == 0xFFu) ? bp : lut[bp];

#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
    uint8_t lp = (uint8_t)_pext_u64(P,   0x0101010101010101ULL);
    uint8_t lo = (uint8_t)_pext_u64(occ, 0x0101010101010101ULL);
    uint8_t rp = (uint8_t)_pext_u64(P,   0x8080808080808080ULL);
    uint8_t ro = (uint8_t)_pext_u64(occ, 0x8080808080808080ULL);
#else
    uint8_t lp = (uint8_t)(((P   & 0x0101010101010101ULL) * 0x0102040810204080ULL) >> 56);
    uint8_t lo = (uint8_t)(((occ & 0x0101010101010101ULL) * 0x0102040810204080ULL) >> 56);
    uint8_t rp = (uint8_t)((((P   & 0x8080808080808080ULL) >> 7) * 0x0102040810204080ULL) >> 56);
    uint8_t ro = (uint8_t)((((occ & 0x8080808080808080ULL) >> 7) * 0x0102040810204080ULL) >> 56);
#endif
    uint8_t ls = (lo == 0xFFu) ? lp : lut[lp];
    uint8_t rs = (ro == 0xFFu) ? rp : lut[rp];

    // Corners occupied by P are counted in BOTH horizontal and vertical edges -> subtract once!
    int cnt = __builtin_popcount((unsigned)ts) + __builtin_popcount((unsigned)bs)
            + __builtin_popcount((unsigned)ls) + __builtin_popcount((unsigned)rs)
            - popcnt64(P & CORNERS_MASK);
    return cnt;
}

OTH4_HD uint64_t legal_moves_v6(uint64_t P, uint64_t O) {
#if OTH6_HAS_AVX512
    uint64_t empty = ~(P | O);
    uint64_t mO = O & 0x7E7E7E7E7E7E7E7EULL;
    const __m256i sh1  = _mm256_set_epi64x(7, 9, 8, 1);
    const __m256i sh2  = _mm256_set_epi64x(14, 18, 16, 2);
    const __m256i mO_v = _mm256_set_epi64x((long long)mO, (long long)mO, (long long)O, (long long)mO);
    const __m256i P_v  = _mm256_set1_epi64x((long long)P);

    // 3-step Kogge-Stone + single-cycle vpternlogq (0xF8 = A | (B & C))
    __m256i fl   = _mm256_and_si256(mO_v, _mm256_sllv_epi64(P_v, sh1));
    __m256i mO2l = _mm256_and_si256(mO_v, _mm256_sllv_epi64(mO_v, sh1));
    fl = _mm256_ternarylogic_epi64(fl, mO_v, _mm256_sllv_epi64(fl, sh1), 0xF8);
    fl = _mm256_ternarylogic_epi64(fl, mO2l, _mm256_sllv_epi64(fl, sh2), 0xF8);
    fl = _mm256_ternarylogic_epi64(fl, mO2l, _mm256_sllv_epi64(fl, sh2), 0xF8);
    __m256i ml = _mm256_sllv_epi64(fl, sh1);

    __m256i fr   = _mm256_and_si256(mO_v, _mm256_srlv_epi64(P_v, sh1));
    __m256i mO2r = _mm256_and_si256(mO_v, _mm256_srlv_epi64(mO_v, sh1));
    fr = _mm256_ternarylogic_epi64(fr, mO_v, _mm256_srlv_epi64(fr, sh1), 0xF8);
    fr = _mm256_ternarylogic_epi64(fr, mO2r, _mm256_srlv_epi64(fr, sh2), 0xF8);
    fr = _mm256_ternarylogic_epi64(fr, mO2r, _mm256_srlv_epi64(fr, sh2), 0xF8);
    __m256i mr = _mm256_srlv_epi64(fr, sh1);

    __m256i m256 = _mm256_or_si256(ml, mr);
    __m128i m128 = _mm_or_si128(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
    uint64_t moves = (uint64_t)_mm_cvtsi128_si64(m128) | (uint64_t)_mm_extract_epi64(m128, 1);
    return moves & empty;
#else
    return othello_v4::legal_moves(P, O);
#endif
}

OTH4_HD uint64_t calc_flip_v6(uint64_t P, uint64_t O, int sq) {
#if OTH6_HAS_AVX512
    uint64_t m = 1ULL << sq;
    uint64_t mO = O & 0x7E7E7E7E7E7E7E7EULL;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i sh1  = _mm256_set_epi64x(7, 9, 8, 1);
    const __m256i sh2  = _mm256_set_epi64x(14, 18, 16, 2);
    const __m256i mO_v = _mm256_set_epi64x((long long)mO, (long long)mO, (long long)O, (long long)mO);
    const __m256i m_v  = _mm256_set1_epi64x((long long)m);
    const __m256i P_v  = _mm256_set1_epi64x((long long)P);

    __m256i tl   = _mm256_and_si256(mO_v, _mm256_sllv_epi64(m_v, sh1));
    __m256i mO2l = _mm256_and_si256(mO_v, _mm256_sllv_epi64(mO_v, sh1));
    tl = _mm256_ternarylogic_epi64(tl, mO_v, _mm256_sllv_epi64(tl, sh1), 0xF8);
    tl = _mm256_ternarylogic_epi64(tl, mO2l, _mm256_sllv_epi64(tl, sh2), 0xF8);
    tl = _mm256_ternarylogic_epi64(tl, mO2l, _mm256_sllv_epi64(tl, sh2), 0xF8);
    __m256i bl = _mm256_and_si256(P_v, _mm256_sllv_epi64(tl, sh1));
    __m256i kl = _mm256_maskz_mov_epi64(_mm256_cmpneq_epi64_mask(bl, zero), tl);

    __m256i tr   = _mm256_and_si256(mO_v, _mm256_srlv_epi64(m_v, sh1));
    __m256i mO2r = _mm256_and_si256(mO_v, _mm256_srlv_epi64(mO_v, sh1));
    tr = _mm256_ternarylogic_epi64(tr, mO_v, _mm256_srlv_epi64(tr, sh1), 0xF8);
    tr = _mm256_ternarylogic_epi64(tr, mO2r, _mm256_srlv_epi64(tr, sh2), 0xF8);
    tr = _mm256_ternarylogic_epi64(tr, mO2r, _mm256_srlv_epi64(tr, sh2), 0xF8);
    __m256i br = _mm256_and_si256(P_v, _mm256_srlv_epi64(tr, sh1));
    __m256i kr = _mm256_maskz_mov_epi64(_mm256_cmpneq_epi64_mask(br, zero), tr);

    __m256i f256 = _mm256_or_si256(kl, kr);
    __m128i f128 = _mm_or_si128(_mm256_castsi256_si128(f256), _mm256_extracti128_si256(f256, 1));
    return (uint64_t)_mm_cvtsi128_si64(f128) | (uint64_t)_mm_extract_epi64(f128, 1);
#else
    return othello_v4::calc_flip(P, O, sq);
#endif
}

} // namespace othello_v6
