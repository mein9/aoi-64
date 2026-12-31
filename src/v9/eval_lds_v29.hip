#pragma once
// ============================================================================
// Aoi-64 V29 ("O29B": O29b-6B-SE6-Q4) Native RDNA4 (gfx1201) Mixed-Precision
// LSQ-INT4 PW1/PW2 + Per-Row INT8 CU-LDS Kernel (59,280 B <= 65,331 B!)
// - C=48 (CK=3), PW_H=96, 6 untied Axial+Diag+SE blocks, Val-Head Phase FiLM,
//   6-Phase PolW2 -> exact same 239..244 VGPR budget as O28C -> 0 VGPR/SGPR
//   spills, 0 scratch bytes!
// - Single 4-byte `ds_load_b32` de-interleaved offset-8 INT4 nibble unpack
//   via FP16 magic-bias `v_perm_b32` + `v_pk_add_f16`:
//     * PW1 uses SHIFT=0 (exact w1 in [-7..+7], ZERO prescale multiply!)
//     * PW2 uses SHIFT=1 (exact w2/2, 16x tighter FP16 range than O28C!)
// - ZERO CUDA: 100% native RDNA4 HIP/LDS + Wave32 FP16 WMMA + DPP + fdot2.
// ============================================================================

#include "model_spec_v29.hpp"
#include "eval_lds_v28.hip"

namespace othello_v9 {

// Branchless RDNA4 gfx1201 de-interleaved offset-8 INT4[8] -> f16x8 unpack!
// Host packs 8 signed INT4 weights w[0..7] in [-8..+7] as u[i]=w[i]+8 in [0..15]:
//   byte[k] = u[k] | (u[k+4] << 4) for k=0..3 -> ONE 4B aligned ds_load_b32!
//   SHIFT=0 -> exact w       (0x6400, bias -1032.0)  (PW1 FP16 WMMA, max sum ~1680 << 65504)
//   SHIFT=1 -> exact w / 2   (0x6000, bias  -516.0)  (PW2 FP16 WMMA, max sum ~1960 << 65504)
// Bit-exact (0.0e+00 error) for all [-8..+7] x SHIFT=0..5, 11 VALU insns, 4 VGPRs, 0 XOR/cvt!
template <int SHIFT = 0>
__device__ __forceinline__ f16x8 ld_w_i4_as_f16x8(
    const uint8_t* __restrict__ w_base,
    int row,
    int col,
    int stride_bytes
) {
    static_assert(SHIFT >= 0 && SHIFT <= 10, "SHIFT must keep FP16 magic exponent normal");
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(w_base + row * stride_bytes + (col >> 1));
    const uint32_t lo4 = raw & 0x0F0F0F0Fu;
    const uint32_t hi4 = (raw >> 4) & 0x0F0F0F0Fu;
    constexpr uint32_t HI_BYTE = (uint32_t)((25 - SHIFT) << 2);
    constexpr uint32_t C_HI = HI_BYTE | (HI_BYTE << 8) | (HI_BYTE << 16) | (HI_BYTE << 24);
    constexpr float BIAS_F = -1032.0f / (float)(1 << SHIFT);
    const f16x2 bias = {(_Float16)BIAS_F, (_Float16)BIAS_F};
    uint32_t p0 = __builtin_amdgcn_perm(C_HI, lo4, 0x04010400u);
    uint32_t p1 = __builtin_amdgcn_perm(C_HI, lo4, 0x04030402u);
    uint32_t p2 = __builtin_amdgcn_perm(C_HI, hi4, 0x04010400u);
    uint32_t p3 = __builtin_amdgcn_perm(C_HI, hi4, 0x04030402u);
    f16x2 h0, h1, h2, h3;
    __builtin_memcpy(&h0, &p0, 4); h0 += bias;
    __builtin_memcpy(&h1, &p1, 4); h1 += bias;
    __builtin_memcpy(&h2, &p2, 4); h2 += bias;
    __builtin_memcpy(&h3, &p3, 4); h3 += bias;
    f16x8 v;
    v[0] = h0[0]; v[1] = h0[1]; v[2] = h1[0]; v[3] = h1[1];
    v[4] = h2[0]; v[5] = h2[1]; v[6] = h3[0]; v[7] = h3[1];
    return v;
}

// ============================================================================
// Native RDNA4 (gfx1201) QLoRA NF4 M3 On-Chip 1,024 B Byte-Pair LUT ("O29N")
// - Synthesizes 256 f16x2 pairs in 1 parallel step at WG=256 launch (0 extra
//   payload bytes! 63,888 + 1,024 = 64,912 B <= 65,331 B CU-LDS!).
// - +0 VGPRs vs INT4, 4x ds_load_b32, 0 v_perm/bias, bit-exact max_err=0.0!
// ============================================================================
__device__ __forceinline__ uint16_t v29_nf4_f16_bits_imm(int idx) {
    // Exact IEEE-754 FP16 bit patterns for K_QLORA_NF4_LUT[0..15] (0 global .rodata loads!)
    switch (idx & 15) {
        case  0: return 0xBC00u; // -1.0
        case  1: return 0xB992u; // -0.6962890625
        case  2: return 0xB833u; // -0.52490234375
        case  3: return 0xB652u; // -0.39501953125
        case  4: return 0xB48Du; // -0.284423828125
        case  5: return 0xB1EAu; // -0.184814453125
        case  6: return 0xADD4u; // -0.091064453125
        case  7: return 0x0000u; //  0.0
        case  8: return 0x2D18u; // +0.07958984375
        case  9: return 0x3126u; // +0.160888671875
        case 10: return 0x33E0u; // +0.24609375
        case 11: return 0x3568u; // +0.337890625
        case 12: return 0x370Du; // +0.440673828125
        case 13: return 0x3880u; // +0.5625
        case 14: return 0x39C9u; // +0.72314453125
        default: return 0x3C00u; // +1.0
    }
}

template <int WG_THREADS>
__device__ __forceinline__ void init_nf4_lut256_lds(uint32_t* __restrict__ sm_lut256) {
    if constexpr (WG_THREADS == 256) {
        const int tid  = threadIdx.x;
        const int lane = tid & 31;
        const int w    = tid >> 5;
        const uint32_t lo_b = (uint32_t)v29_nf4_f16_bits_imm(lane & 15);
        const uint32_t h0   = (uint32_t)__builtin_amdgcn_readlane((int)lo_b, 2 * w);
        const uint32_t h1   = (uint32_t)__builtin_amdgcn_readlane((int)lo_b, 2 * w + 1);
        const uint32_t hi_b = (lane < 16) ? h0 : h1;
        sm_lut256[tid] = lo_b | (hi_b << 16);
    } else if constexpr (WG_THREADS == 128) {
        const int tid  = threadIdx.x;
        const int lane = tid & 31;
        const int w    = tid >> 5; // 0..3
        const uint32_t lo_b = (uint32_t)v29_nf4_f16_bits_imm(lane & 15);
        const uint32_t h0   = (uint32_t)__builtin_amdgcn_readlane((int)lo_b, 2 * w);
        const uint32_t h1   = (uint32_t)__builtin_amdgcn_readlane((int)lo_b, 2 * w + 1);
        const uint32_t h2   = (uint32_t)__builtin_amdgcn_readlane((int)lo_b, 8 + 2 * w);
        const uint32_t h3   = (uint32_t)__builtin_amdgcn_readlane((int)lo_b, 8 + 2 * w + 1);
        sm_lut256[tid]       = lo_b | (((lane < 16) ? h0 : h1) << 16);
        sm_lut256[tid + 128] = lo_b | (((lane < 16) ? h2 : h3) << 16);
    } else {
        for (int i = threadIdx.x; i < 256; i += WG_THREADS) {
            uint32_t lo_b = (uint32_t)v29_nf4_f16_bits_imm(i & 15);
            uint32_t hi_b = (uint32_t)v29_nf4_f16_bits_imm((i >> 4) & 15);
            sm_lut256[i] = lo_b | (hi_b << 16);
        }
    }
}

// Fast bit-exact RDNA4 gfx1201 int8[2] / int8[4] -> f16x2 unpack via FP16 magic-bias v_perm_b32!
// Eliminates LLVM's 7-insn (ds_load_u16 -> v_bfe -> v_mov_b16 -> v_bfe -> v_cvt_f32) sequence!
__device__ __forceinline__ f16x2 i8x2_u16_to_f16x2(uint32_t raw16) {
    const uint32_t u = raw16 ^ 0x8080u;
    const uint32_t p = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
    f16x2 h;
    __builtin_memcpy(&h, &p, 4);
    const f16x2 bias = {(_Float16)(-1152.0f), (_Float16)(-1152.0f)};
    return h + bias;
}

__device__ __forceinline__ f16x2 ld_i8x2_as_f16x2(const int8_t* __restrict__ ptr) {
    uint16_t raw;
    __builtin_memcpy(&raw, ptr, 2);
    return i8x2_u16_to_f16x2((uint32_t)raw);
}

__device__ __forceinline__ void i8x4_u32_to_f16x2(uint32_t raw32, f16x2& lo, f16x2& hi) {
    const uint32_t u  = raw32 ^ 0x80808080u;
    const uint32_t p0 = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
    const uint32_t p1 = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);
    const f16x2 bias  = {(_Float16)(-1152.0f), (_Float16)(-1152.0f)};
    __builtin_memcpy(&lo, &p0, 4); lo += bias;
    __builtin_memcpy(&hi, &p1, 4); hi += bias;
}

__device__ __forceinline__ f16x2 v28_sc_f16x2_splat(const uint16_t* __restrict__ sc_u16, int idx) {
    _Float16 s = *reinterpret_cast<const _Float16*>(sc_u16 + idx);
    return {s, s};
}

__device__ __forceinline__ f16x2 v28_sc_f16x2_pair(const uint16_t* __restrict__ sc_u16, int idx) {
    _Float16 s0 = *reinterpret_cast<const _Float16*>(sc_u16 + idx);
    _Float16 s1 = *reinterpret_cast<const _Float16*>(sc_u16 + idx + 1);
    return {s0, s1};
}

// 100%-Occupancy Wave32 SWAR-16 extractor: computes all 16 features for ONE square in a single
// non-divergent pass (1x calc_flip + 1x legal_moves(O1,P1) instead of 2x across half==0/1!).
__device__ __forceinline__ void swar_v25_full16_f16x8(
    const SwarV25BoardCtx& ctx,
    int sq,
    uint64_t odd_mask,
    f16x8& lo8,
    f16x8& hi8
) {
    using namespace swar_v25_detail;
    const uint64_t bit = 1ULL << sq;
    const bool is_legp = (ctx.legal_p & bit) != 0ULL;
    lo8[0] = (_Float16)((ctx.P & bit) ? 1.0f : 0.0f);
    lo8[1] = (_Float16)((ctx.O & bit) ? 1.0f : 0.0f);
    lo8[2] = (_Float16)(is_legp ? 1.0f : 0.0f);
    lo8[3] = (_Float16)((ctx.legal_o & bit) ? 1.0f : 0.0f);
    lo8[4] = (_Float16)(((ctx.front_p & bit) ? 1.0f : 0.0f) - ((ctx.front_o & bit) ? 1.0f : 0.0f));
    lo8[5] = (_Float16)(((ctx.stab_p  & bit) ? 1.0f : 0.0f) - ((ctx.stab_o  & bit) ? 1.0f : 0.0f));
    if (is_legp) {
        const uint64_t fl       = calc_flip(ctx.P, ctx.O, sq);
        const uint64_t P1       = ctx.P | fl | bit;
        const uint64_t O1       = ctx.O ^ fl;
        const uint64_t emp1     = ctx.empty ^ bit;
        const uint64_t opp_leg1 = legal_moves(O1, P1);
        lo8[6] = (_Float16)((float)popcnt64(fl) * (1.0f / 16.0f));
        lo8[7] = (_Float16)((float)popcnt64(opp_leg1) * (1.0f / 16.0f));
        hi8[0] = (_Float16)((opp_leg1 & CORNERS_BB) ? 1.0f : 0.0f);
        hi8[1] = (_Float16)((opp_leg1 == 0ULL) ? 1.0f : 0.0f);
        hi8[2] = (_Float16)((float)(popcnt64(stable_discs_2d(P1)) - ctx.base_stab_p) * (1.0f / 8.0f));
        hi8[3] = (_Float16)((float)(popcnt64(frontier_discs(P1, emp1)) - ctx.base_front_p) * (1.0f / 8.0f));
        hi8[4] = (_Float16)((float)(popcnt64(adj8(P1) & emp1) - ctx.base_pot_o) * (1.0f / 16.0f));
    } else {
        lo8[6] = (_Float16)0.0f; lo8[7] = (_Float16)0.0f;
        hi8[0] = (_Float16)0.0f; hi8[1] = (_Float16)0.0f; hi8[2] = (_Float16)0.0f;
        hi8[3] = (_Float16)0.0f; hi8[4] = (_Float16)0.0f;
    }
    hi8[5] = (_Float16)(((odd_mask & bit) != 0ULL) ? 1.0f : 0.0f);
    hi8[6] = (_Float16)((ctx.bad_xc & bit) ? 1.0f : 0.0f);
    hi8[7] = (_Float16)((ctx.edge_wedge & bit) ? 1.0f : 0.0f);
}

__device__ __forceinline__ f16x8 swap16_f16x8(f16x8 v) {
    uint32_t w[4];
    __builtin_memcpy(w, &v, 16);
    w[0] = swap16_u32(w[0]);
    w[1] = swap16_u32(w[1]);
    w[2] = swap16_u32(w[2]);
    w[3] = swap16_u32(w[3]);
    f16x8 r;
    __builtin_memcpy(&r, w, 16);
    return r;
}

__device__ __forceinline__ f16x8 ld_w_nf4_as_f16x8(
    const uint8_t* __restrict__ w_base,
    int row,
    int col,
    int stride_bytes,
    const uint32_t* __restrict__ lut256
) {
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(w_base + row * stride_bytes + (col >> 1));
    uint32_t p0 = lut256[raw & 0xFFu];
    uint32_t p1 = lut256[(raw >> 8) & 0xFFu];
    uint32_t p2 = lut256[(raw >> 16) & 0xFFu];
    uint32_t p3 = lut256[raw >> 24];
    f16x8 v;
    __builtin_memcpy(&v, &p0, 4);
    __builtin_memcpy((char*)&v + 4, &p1, 4);
    __builtin_memcpy((char*)&v + 8, &p2, 4);
    __builtin_memcpy((char*)&v + 12, &p3, 4);
    return v;
}

// ============================================================================
// Native RDNA4 (gfx1201) Packed f16x2 SIMD Primitives (2 channels/cycle!)
// - 2x fewer DPP ops, 2x fewer VALU ops, 0 v_alignbit, 0 FP16<->FP32 cvts!
// ============================================================================
template <int CTRL>
__device__ __forceinline__ f16x2 dpp_f16x2(f16x2 v) {
    int bits;
    __builtin_memcpy(&bits, &v, 4);
    int res = __builtin_amdgcn_mov_dpp(bits, CTRL, 0xF, 0xF, true);
    f16x2 r;
    __builtin_memcpy(&r, &res, 4);
    return r;
}

__device__ __forceinline__ f16x2 mask_f16x2(f16x2 v, bool cond) {
    uint32_t bits;
    __builtin_memcpy(&bits, &v, 4);
    bits &= (cond ? 0xFFFFFFFFu : 0u);
    f16x2 r;
    __builtin_memcpy(&r, &bits, 4);
    return r;
}

__device__ __forceinline__ f16x2 select2_disjoint_f16x2(f16x2 a, bool ca, f16x2 b, bool cb) {
    // Mathematically valid iff !(ca && cb): replaces 2x cndmask + v_pk_add_f16 with 2x cndmask!
    uint32_t ab, bb;
    __builtin_memcpy(&ab, &a, 4);
    __builtin_memcpy(&bb, &b, 4);
    uint32_t r = ca ? ab : (cb ? bb : 0u);
    f16x2 out;
    __builtin_memcpy(&out, &r, 4);
    return out;
}

__device__ __forceinline__ f16x2 hswish_f16x2(f16x2 v) {
    // Native RDNA4 gfx1201 VOP3P clamp:1 -> clamps BOTH packed FP16 lanes to [0.0, 1.0] in 1 cycle!
    // hswish(v) = v * clamp(v * (1/6) + 0.5, 0.0, 1.0) -> 2 insns instead of 5 insns + 4 s_delay_alu!
    uint32_t vb, tb;
    __builtin_memcpy(&vb, &v, 4);
    const uint32_t c16 = 0x31553155u; // {(_Float16)(1/6), (_Float16)(1/6)}
    const uint32_t c05 = 0x38003800u; // {(_Float16)0.5,   (_Float16)0.5}
    asm("v_pk_fma_f16 %0, %1, %2, %3 clamp" : "=v"(tb) : "v"(vb), "s"(c16), "s"(c05));
    f16x2 t;
    __builtin_memcpy(&t, &tb, 4);
    return v * t;
}

// Native RDNA4 (gfx1201) hardware bank_mask DPP combiners (0 adds, 0 cndmasks!)
// 16-lane DPP row banks: Bank0={0..3}, Bank1={4..7}, Bank2={8..11}, Bank3={12..15}
//   rb==0 -> bank_mask:0x3 | rb==1 -> bank_mask:0xc | col<4 -> bank_mask:0x5 | col>=4 -> bank_mask:0xa
__device__ __forceinline__ f16x2 dpp_shl8_shr8_f16x2(f16x2 a_for_rb0, f16x2 b_for_rb1) {
    uint32_t ab, bb, out_b;
    __builtin_memcpy(&ab, &a_for_rb0, 4);
    __builtin_memcpy(&bb, &b_for_rb1, 4);
    asm("v_mov_b32_dpp %0, %1 row_shl:8 row_mask:0xf bank_mask:0x3 bound_ctrl:1\n\t"
        "v_mov_b32_dpp %0, %2 row_shr:8 row_mask:0xf bank_mask:0xc bound_ctrl:1"
        : "=&v"(out_b) : "v"(ab), "v"(bb));
    f16x2 out;
    __builtin_memcpy(&out, &out_b, 4);
    return out;
}

__device__ __forceinline__ f16x2 dpp_shl9_shr9_f16x2(f16x2 v) {
    uint32_t vb, out_b;
    __builtin_memcpy(&vb, &v, 4);
    asm("v_mov_b32_dpp %0, %1 row_shl:9 row_mask:0xf bank_mask:0x3 bound_ctrl:1\n\t"
        "v_mov_b32_dpp %0, %1 row_shr:9 row_mask:0xf bank_mask:0xc bound_ctrl:1"
        : "=&v"(out_b) : "v"(vb));
    f16x2 out;
    __builtin_memcpy(&out, &out_b, 4);
    return out;
}

__device__ __forceinline__ f16x2 dpp_anti_pair2_f16x2(f16x2 v, bool not_0_15) {
    uint32_t vb, out_b;
    __builtin_memcpy(&vb, &v, 4);
    asm("v_mov_b32_dpp %0, %1 row_shl:7 row_mask:0xf bank_mask:0x3 bound_ctrl:1\n\t"
        "v_mov_b32_dpp %0, %1 row_shr:7 row_mask:0xf bank_mask:0xc bound_ctrl:1"
        : "=&v"(out_b) : "v"(vb));
    out_b &= (not_0_15 ? 0xFFFFFFFFu : 0u);
    f16x2 out;
    __builtin_memcpy(&out, &out_b, 4);
    return v + out;
}

__device__ __forceinline__ f16x2 dpp_shl4_bm5_over_f16x2(f16x2 base, f16x2 src) {
    uint32_t rb_b, sb;
    __builtin_memcpy(&rb_b, &base, 4);
    __builtin_memcpy(&sb,   &src,  4);
    asm("v_mov_b32_dpp %0, %1 row_shl:4 row_mask:0xf bank_mask:0x5 bound_ctrl:1"
        : "+v"(rb_b) : "v"(sb));
    f16x2 out;
    __builtin_memcpy(&out, &rb_b, 4);
    return out;
}

__device__ __forceinline__ f16x2 dpp_shr4_bma_over_f16x2(f16x2 base, f16x2 src) {
    uint32_t rb_b, sb;
    __builtin_memcpy(&rb_b, &base, 4);
    __builtin_memcpy(&sb,   &src,  4);
    asm("v_mov_b32_dpp %0, %1 row_shr:4 row_mask:0xf bank_mask:0xa bound_ctrl:1"
        : "+v"(rb_b) : "v"(sb));
    f16x2 out;
    __builtin_memcpy(&out, &rb_b, 4);
    return out;
}

__device__ __forceinline__ f16x2 stripe16_sum_f16x2(f16x2 v) {
    v += dpp_f16x2<0x0B1>(v);
    v += dpp_f16x2<0x04E>(v);
    v += dpp_f16x2<0x141>(v);
    v += dpp_shl8_shr8_f16x2(v, v);
    return v;
}

// 32-bit word rotation (2 FP16 channels/step, ZERO v_alignbit!)
__device__ __forceinline__ f16x2 pop_rot_f16x2(uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
    uint32_t old0 = w0;
    w0 = w1; w1 = w2; w2 = w3; w3 = old0;
    f16x2 r;
    __builtin_memcpy(&r, &old0, 4);
    return r;
}

__device__ __forceinline__ void push_rot_f16x2(uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, f16x2 val) {
    uint32_t bits;
    __builtin_memcpy(&bits, &val, 4);
    w0 = w1; w1 = w2; w2 = w3; w3 = bits;
}

// Packed f16x2 Pure-DPP Diagonal Axial Sum using RDNA4 gfx1201 hardware bank_mask!
// aw_dg_g_8 already includes (gamma * 0.125f) so 0 extra scale/mul insns per stripe!
__device__ __forceinline__ void add_diag_axial_dpp_f16x2(
    f16x2 n0, f16x2 n1, f16x2 n2, f16x2 n3,
    int sq16, int col, f16x2 aw_dg_g_8,
    f16x2& d0, f16x2& d1, f16x2& d2, f16x2& d3
) {
    const bool m_c6 = (col < 6);
    const bool m_c2 = (col >= 2);
    const bool not_0_15 = (sq16 != 0) && (sq16 != 15);

    // Main Diagonal (dr=+1, dc=+1): bank_mask shl9|shr9 (0 adds!) + bank_mask shl4/shr4 (0 2nd cndmask!)
    f16x2 ms0, ms1, ms2, ms3;
    {
        f16x2 a0 = n0 + dpp_shl9_shr9_f16x2(n0);
        f16x2 a1 = n1 + dpp_shl9_shr9_f16x2(n1);
        f16x2 a2 = n2 + dpp_shl9_shr9_f16x2(n2);
        f16x2 a3 = n3 + dpp_shl9_shr9_f16x2(n3);

        auto down2 = [&](f16x2 v) -> f16x2 {
            return select2_disjoint_f16x2(dpp_f16x2<0x102>(v), m_c6, dpp_f16x2<0x117>(v), sq16 == 14);
        };
        auto up2 = [&](f16x2 v) -> f16x2 {
            return select2_disjoint_f16x2(dpp_f16x2<0x112>(v), m_c2, dpp_f16x2<0x107>(v), sq16 == 1);
        };

        f16x2 b0 = a0 + down2(a1);
        f16x2 b1 = a1 + up2(a0);
        f16x2 b2 = a2 + down2(a3);
        f16x2 b3 = a3 + up2(a2);

        ms0 = b0 + dpp_shl4_bm5_over_f16x2(mask_f16x2(dpp_f16x2<0x115>(b2), sq16 == 12), b2);
        ms1 = b1 + down2(b2);
        ms2 = b2 + up2(b1);
        ms3 = b3 + dpp_shr4_bma_over_f16x2(mask_f16x2(dpp_f16x2<0x105>(b1), sq16 == 3), b1);
    }

    // Anti-Diagonal (dr=+1, dc=-1): bank_mask pair2 + bank_mask shl4/shr4!
    {
        f16x2 e0 = dpp_anti_pair2_f16x2(n0, not_0_15);
        f16x2 e1 = dpp_anti_pair2_f16x2(n1, not_0_15);
        f16x2 e2 = dpp_anti_pair2_f16x2(n2, not_0_15);
        f16x2 e3 = dpp_anti_pair2_f16x2(n3, not_0_15);

        auto down2 = [&](f16x2 v) -> f16x2 {
            return select2_disjoint_f16x2(dpp_f16x2<0x112>(v), m_c2, dpp_f16x2<0x119>(v), sq16 == 9);
        };
        auto up2 = [&](f16x2 v) -> f16x2 {
            return select2_disjoint_f16x2(dpp_f16x2<0x102>(v), m_c6, dpp_f16x2<0x109>(v), sq16 == 6);
        };

        f16x2 f0 = e0 + down2(e1);
        f16x2 f1 = e1 + up2(e0);
        f16x2 f2 = e2 + down2(e3);
        f16x2 f3 = e3 + up2(e2);

        f16x2 as0 = f0 + dpp_shr4_bma_over_f16x2(mask_f16x2(dpp_f16x2<0x11B>(f2), sq16 == 11), f2);
        f16x2 as1 = f1 + down2(f2);
        f16x2 as2 = f2 + up2(f1);
        f16x2 as3 = f3 + dpp_shl4_bm5_over_f16x2(mask_f16x2(dpp_f16x2<0x10B>(f1), sq16 == 4), f1);

        d0 += (ms0 + as0) * aw_dg_g_8;
        d1 += (ms1 + as1) * aw_dg_g_8;
        d2 += (ms2 + as2) * aw_dg_g_8;
        d3 += (ms3 + as3) * aw_dg_g_8;
    }
}

template <bool COMPILE_POLICY, bool LAST_BLK_Q8 = false, bool USE_NF4 = false, bool USE_P2 = false>
__device__ __forceinline__ void eval_one_board_v29(
    const uint8_t* __restrict__ smem,
    uint64_t P,
    uint64_t O,
    bool need_policy,
    float& out_val_disc,
    float& out_win_logit,
    float* __restrict__ out_pol,
    const uint32_t* __restrict__ sm_nf4_lut = nullptr
) {
    using L = Aoi64V29LayoutT<LAST_BLK_Q8, USE_NF4, USE_P2>;
    constexpr int C  = L::C;   // 48
    constexpr int CK = L::CK;  // 3

    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(smem + L::OFF_SCALES);
    const int8_t*   wb     = reinterpret_cast<const int8_t*>(smem);
    const uint8_t*  ub     = smem;

    const int lane  = threadIdx.x & 31;
    const int sq16  = lane & 15;
    const int half  = lane >> 4;
    const int rb    = sq16 >> 3;
    const int col   = lane & 7;
    const int khalf = half * 8;

    // Force wave-uniform P, O into SGPR pairs -> promotes ALL board-level 64-bit bitboards to 64-bit SALU!
    auto rfl_u64 = [](uint64_t v) -> uint64_t {
        uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v);
        uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(v >> 32));
        return ((uint64_t)hi << 32) | (uint64_t)lo;
    };
    P = rfl_u64(P);
    O = rfl_u64(O);

    uint64_t empty    = ~(P | O);
    uint64_t legal_p  = legal_moves(P, O);
    uint64_t legal_o  = legal_moves(O, P);
    uint64_t front_p  = frontier_discs(P, empty);
    uint64_t front_o  = frontier_discs(O, empty);

    // 1. 2-Pass 100%-Occupancy Wave32 SWAR-16 Features FIRST (while pattern/global SGPRs aren't live -> 0 SGPR spills!)
    //    Uses 4 explicit register vars in0..in3 (0 scratch!) & 1x calc_flip/legal_moves per square!
    f16x8 in0, in1, in2, in3;
    {
        SwarV25BoardCtx sctx;
        sctx.P            = P;
        sctx.O            = O;
        sctx.empty        = empty;
        sctx.legal_p      = legal_p;
        sctx.legal_o      = legal_o;
        sctx.front_p      = front_p;
        sctx.front_o      = front_o;
        sctx.stab_p       = swar_v25_detail::stable_discs_2d(P);
        sctx.stab_o       = swar_v25_detail::stable_discs_2d(O);
        sctx.bad_xc       = swar_v25_detail::bad_xc_mask(empty);
        sctx.edge_wedge   = swar_v25_detail::edge_wedge_mask(O, empty);
        sctx.base_stab_p  = popcnt64(sctx.stab_p);
        sctx.base_front_p = popcnt64(front_p);
        sctx.base_pot_o   = popcnt64(swar_v25_detail::adj8(P) & empty);
        uint64_t odd_mask = swar_v25_detail::empty_odd_parity_mask(empty);

        #pragma unroll 1
        for (int hb = 0; hb < 2; ++hb) {
            f16x8 lo8, hi8;
            swar_v25_full16_f16x8(sctx, hb * 32 + lane, odd_mask, lo8, hi8);
            f16x8 hi_sw  = swap16_f16x8(hi8);
            f16x8 lo_sw  = swap16_f16x8(lo8);
            f16x8 v_even = (half == 0) ? lo8 : hi_sw;
            f16x8 v_odd  = (half == 0) ? lo_sw : hi8;
            if (hb == 0) { in0 = v_even; in1 = v_odd; }
            else         { in2 = v_even; in3 = v_odd; }
        }
    }

    uint64_t stable_p = edge_stable_discs(P);
    uint64_t stable_o = edge_stable_discs(O);

    int empties  = 64 - popcnt64(P | O);
    float phase  = (float)empties * (1.0f / 60.0f);
    float phase2 = phase * phase;

    // 2. Single-Wave 22-Instance 1-Phase 5-Family Pattern Eval (+ O29P Base-INT8 + (t-0.5)*Delta(NF4) + PAT Phase-FiLM!)
    float pv_lane = 0.0f;
    if (lane < 22) {
        if constexpr (!USE_P2) {
            pv_lane = eval_pattern_p5_v28<1,
                                          L::OFF_PAT_C24, L::OFF_PAT_EDGE, L::OFF_PAT_ROW2, L::OFF_PAT_D8, L::OFF_PAT_D7,
                                          L::SC_PAT_C24,  L::SC_PAT_EDGE,  L::SC_PAT_ROW2,  L::SC_PAT_D8,  L::SC_PAT_D7>(
                          wb, sc_u16, P, O, empties, lane);
        } else {
            uint32_t pk = 0u;
            int len = (lane >= 18) ? 7 : 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < len) {
                    int sq = (int)P5_SQS[lane][i];
                    uint32_t tr = ((P >> sq) & 1ULL) ? 1u : (((O >> sq) & 1ULL) ? 2u : 0u);
                    pk |= (tr << (i * 2));
                }
            }
            int fam = (lane < 8) ? 0 : ((lane < 12) ? 1 : ((lane < 16) ? 2 : ((lane < 18) ? 3 : 4)));
            CanonPat cp = (fam == 0) ? canon_nosym_swap_8_packed(pk)
                        : ((fam < 4) ? canon_pal_swap_8_packed(pk) : canon_pal_swap_7_packed(pk));
            if (cp.sign != 0) {
                int base_off = (fam == 0) ? L::OFF_PAT_C24 : ((fam == 1) ? L::OFF_PAT_EDGE : ((fam == 2) ? L::OFF_PAT_ROW2 : ((fam == 3) ? L::OFF_PAT_D8 : L::OFF_PAT_D7)));
                int sc_base  = (fam == 0) ? L::SC_PAT_C24  : ((fam == 1) ? L::SC_PAT_EDGE  : ((fam == 2) ? L::SC_PAT_ROW2  : ((fam == 3) ? L::SC_PAT_D8  : L::SC_PAT_D7)));
                float sgn = (float)cp.sign;
                float v = (float)wb[base_off + cp.idx] * v28_sc(sc_u16, sc_base) * sgn;
                if (fam == 0 || fam == 4) {
                    float dt_ph = fminf(1.0f, fmaxf(0.0f, ((float)empties - 14.0f) * (1.0f / 34.0f))) - 0.5f;
                    int d_off = (fam == 0) ? L::OFF_PAT_C24_DELTA : L::OFF_PAT_D7_DELTA;
                    int d_sc  = (fam == 0) ? L::SC_PAT_C24_DELTA  : L::SC_PAT_D7_DELTA;
                    uint8_t db = ub[d_off + (cp.idx >> 1)];
                    uint32_t pair_u32 = sm_nf4_lut[db];
                    f16x2 pair_h;
                    __builtin_memcpy(&pair_h, &pair_u32, 4);
                    float nv = (float)((cp.idx & 1) ? pair_h[1] : pair_h[0]);
                    v = fmaf(dt_ph, nv * v28_sc(sc_u16, d_sc) * sgn, v);
                }
                float sc_pf = v28_sc(sc_u16, L::SC_PAT_FILM);
                float pf0 = (float)wb[L::OFF_PAT_FILM + fam] * sc_pf;
                float pf1 = (float)wb[L::OFF_PAT_FILM + 5 + fam] * sc_pf;
                pv_lane = v * fmaf(phase2, pf1, fmaf(phase, pf0, 1.0f));
            }
        }
    }

    float h0 = readlane_f32(pv_lane, 0), v0 = readlane_f32(pv_lane, 4);
    float h1 = readlane_f32(pv_lane, 1), v1 = readlane_f32(pv_lane, 5);
    float h2 = readlane_f32(pv_lane, 2), v2 = readlane_f32(pv_lane, 6);
    float h3 = readlane_f32(pv_lane, 3), v3 = readlane_f32(pv_lane, 7);

    float q24s_0 = h0 + v0, q24s_1 = h1 + v1, q24s_2 = h2 + v2, q24s_3 = h3 + v3;
    float q24m_0 = fmaxf(h0, v0), q24m_1 = fmaxf(h1, v1), q24m_2 = fmaxf(h2, v2), q24m_3 = fmaxf(h3, v3);

    float ps0 = q24s_0 + q24s_1 + q24s_2 + q24s_3;
    float ps1 = readlane_f32(pv_lane, 8)  + readlane_f32(pv_lane, 9)  + readlane_f32(pv_lane, 10) + readlane_f32(pv_lane, 11);
    float ps2 = readlane_f32(pv_lane, 12) + readlane_f32(pv_lane, 13) + readlane_f32(pv_lane, 14) + readlane_f32(pv_lane, 15);
    float ps3 = readlane_f32(pv_lane, 16) + readlane_f32(pv_lane, 17);
    float ps4 = readlane_f32(pv_lane, 18) + readlane_f32(pv_lane, 19) + readlane_f32(pv_lane, 20) + readlane_f32(pv_lane, 21);
    float pat_tot = ps0 + ps1 + ps2 + ps3 + ps4;

    float c24s_max = fmaxf(fmaxf(q24s_0, q24s_1), fmaxf(q24s_2, q24s_3));
    float c24s_min = fminf(fminf(q24s_0, q24s_1), fminf(q24s_2, q24s_3));
    float c24m_max = fmaxf(fmaxf(q24m_0, q24m_1), fmaxf(q24m_2, q24m_3));
    float c24m_min = fminf(fminf(q24m_0, q24m_1), fminf(q24m_2, q24m_3));

    // Frozen OLS5 Carrier f0(s) early while bitboards are hot in registers
    float f0_carrier = 0.0f;
    {
        constexpr uint64_t CORNER_MASK = 0x8100000000000081ULL;
        float t_f0  = fminf(1.0f, fmaxf(0.0f, ((float)empties - 14.0f) * (1.0f / 28.0f)));
        float sc_lo = v28_sc(sc_u16, L::SC_F0_LO) * (1.0f - t_f0);
        float sc_hi = v28_sc(sc_u16, L::SC_F0_HI) * t_f0;
        const int8_t* fl = wb + L::OFF_F0_LO;
        const int8_t* fh = wb + L::OFF_F0_HI;
        auto fw = [&](int k) -> float { return fmaf((float)fl[k], sc_lo, (float)fh[k] * sc_hi); };
        float f0 = ps0 * fw(0) + ps1 * fw(1) + ps2 * fw(2) + ps3 * fw(3) + ps4 * fw(4);
        f0 = fmaf((float)(popcnt64(P) - popcnt64(O)), fw(5), f0);
        f0 = fmaf((float)(popcnt64(legal_p) - popcnt64(legal_o)), fw(6), f0);
        f0 = fmaf((float)(popcnt64(stable_p) - popcnt64(stable_o)), fw(7), f0);
        f0 = fmaf((float)(popcnt64(front_p) - popcnt64(front_o)), fw(8), f0);
        f0 = fmaf((float)(popcnt64(P & CORNER_MASK) - popcnt64(O & CORNER_MASK)), fw(9), f0);
        f0 = fmaf((empties & 1) ? 1.0f : -1.0f, fw(10), f0);
        f0 += fw(11);
        f0_carrier = readlane_f32(f0 * (1.0f / 64.0f), 0);
    }

    float gl24_lane = compute_glob_lane_v5(lane, P, O, legal_p, legal_o, front_p, front_o, stable_p, stable_o);
    float aux_lane = gl24_lane;
    if (lane == 24)      aux_lane = ps0;
    else if (lane == 25) aux_lane = ps1;
    else if (lane == 26) aux_lane = ps2;
    else if (lane == 27) aux_lane = ps3;
    else if (lane == 28) aux_lane = ps4;
    else if (lane == 29) aux_lane = c24s_max;
    else if (lane == 30) aux_lane = c24s_min;
    else if (lane == 31) aux_lane = phase2;

    const int8_t* gw = wb + L::OFF_GLOB_W;
    float g_ctx0 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[0 * 32 + lane]) * v28_sc(sc_u16, L::sc_glob_w(0))), 0);
    float g_ctx1 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[1 * 32 + lane]) * v28_sc(sc_u16, L::sc_glob_w(1))), 0);
    float g_ctx2 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[2 * 32 + lane]) * v28_sc(sc_u16, L::sc_glob_w(2))), 0);
    float g_ctx3 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[3 * 32 + lane]) * v28_sc(sc_u16, L::sc_glob_w(3))), 0);
    float g_ctx4 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[4 * 32 + lane]) * v28_sc(sc_u16, L::sc_glob_w(4))), 0);
    float g_ctx5 = readlane_f32(fast_tanh_f32(wave32_sum_v19(aux_lane * (float)gw[5 * 32 + lane]) * v28_sc(sc_u16, L::sc_glob_w(5))), 0);

    // Compact Stem WMMA + Hoisted Channel Bias (4 stripes fused per ck -> -1,600 insns!)
    f16x8 x[4][CK];
    {
        float sc_spg  = v28_sc(sc_u16, L::SC_STEM_PAT_G);
        float sc_sph0 = v28_sc(sc_u16, L::SC_STEM_PH_W + 0);
        float sc_sph1 = v28_sc(sc_u16, L::SC_STEM_PH_W + 1);
        float sc_sqg0 = v28_sc(sc_u16, L::SC_STEM_Q_G  + 0);
        float sc_sqg1 = v28_sc(sc_u16, L::SC_STEM_Q_G  + 1);
        const int8_t* sw_i8 = wb + L::OFF_STEM_W;
        const int8_t* spg   = wb + L::OFF_STEM_PAT_G;
        const int8_t* sqg   = wb + L::OFF_STEM_Q_G;
        const int8_t* spb   = wb + L::OFF_STEM_POS_B;
        const int8_t* sph   = wb + L::OFF_STEM_PH_W;

        int orb0 = sq_d4_orbit(0  + sq16), orb1 = sq_d4_orbit(16 + sq16);
        int orb2 = sq_d4_orbit(32 + sq16), orb3 = sq_d4_orbit(48 + sq16);
        float sc_p0 = v28_sc(sc_u16, L::sc_stem_pos_b(orb0));
        float sc_p1 = v28_sc(sc_u16, L::sc_stem_pos_b(orb1));
        float sc_p2 = v28_sc(sc_u16, L::sc_stem_pos_b(orb2));
        float sc_p3 = v28_sc(sc_u16, L::sc_stem_pos_b(orb3));
        const int8_t* spb0 = spb + orb0 * C;
        const int8_t* spb1 = spb + orb1 * C;
        const int8_t* spb2 = spb + orb2 * C;
        const int8_t* spb3 = spb + orb3 * C;
        // st=0,1 have row<4 (q in {0,1} by col>=4); st=2,3 have row>=4 (q in {2,3} by col>=4)!
        float q14_top = ((col >= 4) ? q24s_1 : q24s_0) * sc_sqg0;
        float q15_top = ((col >= 4) ? q24m_1 : q24m_0) * sc_sqg1;
        float q14_bot = ((col >= 4) ? q24s_3 : q24s_2) * sc_sqg0;
        float q15_bot = ((col >= 4) ? q24m_3 : q24m_2) * sc_sqg1;

        // Compact Stem WMMA + Packed f16x2 Hoisted Bias (ds_load_b64 + 2-insn clamp hswish, 0 v_mov rotations!)
        f16x2 sc_spg_2  = v28_sc_f16x2_splat(sc_u16, L::SC_STEM_PAT_G);
        f16x2 sc_sph0_2 = v28_sc_f16x2_splat(sc_u16, L::SC_STEM_PH_W + 0);
        f16x2 sc_sph1_2 = v28_sc_f16x2_splat(sc_u16, L::SC_STEM_PH_W + 1);
        f16x2 sc_sqg0_2 = v28_sc_f16x2_splat(sc_u16, L::SC_STEM_Q_G  + 0);
        f16x2 sc_sqg1_2 = v28_sc_f16x2_splat(sc_u16, L::SC_STEM_Q_G  + 1);
        f16x2 sc_p0_2   = v28_sc_f16x2_splat(sc_u16, L::sc_stem_pos_b(orb0));
        f16x2 sc_p1_2   = v28_sc_f16x2_splat(sc_u16, L::sc_stem_pos_b(orb1));
        f16x2 sc_p2_2   = v28_sc_f16x2_splat(sc_u16, L::sc_stem_pos_b(orb2));
        f16x2 sc_p3_2   = v28_sc_f16x2_splat(sc_u16, L::sc_stem_pos_b(orb3));
        f16x2 ptot_2    = {(_Float16)pat_tot, (_Float16)pat_tot};
        f16x2 sph_2     = {(_Float16)phase,   (_Float16)phase};
        f16x2 sph2_2    = {(_Float16)phase2,  (_Float16)phase2};
        f16x2 q14t_2    = {(_Float16)q14_top, (_Float16)q14_top};
        f16x2 q15t_2    = {(_Float16)q15_top, (_Float16)q15_top};
        f16x2 q14b_2    = {(_Float16)q14_bot, (_Float16)q14_bot};
        f16x2 q15b_2    = {(_Float16)q15_bot, (_Float16)q15_bot};
        auto pair_of_s  = [](const f16x8& v, int k) -> f16x2 { return {v[k * 2], v[k * 2 + 1]}; };

        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            const int cb = ck * 16 + khalf;
            f16x8 sw_tile = ld_w_i8_as_f16x8<0>(sw_i8, ck * 16 + sq16, khalf, L::C_IN);
            f32x8 a0 = {0,0,0,0,0,0,0,0}, a1 = a0, a2 = a0, a3 = a0;
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(sw_tile, in0, a0);
            a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(sw_tile, in1, a1);
            a2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(sw_tile, in2, a2);
            a3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(sw_tile, in3, a3);

            f16x8 v_spg  = ld_w_i8_as_f16x8<0>(spg,     0, cb, 0);
            f16x8 v_sph0 = ld_w_i8_as_f16x8<0>(sph,     0, cb, 0);
            f16x8 v_sph1 = ld_w_i8_as_f16x8<0>(sph + C, 0, cb, 0);
            f16x8 v_sqg0 = ld_w_i8_as_f16x8<0>(sqg,     0, cb, 0);
            f16x8 v_sqg1 = ld_w_i8_as_f16x8<0>(sqg + C, 0, cb, 0);
            f16x8 v_p0   = ld_w_i8_as_f16x8<0>(spb0,    0, cb, 0);
            f16x8 v_p1   = ld_w_i8_as_f16x8<0>(spb1,    0, cb, 0);
            f16x8 v_p2   = ld_w_i8_as_f16x8<0>(spb2,    0, cb, 0);
            f16x8 v_p3   = ld_w_i8_as_f16x8<0>(spb3,    0, cb, 0);

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int c0 = cb + k * 2;
                f16x2 sw2  = USE_P2 ? v28_sc_f16x2_splat(sc_u16, L::SC_STEM_W)
                                    : v28_sc_f16x2_pair(sc_u16, L::SC_STEM_W + c0);
                f16x2 sh   = ptot_2 * (pair_of_s(v_spg, k) * sc_spg_2)
                           + sph_2  * (pair_of_s(v_sph0, k) * sc_sph0_2)
                           + sph2_2 * (pair_of_s(v_sph1, k) * sc_sph1_2);
                f16x2 q0v  = pair_of_s(v_sqg0, k);
                f16x2 q1v  = pair_of_s(v_sqg1, k);
                f16x2 top  = sh + q14t_2 * q0v + q15t_2 * q1v;
                f16x2 bot  = sh + q14b_2 * q0v + q15b_2 * q1v;

                f16x2 h0 = hswish_f16x2(f16x2{(_Float16)a0[k*2], (_Float16)a0[k*2+1]} * sw2 + (top + pair_of_s(v_p0, k) * sc_p0_2));
                f16x2 h1 = hswish_f16x2(f16x2{(_Float16)a1[k*2], (_Float16)a1[k*2+1]} * sw2 + (top + pair_of_s(v_p1, k) * sc_p1_2));
                f16x2 h2 = hswish_f16x2(f16x2{(_Float16)a2[k*2], (_Float16)a2[k*2+1]} * sw2 + (bot + pair_of_s(v_p2, k) * sc_p2_2));
                f16x2 h3 = hswish_f16x2(f16x2{(_Float16)a3[k*2], (_Float16)a3[k*2+1]} * sw2 + (bot + pair_of_s(v_p3, k) * sc_p3_2));
                x[0][ck][k*2] = h0[0]; x[0][ck][k*2+1] = h0[1];
                x[1][ck][k*2] = h1[0]; x[1][ck][k*2+1] = h1[1];
                x[2][ck][k*2] = h2[0]; x[2][ck][k*2+1] = h2[1];
                x[3][ck][k*2] = h3[0]; x[3][ck][k*2+1] = h3[1];
            }
        }
        (void)sc_sqg0_2; (void)sc_sqg1_2; (void)sc_p0; (void)sc_p1; (void)sc_p2; (void)sc_p3;
        (void)sc_spg; (void)sc_sph0; (void)sc_sph1;
    }

    // 3. 6 Untied Uniform C=48 Axial+Diag+INT4-PW+SE Blocks (SE on ALL 6 ticks, Mid-PE after tick==2!)
    #pragma unroll 1
    for (int tick = 0; tick < L::N_TICKS; ++tick) {
        int boff = L::blk_off(tick);
        int bsc  = L::blk_sc_base(tick);

        const f16x2 sc_trg_2 = v28_sc_f16x2_splat(sc_u16, L::sc_tick_rms_g(tick));
        const f16x2 sc_tg_2  = v28_sc_f16x2_splat(sc_u16, L::sc_tick_g(tick));
        const f16x2 sc_tb_2  = v28_sc_f16x2_splat(sc_u16, L::sc_tick_b(tick));
        const f16x2 sc_ax0_2 = v28_sc_f16x2_splat(sc_u16, bsc + L::bsc_ax_w(0)); // 0.125f applied to rs/cs in f16x2!
        const f16x2 sc_ax1_2 = v28_sc_f16x2_splat(sc_u16, bsc + L::bsc_ax_w(1)); // 1/64 applied to gs in f16x2!
        const f16x2 sc_ax2_2 = v28_sc_f16x2_splat(sc_u16, bsc + L::bsc_ax_w(2)); // 0.125f applied to diag in f16x2!
        const f16x2 sc_db_2  = v28_sc_f16x2_splat(sc_u16, bsc + L::BSC_DW_B);
        const f16x2 sc_ph0_2 = v28_sc_f16x2_splat(sc_u16, bsc + L::bsc_ph_w(0));
        const f16x2 sc_ph1_2 = v28_sc_f16x2_splat(sc_u16, bsc + L::bsc_ph_w(1));
        const f16x2 sc_fg0_2 = v28_sc_f16x2_splat(sc_u16, bsc + L::bsc_film_g(0));
        const f16x2 sc_fg1_2 = v28_sc_f16x2_splat(sc_u16, bsc + L::bsc_film_g(1));
        const f16x2 sc_b1_2  = v28_sc_f16x2_splat(sc_u16, bsc + L::BSC_PW1_B);
        const f16x2 sc_b2_2  = v28_sc_f16x2_splat(sc_u16, bsc + L::BSC_PW2_B);
        const f16x2 sc_dw0_p2 = USE_P2 ? v28_sc_f16x2_splat(sc_u16, bsc + L::BSC_DW_W + 0) : f16x2{0,0};
        const f16x2 sc_dw1_p2 = USE_P2 ? v28_sc_f16x2_splat(sc_u16, bsc + L::BSC_DW_W + 1) : f16x2{0,0};
        const f16x2 sc_dw2_p2 = USE_P2 ? v28_sc_f16x2_splat(sc_u16, bsc + L::BSC_DW_W + 2) : f16x2{0,0};
        const f16x2 ph_2     = {(_Float16)phase,  (_Float16)phase};
        const f16x2 ph2_2    = {(_Float16)phase2, (_Float16)phase2};
        const f16x2 c1_2     = {(_Float16)1.0f,   (_Float16)1.0f};

        const int8_t*  trg   = wb + L::OFF_TICK_RMS_G + tick * C;
        const int8_t*  tg    = wb + L::OFF_TICK_G     + tick * C;
        const int8_t*  tb    = wb + L::OFF_TICK_B     + tick * C;
        const int8_t*  dw    = wb + boff + L::BO_DW_W;
        const int8_t*  ax    = wb + boff + L::BO_AX_W;
        const int8_t*  db    = wb + boff + L::BO_DW_B;
        const int8_t*  phw   = wb + boff + L::BO_PH_W;
        const int8_t*  fgw   = wb + boff + L::BO_FILM_G;
        const bool is_q8 = LAST_BLK_Q8 && (tick == L::N_TICKS - 1);
        const uint8_t* pw1_u = ub + boff + L::BO_PW1_W;
        const int8_t*  pw1_s = wb + boff + L::BO_PW1_W;
        const int8_t*  pb1   = wb + boff + (is_q8 ? L::BO_PW1_B_Q8 : L::BO_PW1_B);
        const uint8_t* pw2_u = ub + boff + L::BO_PW2_W;
        const int8_t*  pw2_s = wb + boff + L::BO_PW2_W_Q8;
        const int8_t*  pb2   = wb + boff + (is_q8 ? L::BO_PW2_B_Q8 : L::BO_PW2_B);
        const float pw2_sc_mul = is_q8 ? 32.0f : (USE_NF4 ? 1.0f : 2.0f);
        const f16x2 pw2_sc_mul_2 = {(_Float16)pw2_sc_mul, (_Float16)pw2_sc_mul};

        auto calc_inv = [&](int st) -> float {
            float ss = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) ss = fdot2_sum_sq_f16x8(x[st][ck], ss);
            ss += swap16_f32(ss);
            return rsqrtf(ss * (1.0f / (float)C) + 1e-5f);
        };
        f16x2 inv0_2 = {(_Float16)calc_inv(0), (_Float16)calc_inv(0)};
        f16x2 inv1_2 = {(_Float16)calc_inv(1), (_Float16)calc_inv(1)};
        f16x2 inv2_2 = {(_Float16)calc_inv(2), (_Float16)calc_inv(2)};
        f16x2 inv3_2 = {(_Float16)calc_inv(3), (_Float16)calc_inv(3)};

        // 3a. Packed f16x2 Spatial Mixing (21.8 KiB 6xBLK <= 32 KiB L0 I$ resident + gfx1201 bank_mask DPP!) -> u[4][3]
        f16x8 u[4][CK];
        const f16x2 c_18  = {(_Float16)0.125f, (_Float16)0.125f};
        const f16x2 c_164 = {(_Float16)(1.0f / 64.0f), (_Float16)(1.0f / 64.0f)};
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            const int cb = ck * 16 + khalf;
            uint32_t x0w0, x0w1, x0w2, x0w3, x1w0, x1w1, x1w2, x1w3;
            uint32_t x2w0, x2w1, x2w2, x2w3, x3w0, x3w1, x3w2, x3w3;
            {
                uint32_t t[4];
                __builtin_memcpy(t, &x[0][ck], 16); x0w0=t[0]; x0w1=t[1]; x0w2=t[2]; x0w3=t[3];
                __builtin_memcpy(t, &x[1][ck], 16); x1w0=t[0]; x1w1=t[1]; x1w2=t[2]; x1w3=t[3];
                __builtin_memcpy(t, &x[2][ck], 16); x2w0=t[0]; x2w1=t[1]; x2w2=t[2]; x2w3=t[3];
                __builtin_memcpy(t, &x[3][ck], 16); x3w0=t[0]; x3w1=t[1]; x3w2=t[2]; x3w3=t[3];
            }
            uint32_t u0w0=0, u0w1=0, u0w2=0, u0w3=0, u1w0=0, u1w1=0, u1w2=0, u1w3=0;
            uint32_t u2w0=0, u2w1=0, u2w2=0, u2w3=0, u3w0=0, u3w1=0, u3w2=0, u3w3=0;

            #pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int c0 = cb + k * 2;
                f16x2 gam = c1_2 + ld_i8x2_as_f16x2(tg + c0) * sc_tg_2
                          + (ld_i8x2_as_f16x2(fgw + c0) * sc_fg0_2) * ph_2
                          + (ld_i8x2_as_f16x2(fgw + C + c0) * sc_fg1_2) * ph2_2;
                f16x2 bet = ld_i8x2_as_f16x2(tb + c0) * sc_tb_2
                          + (ld_i8x2_as_f16x2(phw + c0) * sc_ph0_2) * ph_2
                          + (ld_i8x2_as_f16x2(phw + C + c0) * sc_ph1_2) * ph2_2
                          + (ld_i8x2_as_f16x2(db + c0) * sc_db_2) * gam;
                f16x2 aw_rc_g = (ld_i8x2_as_f16x2(ax + c0) * sc_ax0_2) * (gam * c_18);
                f16x2 aw_g_g  = (ld_i8x2_as_f16x2(ax + C + c0) * sc_ax1_2) * gam;
                f16x2 aw_dg_g = (ld_i8x2_as_f16x2(ax + 2 * C + c0) * sc_ax2_2) * (gam * c_18);
                f16x2 g2      = ld_i8x2_as_f16x2(trg + c0) * sc_trg_2;

                const uint16_t* dw16 = reinterpret_cast<const uint16_t*>(dw + c0 * 3);
                const uint32_t dw_lo = (uint32_t)dw16[0] | ((uint32_t)dw16[1] << 16);
                const uint32_t dw_hi = (uint32_t)dw16[2];
                f16x2 kc, ko, kd;
                if constexpr (USE_P2) {
                    kc = i8x2_u16_to_f16x2(__builtin_amdgcn_perm(dw_hi, dw_lo, 0x0C0C0300u)) * (sc_dw0_p2 * gam);
                    ko = i8x2_u16_to_f16x2(__builtin_amdgcn_perm(dw_hi, dw_lo, 0x0C0C0401u)) * (sc_dw1_p2 * gam);
                    kd = i8x2_u16_to_f16x2(__builtin_amdgcn_perm(dw_hi, dw_lo, 0x0C0C0502u)) * (sc_dw2_p2 * gam);
                } else {
                    f16x2 sc_dwg = v28_sc_f16x2_pair(sc_u16, bsc + L::BSC_DW_W + c0) * gam;
                    kc = i8x2_u16_to_f16x2(__builtin_amdgcn_perm(dw_hi, dw_lo, 0x0C0C0300u)) * sc_dwg;
                    ko = i8x2_u16_to_f16x2(__builtin_amdgcn_perm(dw_hi, dw_lo, 0x0C0C0401u)) * sc_dwg;
                    kd = i8x2_u16_to_f16x2(__builtin_amdgcn_perm(dw_hi, dw_lo, 0x0C0C0502u)) * sc_dwg;
                }

                f16x2 n0 = pop_rot_f16x2(x0w0, x0w1, x0w2, x0w3) * (inv0_2 * g2);
                f16x2 n1 = pop_rot_f16x2(x1w0, x1w1, x1w2, x1w3) * (inv1_2 * g2);
                f16x2 n2 = pop_rot_f16x2(x2w0, x2w1, x2w2, x2w3) * (inv2_2 * g2);
                f16x2 n3 = pop_rot_f16x2(x3w0, x3w1, x3w2, x3w3) * (inv3_2 * g2);

                auto lr_sum = [&](f16x2 v) -> f16x2 {
                    return mask_f16x2(dpp_f16x2<0x111>(v), col > 0) + mask_f16x2(dpp_f16x2<0x101>(v), col < 7);
                };
                f16x2 lh0 = lr_sum(n0), lh1 = lr_sum(n1), lh2 = lr_sum(n2), lh3 = lr_sum(n3);

                f16x2 n01 = n0 + n1, n12 = n1 + n2, n23 = n2 + n3;
                f16x2 lv0 = dpp_shl8_shr8_f16x2(n0,  n01);
                f16x2 lv1 = dpp_shl8_shr8_f16x2(n01, n12);
                f16x2 lv2 = dpp_shl8_shr8_f16x2(n12, n23);
                f16x2 lv3 = dpp_shl8_shr8_f16x2(n23, n3);

                f16x2 lh01 = lh0 + lh1, lh12 = lh1 + lh2, lh23 = lh2 + lh3;
                f16x2 dg0 = dpp_shl8_shr8_f16x2(lh0,  lh01);
                f16x2 dg1 = dpp_shl8_shr8_f16x2(lh01, lh12);
                f16x2 dg2 = dpp_shl8_shr8_f16x2(lh12, lh23);
                f16x2 dg3 = dpp_shl8_shr8_f16x2(lh23, lh3);

                auto rsum8 = [](f16x2 v) -> f16x2 {
                    v += dpp_f16x2<0x0B1>(v);
                    v += dpp_f16x2<0x04E>(v);
                    v += dpp_f16x2<0x141>(v);
                    return v;
                };
                f16x2 rs0 = rsum8(n0), rs1 = rsum8(n1), rs2 = rsum8(n2), rs3 = rsum8(n3);
                f16x2 cs = n01 + n23;
                cs += dpp_shl8_shr8_f16x2(cs, cs);
                f16x2 gs = (rs0 + rs1) + (rs2 + rs3);
                gs += dpp_shl8_shr8_f16x2(gs, gs);

                f16x2 shared = cs * aw_rc_g + (gs * c_164) * aw_g_g + bet;
                f16x2 d0 = shared + n0 * kc + (lh0 + lv0) * ko + dg0 * kd + rs0 * aw_rc_g;
                f16x2 d1 = shared + n1 * kc + (lh1 + lv1) * ko + dg1 * kd + rs1 * aw_rc_g;
                f16x2 d2 = shared + n2 * kc + (lh2 + lv2) * ko + dg2 * kd + rs2 * aw_rc_g;
                f16x2 d3 = shared + n3 * kc + (lh3 + lv3) * ko + dg3 * kd + rs3 * aw_rc_g;

                add_diag_axial_dpp_f16x2(n0, n1, n2, n3, sq16, col, aw_dg_g, d0, d1, d2, d3);

                push_rot_f16x2(u0w0, u0w1, u0w2, u0w3, hswish_f16x2(d0));
                push_rot_f16x2(u1w0, u1w1, u1w2, u1w3, hswish_f16x2(d1));
                push_rot_f16x2(u2w0, u2w1, u2w2, u2w3, hswish_f16x2(d2));
                push_rot_f16x2(u3w0, u3w1, u3w2, u3w3, hswish_f16x2(d3));
            }
            {
                uint32_t t0[4] = {u0w0, u0w1, u0w2, u0w3}; __builtin_memcpy(&u[0][ck], t0, 16);
                uint32_t t1[4] = {u1w0, u1w1, u1w2, u1w3}; __builtin_memcpy(&u[1][ck], t1, 16);
                uint32_t t2[4] = {u2w0, u2w1, u2w2, u2w3}; __builtin_memcpy(&u[2][ck], t2, 16);
                uint32_t t3[4] = {u3w0, u3w1, u3w2, u3w3}; __builtin_memcpy(&u[3][ck], t3, 16);
            }
        }

        // 3b. Unified 4-Stripe FP16-Accum WMMA PW1 + Packed f16x2 HardSwish + PW2
        //     Packed pb1 unpack (10 vs 34 insns!) + sched_barrier keeps PW2 NF4 ds_loads out of PW1 critical path!
        f16x8 y_f16[4][CK];
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                y_f16[0][ck][i] = (_Float16)0.0f; y_f16[1][ck][i] = (_Float16)0.0f;
                y_f16[2][ck][i] = (_Float16)0.0f; y_f16[3][ck][i] = (_Float16)0.0f;
            }
        }
        auto run_pw_q4 = [&]() {
            #pragma unroll 1
            for (int ht = 0; ht < L::PW_TILES; ++ht) {
                int h_base = ht * 16;
                f16x8 hc0 = {0,0,0,0,0,0,0,0}, hc1 = {0,0,0,0,0,0,0,0};
                f16x8 hc2 = {0,0,0,0,0,0,0,0}, hc3 = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck) {
                    f16x8 w1;
                    if constexpr (USE_NF4) {
                        w1 = ld_w_nf4_as_f16x8(pw1_u, h_base + sq16, ck * 16 + khalf, L::PW1_STRIDE, sm_nf4_lut);
                    } else {
                        w1 = ld_w_i4_as_f16x8<0>(pw1_u, h_base + sq16, ck * 16 + khalf, L::PW1_STRIDE);
                    }
                    hc0 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[0][ck], hc0);
                    hc1 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[1][ck], hc1);
                    hc2 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[2][ck], hc2);
                    hc3 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[3][ck], hc3);
                }
                __builtin_amdgcn_sched_barrier(0);
                f16x8 b1_vec = ld_w_i8_as_f16x8<0>(pb1, 0, h_base + khalf, 0);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int m0 = h_base + khalf + k * 2;
                    f16x2 sc1_2 = v28_sc_f16x2_pair(sc_u16, bsc + L::BSC_PW1_W + m0);
                    f16x2 b1_2  = f16x2{b1_vec[k * 2], b1_vec[k * 2 + 1]} * sc_b1_2;
                    auto act2 = [&](f16x8& hc) {
                        f16x2 v = {hc[k * 2], hc[k * 2 + 1]};
                        v = hswish_f16x2(v * sc1_2 + b1_2);
                        hc[k * 2] = v[0]; hc[k * 2 + 1] = v[1];
                    };
                    act2(hc0); act2(hc1); act2(hc2); act2(hc3);
                }
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck) {
                    f16x8 w2;
                    if constexpr (USE_NF4) {
                        w2 = ld_w_nf4_as_f16x8(pw2_u, ck * 16 + sq16, h_base + khalf, L::PW2_STRIDE, sm_nf4_lut);
                    } else {
                        w2 = ld_w_i4_as_f16x8<1>(pw2_u, ck * 16 + sq16, h_base + khalf, L::PW2_STRIDE);
                    }
                    y_f16[0][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc0, y_f16[0][ck]);
                    y_f16[1][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc1, y_f16[1][ck]);
                    y_f16[2][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc2, y_f16[2][ck]);
                    y_f16[3][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc3, y_f16[3][ck]);
                }
            }
        };
        if constexpr (LAST_BLK_Q8) {
            if (is_q8) {
                const f16x2 c8_2 = {(_Float16)8.0f, (_Float16)8.0f};
                #pragma unroll 1
                for (int ht = 0; ht < L::PW_TILES; ++ht) {
                    int h_base = ht * 16;
                    f16x8 hc0 = {0,0,0,0,0,0,0,0}, hc1 = {0,0,0,0,0,0,0,0};
                    f16x8 hc2 = {0,0,0,0,0,0,0,0}, hc3 = {0,0,0,0,0,0,0,0};
                    #pragma unroll
                    for (int ck = 0; ck < CK; ++ck) {
                        f16x8 w1 = ld_w_i8_as_f16x8<3>(pw1_s, h_base + sq16, ck * 16 + khalf, C);
                        hc0 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[0][ck], hc0);
                        hc1 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[1][ck], hc1);
                        hc2 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[2][ck], hc2);
                        hc3 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w1, u[3][ck], hc3);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    f16x8 b1_vec = ld_w_i8_as_f16x8<0>(pb1, 0, h_base + khalf, 0);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int m0 = h_base + khalf + k * 2;
                        f16x2 sc1_2 = v28_sc_f16x2_pair(sc_u16, bsc + L::BSC_PW1_W + m0) * c8_2;
                        f16x2 b1_2  = f16x2{b1_vec[k * 2], b1_vec[k * 2 + 1]} * sc_b1_2;
                        auto act2 = [&](f16x8& hc) {
                            f16x2 v = {hc[k * 2], hc[k * 2 + 1]};
                            v = hswish_f16x2(v * sc1_2 + b1_2);
                            hc[k * 2] = v[0]; hc[k * 2 + 1] = v[1];
                        };
                        act2(hc0); act2(hc1); act2(hc2); act2(hc3);
                    }
                    #pragma unroll
                    for (int ck = 0; ck < CK; ++ck) {
                        f16x8 w2 = ld_w_i8_as_f16x8<5>(pw2_s, ck * 16 + sq16, h_base + khalf, L::PW_H);
                        y_f16[0][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc0, y_f16[0][ck]);
                        y_f16[1][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc1, y_f16[1][ck]);
                        y_f16[2][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc2, y_f16[2][ck]);
                        y_f16[3][ck] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(w2, hc3, y_f16[3][ck]);
                    }
                }
            } else {
                run_pw_q4();
            }
        } else {
            run_pw_q4();
        }

        // 3c. Packed f16x2 Post-PW2 Rank-4 SE Gate (unrolled k=0..3 -> 0 v_mov_b32 rotations, ds_load_b64!)
        {
            int s_idx = tick;
            const int8_t* se1_0 = wb + L::se_w1_off(s_idx);
            const int8_t* se1_1 = se1_0 + L::SE_IN;
            const int8_t* se1_2 = se1_0 + 2 * L::SE_IN;
            const int8_t* se1_3 = se1_0 + 3 * L::SE_IN;
            const int8_t* se2   = wb + L::se_w2_off(s_idx);
            auto pair_of = [](const f16x8& v, int k) -> f16x2 { return {v[k * 2], v[k * 2 + 1]}; };
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                const int cb = ck * 16 + khalf;
                f16x8 ys = (y_f16[0][ck] + y_f16[1][ck]) + (y_f16[2][ck] + y_f16[3][ck]);
                f16x8 v_pb2 = ld_w_i8_as_f16x8<0>(pb2,   0, cb, 0);
                f16x8 v_s0  = ld_w_i8_as_f16x8<0>(se1_0, 0, cb, 0);
                f16x8 v_s1  = ld_w_i8_as_f16x8<0>(se1_1, 0, cb, 0);
                f16x8 v_s2  = ld_w_i8_as_f16x8<0>(se1_2, 0, cb, 0);
                f16x8 v_s3  = ld_w_i8_as_f16x8<0>(se1_3, 0, cb, 0);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int c0 = cb + k * 2;
                    f16x2 s64   = stripe16_sum_f16x2(pair_of(ys, k) * c_164);
                    f16x2 sc2_2 = v28_sc_f16x2_pair(sc_u16, bsc + L::BSC_PW2_W + c0) * pw2_sc_mul_2;
                    f16x2 ym2   = s64 * sc2_2 + pair_of(v_pb2, k) * sc_b2_2;
                    a0 = __builtin_amdgcn_fdot2(ym2, pair_of(v_s0, k), a0, false);
                    a1 = __builtin_amdgcn_fdot2(ym2, pair_of(v_s1, k), a1, false);
                    a2 = __builtin_amdgcn_fdot2(ym2, pair_of(v_s2, k), a2, false);
                    a3 = __builtin_amdgcn_fdot2(ym2, pair_of(v_s3, k), a3, false);
                }
            }
            a0 += swap16_f32(a0); a1 += swap16_f32(a1);
            a2 += swap16_f32(a2); a3 += swap16_f32(a3);
            {
                const f16x2 cx0 = {(_Float16)phase,  (_Float16)phase2};
                const f16x2 cx1 = {(_Float16)g_ctx0, (_Float16)g_ctx1};
                const f16x2 cx2 = {(_Float16)g_ctx2, (_Float16)g_ctx3};
                const f16x2 cx3 = {(_Float16)g_ctx4, (_Float16)g_ctx5};
                auto dot_ctx8 = [&](const int8_t* ptr, float acc) -> float {
                    f16x8 w = ld_w_i8_as_f16x8<0>(ptr, 0, C, 0);
                    acc = __builtin_amdgcn_fdot2(pair_of(w, 0), cx0, acc, false);
                    acc = __builtin_amdgcn_fdot2(pair_of(w, 1), cx1, acc, false);
                    acc = __builtin_amdgcn_fdot2(pair_of(w, 2), cx2, acc, false);
                    acc = __builtin_amdgcn_fdot2(pair_of(w, 3), cx3, acc, false);
                    return acc;
                };
                a0 = dot_ctx8(se1_0, a0);
                a1 = dot_ctx8(se1_1, a1);
                a2 = dot_ctx8(se1_2, a2);
                a3 = dot_ctx8(se1_3, a3);
            }
            float sh0 = readlane_f32(hswish_f32(a0 * v28_sc(sc_u16, L::se_sc_w1_row(s_idx, 0))), 0);
            float sh1 = readlane_f32(hswish_f32(a1 * v28_sc(sc_u16, L::se_sc_w1_row(s_idx, 1))), 0);
            float sh2 = readlane_f32(hswish_f32(a2 * v28_sc(sc_u16, L::se_sc_w1_row(s_idx, 2))), 0);
            float sh3 = readlane_f32(hswish_f32(a3 * v28_sc(sc_u16, L::se_sc_w1_row(s_idx, 3))), 0);
            const f16x2 sh01 = {(_Float16)sh0, (_Float16)sh1};
            const f16x2 sh23 = {(_Float16)sh2, (_Float16)sh3};

            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                const int cb = ck * 16 + khalf;
                f16x8 v_pb2 = ld_w_i8_as_f16x8<0>(pb2, 0, cb, 0);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int c0 = cb + k * 2, c1 = c0 + 1;
                    uint64_t w01 = *reinterpret_cast<const uint64_t*>(se2 + c0 * 4);
                    f16x2 w0_lo, w0_hi, w1_lo, w1_hi;
                    i8x4_u32_to_f16x2((uint32_t)w01,         w0_lo, w0_hi);
                    i8x4_u32_to_f16x2((uint32_t)(w01 >> 32), w1_lo, w1_hi);
                    float z0 = __builtin_amdgcn_fdot2(w0_hi, sh23, __builtin_amdgcn_fdot2(w0_lo, sh01, 0.0f, false), false)
                             * v28_sc(sc_u16, L::se_sc_w2_row(s_idx, c0));
                    float z1 = __builtin_amdgcn_fdot2(w1_hi, sh23, __builtin_amdgcn_fdot2(w1_lo, sh01, 0.0f, false), false)
                             * v28_sc(sc_u16, L::se_sc_w2_row(s_idx, c1));
                    f16x2 gate2 = {
                        (_Float16)(2.0f * __builtin_amdgcn_rcpf(1.0f + __expf(-z0))),
                        (_Float16)(2.0f * __builtin_amdgcn_rcpf(1.0f + __expf(-z1)))
                    };
                    f16x2 g_sc = gate2 * (v28_sc_f16x2_pair(sc_u16, bsc + L::BSC_PW2_W + c0) * pw2_sc_mul_2);
                    f16x2 g_bv = gate2 * (pair_of(v_pb2, k) * sc_b2_2);
                    #pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        f16x2 xv = pair_of(x[st][ck], k);
                        f16x2 yv = pair_of(y_f16[st][ck], k);
                        f16x2 rv = yv * g_sc + (xv + g_bv);
                        x[st][ck][k * 2]     = rv[0];
                        x[st][ck][k * 2 + 1] = rv[1];
                    }
                }
            }
        }

        // Mid-Trunk D4-Orbit PE after tick == 2 (packed ds_load_b64 + unrolled f16x2, 0 v_mov rotations!)
        if (tick == L::MID_TICK) {
            int orb0 = sq_d4_orbit(0  + sq16), orb1 = sq_d4_orbit(16 + sq16);
            int orb2 = sq_d4_orbit(32 + sq16), orb3 = sq_d4_orbit(48 + sq16);
            f16x2 sm0_0 = v28_sc_f16x2_splat(sc_u16, L::sc_mid_pos_b(0, orb0));
            f16x2 sm1_0 = v28_sc_f16x2_splat(sc_u16, L::sc_mid_pos_b(1, orb0)) * ph_2;
            f16x2 sm0_1 = v28_sc_f16x2_splat(sc_u16, L::sc_mid_pos_b(0, orb1));
            f16x2 sm1_1 = v28_sc_f16x2_splat(sc_u16, L::sc_mid_pos_b(1, orb1)) * ph_2;
            f16x2 sm0_2 = v28_sc_f16x2_splat(sc_u16, L::sc_mid_pos_b(0, orb2));
            f16x2 sm1_2 = v28_sc_f16x2_splat(sc_u16, L::sc_mid_pos_b(1, orb2)) * ph_2;
            f16x2 sm0_3 = v28_sc_f16x2_splat(sc_u16, L::sc_mid_pos_b(0, orb3));
            f16x2 sm1_3 = v28_sc_f16x2_splat(sc_u16, L::sc_mid_pos_b(1, orb3)) * ph_2;
            const int8_t* m0_0 = wb + L::OFF_MID_POS_B + orb0 * C, *m1_0 = wb + L::OFF_MID_POS_B + (L::ORBITS + orb0) * C;
            const int8_t* m0_1 = wb + L::OFF_MID_POS_B + orb1 * C, *m1_1 = wb + L::OFF_MID_POS_B + (L::ORBITS + orb1) * C;
            const int8_t* m0_2 = wb + L::OFF_MID_POS_B + orb2 * C, *m1_2 = wb + L::OFF_MID_POS_B + (L::ORBITS + orb2) * C;
            const int8_t* m0_3 = wb + L::OFF_MID_POS_B + orb3 * C, *m1_3 = wb + L::OFF_MID_POS_B + (L::ORBITS + orb3) * C;
            auto add_mid = [](f16x8& dst, const f16x8& a, const f16x8& b, f16x2 sa, f16x2 sb) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    f16x2 dv = {dst[k*2], dst[k*2+1]};
                    f16x2 av = {a[k*2],   a[k*2+1]};
                    f16x2 bv = {b[k*2],   b[k*2+1]};
                    dv += av * sa + bv * sb;
                    dst[k*2] = dv[0]; dst[k*2+1] = dv[1];
                }
            };
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                const int cb = ck * 16 + khalf;
                add_mid(x[0][ck], ld_w_i8_as_f16x8<0>(m0_0, 0, cb, 0), ld_w_i8_as_f16x8<0>(m1_0, 0, cb, 0), sm0_0, sm1_0);
                add_mid(x[1][ck], ld_w_i8_as_f16x8<0>(m0_1, 0, cb, 0), ld_w_i8_as_f16x8<0>(m1_1, 0, cb, 0), sm0_1, sm1_1);
                add_mid(x[2][ck], ld_w_i8_as_f16x8<0>(m0_2, 0, cb, 0), ld_w_i8_as_f16x8<0>(m1_2, 0, cb, 0), sm0_2, sm1_2);
                add_mid(x[3][ck], ld_w_i8_as_f16x8<0>(m0_3, 0, cb, 0), ld_w_i8_as_f16x8<0>(m1_3, 0, cb, 0), sm0_3, sm1_3);
            }
        }
    }

    // 4. Final RMSNorm (v_dot2_f32_f16 + packed ds_load_b64 f16x2!)
    {
        const f16x2 sc_frg_2 = v28_sc_f16x2_splat(sc_u16, L::SC_FINAL_RMS);
        const int8_t* frg = wb + L::OFF_FINAL_RMS;
        f16x8 frg_v[CK];
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            f16x8 v = ld_w_i8_as_f16x8<0>(frg, 0, ck * 16 + khalf, 0);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                f16x2 p = f16x2{v[k*2], v[k*2+1]} * sc_frg_2;
                v[k*2] = p[0]; v[k*2+1] = p[1];
            }
            frg_v[ck] = v;
        }
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float ss = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) ss = fdot2_sum_sq_f16x8(x[st][ck], ss);
            ss += swap16_f32(ss);
            _Float16 inv_h = (_Float16)rsqrtf(ss * (1.0f / (float)C) + 1e-5f);
            f16x2 inv_2 = {inv_h, inv_h};
            #pragma unroll
            for (int ck = 0; ck < CK; ++ck) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    f16x2 xv = f16x2{x[st][ck][k*2], x[st][ck][k*2+1]} * (f16x2{frg_v[ck][k*2], frg_v[ck][k*2+1]} * inv_2);
                    x[st][ck][k*2] = xv[0]; x[st][ck][k*2+1] = xv[1];
                }
            }
        }
    }

    // 5. 6-Phase Deep-PV Policy Head (POL_H = 32, POL_PB = 6, 4-stripe FP16 WMMA POL_W1!)
    //    Local pb6_p + pc[4] computed before w2_loc[8] + compact st loop -> 0 VGPR spills!
    if constexpr (COMPILE_POLICY) {
        if (need_policy && out_pol != nullptr) {
            float pb6_p[L::N_PB];
            phase_buckets_6_v25((float)empties, pb6_p);
            float pb0 = pb6_p[0], pb1_p = pb6_p[1], pb2_p = pb6_p[2];
            float pb3 = pb6_p[3], pb4_p = pb6_p[4], pb5_p = pb6_p[5];
            float w_early = pb0 + pb1_p + pb2_p;
            float w_late  = pb3 + pb4_p + pb5_p;

            const int8_t* pw1  = wb + L::OFF_POL_W1;
            const int8_t* ppb  = wb + L::OFF_POL_POS_B1;
            const int8_t* pph  = wb + L::OFF_POL_PH_W1;
            const int8_t* pfg  = wb + L::OFF_POL_FILM_G1;
            const int8_t* pxm  = wb + L::OFF_POL_XM_W1;
            const int8_t* pctx = wb + L::OFF_POL_CTX_W2;
            const int8_t* pw2  = wb + L::OFF_POL_W2;
            float sc_pfg0 = v28_sc(sc_u16, L::SC_POL_FILM_G1 + 0);
            float sc_pfg1 = v28_sc(sc_u16, L::SC_POL_FILM_G1 + 1);
            float sc_pph0 = v28_sc(sc_u16, L::SC_POL_PH_W1 + 0);
            float sc_pph1 = v28_sc(sc_u16, L::SC_POL_PH_W1 + 1);
            float sc_pb2  = v28_sc(sc_u16, L::SC_POL_B2);
            float pb2_v = (pb0   * (float)wb[L::OFF_POL_B2 + 0] + pb1_p * (float)wb[L::OFF_POL_B2 + 1]
                         + pb2_p * (float)wb[L::OFF_POL_B2 + 2] + pb3   * (float)wb[L::OFF_POL_B2 + 3]
                         + pb4_p * (float)wb[L::OFF_POL_B2 + 4] + pb5_p * (float)wb[L::OFF_POL_B2 + 5]) * sc_pb2;

            float sp0 = 0.0f, sp1 = 0.0f;
            {
                const f16x2 c_164_p = {(_Float16)(1.0f / 64.0f), (_Float16)(1.0f / 64.0f)};
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck) {
                    const int cb = ck * 16 + khalf;
                    f16x8 xs = (x[0][ck] + x[1][ck]) + (x[2][ck] + x[3][ck]);
                    f16x8 p0 = ld_w_i8_as_f16x8<0>(pxm,     0, cb, 0);
                    f16x8 p1 = ld_w_i8_as_f16x8<0>(pxm + C, 0, cb, 0);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        f16x2 sm = stripe16_sum_f16x2(f16x2{xs[k*2], xs[k*2+1]} * c_164_p);
                        sp0 = __builtin_amdgcn_fdot2(sm, f16x2{p0[k*2], p0[k*2+1]}, sp0, false);
                        sp1 = __builtin_amdgcn_fdot2(sm, f16x2{p1[k*2], p1[k*2+1]}, sp1, false);
                    }
                }
            }
            sp0 = readlane_f32(fast_tanh_f32((sp0 + swap16_f32(sp0)) * v28_sc(sc_u16, L::SC_POL_XM_W1 + 0)), 0);
            sp1 = readlane_f32(fast_tanh_f32((sp1 + swap16_f32(sp1)) * v28_sc(sc_u16, L::SC_POL_XM_W1 + 1)), 0);

            float ps_w0 = pb0   * v28_sc(sc_u16, L::sc_pol_w2(0));
            float ps_w1 = pb1_p * v28_sc(sc_u16, L::sc_pol_w2(1));
            float ps_w2 = pb2_p * v28_sc(sc_u16, L::sc_pol_w2(2));
            float ps_w3 = pb3   * v28_sc(sc_u16, L::sc_pol_w2(3));
            float ps_w4 = pb4_p * v28_sc(sc_u16, L::sc_pol_w2(4));
            float ps_w5 = pb5_p * v28_sc(sc_u16, L::sc_pol_w2(5));

            const f16x2 ps_w0_2 = {(_Float16)ps_w0, (_Float16)ps_w0};
            const f16x2 ps_w1_2 = {(_Float16)ps_w1, (_Float16)ps_w1};
            const f16x2 ps_w2_2 = {(_Float16)ps_w2, (_Float16)ps_w2};
            const f16x2 ps_w3_2 = {(_Float16)ps_w3, (_Float16)ps_w3};
            const f16x2 ps_w4_2 = {(_Float16)ps_w4, (_Float16)ps_w4};
            const f16x2 ps_w5_2 = {(_Float16)ps_w5, (_Float16)ps_w5};
            const f16x2 pfg0_s  = {(_Float16)(phase  * sc_pfg0), (_Float16)(phase  * sc_pfg0)};
            const f16x2 pfg1_s  = {(_Float16)(phase2 * sc_pfg1), (_Float16)(phase2 * sc_pfg1)};
            const f16x2 pph0_s  = {(_Float16)(phase  * sc_pph0), (_Float16)(phase  * sc_pph0)};
            const f16x2 pph1_s  = {(_Float16)(phase2 * sc_pph1), (_Float16)(phase2 * sc_pph1)};
            const f16x2 c1_p    = {(_Float16)1.0f, (_Float16)1.0f};
            const f16x2 c8_p    = {(_Float16)8.0f, (_Float16)8.0f};
            const f16x2 pcx0    = {(_Float16)sp0,    (_Float16)sp1};
            const f16x2 pcx1    = {(_Float16)g_ctx0, (_Float16)g_ctx1};
            const f16x2 pcx2    = {(_Float16)g_ctx2, (_Float16)g_ctx3};
            const f16x2 pcx3    = {(_Float16)g_ctx4, (_Float16)g_ctx5};
            auto pair_of_p = [](const f16x8& v, int k) -> f16x2 { return {v[k * 2], v[k * 2 + 1]}; };

            int orb0 = sq_d4_orbit(0  + sq16), orb1 = sq_d4_orbit(16 + sq16);
            int orb2 = sq_d4_orbit(32 + sq16), orb3 = sq_d4_orbit(48 + sq16);
            const f16x2 sc_pe0_2 = v28_sc_f16x2_splat(sc_u16, L::sc_pol_pos_b1(0, orb0)) * f16x2{(_Float16)w_early, (_Float16)w_early};
            const f16x2 sc_pl0_2 = v28_sc_f16x2_splat(sc_u16, L::sc_pol_pos_b1(1, orb0)) * f16x2{(_Float16)w_late, (_Float16)w_late};
            const f16x2 sc_pe1_2 = v28_sc_f16x2_splat(sc_u16, L::sc_pol_pos_b1(0, orb1)) * f16x2{(_Float16)w_early, (_Float16)w_early};
            const f16x2 sc_pl1_2 = v28_sc_f16x2_splat(sc_u16, L::sc_pol_pos_b1(1, orb1)) * f16x2{(_Float16)w_late, (_Float16)w_late};
            const f16x2 sc_pe2_2 = v28_sc_f16x2_splat(sc_u16, L::sc_pol_pos_b1(0, orb2)) * f16x2{(_Float16)w_early, (_Float16)w_early};
            const f16x2 sc_pl2_2 = v28_sc_f16x2_splat(sc_u16, L::sc_pol_pos_b1(1, orb2)) * f16x2{(_Float16)w_late, (_Float16)w_late};
            const f16x2 sc_pe3_2 = v28_sc_f16x2_splat(sc_u16, L::sc_pol_pos_b1(0, orb3)) * f16x2{(_Float16)w_early, (_Float16)w_early};
            const f16x2 sc_pl3_2 = v28_sc_f16x2_splat(sc_u16, L::sc_pol_pos_b1(1, orb3)) * f16x2{(_Float16)w_late, (_Float16)w_late};

            #pragma unroll 1
            for (int pt = 0; pt < 2; ++pt) {
                int m_base = pt * 16;
                int cb_m   = m_base + khalf;
                f16x8 pc0 = {0,0,0,0,0,0,0,0}, pc1 = {0,0,0,0,0,0,0,0};
                f16x8 pc2 = {0,0,0,0,0,0,0,0}, pc3 = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int ck = 0; ck < CK; ++ck) {
                    f16x8 wm = ld_w_i8_as_f16x8<3>(pw1, m_base + sq16, ck * 16 + khalf, C);
                    pc0 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(wm, x[0][ck], pc0);
                    pc1 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(wm, x[1][ck], pc1);
                    pc2 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(wm, x[2][ck], pc2);
                    pc3 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(wm, x[3][ck], pc3);
                }

                // Coalesced 8-byte LDS loads for all Policy weights (0 ds_load_i8, 0 pop_rot_f16, 2-insn hswish_f16x2!)
                f16x8 v_w20  = ld_w_i8_as_f16x8<0>(pw2, 0, cb_m, L::POL_H);
                f16x8 v_w21  = ld_w_i8_as_f16x8<0>(pw2, 1, cb_m, L::POL_H);
                f16x8 v_w22  = ld_w_i8_as_f16x8<0>(pw2, 2, cb_m, L::POL_H);
                f16x8 v_w23  = ld_w_i8_as_f16x8<0>(pw2, 3, cb_m, L::POL_H);
                f16x8 v_w24  = ld_w_i8_as_f16x8<0>(pw2, 4, cb_m, L::POL_H);
                f16x8 v_w25  = ld_w_i8_as_f16x8<0>(pw2, 5, cb_m, L::POL_H);
                f16x8 v_fg0  = ld_w_i8_as_f16x8<0>(pfg, 0, cb_m, L::POL_H);
                f16x8 v_fg1  = ld_w_i8_as_f16x8<0>(pfg, 1, cb_m, L::POL_H);
                f16x8 v_ph0  = ld_w_i8_as_f16x8<0>(pph, 0, cb_m, L::POL_H);
                f16x8 v_ph1  = ld_w_i8_as_f16x8<0>(pph, 1, cb_m, L::POL_H);
                f16x8 v_pe0  = ld_w_i8_as_f16x8<0>(ppb, orb0, cb_m, L::POL_H);
                f16x8 v_pl0  = ld_w_i8_as_f16x8<0>(ppb, L::ORBITS + orb0, cb_m, L::POL_H);
                f16x8 v_pe1  = ld_w_i8_as_f16x8<0>(ppb, orb1, cb_m, L::POL_H);
                f16x8 v_pl1  = ld_w_i8_as_f16x8<0>(ppb, L::ORBITS + orb1, cb_m, L::POL_H);
                f16x8 v_pe2  = ld_w_i8_as_f16x8<0>(ppb, orb2, cb_m, L::POL_H);
                f16x8 v_pl2  = ld_w_i8_as_f16x8<0>(ppb, L::ORBITS + orb2, cb_m, L::POL_H);
                f16x8 v_pe3  = ld_w_i8_as_f16x8<0>(ppb, orb3, cb_m, L::POL_H);
                f16x8 v_pl3  = ld_w_i8_as_f16x8<0>(ppb, L::ORBITS + orb3, cb_m, L::POL_H);

                auto ctx_dot = [&](int m_idx) -> float {
                    f16x8 wc = ld_w_i8_as_f16x8<0>(pctx, m_idx, 0, 8);
                    float d = __builtin_amdgcn_fdot2(pair_of_p(wc, 0), pcx0, 0.0f, false);
                    d = __builtin_amdgcn_fdot2(pair_of_p(wc, 1), pcx1, d, false);
                    d = __builtin_amdgcn_fdot2(pair_of_p(wc, 2), pcx2, d, false);
                    d = __builtin_amdgcn_fdot2(pair_of_p(wc, 3), pcx3, d, false);
                    return d * v28_sc(sc_u16, L::sc_pol_ctx_w2(m_idx));
                };

                float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f, lg3 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int m0 = cb_m + k * 2;
                    f16x2 bw = pair_of_p(v_w20, k) * ps_w0_2 + pair_of_p(v_w21, k) * ps_w1_2
                             + pair_of_p(v_w22, k) * ps_w2_2 + pair_of_p(v_w23, k) * ps_w3_2
                             + pair_of_p(v_w24, k) * ps_w4_2 + pair_of_p(v_w25, k) * ps_w5_2;
                    f16x2 w2_2 = bw + f16x2{(_Float16)ctx_dot(m0), (_Float16)ctx_dot(m0 + 1)};
                    f16x2 sc_pw1_2 = USE_P2 ? v28_sc_f16x2_splat(sc_u16, L::SC_POL_W1)
                                            : v28_sc_f16x2_pair(sc_u16, L::SC_POL_W1 + m0);
                    f16x2 g2 = (c1_p + pair_of_p(v_fg0, k) * pfg0_s + pair_of_p(v_fg1, k) * pfg1_s)
                             * (sc_pw1_2 * c8_p);
                    f16x2 bph = pair_of_p(v_ph0, k) * pph0_s + pair_of_p(v_ph1, k) * pph1_s;
                    f16x2 b0  = bph + pair_of_p(v_pe0, k) * sc_pe0_2 + pair_of_p(v_pl0, k) * sc_pl0_2;
                    f16x2 b1  = bph + pair_of_p(v_pe1, k) * sc_pe1_2 + pair_of_p(v_pl1, k) * sc_pl1_2;
                    f16x2 b2  = bph + pair_of_p(v_pe2, k) * sc_pe2_2 + pair_of_p(v_pl2, k) * sc_pl2_2;
                    f16x2 b3  = bph + pair_of_p(v_pe3, k) * sc_pe3_2 + pair_of_p(v_pl3, k) * sc_pl3_2;
                    lg0 = __builtin_amdgcn_fdot2(hswish_f16x2(pair_of_p(pc0, k) * g2 + b0), w2_2, lg0, false);
                    lg1 = __builtin_amdgcn_fdot2(hswish_f16x2(pair_of_p(pc1, k) * g2 + b1), w2_2, lg1, false);
                    lg2 = __builtin_amdgcn_fdot2(hswish_f16x2(pair_of_p(pc2, k) * g2 + b2), w2_2, lg2, false);
                    lg3 = __builtin_amdgcn_fdot2(hswish_f16x2(pair_of_p(pc3, k) * g2 + b3), w2_2, lg3, false);
                }
                lg0 += swap16_f32(lg0); lg1 += swap16_f32(lg1);
                lg2 += swap16_f32(lg2); lg3 += swap16_f32(lg3);
                if (half == 0) {
                    if (pt == 0) {
                        out_pol[0  + sq16] = lg0 + pb2_v;
                        out_pol[16 + sq16] = lg1 + pb2_v;
                        out_pol[32 + sq16] = lg2 + pb2_v;
                        out_pol[48 + sq16] = lg3 + pb2_v;
                    } else {
                        out_pol[0  + sq16] += lg0;
                        out_pol[16 + sq16] += lg1;
                        out_pol[32 + sq16] += lg2;
                        out_pol[48 + sq16] += lg3;
                    }
                }
            }
        }
    }

    // 6. 6-Phase-Bucket Deep-PV Value + Win Head + Val-Head Phase FiLM (VAL_H=32 -> N_VP=1!)
    {
        float pb6[L::N_PB];
        phase_buckets_6_v25((float)empties, pb6);
        float sc_vb1  = v28_sc(sc_u16, L::SC_VAL_B1);
        float sc_vfg0 = v28_sc(sc_u16, L::SC_VAL_FILM_G + 0);
        float sc_vfg1 = v28_sc(sc_u16, L::SC_VAL_FILM_G + 1);
        float sc_vpb0 = v28_sc(sc_u16, L::SC_VAL_PH_B   + 0);
        float sc_vpb1 = v28_sc(sc_u16, L::SC_VAL_PH_B   + 1);
        float sc_vb2  = v28_sc(sc_u16, L::SC_VAL_B2);
        float sc_wb2  = v28_sc(sc_u16, L::SC_WIN_B2);
        const int8_t* vw2   = wb + L::OFF_VAL_W2;
        const int8_t* vb2   = wb + L::OFF_VAL_B2;
        const int8_t* ww2   = wb + L::OFF_WIN_W2;
        const int8_t* wb2   = wb + L::OFF_WIN_B2;
        const int8_t* vskip = wb + L::OFF_VAL_SKIP;

        float e_w0 = (sq16 < 8 || col == 0 || col == 7) ? 1.0f : 0.0f;
        float e_wm = (col == 0 || col == 7) ? 1.0f : 0.0f;
        float e_w3 = (sq16 >= 8 || col == 0 || col == 7) ? 1.0f : 0.0f;

        const f16x2 ew0_2 = {(_Float16)e_w0, (_Float16)e_w0};
        const f16x2 ewm_2 = {(_Float16)e_wm, (_Float16)e_wm};
        const f16x2 ew3_2 = {(_Float16)e_w3, (_Float16)e_w3};
        const f16x2 c_164v = {(_Float16)(1.0f / 64.0f), (_Float16)(1.0f / 64.0f)};
        const f16x2 c_128v = {(_Float16)(1.0f / 28.0f), (_Float16)(1.0f / 28.0f)};

        const int8_t* vrow = wb + L::OFF_VAL_W1 + lane * L::VAL_IN;
        float acc_v = 0.0f;

        // Compact #pragma unroll 1 Value Head pooling: packed f16x2 stripe16_sum (2x fewer DPPs + readlanes!) + exact FP32 stripe16_max!
        #pragma unroll
        for (int ck = 0; ck < CK; ++ck) {
            uint32_t x0w0, x0w1, x0w2, x0w3, x1w0, x1w1, x1w2, x1w3;
            uint32_t x2w0, x2w1, x2w2, x2w3, x3w0, x3w1, x3w2, x3w3;
            {
                uint32_t tmp[4];
                __builtin_memcpy(tmp, &x[0][ck], 16); x0w0=tmp[0]; x0w1=tmp[1]; x0w2=tmp[2]; x0w3=tmp[3];
                __builtin_memcpy(tmp, &x[1][ck], 16); x1w0=tmp[0]; x1w1=tmp[1]; x1w2=tmp[2]; x1w3=tmp[3];
                __builtin_memcpy(tmp, &x[2][ck], 16); x2w0=tmp[0]; x2w1=tmp[1]; x2w2=tmp[2]; x2w3=tmp[3];
                __builtin_memcpy(tmp, &x[3][ck], 16); x3w0=tmp[0]; x3w1=tmp[1]; x3w2=tmp[2]; x3w3=tmp[3];
            }
            #pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                f16x2 p0 = pop_rot_f16x2(x0w0, x0w1, x0w2, x0w3);
                f16x2 p1 = pop_rot_f16x2(x1w0, x1w1, x1w2, x1w3);
                f16x2 p2 = pop_rot_f16x2(x2w0, x2w1, x2w2, x2w3);
                f16x2 p3 = pop_rot_f16x2(x3w0, x3w1, x3w2, x3w3);

                f16x2 sm2  = stripe16_sum_f16x2(((p0 + p1) + (p2 + p3)) * c_164v);
                f16x2 esm2 = stripe16_sum_f16x2((p0 * ew0_2 + (p1 + p2) * ewm_2 + p3 * ew3_2) * c_128v);
                float mxa  = stripe16_max(fmaxf(fmaxf((float)p0[0], (float)p1[0]), fmaxf((float)p2[0], (float)p3[0])));
                float mxb  = stripe16_max(fmaxf(fmaxf((float)p0[1], (float)p1[1]), fmaxf((float)p2[1], (float)p3[1])));

                int sm_b, esm_b;
                __builtin_memcpy(&sm_b,  &sm2,  4);
                __builtin_memcpy(&esm_b, &esm2, 4);
                int sm_b0 = __builtin_amdgcn_readlane(sm_b, 0),  sm_b1 = __builtin_amdgcn_readlane(sm_b, 16);
                int es_b0 = __builtin_amdgcn_readlane(esm_b, 0), es_b1 = __builtin_amdgcn_readlane(esm_b, 16);
                f16x2 sm_0, sm_1, es_0, es_1;
                __builtin_memcpy(&sm_0, &sm_b0, 4); __builtin_memcpy(&sm_1, &sm_b1, 4);
                __builtin_memcpy(&es_0, &es_b0, 4); __builtin_memcpy(&es_1, &es_b1, 4);

                float mxa_0 = readlane_f32(mxa, 0), mxa_1 = readlane_f32(mxa, 16);
                float mxb_0 = readlane_f32(mxb, 0), mxb_1 = readlane_f32(mxb, 16);

                int c0a = ck * 16 + k * 2, c0b = c0a + 1;
                int c1a = ck * 16 + 8 + k * 2, c1b = c1a + 1;
                acc_v = fmaf((float)sm_0[0], (float)vrow[c0a],         acc_v);
                acc_v = fmaf((float)sm_0[1], (float)vrow[c0b],         acc_v);
                acc_v = fmaf((float)sm_1[0], (float)vrow[c1a],         acc_v);
                acc_v = fmaf((float)sm_1[1], (float)vrow[c1b],         acc_v);
                acc_v = fmaf((float)es_0[0], (float)vrow[C + c0a],     acc_v);
                acc_v = fmaf((float)es_0[1], (float)vrow[C + c0b],     acc_v);
                acc_v = fmaf((float)es_1[0], (float)vrow[C + c1a],     acc_v);
                acc_v = fmaf((float)es_1[1], (float)vrow[C + c1b],     acc_v);
                acc_v = fmaf(mxa_0,          (float)vrow[2 * C + c0a], acc_v);
                acc_v = fmaf(mxb_0,          (float)vrow[2 * C + c0b], acc_v);
                acc_v = fmaf(mxa_1,          (float)vrow[2 * C + c1a], acc_v);
                acc_v = fmaf(mxb_1,          (float)vrow[2 * C + c1b], acc_v);
            }
        }

        #pragma unroll
        for (int k = 0; k < 24; ++k) {
            acc_v = fmaf(readlane_f32(gl24_lane, k), (float)vrow[3 * C + k], acc_v);
        }

        const int8_t* tail = vrow + 3 * C + 24;
        acc_v = fmaf(ps0,      (float)tail[0], acc_v);
        acc_v = fmaf(ps1,      (float)tail[1], acc_v);
        acc_v = fmaf(ps2,      (float)tail[2], acc_v);
        acc_v = fmaf(ps3,      (float)tail[3], acc_v);
        acc_v = fmaf(ps4,      (float)tail[4], acc_v);
        acc_v = fmaf(c24s_max, (float)tail[5], acc_v);
        acc_v = fmaf(c24s_min, (float)tail[6], acc_v);
        acc_v = fmaf(c24m_max, (float)tail[7], acc_v);
        acc_v = fmaf(c24m_min, (float)tail[8], acc_v);

        float vpre  = fmaf(acc_v, v28_sc(sc_u16, L::SC_VAL_W1 + lane), (float)wb[L::OFF_VAL_B1 + lane] * sc_vb1);
        float vg    = 1.0f + phase * ((float)wb[L::OFF_VAL_FILM_G + lane] * sc_vfg0)
                           + phase2 * ((float)wb[L::OFF_VAL_FILM_G + L::VAL_H + lane] * sc_vfg1);
        float vb_ph = phase * ((float)wb[L::OFF_VAL_PH_B + lane] * sc_vpb0)
                    + phase2 * ((float)wb[L::OFF_VAL_PH_B + L::VAL_H + lane] * sc_vpb1);
        float vh = hswish_f32(fmaf(vpre, vg, vb_ph));

        float vv = 0.0f, ww = 0.0f;
        #pragma unroll
        for (int b = 0; b < L::N_PB; ++b) {
            float d_val = wave32_sum_v19(vh * (float)vw2[b * L::VAL_H + lane]) * v28_sc(sc_u16, L::sc_val_w2(b));
            float d_win = wave32_sum_v19(vh * (float)ww2[b * L::VAL_H + lane]) * v28_sc(sc_u16, L::sc_win_w2(b));
            if (lane == 0) {
                float sk = ((float)vskip[b * 5 + 0] * ps0
                          + (float)vskip[b * 5 + 1] * ps1
                          + (float)vskip[b * 5 + 2] * ps2
                          + (float)vskip[b * 5 + 3] * ps3
                          + (float)vskip[b * 5 + 4] * ps4) * v28_sc(sc_u16, L::sc_val_skip(b));
                vv += pb6[b] * (d_val + (float)vb2[b] * sc_vb2 + sk);
                ww += pb6[b] * (d_win + (float)wb2[b] * sc_wb2);
            }
        }
        out_val_disc  = 64.0f * tanhf(f0_carrier + vv);
        out_win_logit = ww;
    }
}

template <int WG_THREADS, bool COMPILE_POLICY, bool LAST_BLK_Q8 = false, bool USE_NF4 = false, bool USE_P2 = false>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v29_kernel(
    const uint8_t* __restrict__ g_blob,
    const BoardInputV5* __restrict__ g_boards,
    int n_boards,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V29LayoutT<LAST_BLK_Q8, USE_NF4, USE_P2>;
    __shared__ __align__(16) uint8_t  smem[L::TOTAL_BYTES];
    __shared__ __align__(16) uint32_t sm_lut256[USE_NF4 ? 256 : 1];
    if constexpr (USE_NF4) init_nf4_lut256_lds<WG_THREADS>(sm_lut256);
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_boards) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v29<COMPILE_POLICY, LAST_BLK_Q8, USE_NF4, USE_P2>(
        smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr,
        USE_NF4 ? sm_lut256 : nullptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

template <int WG_THREADS, bool LAST_BLK_Q8 = false, bool USE_NF4 = false, bool USE_P2 = false>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v29_mixed_kernel(
    const uint8_t* __restrict__ g_blob,
    const BoardInputV5* __restrict__ g_boards,
    int n_pol,
    int n_total,
    float* __restrict__ g_values,
    float* __restrict__ g_wins,
    float* __restrict__ g_policies
) {
    using L = Aoi64V29LayoutT<LAST_BLK_Q8, USE_NF4, USE_P2>;
    __shared__ __align__(16) uint8_t  smem[L::TOTAL_BYTES];
    __shared__ __align__(16) uint32_t sm_lut256[USE_NF4 ? 256 : 1];
    if constexpr (USE_NF4) init_nf4_lut256_lds<WG_THREADS>(sm_lut256);
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);

    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int b_idx      = blockIdx.x * WAVES_PER_WG + wave_in_wg;
    if (b_idx >= n_total) return;

    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    const bool want_pol = (b_idx < n_pol) && (g_policies != nullptr);
    float* pol_ptr = want_pol ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v29<true, LAST_BLK_Q8, USE_NF4, USE_P2>(
        smem, bi.P, bi.O, want_pol, val_d, win_l, pol_ptr,
        USE_NF4 ? sm_lut256 : nullptr);
    if (lane == 0) {
        g_values[b_idx] = val_d;
        g_wins[b_idx]   = win_l;
    }
}

// Back-compat aliases for O29B (LAST_BLK_Q8=false) & O29C (LAST_BLK_Q8=true)
template <int WG_THREADS, bool COMPILE_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v29b_kernel(const uint8_t* __restrict__ g_blob, const BoardInputV5* __restrict__ g_boards, int n_boards,
                          float* __restrict__ g_values, float* __restrict__ g_wins, float* __restrict__ g_policies) {
    using L = Aoi64V29BLayout;
    __shared__ __align__(16) uint8_t smem[L::TOTAL_BYTES];
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);
    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int b_idx = blockIdx.x * WAVES_PER_WG + (threadIdx.x >> 5);
    if (b_idx >= n_boards) return;
    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v29<COMPILE_POLICY, false>(smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr);
    if ((threadIdx.x & 31) == 0) { g_values[b_idx] = val_d; g_wins[b_idx] = win_l; }
}

template <int WG_THREADS>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v29b_mixed_kernel(const uint8_t* __restrict__ g_blob, const BoardInputV5* __restrict__ g_boards, int n_pol, int n_total,
                                float* __restrict__ g_values, float* __restrict__ g_wins, float* __restrict__ g_policies) {
    using L = Aoi64V29BLayout;
    __shared__ __align__(16) uint8_t smem[L::TOTAL_BYTES];
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);
    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int b_idx = blockIdx.x * WAVES_PER_WG + (threadIdx.x >> 5);
    if (b_idx >= n_total) return;
    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    const bool want_pol = (b_idx < n_pol) && (g_policies != nullptr);
    float* pol_ptr = want_pol ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v29<true, false>(smem, bi.P, bi.O, want_pol, val_d, win_l, pol_ptr);
    if ((threadIdx.x & 31) == 0) { g_values[b_idx] = val_d; g_wins[b_idx] = win_l; }
}

template <int WG_THREADS, bool COMPILE_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v29c_kernel(const uint8_t* __restrict__ g_blob, const BoardInputV5* __restrict__ g_boards, int n_boards,
                          float* __restrict__ g_values, float* __restrict__ g_wins, float* __restrict__ g_policies) {
    using L = Aoi64V29CLayout;
    __shared__ __align__(16) uint8_t smem[L::TOTAL_BYTES];
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);
    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int b_idx = blockIdx.x * WAVES_PER_WG + (threadIdx.x >> 5);
    if (b_idx >= n_boards) return;
    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v29<COMPILE_POLICY, true>(smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr);
    if ((threadIdx.x & 31) == 0) { g_values[b_idx] = val_d; g_wins[b_idx] = win_l; }
}

template <int WG_THREADS>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v29c_mixed_kernel(const uint8_t* __restrict__ g_blob, const BoardInputV5* __restrict__ g_boards, int n_pol, int n_total,
                                float* __restrict__ g_values, float* __restrict__ g_wins, float* __restrict__ g_policies) {
    using L = Aoi64V29CLayout;
    __shared__ __align__(16) uint8_t smem[L::TOTAL_BYTES];
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);
    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int b_idx = blockIdx.x * WAVES_PER_WG + (threadIdx.x >> 5);
    if (b_idx >= n_total) return;
    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    const bool want_pol = (b_idx < n_pol) && (g_policies != nullptr);
    float* pol_ptr = want_pol ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v29<true, true, false>(smem, bi.P, bi.O, want_pol, val_d, win_l, pol_ptr);
    if ((threadIdx.x & 31) == 0) { g_values[b_idx] = val_d; g_wins[b_idx] = win_l; }
}

// O29N ("O29N", arch=20, 63,888 B payload + 1,024 B synthesized NF4 Pair-LUT = 64,912 B <= 65,331 B CU-LDS!)
template <int WG_THREADS, bool COMPILE_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v29n_kernel(const uint8_t* __restrict__ g_blob, const BoardInputV5* __restrict__ g_boards, int n_boards,
                          float* __restrict__ g_values, float* __restrict__ g_wins, float* __restrict__ g_policies) {
    using L = Aoi64V29NLayout;
    __shared__ __align__(16) uint8_t  smem[L::TOTAL_BYTES];
    __shared__ __align__(16) uint32_t sm_lut256[256];
    init_nf4_lut256_lds<WG_THREADS>(sm_lut256);
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);
    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int b_idx = blockIdx.x * WAVES_PER_WG + (threadIdx.x >> 5);
    if (b_idx >= n_boards) return;
    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v29<COMPILE_POLICY, true, true>(smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr, sm_lut256);
    if ((threadIdx.x & 31) == 0) { g_values[b_idx] = val_d; g_wins[b_idx] = win_l; }
}

template <int WG_THREADS>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v29n_mixed_kernel(const uint8_t* __restrict__ g_blob, const BoardInputV5* __restrict__ g_boards, int n_pol, int n_total,
                                float* __restrict__ g_values, float* __restrict__ g_wins, float* __restrict__ g_policies) {
    using L = Aoi64V29NLayout;
    __shared__ __align__(16) uint8_t  smem[L::TOTAL_BYTES];
    __shared__ __align__(16) uint32_t sm_lut256[256];
    init_nf4_lut256_lds<WG_THREADS>(sm_lut256);
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);
    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int b_idx = blockIdx.x * WAVES_PER_WG + (threadIdx.x >> 5);
    if (b_idx >= n_total) return;
    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    const bool want_pol = (b_idx < n_pol) && (g_policies != nullptr);
    float* pol_ptr = want_pol ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v29<true, true, true, false>(smem, bi.P, bi.O, want_pol, val_d, win_l, pol_ptr, sm_lut256);
    if ((threadIdx.x & 31) == 0) { g_values[b_idx] = val_d; g_wins[b_idx] = win_l; }
}

// O29P ("O29P", arch=21, 64,304 B payload + 1,024 B synthesized NF4 Pair-LUT = 65,328 B <= 65,331 B CU-LDS!)
template <int WG_THREADS, bool COMPILE_POLICY>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v29p_kernel(const uint8_t* __restrict__ g_blob, const BoardInputV5* __restrict__ g_boards, int n_boards,
                          float* __restrict__ g_values, float* __restrict__ g_wins, float* __restrict__ g_policies) {
    using L = Aoi64V29PLayout;
    __shared__ __align__(16) uint8_t  smem[L::TOTAL_BYTES];
    __shared__ __align__(16) uint32_t sm_lut256[256];
    init_nf4_lut256_lds<WG_THREADS>(sm_lut256);
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);
    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int b_idx = blockIdx.x * WAVES_PER_WG + (threadIdx.x >> 5);
    if (b_idx >= n_boards) return;
    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    float* pol_ptr = (COMPILE_POLICY && g_policies) ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v29<COMPILE_POLICY, true, true, true>(smem, bi.P, bi.O, COMPILE_POLICY && (g_policies != nullptr), val_d, win_l, pol_ptr, sm_lut256);
    if ((threadIdx.x & 31) == 0) { g_values[b_idx] = val_d; g_wins[b_idx] = win_l; }
}

template <int WG_THREADS>
__global__ __launch_bounds__(WG_THREADS, 1)
void eval_lds_v29p_mixed_kernel(const uint8_t* __restrict__ g_blob, const BoardInputV5* __restrict__ g_boards, int n_pol, int n_total,
                                float* __restrict__ g_values, float* __restrict__ g_wins, float* __restrict__ g_policies) {
    using L = Aoi64V29PLayout;
    __shared__ __align__(16) uint8_t  smem[L::TOTAL_BYTES];
    __shared__ __align__(16) uint32_t sm_lut256[256];
    init_nf4_lut256_lds<WG_THREADS>(sm_lut256);
    load_model_to_lds_v28<WG_THREADS, L::TOTAL_BYTES>(g_blob, smem);
    constexpr int WAVES_PER_WG = WG_THREADS / 32;
    const int b_idx = blockIdx.x * WAVES_PER_WG + (threadIdx.x >> 5);
    if (b_idx >= n_total) return;
    BoardInputV5 bi = g_boards[b_idx];
    float val_d = 0.0f, win_l = 0.0f;
    const bool want_pol = (b_idx < n_pol) && (g_policies != nullptr);
    float* pol_ptr = want_pol ? (g_policies + (size_t)b_idx * 64) : nullptr;
    eval_one_board_v29<true, true, true, true>(smem, bi.P, bi.O, want_pol, val_d, win_l, pol_ptr, sm_lut256);
    if ((threadIdx.x & 31) == 0) { g_values[b_idx] = val_d; g_wins[b_idx] = win_l; }
}

} // namespace othello_v9
