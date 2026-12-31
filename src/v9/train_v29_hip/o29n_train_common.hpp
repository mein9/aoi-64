#pragma once
// ============================================================================
// Aoi-64 O29N Standalone Native C++ / RDNA4 (gfx1201) HIP Trainer
// Shared Contract Header: Parameter Layout (117 Tensors / 85,642 FP32 Floats),
// Batch Layout, Loss/Optim Configs, Checkpoint & Golden Grad-Parity Format.
//
// Zero Python / Zero PyTorch / Zero CUDA runtime dependency!
// Exact 1:1 match with `Aoi64V30Mixed(48, 96, [4,4,4,4,4,8], n_se=6,
//   nf4=True, lsq_nf4=True, aux_qw=True, aux_b3=False)` & `model_spec_v29.hpp`.
// ============================================================================

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <array>

#include "../model_spec_v29.hpp"

namespace o29n_train {

static constexpr int C          = 48;
static constexpr int CK         = 3;
static constexpr int PW_H       = 96;
static constexpr int PW_TILES   = 6;
static constexpr int N_TICKS    = 6;
static constexpr int MID_TICK   = 2;
static constexpr int N_SE       = 6;
static constexpr int SE_R       = 4;
static constexpr int SE_IN      = C + 8;       // 56
static constexpr int ORBITS     = 10;
static constexpr int G_CTX      = 6;
static constexpr int POL_H      = 32;
static constexpr int POL_PB     = 6;
static constexpr int VAL_H      = 32;
static constexpr int N_PB       = 6;
static constexpr int PAT_FAMS   = 5;
static constexpr int VAL_IN     = 3 * C + 33;  // 177
static constexpr int F0_DIM     = 12;
static constexpr int C_IN       = 16;
static constexpr int AUX_QW_H   = 32;

// Exact canonical pattern table sizes (1-phase)
static constexpr int PAT_C24_LEN  = 3280;
static constexpr int PAT_EDGE_LEN = 1640;
static constexpr int PAT_ROW2_LEN = 1640;
static constexpr int PAT_D8_LEN   = 1640;
static constexpr int PAT_D7_LEN   = 560;

// Exact IEEE-754 FP16-rounded Dettmers/HexODE QLoRA NF4 codebook (matches K_QLORA_NF4_LUT 1:1!)
static constexpr float NF4_LUT_F16[16] = {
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

enum class OptGroup : uint8_t {
    MP2S      = 0,  // stem_w, blocks[0..5].{pw1_w, pw2_w} (13 matrices)
    OTH       = 1,  // all other weights/biases/aux_eg/aux_qw
    PAT       = 2,  // pat_c24, pat_edge, pat_row2, pat_d8, pat_d7, pat_film
    F0        = 3,  // f0_lo, f0_hi (frozen at ep >= qat_start!)
    SCALE     = 4,  // blocks[0..4].{pw1,pw2}_nf4_scale + pat_{c24,d7}_delta_nf4_scale (wd=0, lr*0.02!)
    PAT_DELTA = 5,  // pat_c24_delta, pat_d7_delta (dedicated --pat-delta-wd!)
};

enum class QuantKind : uint8_t {
    Q8_ROW      = 0, // 2D [R, K] or 3D [D0, D1, K] per-row symmetric INT8 STE (1 FP16 scale per row)
    Q8_1D       = 1, // 1D or per-tensor symmetric INT8 STE (1 FP16 scale for whole tensor)
    LSQ_NF4     = 2, // 2D [R, K] per-row learnable LSQ-NF4 STE (paired with *_nf4_scale)
    FP32_ONLY   = 3, // Never quantized & stripped at .bin export (scales, aux_eg, aux_qw)
    Q8_DW_ORBIT = 4, // 2D [C, 3] D4-exact 3-orbit per-column INT8 STE (3 FP16 scales)
};

#ifdef O29P_MODE
static constexpr int N_LSQ_MATS = 12; // 10 block PW1/PW2 + pat_c24_delta + pat_d7_delta
#else
static constexpr int N_LSQ_MATS = 10; // 10 block PW1/PW2
#endif

// Exact canonical tensor order matching PyTorch `named_parameters()` 1:1!
enum O29NParamId : int {
    P_PAT_C24 = 0,
    P_PAT_EDGE,
    P_PAT_ROW2,
    P_PAT_D8,
    P_PAT_D7,
#ifdef O29P_MODE
    P_PAT_C24_DELTA,
    P_PAT_D7_DELTA,
    P_PAT_C24_DELTA_SC,
    P_PAT_D7_DELTA_SC,
    P_PAT_FILM,
#endif

    P_STEM_W,
    P_STEM_PAT_G,
    P_STEM_POS_B,
    P_STEM_PH_W,
    P_STEM_Q_G,
    P_GLOB_W,

    P_TICK_RMS_G,
    P_TICK_G,
    P_TICK_B,
    P_MID_POS_B,

    // Blocks 0..4 (NF4 + LSQ-NF4 scale: 11 tensors each = 55 tensors, IDs 15..69)
    P_B0_DW_W, P_B0_AX_W, P_B0_DW_B, P_B0_PH_W, P_B0_FILM_G, P_B0_PW1_W, P_B0_PW1_B, P_B0_PW2_W, P_B0_PW2_B, P_B0_PW1_SC, P_B0_PW2_SC,
    P_B1_DW_W, P_B1_AX_W, P_B1_DW_B, P_B1_PH_W, P_B1_FILM_G, P_B1_PW1_W, P_B1_PW1_B, P_B1_PW2_W, P_B1_PW2_B, P_B1_PW1_SC, P_B1_PW2_SC,
    P_B2_DW_W, P_B2_AX_W, P_B2_DW_B, P_B2_PH_W, P_B2_FILM_G, P_B2_PW1_W, P_B2_PW1_B, P_B2_PW2_W, P_B2_PW2_B, P_B2_PW1_SC, P_B2_PW2_SC,
    P_B3_DW_W, P_B3_AX_W, P_B3_DW_B, P_B3_PH_W, P_B3_FILM_G, P_B3_PW1_W, P_B3_PW1_B, P_B3_PW2_W, P_B3_PW2_B, P_B3_PW1_SC, P_B3_PW2_SC,
    P_B4_DW_W, P_B4_AX_W, P_B4_DW_B, P_B4_PH_W, P_B4_FILM_G, P_B4_PW1_W, P_B4_PW1_B, P_B4_PW2_W, P_B4_PW2_B, P_B4_PW1_SC, P_B4_PW2_SC,

    // Block 5 (INT8 PW1/PW2: 9 tensors, IDs 70..78)
    P_B5_DW_W, P_B5_AX_W, P_B5_DW_B, P_B5_PH_W, P_B5_FILM_G, P_B5_PW1_W, P_B5_PW1_B, P_B5_PW2_W, P_B5_PW2_B,

    // SE0..SE5 (W1[0..5], then W2[0..5] — exact PyTorch ParameterList order! IDs 79..90)
    P_SE0_W1, P_SE1_W1, P_SE2_W1, P_SE3_W1, P_SE4_W1, P_SE5_W1,
    P_SE0_W2, P_SE1_W2, P_SE2_W2, P_SE3_W2, P_SE4_W2, P_SE5_W2,

    P_FINAL_RMS_G,

    P_POL_W1,
    P_POL_POS_B1,
    P_POL_PH_W1,
    P_POL_FILM_G1,
    P_POL_XM_W1,
    P_POL_CTX_W2,
    P_POL_W2,
    P_POL_B2,

    P_VAL_SKIP,
    P_VAL_W1,
    P_VAL_B1,
    P_VAL_FILM_G,
    P_VAL_PH_B,
    P_VAL_W2,
    P_VAL_B2,
    P_WIN_W2,
    P_WIN_B2,

    P_F0_LO,
    P_F0_HI,
    P_AUX_EG_LO,
    P_AUX_EG_HI,

    P_AUX_QW_FC1_W,
    P_AUX_QW_FC1_B,
    P_AUX_QW_FC2_W,
    P_AUX_QW_FC2_B,

    N_TENSORS // == 117 (O29N) or 122 (O29P)
};

#ifdef O29P_MODE
static_assert(N_TENSORS == 122, "O29P exact tensor count must be 122");
#else
static_assert(N_TENSORS == 117, "O29N exact tensor count must be 117");
#endif

struct O29NTensorDesc {
    int         id;
    const char* pt_name;   // Exact PyTorch state_dict / named_parameters key!
    int         ndim;
    int         d0, d1, d2;
    int         numel;
    int         offset;    // Float offset in flat FP32 parameter / gradient vector
    OptGroup    opt_grp;
    QuantKind   quant;
    int         paired_sc; // ParamId of paired LSQ-NF4 scale tensor (-1 if none)
};

// Block param ID helper (b in 0..5, field in 0..10: 0=dw_w..8=pw2_b, 9=pw1_sc, 10=pw2_sc)
constexpr int blk_pid(int b, int field) {
    return (b < 5) ? (P_B0_DW_W + b * 11 + field) : (P_B5_DW_W + field);
}

struct O29NParamLayout {
    O29NTensorDesc desc[N_TENSORS];
    int total_floats;

    constexpr O29NParamLayout() : desc{}, total_floats(0) {
        int off = 0;
        auto add = [&](int id, const char* nm, int nd, int d0, int d1, int d2, OptGroup og, QuantKind qk, int psc = -1) {
            int n = d0 * (nd >= 2 ? d1 : 1) * (nd >= 3 ? d2 : 1);
            desc[id] = {id, nm, nd, d0, d1, d2, n, off, og, qk, psc};
            off += n;
        };
#ifdef O29P_MODE
        constexpr QuantKind Q_PP  = QuantKind::Q8_1D;
        constexpr QuantKind Q_POS = QuantKind::Q8_1D;
        constexpr QuantKind Q_DW  = QuantKind::Q8_DW_ORBIT;
#else
        constexpr QuantKind Q_PP  = QuantKind::Q8_ROW;
        constexpr QuantKind Q_POS = QuantKind::Q8_ROW;
        constexpr QuantKind Q_DW  = QuantKind::Q8_ROW;
#endif
        add(P_PAT_C24,    "pat_c24",    2, 1, PAT_C24_LEN,  1, OptGroup::PAT,  QuantKind::Q8_ROW);
        add(P_PAT_EDGE,   "pat_edge",   2, 1, PAT_EDGE_LEN, 1, OptGroup::PAT,  QuantKind::Q8_ROW);
        add(P_PAT_ROW2,   "pat_row2",   2, 1, PAT_ROW2_LEN, 1, OptGroup::PAT,  QuantKind::Q8_ROW);
        add(P_PAT_D8,     "pat_d8",     2, 1, PAT_D8_LEN,   1, OptGroup::PAT,  QuantKind::Q8_ROW);
        add(P_PAT_D7,     "pat_d7",     2, 1, PAT_D7_LEN,   1, OptGroup::PAT,  QuantKind::Q8_ROW);
#ifdef O29P_MODE
        add(P_PAT_C24_DELTA,    "pat_c24_delta",           2, 1, PAT_C24_LEN, 1, OptGroup::PAT_DELTA, QuantKind::LSQ_NF4, P_PAT_C24_DELTA_SC);
        add(P_PAT_D7_DELTA,     "pat_d7_delta",            2, 1, PAT_D7_LEN,  1, OptGroup::PAT_DELTA, QuantKind::LSQ_NF4, P_PAT_D7_DELTA_SC);
        add(P_PAT_C24_DELTA_SC, "pat_c24_delta_nf4_scale", 1, 1, 1,           1, OptGroup::SCALE,     QuantKind::FP32_ONLY);
        add(P_PAT_D7_DELTA_SC,  "pat_d7_delta_nf4_scale",  1, 1, 1,           1, OptGroup::SCALE,     QuantKind::FP32_ONLY);
        add(P_PAT_FILM,         "pat_film",                2, 2, PAT_FAMS,    1, OptGroup::PAT,       QuantKind::Q8_1D);
#endif

        add(P_STEM_W,     "stem_w",     2, C, C_IN,   1, OptGroup::MP2S, Q_PP);
        add(P_STEM_PAT_G, "stem_pat_g", 1, C, 1,      1, OptGroup::OTH,  QuantKind::Q8_1D);
        add(P_STEM_POS_B, "stem_pos_b", 2, ORBITS, C, 1, OptGroup::OTH,  Q_POS);
        add(P_STEM_PH_W,  "stem_ph_w",  2, 2, C,      1, OptGroup::OTH,  QuantKind::Q8_ROW);
        add(P_STEM_Q_G,   "stem_q_g",   2, 2, C,      1, OptGroup::OTH,  QuantKind::Q8_ROW);
        add(P_GLOB_W,     "glob_w",     2, G_CTX, 32, 1, OptGroup::OTH,  Q_PP);

        add(P_TICK_RMS_G, "tick_rms_g", 2, N_TICKS, C, 1, OptGroup::OTH, Q_PP);
        add(P_TICK_G,     "tick_g",     2, N_TICKS, C, 1, OptGroup::OTH, Q_PP);
        add(P_TICK_B,     "tick_b",     2, N_TICKS, C, 1, OptGroup::OTH, Q_PP);
        add(P_MID_POS_B,  "mid_pos_b",  3, 2, ORBITS, C,  OptGroup::OTH, Q_POS);

        constexpr const char* B_NM[6][11] = {
            {"blocks.0.dw_w","blocks.0.ax_w","blocks.0.dw_b","blocks.0.ph_w","blocks.0.film_g","blocks.0.pw1_w","blocks.0.pw1_b","blocks.0.pw2_w","blocks.0.pw2_b","blocks.0.pw1_nf4_scale","blocks.0.pw2_nf4_scale"},
            {"blocks.1.dw_w","blocks.1.ax_w","blocks.1.dw_b","blocks.1.ph_w","blocks.1.film_g","blocks.1.pw1_w","blocks.1.pw1_b","blocks.1.pw2_w","blocks.1.pw2_b","blocks.1.pw1_nf4_scale","blocks.1.pw2_nf4_scale"},
            {"blocks.2.dw_w","blocks.2.ax_w","blocks.2.dw_b","blocks.2.ph_w","blocks.2.film_g","blocks.2.pw1_w","blocks.2.pw1_b","blocks.2.pw2_w","blocks.2.pw2_b","blocks.2.pw1_nf4_scale","blocks.2.pw2_nf4_scale"},
            {"blocks.3.dw_w","blocks.3.ax_w","blocks.3.dw_b","blocks.3.ph_w","blocks.3.film_g","blocks.3.pw1_w","blocks.3.pw1_b","blocks.3.pw2_w","blocks.3.pw2_b","blocks.3.pw1_nf4_scale","blocks.3.pw2_nf4_scale"},
            {"blocks.4.dw_w","blocks.4.ax_w","blocks.4.dw_b","blocks.4.ph_w","blocks.4.film_g","blocks.4.pw1_w","blocks.4.pw1_b","blocks.4.pw2_w","blocks.4.pw2_b","blocks.4.pw1_nf4_scale","blocks.4.pw2_nf4_scale"},
            {"blocks.5.dw_w","blocks.5.ax_w","blocks.5.dw_b","blocks.5.ph_w","blocks.5.film_g","blocks.5.pw1_w","blocks.5.pw1_b","blocks.5.pw2_w","blocks.5.pw2_b","",""},
        };
        for (int b = 0; b < 6; ++b) {
            bool is_nf4 = (b < 5);
            add(blk_pid(b, 0), B_NM[b][0], 2, C, 3,    1, OptGroup::OTH,  Q_DW);
            add(blk_pid(b, 1), B_NM[b][1], 2, 3, C,    1, OptGroup::OTH,  Q_PP);
            add(blk_pid(b, 2), B_NM[b][2], 1, C, 1,    1, OptGroup::OTH,  QuantKind::Q8_1D);
            add(blk_pid(b, 3), B_NM[b][3], 2, 2, C,    1, OptGroup::OTH,  Q_PP);
            add(blk_pid(b, 4), B_NM[b][4], 2, 2, C,    1, OptGroup::OTH,  Q_PP);
            add(blk_pid(b, 5), B_NM[b][5], 2, PW_H, C, 1, OptGroup::MP2S, is_nf4 ? QuantKind::LSQ_NF4 : QuantKind::Q8_ROW, is_nf4 ? blk_pid(b, 9) : -1);
            add(blk_pid(b, 6), B_NM[b][6], 1, PW_H, 1, 1, OptGroup::OTH,  QuantKind::Q8_1D);
            add(blk_pid(b, 7), B_NM[b][7], 2, C, PW_H, 1, OptGroup::MP2S, is_nf4 ? QuantKind::LSQ_NF4 : QuantKind::Q8_ROW, is_nf4 ? blk_pid(b, 10) : -1);
            add(blk_pid(b, 8), B_NM[b][8], 1, C, 1,    1, OptGroup::OTH,  QuantKind::Q8_1D);
            if (is_nf4) {
                add(blk_pid(b, 9),  B_NM[b][9],  1, PW_H, 1, 1, OptGroup::SCALE, QuantKind::FP32_ONLY);
                add(blk_pid(b, 10), B_NM[b][10], 1, C,    1, 1, OptGroup::SCALE, QuantKind::FP32_ONLY);
            }
        }

        constexpr const char* SE1_NM[6] = {"se_w1.0","se_w1.1","se_w1.2","se_w1.3","se_w1.4","se_w1.5"};
        constexpr const char* SE2_NM[6] = {"se_w2.0","se_w2.1","se_w2.2","se_w2.3","se_w2.4","se_w2.5"};
        for (int s = 0; s < N_SE; ++s) add(P_SE0_W1 + s, SE1_NM[s], 2, SE_R, SE_IN, 1, OptGroup::OTH, QuantKind::Q8_ROW);
        for (int s = 0; s < N_SE; ++s) add(P_SE0_W2 + s, SE2_NM[s], 2, C,    SE_R,  1, OptGroup::OTH, Q_POS);

        add(P_FINAL_RMS_G, "final_rms_g", 1, C, 1, 1, OptGroup::OTH, QuantKind::Q8_1D);

        add(P_POL_W1,      "pol_w1",      2, POL_H, C, 1, OptGroup::OTH, Q_PP);
        add(P_POL_POS_B1,  "pol_pos_b1",  3, 2, ORBITS, POL_H, OptGroup::OTH, Q_POS);
        add(P_POL_PH_W1,   "pol_ph_w1",   2, 2, POL_H, 1, OptGroup::OTH, QuantKind::Q8_ROW);
        add(P_POL_FILM_G1, "pol_film_g1", 2, 2, POL_H, 1, OptGroup::OTH, QuantKind::Q8_ROW);
        add(P_POL_XM_W1,   "pol_xm_w1",   2, 2, C,     1, OptGroup::OTH, QuantKind::Q8_ROW);
        add(P_POL_CTX_W2,  "pol_ctx_w2",  2, POL_H, 8, 1, OptGroup::OTH, Q_PP);
        add(P_POL_W2,      "pol_w2",      2, POL_PB, POL_H, 1, OptGroup::OTH, Q_PP);
        add(P_POL_B2,      "pol_b2",      1, POL_PB, 1, 1, OptGroup::OTH, QuantKind::Q8_1D);

        add(P_VAL_SKIP,    "val_skip",    2, N_PB, PAT_FAMS, 1, OptGroup::OTH, Q_POS);
        add(P_VAL_W1,      "val_w1",      2, VAL_H, VAL_IN,  1, OptGroup::OTH, QuantKind::Q8_ROW);
        add(P_VAL_B1,      "val_b1",      1, VAL_H, 1,       1, OptGroup::OTH, QuantKind::Q8_1D);
        add(P_VAL_FILM_G,  "val_film_g",  2, 2, VAL_H,       1, OptGroup::OTH, QuantKind::Q8_ROW);
        add(P_VAL_PH_B,    "val_ph_b",    2, 2, VAL_H,       1, OptGroup::OTH, QuantKind::Q8_ROW);
        add(P_VAL_W2,      "val_w2",      2, N_PB, VAL_H,    1, OptGroup::OTH, QuantKind::Q8_ROW);
        add(P_VAL_B2,      "val_b2",      1, N_PB, 1,        1, OptGroup::OTH, QuantKind::Q8_1D);
        add(P_WIN_W2,      "win_w2",      2, N_PB, VAL_H,    1, OptGroup::OTH, Q_PP);
        add(P_WIN_B2,      "win_b2",      1, N_PB, 1,        1, OptGroup::OTH, QuantKind::Q8_1D);

        add(P_F0_LO,       "f0_lo",       1, F0_DIM, 1, 1, OptGroup::F0,  QuantKind::Q8_1D);
        add(P_F0_HI,       "f0_hi",       1, F0_DIM, 1, 1, OptGroup::F0,  QuantKind::Q8_1D);
        add(P_AUX_EG_LO,   "aux_eg_lo",   1, F0_DIM, 1, 1, OptGroup::OTH, QuantKind::FP32_ONLY);
        add(P_AUX_EG_HI,   "aux_eg_hi",   1, F0_DIM, 1, 1, OptGroup::OTH, QuantKind::FP32_ONLY);

        add(P_AUX_QW_FC1_W,"aux_qw_fc1.weight", 2, AUX_QW_H, C, 1, OptGroup::OTH, QuantKind::FP32_ONLY);
        add(P_AUX_QW_FC1_B,"aux_qw_fc1.bias",   1, AUX_QW_H, 1, 1, OptGroup::OTH, QuantKind::FP32_ONLY);
        add(P_AUX_QW_FC2_W,"aux_qw_fc2.weight", 2, 2, AUX_QW_H, 1, OptGroup::OTH, QuantKind::FP32_ONLY);
        add(P_AUX_QW_FC2_B,"aux_qw_fc2.bias",   1, 2, 1,        1, OptGroup::OTH, QuantKind::FP32_ONLY);

        total_floats = off;
    }
};

static constexpr O29NParamLayout K_LAYOUT{};
static constexpr int TOTAL_PARAM_FLOATS = K_LAYOUT.total_floats;
#ifdef O29P_MODE
static_assert(TOTAL_PARAM_FLOATS == 89494, "O29P total FP32 floats must equal 89,494 (87,114 deployed + 722 NF4 scales + 24 aux_eg + 1,634 aux_qw)");
#else
static_assert(TOTAL_PARAM_FLOATS == 85642, "O29N total FP32 floats must equal 85,642 (83,264 deployed + 720 NF4 scales + 24 aux_eg + 1,634 aux_qw)");
#endif

// Per-sample flag bits in O29NBatch::flags[b]
static constexpr uint8_t BF_IS_D10_SQ   = 1u << 0;
static constexpr uint8_t BF_IS_D9_SQ    = 1u << 1;
static constexpr uint8_t BF_IS_DEEP     = 1u << 2;
static constexpr uint8_t BF_EG_OK       = 1u << 3;
static constexpr uint8_t BF_IS_SOFTQ    = 1u << 4;
static constexpr uint8_t BF_IS_ANCHOR   = 1u << 5;

// Unified flat batch layout (host pinned or GPU device pointers).
// Sample order: [0 .. Bp-1] main .v6train, [Bp .. Bp+Bs-1] SoftQ, [Bp+Bs .. Bp+Bs+Ba-1] OpenAnchor!
// On-GPU kernel applies D4 symmetry `sym[b]` (0..7) to P, O, move, t_pol, q_soft & extracts SWAR-16/glob24/eg7/pat!
struct O29NBatchView {
    int       B_main = 0;      // Bp
    int       B_sq   = 0;      // Bs
    int       B_anc  = 0;      // Ba
    uint64_t* P      = nullptr; // [B_tot]
    uint64_t* O      = nullptr; // [B_tot]
    uint8_t*  sym    = nullptr; // [B_tot] in 0..7 (exact D4 transform: bit2=transpose, bit1=vflip, bit0=hflip!)
    uint8_t*  flags  = nullptr; // [B_tot] BF_* bitmask
    int32_t*  move   = nullptr; // [B_tot] 0..63 (raw pre-D4 move index)
    float*    y_val  = nullptr; // [B_tot] disc target in [-64, +64]
    float*    w_val  = nullptr; // [B_tot]
    float*    w_pol  = nullptr; // [B_tot]
    float*    w_eg   = nullptr; // [B_tot]
    float*    t_val  = nullptr; // [B_tot] teacher soft disc
    float*    t_val_w= nullptr; // [B_tot] teacher soft disc weight
    float*    t_win  = nullptr; // [B_tot] teacher soft win logit
    float*    t_pol  = nullptr; // [B_tot * 64] teacher policy logits (raw pre-D4)
    float*    q_soft = nullptr; // [B_tot * 64] Soft-Q disc values (raw pre-D4, <= -100.0f = invalid)

    inline int B_tot() const { return B_main + B_sq + B_anc; }
};

struct O29NLossConfig {
    float pol_v9_mult   = 1.08f;
    float kd_val_mult   = 1.00f;
    float kd_win_w      = 0.22f;
    float w_sq          = 0.25f;
    float open_anchor_w = 0.08f;
    float w_aux_qw      = 0.12f;
    float T_kl          = 1.25f;
    int   use_aux_qw    = 1;
};

struct O29NOptimConfig {
    float lr              = 9.5e-3f;
    float min_lr          = 6.0e-5f;
    float mp2s_lr_mult    = 0.40f;
    float mp2s_qat_mult   = 0.10f;
    float mp2s_momentum   = 0.92f;
    float mp2s_eps        = 1.0e-3f;
    int   mp2s_ns_iters   = 10;
    float scale_lr_mult   = 0.02f;
    float pat_lr_mult     = 1.25f;
    float f0_lr_mult      = 0.20f;
    float oth_wd          = 2.0e-4f;
    float pat_wd          = 4.0e-3f;
    float pat_delta_wd    = 4.0e-3f;
    float f0_wd           = 1.0e-3f;
    float adam_beta1      = 0.90f;
    float adam_beta2      = 0.98f;
    float adam_eps        = 1.0e-8f;
    float grad_clip_norm  = 3.0f;
    float ema_decay       = 0.9968f;
    float wsd_warmup_frac = 0.05f;
    float wsd_stable_frac = 0.38f;
    float w2_norm_floor   = 0.05f; // Prevents dead channels in MP-2S / value heads
};

// ============================================================================
// Binary Format 1: `/tmp/o29n_grad_golden.bin` (PyTorch -> HIP 1:1 Parity!)
// Exact packed layout (little-endian):
//   [O29NGoldenHeader (128 B)]
//   uint64_t P[B_tot], O[B_tot]
//   uint8_t  sym[B_tot], flags[B_tot]
//   int32_t  move[B_tot]
//   float    y_val[B_tot], w_val[B_tot], w_pol[B_tot], w_eg[B_tot]
//   float    t_val[B_tot], t_val_w[B_tot], t_win[B_tot]
//   float    t_pol[B_tot * 64], q_soft[B_tot * 64]
//   float    params_fp32[TOTAL_PARAM_FLOATS]
//   float    out_val[B_tot], out_win[B_tot], out_pol[B_tot * 64], out_aux_eg[B_tot]
//   float    out_q_sq[B_tot * 64], out_w_sq[B_tot * 64]
//   float    grads_fp32[TOTAL_PARAM_FLOATS]
// ============================================================================
static constexpr uint32_t MAGIC_O29N_GOLDEN = 0x4739324Fu; // "O29G"
static constexpr uint32_t MAGIC_O29N_CKPT   = 0x5039324Fu; // "O29P"

struct O29NGoldenHeader {
    uint32_t magic;          // MAGIC_O29N_GOLDEN
    uint32_t version;        // 1
    int32_t  B_main;         // e.g. 48
    int32_t  B_sq;           // e.g. 12
    int32_t  B_anc;          // e.g. 4
    int32_t  qat;            // 0 or 1
    int32_t  n_tensors;      // 117
    int32_t  total_floats;   // 85642
    float    loss_total;     // exact PyTorch scalar loss
    float    pol_v9_mult;
    float    kd_val_mult;
    float    kd_win_w;
    float    w_sq;
    float    open_anchor_w;
    float    w_aux_qw;
    float    T_kl;
    int32_t  use_aux_qw;
    int32_t  reserved[15];   // pad to 128 B
};
static_assert(sizeof(O29NGoldenHeader) == 128, "O29NGoldenHeader must be 128 B");

// ============================================================================
// Binary Format 2: Native FP32 Checkpoint (`.o29pt`, warm-start / resume!)
//   [O29NCkptHeader (64 B)]
//   float params_fp32[TOTAL_PARAM_FLOATS]
//   float ema_fp32[TOTAL_PARAM_FLOATS]
// ============================================================================
struct O29NCkptHeader {
    uint32_t magic;          // MAGIC_O29N_CKPT
    uint32_t version;        // 1
    int32_t  n_tensors;      // 117
    int32_t  total_floats;   // 85642
    int32_t  epoch;
    int32_t  gstep;
    int32_t  has_ema;        // 1 if ema_fp32 follows params_fp32
    int32_t  has_nf4_scales; // 1 if blocks[0..4].pw{1,2}_nf4_scale are initialized
    int32_t  reserved[8];    // pad to 64 B
};
static_assert(sizeof(O29NCkptHeader) == 64, "O29NCkptHeader must be 64 B");

} // namespace o29n_train
