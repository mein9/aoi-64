// ============================================================================
// Aoi-64 v7 Native RDNA4 (gfx1201) Equal-Clock Engine (`bin/engine_aoi64_v7`)
// - Loads <= 63.80 KB Q1.15 V7-B ("OX7B", 65,024 B) & V7-A ("OX7A", 65,280 B)
// - Ultra-Fast 16-Pattern BMI2 2-Bucket 3-Fam+st2d Endgame Orderer
//   ({C24, Edge, Row2} -> 20% fewer lookups than V6-A, 47% fewer than V5!)
//   with built-in OLS defaults + dynamic OTHELLO_TB_OLS_LO/HI (10 floats each)
// - Runs on locked S2.3 Champion MCTS + 16T Lock-Free YBWC AVX-512VL Solver
// ============================================================================

#include "../v4/bitboard_v4.hpp"
#include "../v6/bitboard_v6.hpp"
#include "../v4/endgame_v4.hpp"
#include "../v5/model_spec_v5_axial.hpp"
#include "../v5/eval_lds_v5_axial.hip"
#include "mcts_turbo_v9.hpp"
#include "../v7/model_spec_v7.hpp"
#include "eval_lds_v9.hip"
#include "eval_lds_v17.hip"
#include "eval_lds_v17_la.hip"
#include "eval_lds_v19.hip"
#include "eval_lds_v20.hip"
#include "eval_lds_v22.hip"
#include "eval_lds_v23.hip"
#include "eval_lds_v24.hip"
#include "eval_lds_v25.hip"
#include "eval_lds_v26.hip"
#include "eval_lds_v27.hip"
#include "eval_lds_v27b.hip"
#include "eval_lds_v28.hip"
#include "eval_lds_v29.hip"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace othello_v7 {

using namespace othello_v4;
using namespace othello_v5;

// Ultra-Fast 16-Pattern BMI2 2-Bucket 3-Family ({C24, Edge, Row2}) + st2d Endgame Orderer
template <int V7_ARCH>
class CpuPatternOrdererAoi64V7 final : public IPatternOrdererV5 {
public:
    struct Pair16 { int16_t lo, hi; };

    void init(const int16_t* model, const std::string& model_path) {
        using L = Aoi64V7Layout<V7_ARCH>;
        for (int b = 0; b < 512; ++b) {
            int v = 0, p3 = 1;
            for (int i = 0; i < 9; ++i) { if ((b >> i) & 1) v += p3; p3 *= 3; }
            b2t_[b] = (uint16_t)v;
        }

        // Exact 10-weight 2-Bucket OLS defaults ([C24, Edge, Row2, dd, md, st2d, frd, cor, par, bias])
        float wlo[3], whi[3];
        if constexpr (V7_ARCH == 1) {
            // V7-A (OLS=5.9267)
            wlo[0]=+5.43653f; wlo[1]=-2.77775f; wlo[2]=-2.14668f;
            whi[0]=+9.51948f; whi[1]=-7.93225f; whi[2]=-7.35254f;
            glo_[0]=+0.16411f; glo_[1]=+1.10750f; glo_[2]=+0.64163f; glo_[3]=-0.84441f; glo_[4]=+1.93526f; glo_[5]=+1.86317f; glo_[6]=-1.58480f;
            ghi_[0]=-0.01788f; ghi_[1]=+1.13961f; ghi_[2]=+1.06749f; ghi_[3]=-0.97841f; ghi_[4]=+3.78816f; ghi_[5]=+1.81522f; ghi_[6]=-3.46033f;
        } else if (model_path.find("v17_l32d") != std::string::npos) {
            // V17-L32D ("OX17") placeholder OLS until trained OLS is fitted (always overridable via OTHELLO_TB_OLS_LO/HI!)
            wlo[0]=-2.78080f; wlo[1]=-1.99107f; wlo[2]=-0.92529f;
            whi[0]=-6.41736f; whi[1]=-6.56295f; whi[2]=-3.78318f;
            glo_[0]=+0.15668f; glo_[1]=+0.94830f; glo_[2]=+0.52006f; glo_[3]=-0.83277f; glo_[4]=+1.19402f; glo_[5]=+1.77263f; glo_[6]=-1.64823f;
            ghi_[0]=-0.01666f; ghi_[1]=+0.91445f; ghi_[2]=+0.68406f; ghi_[3]=-0.98557f; ghi_[4]=+2.51061f; ghi_[5]=+1.81956f; ghi_[6]=-3.47181f;
        } else if (model_path.find("v15_v7l48_s777") != std::string::npos) {
            // V15 V7-L48P s777 (Win=86.86%, CE=1.198, T1=54.62%, OLS=6.0729)
            wlo[0]=+3.54068f; wlo[1]=+2.30272f; wlo[2]=+1.66790f;
            whi[0]=+7.25651f; whi[1]=+7.26975f; whi[2]=+1.75220f;
            glo_[0]=+0.11812f; glo_[1]=+1.07473f; glo_[2]=+0.20721f; glo_[3]=-0.45636f; glo_[4]=-0.11798f; glo_[5]=+1.76495f; glo_[6]=-1.59364f;
            ghi_[0]=-0.09704f; ghi_[1]=+1.11151f; ghi_[2]=+0.11390f; ghi_[3]=-0.53766f; ghi_[4]=-0.37523f; ghi_[5]=+1.79714f; ghi_[6]=-3.26067f;
        } else if (model_path.find("v14_v7l48_s777") != std::string::npos) {
            // V14 V7-L48P s777 (OLS=5.9665, 18..21:5.595, 22..26:5.698)
            wlo[0]=+3.30339f; wlo[1]=+2.19280f; wlo[2]=+1.75797f;
            whi[0]=+6.66825f; whi[1]=+7.12786f; whi[2]=+1.83610f;
            glo_[0]=+0.11332f; glo_[1]=+1.15833f; glo_[2]=+0.17195f; glo_[3]=-0.38881f; glo_[4]=-0.01193f; glo_[5]=+1.76106f; glo_[6]=-1.68638f;
            ghi_[0]=-0.14339f; ghi_[1]=+1.21951f; ghi_[2]=-0.00026f; ghi_[3]=-0.47004f; ghi_[4]=+0.24701f; ghi_[5]=+1.79520f; ghi_[6]=-3.31389f;
        } else if (model_path.find("v12_v7g2_la") != std::string::npos) {
            // V12 LA-focused V7-G2 s777 (OLS=5.9273, 18..21:5.549, 22..26:5.592)
            wlo[0]=-2.78080f; wlo[1]=-1.99107f; wlo[2]=-0.92529f;
            whi[0]=-6.41736f; whi[1]=-6.56295f; whi[2]=-3.78318f;
            glo_[0]=+0.15668f; glo_[1]=+0.94830f; glo_[2]=+0.52006f; glo_[3]=-0.83277f; glo_[4]=+1.19402f; glo_[5]=+1.77263f; glo_[6]=-1.64823f;
            ghi_[0]=-0.01666f; ghi_[1]=+0.91445f; ghi_[2]=+0.68406f; ghi_[3]=-0.98557f; ghi_[4]=+2.51061f; ghi_[5]=+1.81956f; ghi_[6]=-3.47181f;
        } else if (model_path.find("v9_v7g2_s777") != std::string::npos) {
            // V9 V7-G2 s777 champion (OLS=5.9643, 18..21:5.578, 22..26:5.590 — FIXES SIGN INVERSION ON Edge & Row2!)
            wlo[0]=-3.67168f; wlo[1]=+2.66217f; wlo[2]=+3.29934f;
            whi[0]=-8.24572f; whi[1]=+7.61068f; whi[2]=+1.34139f;
            glo_[0]=+0.17008f; glo_[1]=+0.85912f; glo_[2]=+0.45161f; glo_[3]=-0.84151f; glo_[4]=+0.81549f; glo_[5]=+1.77033f; glo_[6]=-1.55451f;
            ghi_[0]=-0.01859f; ghi_[1]=+0.85295f; ghi_[2]=+0.66131f; ghi_[3]=-1.01054f; ghi_[4]=+2.17025f; ghi_[5]=+1.81757f; ghi_[6]=-3.38722f;
        } else if (model_path.find("lr85") != std::string::npos) {
            // V7-B s77 lr85 (OLS=6.3327)
            wlo[0]=+5.69611f; wlo[1]=-3.11021f; wlo[2]=-2.68590f;
            whi[0]=+2.84158f; whi[1]=-8.96442f; whi[2]=-7.42521f;
            glo_[0]=+0.19020f; glo_[1]=+1.27517f; glo_[2]=+0.50474f; glo_[3]=-0.86938f; glo_[4]=+3.57477f; glo_[5]=+1.83865f; glo_[6]=-1.48558f;
            ghi_[0]=-0.02485f; ghi_[1]=+1.08213f; ghi_[2]=+1.19747f; ghi_[3]=-1.05226f; ghi_[4]=+4.72803f; ghi_[5]=+1.79405f; ghi_[6]=-3.39799f;
        } else {
            // V7-B s42 primary (OLS=6.0266)
            wlo[0]=-3.84893f; wlo[1]=-2.35922f; wlo[2]=-2.10485f;
            whi[0]=-8.38247f; whi[1]=-6.99601f; whi[2]=-2.67246f;
            glo_[0]=+0.19464f; glo_[1]=+0.87042f; glo_[2]=+0.63416f; glo_[3]=-0.83182f; glo_[4]=+1.07396f; glo_[5]=+1.86931f; glo_[6]=-1.60905f;
            ghi_[0]=-0.01015f; ghi_[1]=+0.87678f; ghi_[2]=+1.18428f; ghi_[3]=-1.02335f; ghi_[4]=+2.02623f; ghi_[5]=+1.82170f; ghi_[6]=-3.48985f;
        }

        // Dynamic runtime override via OTHELLO_TB_OLS_LO / OTHELLO_TB_OLS_HI (10 comma-separated floats!)
        auto parse10 = [](const char* env_name, float w3[3], float g7[7]) {
            const char* s = std::getenv(env_name);
            if (!s || !s[0]) return;
            float tmp[10]; int n = 0; const char* p = s;
            while (*p && n < 10) {
                char* end = nullptr;
                float v = std::strtof(p, &end);
                if (end == p) { ++p; continue; }
                tmp[n++] = v; p = end;
                while (*p == ',' || *p == ' ' || *p == ';') ++p;
            }
            if (n == 10) {
                for (int i = 0; i < 3; ++i) w3[i] = tmp[i];
                for (int i = 0; i < 7; ++i) g7[i] = tmp[3 + i];
            }
        };
        parse10("OTHELLO_TB_OLS_LO", wlo, glo_);
        parse10("OTHELLO_TB_OLS_HI", whi, ghi_);

        for (int inst = 0; inst < 16; ++inst) {
            int p4 = v7_inst_to_pat4(inst);
            uint64_t mask = 0ULL;
            int sorted_sqs[8];
            for (int i = 0; i < 8; ++i) {
                mask |= (1ULL << PAT4_SQS[p4][i]);
                sorted_sqs[i] = PAT4_SQS[p4][i];
            }
            std::sort(sorted_sqs, sorted_sqs + 8);
            inst_mask_[inst] = mask;
            int perm[8];
            for (int i = 0; i < 8; ++i) {
                int pos = 0; while (sorted_sqs[pos] != PAT4_SQS[p4][i]) ++pos; perm[i] = pos;
            }
            int off, sc_idx, fam, mode;
            if (inst < 8)       { off = L::OFF_PAT_C24;  sc_idx = L::SC_PAT_C24;  fam = 0; mode = 0; }
            else if (inst < 12) { off = L::OFF_PAT_EDGE; sc_idx = L::SC_PAT_EDGE; fam = 1; mode = 1; }
            else                { off = L::OFF_PAT_ROW2; sc_idx = L::SC_PAT_ROW2; fam = 2; mode = 1; }

            eg_lut_[inst].resize(6561, {0, 0});
            float sc_base = get_q115_scale_v7(model, sc_idx) * 256.0f;
            float sc_lo = sc_base * wlo[fam], sc_hi = sc_base * whi[fam];
            for (int s = 0; s < 6561; ++s) {
                int pext_d[8], tmp = s;
                for (int i = 0; i < 8; ++i) { pext_d[i] = tmp % 3; tmp /= 3; }
                uint32_t pk = 0u;
                for (int i = 0; i < 8; ++i) pk |= ((uint32_t)pext_d[perm[i]] << (i * 2));
                CanonPat cp = (mode == 0) ? canon_nosym_swap_8_packed(pk) : canon_pal_swap_8_packed(pk);
                if (cp.sign == 0) { eg_lut_[inst][s] = {0, 0}; continue; }
                float raw = (float)model[off + cp.idx] * (float)cp.sign;
                eg_lut_[inst][s] = {
                    (int16_t)std::max(-30000, std::min(30000, (int)std::lround(raw * sc_lo))),
                    (int16_t)std::max(-30000, std::min(30000, (int)std::lround(raw * sc_hi)))
                };
            }
        }
        ready_ = true;
    }

    int score_fast(uint64_t P, uint64_t O) const override {
        if (!ready_) return 0;
        int sum_lo = 0, sum_hi = 0;
#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
        for (int inst = 0; inst < 16; ++inst) {
            uint64_t m = inst_mask_[inst];
            const Pair16& p = eg_lut_[inst][b2t_[(uint32_t)_pext_u64(P, m)] + (b2t_[(uint32_t)_pext_u64(O, m)] << 1)];
            sum_lo += (int)p.lo; sum_hi += (int)p.hi;
        }
#else
        for (int inst = 0; inst < 16; ++inst) {
            uint64_t m = inst_mask_[inst]; int idx = 0, p3 = 1;
            while (m) { int sq = ctz64(m); m &= m - 1; idx += ((int)((P>>sq)&1ULL) + (int)(((O>>sq)&1ULL)<<1))*p3; p3 *= 3; }
            sum_lo += (int)eg_lut_[inst][idx].lo; sum_hi += (int)eg_lut_[inst][idx].hi;
        }
#endif
        return (sum_lo + sum_hi) >> 8;
    }

    bool eval_eg_full(uint64_t P, uint64_t O, uint64_t mp, uint64_t mo, int emp, float& out_disc) const override {
        if (!ready_) return false;
        int sum_lo = 0, sum_hi = 0;
#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
        for (int inst = 0; inst < 16; ++inst) {
            uint64_t m = inst_mask_[inst];
            const Pair16& p = eg_lut_[inst][b2t_[(uint32_t)_pext_u64(P, m)] + (b2t_[(uint32_t)_pext_u64(O, m)] << 1)];
            sum_lo += (int)p.lo; sum_hi += (int)p.hi;
        }
#else
        for (int inst = 0; inst < 16; ++inst) {
            uint64_t m = inst_mask_[inst]; int idx = 0, p3 = 1;
            while (m) { int sq = ctz64(m); m &= m - 1; idx += ((int)((P>>sq)&1ULL) + (int)(((O>>sq)&1ULL)<<1))*p3; p3 *= 3; }
            sum_lo += (int)eg_lut_[inst][idx].lo; sum_hi += (int)eg_lut_[inst][idx].hi;
        }
#endif
        float t = std::max(0.0f, std::min(1.0f, (float)(emp - 10) * (1.0f / 16.0f)));
        float pat_v = ((1.0f - t) * (float)sum_lo + t * (float)sum_hi) * (1.0f / 256.0f);
        uint64_t empty = ~(P | O);
        float dd   = (float)(popcnt64(P) - popcnt64(O));
        float md   = (float)(popcnt64(mp) - popcnt64(mo));
        float st2d = (float)(popcnt64(stable_discs_2d(P)) - popcnt64(stable_discs_2d(O)));
        float frd  = (float)(popcnt64(frontier_discs(P, empty)) - popcnt64(frontier_discs(O, empty)));
        float cor  = (float)(popcnt64(P & CORNERS_MASK) - popcnt64(O & CORNERS_MASK));
        float par  = (emp & 1) ? 1.0f : -1.0f;

        out_disc = pat_v
            + (glo_[0] + t * (ghi_[0] - glo_[0])) * dd
            + (glo_[1] + t * (ghi_[1] - glo_[1])) * md
            + (glo_[2] + t * (ghi_[2] - glo_[2])) * st2d
            + (glo_[3] + t * (ghi_[3] - glo_[3])) * frd
            + (glo_[4] + t * (ghi_[4] - glo_[4])) * cor
            + (glo_[5] + t * (ghi_[5] - glo_[5])) * par
            + (glo_[6] + t * (ghi_[6] - glo_[6]));
        return true;
    }

    float eg_sigma_scale() const override { return 0.90f; }

    static_assert(V7_ARCH != 0 || (
        Aoi64V7Layout<0>::OFF_PAT_C24  == othello_v9::Aoi64V17Layout::OFF_PAT_C24 &&
        Aoi64V7Layout<0>::OFF_PAT_EDGE == othello_v9::Aoi64V17Layout::OFF_PAT_EDGE &&
        Aoi64V7Layout<0>::OFF_PAT_ROW2 == othello_v9::Aoi64V17Layout::OFF_PAT_ROW2 &&
        Aoi64V7Layout<0>::SC_PAT_C24   == othello_v9::Aoi64V17Layout::SC_PAT_C24 &&
        Aoi64V7Layout<0>::SC_PAT_EDGE  == othello_v9::Aoi64V17Layout::SC_PAT_EDGE &&
        Aoi64V7Layout<0>::SC_PAT_ROW2  == othello_v9::Aoi64V17Layout::SC_PAT_ROW2 &&
        Aoi64V7Layout<0>::OFF_PAT_C24  == othello_v9::Aoi64V17LALayout::OFF_PAT_C24 &&
        Aoi64V7Layout<0>::OFF_PAT_EDGE == othello_v9::Aoi64V17LALayout::OFF_PAT_EDGE &&
        Aoi64V7Layout<0>::OFF_PAT_ROW2 == othello_v9::Aoi64V17LALayout::OFF_PAT_ROW2 &&
        Aoi64V7Layout<0>::SC_PAT_C24   == othello_v9::Aoi64V17LALayout::SC_PAT_C24 &&
        Aoi64V7Layout<0>::SC_PAT_EDGE  == othello_v9::Aoi64V17LALayout::SC_PAT_EDGE &&
        Aoi64V7Layout<0>::SC_PAT_ROW2  == othello_v9::Aoi64V17LALayout::SC_PAT_ROW2),
        "V17-L32D / V17-L32D-LA 3-Core Pattern layout must match Aoi64V7Layout<0> 1:1!");

private:
    bool ready_ = false;
    float glo_[7] = {0}, ghi_[7] = {0};
    uint16_t b2t_[512] = {0};
    uint64_t inst_mask_[16] = {0};
    std::vector<Pair16> eg_lut_[16];
};

// V16 Ultra-Fast 30-Instance BMI2 2-Bucket 7-Family ({C24,Edge,Row2,Row3,Row4,Diag8,Diag7}) + st2d Endgame Orderer!
// -1.0 d RMSE sharper than 3-Fam -> 3-5x faster emp=24..28 solve_mpc!
class CpuPatternOrdererAoi64P7 final : public IPatternOrdererV5 {
public:
    struct Pair16 { int16_t lo, hi; };

    void init(const int16_t* model, const std::string& /*model_path*/) {
        using L = othello_v9::Aoi64P7L32Layout;
        for (int b = 0; b < 512; ++b) {
            int v = 0, p3 = 1;
            for (int i = 0; i < 9; ++i) { if ((b >> i) & 1) v += p3; p3 *= 3; }
            b2t_[b] = (uint16_t)v;
        }

        // Default 14-weight 2-bucket OLS ([7 pat_fams, dd, md, st2d, frd, cor, par, bias]); exact v16_p7l32_s777 raw fit!
        float wlo[7] = {3.01173f,2.07946f,0.90515f,1.89203f,1.71881f,2.75537f,2.11697f};
        float whi[7] = {5.70418f,6.52894f,3.05663f,2.09249f,1.64145f,1.12754f,1.67845f};
        glo_[0]=+0.07983f; glo_[1]=+0.95785f; glo_[2]=+0.17966f; glo_[3]=-0.12036f; glo_[4]=-0.39780f; glo_[5]=+1.74608f; glo_[6]=-1.55705f;
        ghi_[0]=-0.12103f; ghi_[1]=+0.73114f; ghi_[2]=-0.11074f; ghi_[3]=-0.14878f; ghi_[4]=+0.53076f; ghi_[5]=+1.84436f; ghi_[6]=-3.67456f;

        auto parse14 = [](const char* env_name, float w7[7], float g7[7]) {
            const char* s = std::getenv(env_name);
            if (!s || !s[0]) return;
            float tmp[14]; int n = 0; const char* p = s;
            while (*p && n < 14) {
                char* end = nullptr;
                float v = std::strtof(p, &end);
                if (end == p) { ++p; continue; }
                tmp[n++] = v; p = end;
                while (*p == ',' || *p == ' ' || *p == ';') ++p;
            }
            if (n == 14) {
                for (int i = 0; i < 7; ++i) w7[i] = tmp[i];
                for (int i = 0; i < 7; ++i) g7[i] = tmp[7 + i];
            }
        };
        parse14("OTHELLO_TB_OLS7_LO", wlo, glo_);
        parse14("OTHELLO_TB_OLS7_HI", whi, ghi_);

        for (int inst = 0; inst < 30; ++inst) {
            int len = (inst >= 26) ? 7 : 8;
            int n_states = (len == 7) ? 2187 : 6561;
            uint64_t mask = 0ULL;
            int sorted_sqs[8];
            for (int i = 0; i < len; ++i) {
                int sq = (int)othello_v9::P7_SQS[inst][i];
                mask |= (1ULL << sq);
                sorted_sqs[i] = sq;
            }
            std::sort(sorted_sqs, sorted_sqs + len);
            inst_mask_[inst] = mask;
            int perm[8];
            for (int i = 0; i < len; ++i) {
                int sq = (int)othello_v9::P7_SQS[inst][i];
                int pos = 0; while (sorted_sqs[pos] != sq) ++pos; perm[i] = pos;
            }
            int off, sc_idx, fam, mode;
            if (inst < 8)       { off = L::OFF_PAT_C24;  sc_idx = L::SC_PAT_C24;  fam = 0; mode = 0; }
            else if (inst < 12) { off = L::OFF_PAT_EDGE; sc_idx = L::SC_PAT_EDGE; fam = 1; mode = 1; }
            else if (inst < 16) { off = L::OFF_PAT_ROW2; sc_idx = L::SC_PAT_ROW2; fam = 2; mode = 1; }
            else if (inst < 20) { off = L::OFF_PAT_ROW3; sc_idx = L::SC_PAT_ROW3; fam = 3; mode = 1; }
            else if (inst < 24) { off = L::OFF_PAT_ROW4; sc_idx = L::SC_PAT_ROW4; fam = 4; mode = 1; }
            else if (inst < 26) { off = L::OFF_PAT_D8;   sc_idx = L::SC_PAT_D8;   fam = 5; mode = 1; }
            else                { off = L::OFF_PAT_D7;   sc_idx = L::SC_PAT_D7;   fam = 6; mode = 2; }

            eg_lut_[inst].resize(n_states, {0, 0});
            float sc_base = get_q115_scale_v7(model, sc_idx) * 256.0f;
            float sc_lo = sc_base * wlo[fam], sc_hi = sc_base * whi[fam];
            for (int s = 0; s < n_states; ++s) {
                int pext_d[8], tmp = s;
                for (int i = 0; i < len; ++i) { pext_d[i] = tmp % 3; tmp /= 3; }
                uint32_t pk = 0u;
                for (int i = 0; i < len; ++i) pk |= ((uint32_t)pext_d[perm[i]] << (i * 2));
                CanonPat cp = (mode == 0) ? canon_nosym_swap_8_packed(pk)
                            : ((mode == 1) ? canon_pal_swap_8_packed(pk) : canon_pal_swap_7_packed(pk));
                if (cp.sign == 0) { eg_lut_[inst][s] = {0, 0}; continue; }
                float raw = (float)model[off + cp.idx] * (float)cp.sign;
                eg_lut_[inst][s] = {
                    (int16_t)std::max(-30000, std::min(30000, (int)std::lround(raw * sc_lo))),
                    (int16_t)std::max(-30000, std::min(30000, (int)std::lround(raw * sc_hi)))
                };
            }
        }
        ready_ = true;
    }

    int score_fast(uint64_t P, uint64_t O) const override {
        if (!ready_) return 0;
        int sum_lo = 0, sum_hi = 0;
#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
        for (int inst = 0; inst < 30; ++inst) {
            uint64_t m = inst_mask_[inst];
            const Pair16& p = eg_lut_[inst][b2t_[(uint32_t)_pext_u64(P, m)] + (b2t_[(uint32_t)_pext_u64(O, m)] << 1)];
            sum_lo += (int)p.lo; sum_hi += (int)p.hi;
        }
#else
        for (int inst = 0; inst < 30; ++inst) {
            uint64_t m = inst_mask_[inst]; int idx = 0, p3 = 1;
            while (m) { int sq = ctz64(m); m &= m - 1; idx += ((int)((P>>sq)&1ULL) + (int)(((O>>sq)&1ULL)<<1))*p3; p3 *= 3; }
            sum_lo += (int)eg_lut_[inst][idx].lo; sum_hi += (int)eg_lut_[inst][idx].hi;
        }
#endif
        return (sum_lo + sum_hi) >> 8;
    }

    bool eval_eg_full(uint64_t P, uint64_t O, uint64_t mp, uint64_t mo, int emp, float& out_disc) const override {
        if (!ready_) return false;
        int sum_lo = 0, sum_hi = 0;
#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
        for (int inst = 0; inst < 30; ++inst) {
            uint64_t m = inst_mask_[inst];
            const Pair16& p = eg_lut_[inst][b2t_[(uint32_t)_pext_u64(P, m)] + (b2t_[(uint32_t)_pext_u64(O, m)] << 1)];
            sum_lo += (int)p.lo; sum_hi += (int)p.hi;
        }
#else
        for (int inst = 0; inst < 30; ++inst) {
            uint64_t m = inst_mask_[inst]; int idx = 0, p3 = 1;
            while (m) { int sq = ctz64(m); m &= m - 1; idx += ((int)((P>>sq)&1ULL) + (int)(((O>>sq)&1ULL)<<1))*p3; p3 *= 3; }
            sum_lo += (int)eg_lut_[inst][idx].lo; sum_hi += (int)eg_lut_[inst][idx].hi;
        }
#endif
        float t = std::max(0.0f, std::min(1.0f, (float)(emp - 10) * (1.0f / 18.0f)));
        float pat_v = ((1.0f - t) * (float)sum_lo + t * (float)sum_hi) * (1.0f / 256.0f);
        uint64_t empty = ~(P | O);
        float dd   = (float)(popcnt64(P) - popcnt64(O));
        float md   = (float)(popcnt64(mp) - popcnt64(mo));
        float st2d = (float)(popcnt64(stable_discs_2d(P)) - popcnt64(stable_discs_2d(O)));
        float frd  = (float)(popcnt64(frontier_discs(P, empty)) - popcnt64(frontier_discs(O, empty)));
        float cor  = (float)(popcnt64(P & CORNERS_MASK) - popcnt64(O & CORNERS_MASK));
        float par  = (emp & 1) ? 1.0f : -1.0f;

        out_disc = pat_v
            + (glo_[0] + t * (ghi_[0] - glo_[0])) * dd
            + (glo_[1] + t * (ghi_[1] - glo_[1])) * md
            + (glo_[2] + t * (ghi_[2] - glo_[2])) * st2d
            + (glo_[3] + t * (ghi_[3] - glo_[3])) * frd
            + (glo_[4] + t * (ghi_[4] - glo_[4])) * cor
            + (glo_[5] + t * (ghi_[5] - glo_[5])) * par
            + (glo_[6] + t * (ghi_[6] - glo_[6]));
        return true;
    }

    float eg_sigma_scale() const override { return 0.92f; } // Calibrated to exact 5.88d raw RMSE (zero false MPC cuts!)

private:
    bool ready_ = false;
    float glo_[7] = {0}, ghi_[7] = {0};
    uint16_t b2t_[512] = {0};
    uint64_t inst_mask_[30] = {0};
    std::vector<Pair16> eg_lut_[30];
};

// V19/V42 Ultra-Fast 22-Instance BMI2 2-Bucket 5-Family ({C24,Edge,Row2,Diag8,Diag7}) + st2d Endgame & GPU-PVS Orderer!
// V42 L2-Fit Upgrade: 5 canonical family LUTs (113.7 KB vs 507.4 KB = 4.46x smaller!) + 8x256 L1 b2t_perm_ (8 KB)
// -> per-core stt_(384KB) + ltt_(336KB) + eg_lut(122KB) = 842 KB <= 1,024 KB Zen4 L2, 100.000% bit-exact!
// Parses dynamic OTHELLO_TB_OLS5_LO / OTHELLO_TB_OLS5_HI (12 floats: [5 pat_fams, dd, md, st2d, frd, cor, par, bias]).
class CpuPatternOrdererAoi64P5 final : public IPatternOrdererV5 {
public:
    struct Pair16 { int16_t lo, hi; };

    void init(const int16_t* model, const std::string& /*model_path*/) {
        using L = othello_v9::Aoi64V19Layout;

        // Clean 12-weight 2-bucket placeholder OLS until V19-5Fam-VOnly trained OLS5 is baked in (always overridable!)
        float wlo[5] = {3.0f, 2.1f, 1.0f, 2.5f, 2.0f};
        float whi[5] = {6.0f, 6.5f, 3.0f, 1.5f, 1.8f};
        glo_[0]=+0.10f; glo_[1]=+0.95f; glo_[2]=+0.25f; glo_[3]=-0.30f; glo_[4]=+0.50f; glo_[5]=+1.75f; glo_[6]=-1.60f;
        ghi_[0]=-0.08f; ghi_[1]=+0.80f; ghi_[2]=+0.15f; ghi_[3]=-0.40f; ghi_[4]=+1.00f; ghi_[5]=+1.82f; ghi_[6]=-3.45f;

        auto parse12 = [](const char* env_name, float w5[5], float g7[7]) {
            const char* s = std::getenv(env_name);
            if (!s || !s[0]) return;
            float tmp[12]; int n = 0; const char* p = s;
            while (*p && n < 12) {
                char* end = nullptr;
                float v = std::strtof(p, &end);
                if (end == p) { ++p; continue; }
                tmp[n++] = v; p = end;
                while (*p == ',' || *p == ' ' || *p == ';') ++p;
            }
            if (n == 12) {
                for (int i = 0; i < 5; ++i) w5[i] = tmp[i];
                for (int i = 0; i < 7; ++i) g7[i] = tmp[5 + i];
            }
        };
        parse12("OTHELLO_TB_OLS5_LO", wlo, glo_);
        parse12("OTHELLO_TB_OLS5_HI", whi, ghi_);

        // 1. Build 8x256 L1-resident bit-permutation -> ternary tables (8 KB total!)
        //    inst 0..7 (C24) use perm_id 0..7; inst 8..21 (Edge/Row2/Diag8/Diag7) are strictly ascending -> perm_id 0!
        for (int p = 0; p < 8; ++p) {
            int sorted_sqs[8];
            for (int i = 0; i < 8; ++i) sorted_sqs[i] = (int)othello_v9::P5_SQS[p][i];
            std::sort(sorted_sqs, sorted_sqs + 8);
            int perm[8];
            for (int i = 0; i < 8; ++i) {
                int sq = (int)othello_v9::P5_SQS[p][i];
                int pos = 0; while (sorted_sqs[pos] != sq) ++pos;
                perm[i] = pos;
            }
            for (int b = 0; b < 256; ++b) {
                int v = 0, p3 = 1;
                for (int i = 0; i < 8; ++i) {
                    if ((b >> perm[i]) & 1) v += p3;
                    p3 *= 3;
                }
                b2t_perm_[p][b]  = (uint16_t)v;
                b2t2_perm_[p][b] = (uint16_t)(v << 1);
            }
        }

        // 2. Build 5 canonical family LUTs (4 * 6561 + 2187 = 28,431 Pair16 = 113.7 KB!)
        static constexpr int FAM_LEN[5]    = {8, 8, 8, 8, 7};
        static constexpr int FAM_STATES[5] = {6561, 6561, 6561, 6561, 2187};
        static constexpr int FAM_OFF[5]    = {L::OFF_PAT_C24, L::OFF_PAT_EDGE, L::OFF_PAT_ROW2, L::OFF_PAT_D8, L::OFF_PAT_D7};
        static constexpr int FAM_SC[5]     = {L::SC_PAT_C24,  L::SC_PAT_EDGE,  L::SC_PAT_ROW2,  L::SC_PAT_D8,  L::SC_PAT_D7};
        static constexpr int FAM_MODE[5]   = {0, 1, 1, 1, 2};

        eg_lut_flat_.assign(4 * 6561 + 2187, {0, 0});
        int fam_base[5];
        int flat_cur = 0;
        for (int fam = 0; fam < 5; ++fam) {
            fam_base[fam] = flat_cur;
            Pair16* dst = eg_lut_flat_.data() + flat_cur;
            int len = FAM_LEN[fam], n_states = FAM_STATES[fam], mode = FAM_MODE[fam];
            flat_cur += n_states;
            float sc_base = get_q115_scale_v7(model, FAM_SC[fam]) * 256.0f;
            float sc_lo = sc_base * wlo[fam], sc_hi = sc_base * whi[fam];
            for (int s = 0; s < n_states; ++s) {
                uint32_t pk = 0u;
                int tmp = s;
                for (int i = 0; i < len; ++i) { pk |= ((uint32_t)(tmp % 3) << (i * 2)); tmp /= 3; }
                CanonPat cp = (mode == 0) ? canon_nosym_swap_8_packed(pk)
                            : ((mode == 1) ? canon_pal_swap_8_packed(pk) : canon_pal_swap_7_packed(pk));
                if (cp.sign == 0) { dst[s] = {0, 0}; continue; }
                float raw = (float)model[FAM_OFF[fam] + cp.idx] * (float)cp.sign;
                dst[s] = {
                    (int16_t)std::max(-30000, std::min(30000, (int)std::lround(raw * sc_lo))),
                    (int16_t)std::max(-30000, std::min(30000, (int)std::lround(raw * sc_hi)))
                };
            }
        }

        // 3. Map all 22 instances to (mask, canonical family offset, perm_id)
        for (int inst = 0; inst < 22; ++inst) {
            int len = (inst >= 18) ? 7 : 8;
            uint64_t mask = 0ULL;
            for (int i = 0; i < len; ++i) mask |= (1ULL << (int)othello_v9::P5_SQS[inst][i]);
            inst_mask_[inst] = mask;
            int fam = (inst < 8) ? 0 : ((inst < 12) ? 1 : ((inst < 16) ? 2 : ((inst < 18) ? 3 : 4)));
            inst_off_[inst] = fam_base[fam];
            inst_pid_[inst] = (inst < 8) ? inst : 0;
        }
        ready_ = true;
    }

    inline void sum_22_p5(uint64_t P, uint64_t O, int& sum_lo, int& sum_hi) const {
        int slo = 0, shi = 0;
        const Pair16* __restrict lut = eg_lut_flat_.data();
#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
        #pragma unroll
        for (int inst = 0; inst < 22; ++inst) {
            uint64_t m = inst_mask_[inst];
            int pid = (inst < 8) ? inst : 0;
            const Pair16& p = lut[inst_off_[inst]
                                + b2t_perm_[pid][(uint32_t)_pext_u64(P, m)]
                                + b2t2_perm_[pid][(uint32_t)_pext_u64(O, m)]];
            slo += (int)p.lo; shi += (int)p.hi;
        }
#else
        for (int inst = 0; inst < 22; ++inst) {
            uint64_t m = inst_mask_[inst];
            uint32_t bp = 0u, bo = 0u; int bit = 0;
            while (m) {
                int sq = ctz64(m); m &= m - 1;
                bp |= ((uint32_t)((P >> sq) & 1ULL) << bit);
                bo |= ((uint32_t)((O >> sq) & 1ULL) << bit);
                ++bit;
            }
            int pid = inst_pid_[inst];
            const Pair16& p = lut[inst_off_[inst] + b2t_perm_[pid][bp] + b2t2_perm_[pid][bo]];
            slo += (int)p.lo; shi += (int)p.hi;
        }
#endif
        sum_lo = slo; sum_hi = shi;
    }

    int score_fast(uint64_t P, uint64_t O) const override {
        if (!ready_) return 0;
        int sum_lo = 0, sum_hi = 0;
        sum_22_p5(P, O, sum_lo, sum_hi);
        return (sum_lo + sum_hi) >> 8;
    }

    bool eval_eg_full(uint64_t P, uint64_t O, uint64_t mp, uint64_t mo, int emp, float& out_disc) const override {
        if (!ready_) return false;
        int sum_lo = 0, sum_hi = 0;
        sum_22_p5(P, O, sum_lo, sum_hi);
        float t = std::max(0.0f, std::min(1.0f, (float)(emp - 10) * (1.0f / 16.0f)));
        float pat_v = ((1.0f - t) * (float)sum_lo + t * (float)sum_hi) * (1.0f / 256.0f);
        uint64_t empty = ~(P | O);
        float dd   = (float)(popcnt64(P) - popcnt64(O));
        float md   = (float)(popcnt64(mp) - popcnt64(mo));
        float st2d = (float)(popcnt64(stable_discs_2d(P)) - popcnt64(stable_discs_2d(O)));
        float frd  = (float)(popcnt64(frontier_discs(P, empty)) - popcnt64(frontier_discs(O, empty)));
        float cor  = (float)(popcnt64(P & CORNERS_MASK) - popcnt64(O & CORNERS_MASK));
        float par  = (emp & 1) ? 1.0f : -1.0f;

        out_disc = pat_v
            + (glo_[0] + t * (ghi_[0] - glo_[0])) * dd
            + (glo_[1] + t * (ghi_[1] - glo_[1])) * md
            + (glo_[2] + t * (ghi_[2] - glo_[2])) * st2d
            + (glo_[3] + t * (ghi_[3] - glo_[3])) * frd
            + (glo_[4] + t * (ghi_[4] - glo_[4])) * cor
            + (glo_[5] + t * (ghi_[5] - glo_[5])) * par
            + (glo_[6] + t * (ghi_[6] - glo_[6]));
        return true;
    }

    float eg_sigma_scale() const override { return 0.90f; }

private:
    bool ready_ = false;
    float glo_[7] = {0}, ghi_[7] = {0};
    alignas(64) uint16_t b2t_perm_[8][256] = {{0}};
    alignas(64) uint16_t b2t2_perm_[8][256] = {{0}};
    alignas(64) uint64_t inst_mask_[22] = {0};
    int inst_off_[22] = {0};
    int inst_pid_[22] = {0};
    std::vector<Pair16> eg_lut_flat_;
};

// Lightweight SWAR mobility+stability+corner orderer for pure-neural OX27 (arch=14, 13.45 KiB INT8)
class CpuPatternOrdererOx27 final : public IPatternOrdererV5 {
public:
    int score_fast(uint64_t P, uint64_t O) const override {
        uint64_t empty = ~(P | O);
        uint64_t mp = legal_moves(P, O), mo = legal_moves(O, P);
        int dd  = popcnt64(P) - popcnt64(O);
        int md  = popcnt64(mp) - popcnt64(mo);
        int st  = popcnt64(stable_discs_2d(P)) - popcnt64(stable_discs_2d(O));
        int frd = popcnt64(frontier_discs(P, empty)) - popcnt64(frontier_discs(O, empty));
        int cor = popcnt64(P & CORNERS_MASK) - popcnt64(O & CORNERS_MASK);
        return cor * 48 + st * 24 + md * 18 - frd * 8 + dd * 2;
    }
    bool eval_eg_full(uint64_t P, uint64_t O, uint64_t mp, uint64_t mo, int emp, float& out_disc) const override {
        uint64_t empty = ~(P | O);
        float dd   = (float)(popcnt64(P) - popcnt64(O));
        float md   = (float)(popcnt64(mp) - popcnt64(mo));
        float st2d = (float)(popcnt64(stable_discs_2d(P)) - popcnt64(stable_discs_2d(O)));
        float frd  = (float)(popcnt64(frontier_discs(P, empty)) - popcnt64(frontier_discs(O, empty)));
        float cor  = (float)(popcnt64(P & CORNERS_MASK) - popcnt64(O & CORNERS_MASK));
        float par  = (emp & 1) ? 1.0f : -1.0f;
        out_disc = 0.25f * dd + 1.35f * md + 1.10f * st2d - 0.55f * frd + 3.20f * cor + 1.40f * par;
        return true;
    }
    float eg_sigma_scale() const override { return 1.15f; }
};

// Exact BMI2 2-Phase 5-Family Pattern LUT + F0 Carrier Orderer for O27B (arch=15, 30.84 KiB INT8)!
class CpuPatternOrdererO27b final : public IPatternOrdererV5 {
public:
    void init(const othello_v9::Aoi64V27bModel& m) {
        using L = othello_v9::Aoi64V27bLayout;
        const float* W = m.w.data();
        pat_lo_.assign(W + L::OFF_PAT_LO, W + L::OFF_PAT_LO + L::PAT_ONE_SZ);
        pat_hi_.assign(W + L::OFF_PAT_HI, W + L::OFF_PAT_HI + L::PAT_ONE_SZ);
        for (int k = 0; k < 12; ++k) {
            f0_lo_[k] = W[L::OFF_F0_LO + k];
            f0_hi_[k] = W[L::OFF_F0_HI + k];
        }
        ready_ = true;
    }

    int score_fast(uint64_t P, uint64_t O) const override {
        if (!ready_) return 0;
        float s = 0.0f;
        for (int inst = 0; inst < 22; ++inst) {
            int idx_f = 0, sgn = 0;
            othello_v9::eval_p5_canon_v27b(P, O, inst, idx_f, sgn);
            if (sgn) {
                int fam = othello_v9::Aoi64V27bLayout::pat_fam_id(inst);
                s += (float)sgn * (pat_lo_[idx_f] * f0_lo_[fam] + pat_hi_[idx_f] * f0_hi_[fam]);
            }
        }
        return (int)(s * 16.0f);
    }

    bool eval_eg_full(uint64_t P, uint64_t O, uint64_t mp, uint64_t mo, int emp, float& out_disc) const override {
        if (!ready_) return false;
        float t = std::max(0.0f, std::min(1.0f, ((float)emp - 14.0f) * (1.0f / 28.0f)));
        float p_lo[5]{}, p_hi[5]{};
        for (int inst = 0; inst < 22; ++inst) {
            int idx_f = 0, sgn = 0;
            othello_v9::eval_p5_canon_v27b(P, O, inst, idx_f, sgn);
            if (sgn) {
                int fam = othello_v9::Aoi64V27bLayout::pat_fam_id(inst);
                p_lo[fam] += (float)sgn * pat_lo_[idx_f];
                p_hi[fam] += (float)sgn * pat_hi_[idx_f];
            }
        }
        float v = 0.0f;
        for (int f = 0; f < 5; ++f) v += (1.0f - t) * p_lo[f] * f0_lo_[f] + t * p_hi[f] * f0_hi_[f];
        uint64_t empty = ~(P | O);
        auto fw = [&](int k) { return (1.0f - t) * f0_lo_[k] + t * f0_hi_[k]; };
        v += (float)(popcnt64(P) - popcnt64(O)) * fw(5);
        v += (float)(popcnt64(mp) - popcnt64(mo)) * fw(6);
        v += (float)(popcnt64(stable_discs_2d(P)) - popcnt64(stable_discs_2d(O))) * fw(7);
        v += (float)(popcnt64(frontier_discs(P, empty)) - popcnt64(frontier_discs(O, empty))) * fw(8);
        v += (float)(popcnt64(P & CORNERS_MASK) - popcnt64(O & CORNERS_MASK)) * fw(9);
        v += ((emp & 1) ? 1.0f : -1.0f) * fw(10) + fw(11);
        out_disc = v;
        return true;
    }

    float eg_sigma_scale() const override { return 0.90f; }

private:
    bool ready_ = false;
    std::vector<float> pat_lo_, pat_hi_;
    float f0_lo_[12]{}, f0_hi_[12]{};
};

// Exact BMI2 1-Phase / 2-Phase 5-Family Pattern LUT Orderer for O28C (arch=16), O28A (arch=17) & O29B (arch=18)!
// Supports OTHELLO_TB_OLS5_LO / OTHELLO_TB_OLS5_HI (12 floats each) matching fit_ols_v28/v29 1:1:
//   - N_PAT_PH==1 (O28C, O29B): compact 4B Pair16 LUT (113.7 KB, fits cleanly in L2 cache!)
//   - N_PAT_PH==2 (O28A):       8B Quad16 LUT (227.4 KB) with true 2-phase (emp=16..44) interpolation!
template <typename L>
class CpuPatternOrdererO28 final : public IPatternOrdererV5 {
public:
    static constexpr int N_PAT_PH = L::N_PAT_PH;
    struct Pair16 { int16_t p0_lo, p0_hi; };
    struct Quad16 { int16_t p0_lo, p0_hi, p1_lo, p1_hi; };
    using LutEntry = std::conditional_t<N_PAT_PH == 1, Pair16, Quad16>;

    void init(const uint8_t* blob) {
        const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(blob + L::OFF_SCALES);
        const int8_t*   wb     = reinterpret_cast<const int8_t*>(blob);
        auto sc = [&](int idx) -> float { return othello_v9::v28_fp16_to_f32_host(sc_u16[idx]); };

        // Default weights from model's f0_lo/f0_hi carrier (always overridable by OTHELLO_TB_OLS5_LO/HI!)
        float wlo[5], whi[5];
        float sc_f0_lo = sc(L::SC_F0_LO), sc_f0_hi = sc(L::SC_F0_HI);
        for (int i = 0; i < 5; ++i) {
            wlo[i] = (float)wb[L::OFF_F0_LO + i] * sc_f0_lo;
            whi[i] = (float)wb[L::OFF_F0_HI + i] * sc_f0_hi;
        }
        for (int i = 0; i < 7; ++i) {
            glo_[i] = (float)wb[L::OFF_F0_LO + 5 + i] * sc_f0_lo;
            ghi_[i] = (float)wb[L::OFF_F0_HI + 5 + i] * sc_f0_hi;
        }

        auto parse12 = [](const char* env_name, float w5[5], float g7[7]) {
            const char* s = std::getenv(env_name);
            if (!s || !s[0]) return;
            float tmp[12]; int n = 0; const char* p = s;
            while (*p && n < 12) {
                char* end = nullptr;
                float v = std::strtof(p, &end);
                if (end == p) { ++p; continue; }
                tmp[n++] = v; p = end;
                while (*p == ',' || *p == ' ' || *p == ';') ++p;
            }
            if (n == 12) {
                for (int i = 0; i < 5; ++i) w5[i] = tmp[i];
                for (int i = 0; i < 7; ++i) g7[i] = tmp[5 + i];
            }
        };
        parse12("OTHELLO_TB_OLS5_LO", wlo, glo_);
        parse12("OTHELLO_TB_OLS5_HI", whi, ghi_);

        for (int p = 0; p < 8; ++p) {
            int sorted_sqs[8];
            for (int i = 0; i < 8; ++i) sorted_sqs[i] = (int)othello_v9::P5_SQS[p][i];
            std::sort(sorted_sqs, sorted_sqs + 8);
            int perm[8];
            for (int i = 0; i < 8; ++i) {
                int sq = (int)othello_v9::P5_SQS[p][i];
                int pos = 0; while (sorted_sqs[pos] != sq) ++pos;
                perm[i] = pos;
            }
            for (int b = 0; b < 256; ++b) {
                int v = 0, p3 = 1;
                for (int i = 0; i < 8; ++i) {
                    if ((b >> perm[i]) & 1) v += p3;
                    p3 *= 3;
                }
                b2t_perm_[p][b]  = (uint16_t)v;
                b2t2_perm_[p][b] = (uint16_t)(v << 1);
            }
        }

        static constexpr int FAM_LEN[5]    = {8, 8, 8, 8, 7};
        static constexpr int FAM_STATES[5] = {6561, 6561, 6561, 6561, 2187};
        static constexpr int FAM_STRIDE[5] = {3280, 1640, 1640, 1640, 560};
        static constexpr int FAM_OFF[5]    = {L::OFF_PAT_C24, L::OFF_PAT_EDGE, L::OFF_PAT_ROW2, L::OFF_PAT_D8, L::OFF_PAT_D7};
        static constexpr int FAM_SC[5]     = {L::SC_PAT_C24,  L::SC_PAT_EDGE,  L::SC_PAT_ROW2,  L::SC_PAT_D8,  L::SC_PAT_D7};
        static constexpr int FAM_MODE[5]   = {0, 1, 1, 1, 2};

        eg_lut_flat_.assign(4 * 6561 + 2187, LutEntry{});
        int fam_base[5];
        int flat_cur = 0;
        auto cl16 = [](float x) -> int16_t {
            return (int16_t)std::max(-30000, std::min(30000, (int)std::lround(x)));
        };
        for (int fam = 0; fam < 5; ++fam) {
            fam_base[fam] = flat_cur;
            LutEntry* dst = eg_lut_flat_.data() + flat_cur;
            int len = FAM_LEN[fam], n_states = FAM_STATES[fam], mode = FAM_MODE[fam];
            flat_cur += n_states;
            float sc0 = sc(FAM_SC[fam] + 0) * 256.0f;
            float sc1 = (N_PAT_PH >= 2) ? (sc(FAM_SC[fam] + 1) * 256.0f) : sc0;
            for (int s = 0; s < n_states; ++s) {
                uint32_t pk = 0u;
                int tmp = s;
                for (int i = 0; i < len; ++i) { pk |= ((uint32_t)(tmp % 3) << (i * 2)); tmp /= 3; }
                CanonPat cp = (mode == 0) ? canon_nosym_swap_8_packed(pk)
                            : ((mode == 1) ? canon_pal_swap_8_packed(pk) : canon_pal_swap_7_packed(pk));
                if (cp.sign == 0) { dst[s] = LutEntry{}; continue; }
                float r0 = (float)wb[FAM_OFF[fam] + cp.idx] * (float)cp.sign * sc0;
                if constexpr (N_PAT_PH == 1) {
                    dst[s] = Pair16{cl16(r0 * wlo[fam]), cl16(r0 * whi[fam])};
                } else {
                    float r1 = (float)wb[FAM_OFF[fam] + FAM_STRIDE[fam] + cp.idx] * (float)cp.sign * sc1;
                    dst[s] = Quad16{cl16(r0 * wlo[fam]), cl16(r0 * whi[fam]), cl16(r1 * wlo[fam]), cl16(r1 * whi[fam])};
                }
            }
        }
        for (int inst = 0; inst < 22; ++inst) {
            int len = (inst >= 18) ? 7 : 8;
            uint64_t mask = 0ULL;
            for (int i = 0; i < len; ++i) mask |= (1ULL << (int)othello_v9::P5_SQS[inst][i]);
            inst_mask_[inst] = mask;
            int fam = (inst < 8) ? 0 : ((inst < 12) ? 1 : ((inst < 16) ? 2 : ((inst < 18) ? 3 : 4)));
            inst_off_[inst] = fam_base[fam];
            inst_pid_[inst] = (inst < 8) ? inst : 0;
        }
        ready_ = true;
    }

    inline void sum_22_p5(uint64_t P, uint64_t O, int& s0_lo, int& s0_hi, int& s1_lo, int& s1_hi) const {
        int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        const LutEntry* __restrict lut = eg_lut_flat_.data();
#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
        #pragma unroll
        for (int inst = 0; inst < 22; ++inst) {
            uint64_t m = inst_mask_[inst];
            int pid = (inst < 8) ? inst : 0;
            const LutEntry& q = lut[inst_off_[inst]
                                  + b2t_perm_[pid][(uint32_t)_pext_u64(P, m)]
                                  + b2t2_perm_[pid][(uint32_t)_pext_u64(O, m)]];
            a0 += (int)q.p0_lo; a1 += (int)q.p0_hi;
            if constexpr (N_PAT_PH >= 2) { b0 += (int)q.p1_lo; b1 += (int)q.p1_hi; }
        }
#else
        for (int inst = 0; inst < 22; ++inst) {
            uint64_t m = inst_mask_[inst];
            uint32_t bp = 0u, bo = 0u; int bit = 0;
            while (m) {
                int sq = ctz64(m); m &= m - 1;
                bp |= ((uint32_t)((P >> sq) & 1ULL) << bit);
                bo |= ((uint32_t)((O >> sq) & 1ULL) << bit);
                ++bit;
            }
            int pid = inst_pid_[inst];
            const LutEntry& q = lut[inst_off_[inst] + b2t_perm_[pid][bp] + b2t2_perm_[pid][bo]];
            a0 += (int)q.p0_lo; a1 += (int)q.p0_hi;
            if constexpr (N_PAT_PH >= 2) { b0 += (int)q.p1_lo; b1 += (int)q.p1_hi; }
        }
#endif
        s0_lo = a0; s0_hi = a1; s1_lo = b0; s1_hi = b1;
    }

    int score_fast(uint64_t P, uint64_t O) const override {
        if (!ready_) return 0;
        int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        sum_22_p5(P, O, a0, a1, b0, b1);
        return (a0 + a1) >> 8;
    }

    bool eval_eg_full(uint64_t P, uint64_t O, uint64_t mp, uint64_t mo, int emp, float& out_disc) const override {
        if (!ready_) return false;
        int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        sum_22_p5(P, O, a0, a1, b0, b1);
        // Exact 2-bucket OLS knot (emp=10..26, matching fit_ols_v28) + smooth 2-phase pattern knot (emp=16..44)!
        float t_ols = std::max(0.0f, std::min(1.0f, (float)(emp - 10) * (1.0f / 16.0f)));
        float pat_v;
        if constexpr (N_PAT_PH >= 2) {
            float t_pat = std::max(0.0f, std::min(1.0f, (float)(emp - 16) * (1.0f / 28.0f)));
            float v_lo = ((1.0f - t_pat) * (float)a0 + t_pat * (float)b0) * (1.0f / 256.0f);
            float v_hi = ((1.0f - t_pat) * (float)a1 + t_pat * (float)b1) * (1.0f / 256.0f);
            pat_v = (1.0f - t_ols) * v_lo + t_ols * v_hi;
        } else {
            pat_v = ((1.0f - t_ols) * (float)a0 + t_ols * (float)a1) * (1.0f / 256.0f);
        }
        uint64_t empty = ~(P | O);
        float dd   = (float)(popcnt64(P) - popcnt64(O));
        float md   = (float)(popcnt64(mp) - popcnt64(mo));
        float st2d = (float)(popcnt64(stable_discs_2d(P)) - popcnt64(stable_discs_2d(O)));
        float frd  = (float)(popcnt64(frontier_discs(P, empty)) - popcnt64(frontier_discs(O, empty)));
        float cor  = (float)(popcnt64(P & CORNERS_MASK) - popcnt64(O & CORNERS_MASK));
        float par  = (emp & 1) ? 1.0f : -1.0f;

        out_disc = pat_v
            + (glo_[0] + t_ols * (ghi_[0] - glo_[0])) * dd
            + (glo_[1] + t_ols * (ghi_[1] - glo_[1])) * md
            + (glo_[2] + t_ols * (ghi_[2] - glo_[2])) * st2d
            + (glo_[3] + t_ols * (ghi_[3] - glo_[3])) * frd
            + (glo_[4] + t_ols * (ghi_[4] - glo_[4])) * cor
            + (glo_[5] + t_ols * (ghi_[5] - glo_[5])) * par
            + (glo_[6] + t_ols * (ghi_[6] - glo_[6]));
        return true;
    }

    float eg_sigma_scale() const override { return (N_PAT_PH >= 2) ? 0.88f : 0.90f; }

private:
    bool ready_ = false;
    uint16_t b2t_perm_[8][256]{};
    uint16_t b2t2_perm_[8][256]{};
    uint64_t inst_mask_[22]{};
    int inst_off_[22]{};
    int inst_pid_[22]{};
    std::vector<LutEntry> eg_lut_flat_;
    float glo_[7]{}, ghi_[7]{};
};

} // namespace othello_v7

// V17 Unified GPU Evaluator: wraps HipLdsEvaluatorV9 (arch 0..4) + V17..V28 (arch 5..17)!
class HipLdsEvaluatorEngineV17 {
public:
    HipLdsEvaluatorEngineV17() = default;
    ~HipLdsEvaluatorEngineV17() { destroy(); }

    static inline bool is_v17_arch(int a) { return a >= 5 && a <= 21; }

    static constexpr int MAX_PIPE_SLOTS = 4;

    void init(const std::vector<int16_t>& model, int arch, int max_batch = 2048) {
        destroy();
        arch_ = arch;
        max_batch_ = max_batch;
        if (!is_v17_arch(arch_)) {
            base_.init(model, arch_, max_batch_);
            inited_ = true;
            return;
        }
        const char* zc = std::getenv("OTHELLO_TB_ZEROCOPY");
        zero_copy_ = (zc && std::atoi(zc) != 0);
        const char* zci = std::getenv("OTHELLO_TB_ZC_IN");
        zc_in_ = zci ? (std::atoi(zci) != 0) : false;
        const char* spw = std::getenv("OTHELLO_TB_SPIN_WAIT");
        spin_wait_ = spw ? (std::atoi(spw) != 0) : true;
        const char* psl = std::getenv("OTHELLO_TB_PIPE_SLOTS");
        num_pipe_slots_ = psl ? std::max(2, std::min(MAX_PIPE_SLOTS, std::atoi(psl))) : 2;
        const char* wg128 = std::getenv("OTHELLO_V29_WG128_MAXB");
        v29_wg128_maxb_ = wg128 ? std::atoi(wg128) : 0;
        out_stride_ = max_batch_;
        HIP_CHECK_V7(hipMalloc(&d_model_, model.size() * sizeof(int16_t)));
        if (arch_ == 12) {
            auto baked = othello_v9::prebake_v25_model_for_gpu(model);
            HIP_CHECK_V7(hipMemcpy(d_model_, baked.data(), baked.size() * sizeof(int16_t), hipMemcpyHostToDevice));
        } else {
            HIP_CHECK_V7(hipMemcpy(d_model_, model.data(), model.size() * sizeof(int16_t), hipMemcpyHostToDevice));
        }
        unsigned int in_hflags = (zero_copy_ || zc_in_) ? (hipHostMallocMapped | hipHostMallocWriteCombined) : hipHostMallocDefault;
        unsigned int out_hflags = zero_copy_ ? hipHostMallocMapped : hipHostMallocDefault;
        size_t out_floats = (size_t)out_stride_ * 2 + (size_t)max_batch_ * 64;
        for (int s = 0; s < num_pipe_slots_; ++s) {
            HIP_CHECK_V7(hipStreamCreateWithFlags(&streams_[s], hipStreamNonBlocking));
            HIP_CHECK_V7(hipEventCreateWithFlags(&events_[s], hipEventDisableTiming));
            HIP_CHECK_V7(hipHostMalloc(&h_boards_[s], (size_t)max_batch_ * sizeof(othello_v5::BoardInputV5), in_hflags));
            if (zero_copy_ || zc_in_) {
                HIP_CHECK_V7(hipHostGetDevicePointer((void**)&d_boards_[s], h_boards_[s], 0));
            } else {
                HIP_CHECK_V7(hipMalloc(&d_boards_[s], (size_t)max_batch_ * sizeof(othello_v5::BoardInputV5)));
            }
            HIP_CHECK_V7(hipHostMalloc(&h_out_[s], out_floats * sizeof(float), out_hflags));
            if (zero_copy_) {
                HIP_CHECK_V7(hipHostGetDevicePointer((void**)&d_out_[s], h_out_[s], 0));
            } else {
                HIP_CHECK_V7(hipMalloc(&d_out_[s], out_floats * sizeof(float)));
            }
            h_values_[s]   = h_out_[s];
            h_wins_[s]     = h_out_[s] + out_stride_;
            h_policies_[s] = h_out_[s] + (size_t)out_stride_ * 2;
            d_values_[s]   = d_out_[s];
            d_wins_[s]     = d_out_[s] + out_stride_;
            d_policies_[s] = d_out_[s] + (size_t)out_stride_ * 2;
        }
        // Dedicated 8-board device-only wakeup buffer (192 B VRAM, zero race with h_boards_/d_boards_[0..1]!)
        HIP_CHECK_V7(hipMalloc(&d_wake_boards_, 8 * sizeof(othello_v5::BoardInputV5)));
        HIP_CHECK_V7(hipMalloc(&d_wake_values_, 8 * sizeof(float)));
        HIP_CHECK_V7(hipMalloc(&d_wake_wins_,   8 * sizeof(float)));
        othello_v5::BoardInputV5 wb[8];
        for (int i = 0; i < 8; ++i) wb[i] = {othello_v4::INIT_BLACK, othello_v4::INIT_WHITE};
        HIP_CHECK_V7(hipMemcpy(d_wake_boards_, wb, sizeof(wb), hipMemcpyHostToDevice));
        inited_ = true;
    }

    void destroy() {
        if (!inited_) return;
        if (!is_v17_arch(arch_)) {
            base_.destroy();
            inited_ = false;
            return;
        }
        for (int s = 0; s < MAX_PIPE_SLOTS; ++s) {
            if (streams_[s]) { (void)hipStreamSynchronize(streams_[s]); (void)hipStreamDestroy(streams_[s]); streams_[s] = nullptr; }
            if (events_[s])  { (void)hipEventDestroy(events_[s]); events_[s] = nullptr; }
            if (!zero_copy_ && !zc_in_ && d_boards_[s]) (void)hipFree(d_boards_[s]);
            if (!zero_copy_ && d_out_[s])               (void)hipFree(d_out_[s]);
            d_boards_[s] = nullptr; d_out_[s] = nullptr;
            d_values_[s] = nullptr; d_wins_[s] = nullptr; d_policies_[s] = nullptr;
            if (h_boards_[s]) { (void)hipHostFree(h_boards_[s]); h_boards_[s] = nullptr; }
            if (h_out_[s])    { (void)hipHostFree(h_out_[s]);    h_out_[s] = nullptr; }
            h_values_[s] = nullptr; h_wins_[s] = nullptr; h_policies_[s] = nullptr;
        }
        if (d_wake_boards_) { (void)hipFree(d_wake_boards_); d_wake_boards_ = nullptr; }
        if (d_wake_values_) { (void)hipFree(d_wake_values_); d_wake_values_ = nullptr; }
        if (d_wake_wins_)   { (void)hipFree(d_wake_wins_);   d_wake_wins_ = nullptr; }
        if (d_model_) { (void)hipFree(d_model_); d_model_ = nullptr; }
        inited_ = false;
    }

    int max_batch() const { return !is_v17_arch(arch_) ? base_.max_batch() : max_batch_; }
    int max_pipe_slots() const { return !is_v17_arch(arch_) ? 2 : num_pipe_slots_; }
    othello_v5::BoardInputV5* host_boards_ptr(int slot) { return !is_v17_arch(arch_) ? base_.host_boards_ptr(slot) : h_boards_[slot]; }
    const float* host_values_ptr(int slot)   const { return !is_v17_arch(arch_) ? base_.host_values_ptr(slot)   : h_values_[slot]; }
    const float* host_wins_ptr(int slot)     const { return !is_v17_arch(arch_) ? base_.host_wins_ptr(slot)     : h_wins_[slot]; }
    const float* host_policies_ptr(int slot) const { return !is_v17_arch(arch_) ? base_.host_policies_ptr(slot) : h_policies_[slot]; }

    void submit_batch(int slot, int B, bool need_policy = true) {
        if (!is_v17_arch(arch_)) { base_.submit_batch(slot, B, need_policy); return; }
        if (B <= 0) return;
        hipStream_t st = streams_[slot];
        if (!zero_copy_ && !zc_in_) {
            HIP_CHECK_V7(hipMemcpyAsync(d_boards_[slot], h_boards_[slot], (size_t)B * sizeof(othello_v5::BoardInputV5), hipMemcpyHostToDevice, st));
        }
        constexpr int WG = 256;
        int blocks = (B + 7) / 8;
        if (arch_ == 5) {
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v17_kernel<WG, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v17_kernel<WG, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 6) {
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v17_la_kernel<WG, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v17_la_kernel<WG, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 8) {
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v20_kernel<WG, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v20_kernel<WG, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 9) {
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v22_kernel<WG, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v22_kernel<WG, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 10) {
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v23_kernel<WG, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v23_kernel<WG, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 11) {
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v24_kernel<WG, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v24_kernel<WG, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 12) {
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v25_kernel<WG, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v25_kernel<WG, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 13) {
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v26_kernel<WG, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v26_kernel<WG, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 14) {
            // arch == 14: V27 ("OX27", 13.45 KiB Group-32 INT8, WG=128 = 4 waves/WG, LDS=29,440 B -> 2 WGs/CU!)
            constexpr int WG27 = 128;
            int blocks27 = (B + 3) / 4;
            const uint8_t* d_blob27 = reinterpret_cast<const uint8_t*>(d_model_);
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v27_kernel<WG27, true, othello_v5::BoardInputV5>),  dim3(blocks27), dim3(WG27), 0, st, d_blob27, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v27_kernel<WG27, false, othello_v5::BoardInputV5>), dim3(blocks27), dim3(WG27), 0, st, d_blob27, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 15) {
            // arch == 15: V27b ("O27B", 30.84 KiB INT8, WG=128 = 4 waves/WG = 64 WGs @ B=256 -> 104us val / 115us pol, LDS=46,544 B <= 64 KiB!)
            constexpr int WG27B = 128;
            int blocks27b = (B + 3) / 4;
            const uint8_t* d_blob27b = reinterpret_cast<const uint8_t*>(d_model_);
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v27b_kernel<WG27B, true, othello_v5::BoardInputV5>),  dim3(blocks27b), dim3(WG27B), 0, st, d_blob27b, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v27b_kernel<WG27B, false, othello_v5::BoardInputV5>), dim3(blocks27b), dim3(WG27B), 0, st, d_blob27b, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 16) {
            // arch == 16: V28c ("O28C", C=48 PW=96 1-ph VAL_H=32, 63,760 B Per-Row INT8 CU-LDS, WG=128 -> 64 WGs @ B=256 = 155us val / 168us pol!)
            constexpr int WG28 = 128;
            int blocks28 = (B + 3) / 4;
            const uint8_t* d_blob28 = reinterpret_cast<const uint8_t*>(d_model_);
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v28_kernel<WG28, 96, 1, 32, true>),  dim3(blocks28), dim3(WG28), 0, st, d_blob28, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v28_kernel<WG28, 96, 1, 32, false>), dim3(blocks28), dim3(WG28), 0, st, d_blob28, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 17) {
            // arch == 17: V28a ("O28A", C=48 PW=64 2-ph VAL_H=48, 62,928 B Per-Row INT8 CU-LDS, WG=128 -> 64 WGs @ B=256!)
            constexpr int WG28 = 128;
            int blocks28 = (B + 3) / 4;
            const uint8_t* d_blob28 = reinterpret_cast<const uint8_t*>(d_model_);
            if (need_policy) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v28_kernel<WG28, 64, 2, 48, true>),  dim3(blocks28), dim3(WG28), 0, st, d_blob28, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v28_kernel<WG28, 64, 2, 48, false>), dim3(blocks28), dim3(WG28), 0, st, d_blob28, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 18) {
            // arch == 18: V29b ("O29B", C=48 PW=96 6B SE6 LSQ-INT4 PW, 59,280 B CU-LDS) — adaptive WG=128 (B<=256) / WG=256 (B>256)!
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            if (B <= v29_wg128_maxb_) {
                constexpr int WG29 = 128;
                int blocks29 = (B + 3) / 4;
                if (need_policy) hipLaunchKernelGGL((othello_v9::eval_lds_v29b_kernel<WG29, true>),  dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
                else             hipLaunchKernelGGL((othello_v9::eval_lds_v29b_kernel<WG29, false>), dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            } else {
                constexpr int WG29 = 256;
                int blocks29 = (B + 7) / 8;
                if (need_policy) hipLaunchKernelGGL((othello_v9::eval_lds_v29b_kernel<WG29, true>),  dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
                else             hipLaunchKernelGGL((othello_v9::eval_lds_v29b_kernel<WG29, false>), dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 19) {
            // arch == 19: V29c ("O29C", C=48 PW=96 6B SE6 B0..4 INT4 + B5 INT8, 63,888 B CU-LDS) — adaptive WG=128 / WG=256!
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            if (B <= v29_wg128_maxb_) {
                constexpr int WG29 = 128;
                int blocks29 = (B + 3) / 4;
                if (need_policy) hipLaunchKernelGGL((othello_v9::eval_lds_v29c_kernel<WG29, true>),  dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
                else             hipLaunchKernelGGL((othello_v9::eval_lds_v29c_kernel<WG29, false>), dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            } else {
                constexpr int WG29 = 256;
                int blocks29 = (B + 7) / 8;
                if (need_policy) hipLaunchKernelGGL((othello_v9::eval_lds_v29c_kernel<WG29, true>),  dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
                else             hipLaunchKernelGGL((othello_v9::eval_lds_v29c_kernel<WG29, false>), dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 20) {
            // arch == 20: V29n ("O29N", C=48 PW=96 6B SE6 B0..4 QLoRA NF4 + B5 INT8, 64,912 B CU-LDS) — adaptive WG=128 / WG=256!
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            if (B <= v29_wg128_maxb_) {
                constexpr int WG29 = 128;
                int blocks29 = (B + 3) / 4;
                if (need_policy) hipLaunchKernelGGL((othello_v9::eval_lds_v29n_kernel<WG29, true>),  dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
                else             hipLaunchKernelGGL((othello_v9::eval_lds_v29n_kernel<WG29, false>), dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            } else {
                constexpr int WG29 = 256;
                int blocks29 = (B + 7) / 8;
                if (need_policy) hipLaunchKernelGGL((othello_v9::eval_lds_v29n_kernel<WG29, true>),  dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
                else             hipLaunchKernelGGL((othello_v9::eval_lds_v29n_kernel<WG29, false>), dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else if (arch_ == 21) {
            // arch == 21: V29p ("O29P", O29N_P2: Base-INT8 + C24/D7 NF4-Delta + PAT-FiLM + LeanSc++, 65,328 B <= 65,331 B CU-LDS!)
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            if (B <= v29_wg128_maxb_) {
                constexpr int WG29 = 128;
                int blocks29 = (B + 3) / 4;
                if (need_policy) hipLaunchKernelGGL((othello_v9::eval_lds_v29p_kernel<WG29, true>),  dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
                else             hipLaunchKernelGGL((othello_v9::eval_lds_v29p_kernel<WG29, false>), dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            } else {
                constexpr int WG29 = 256;
                int blocks29 = (B + 7) / 8;
                if (need_policy) hipLaunchKernelGGL((othello_v9::eval_lds_v29p_kernel<WG29, true>),  dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], d_policies_[slot]);
                else             hipLaunchKernelGGL((othello_v9::eval_lds_v29p_kernel<WG29, false>), dim3(blocks29), dim3(WG29), 0, st, d_blob29, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
            }
        } else {
            // arch == 7: V19-5Fam-VOnly ("OX19", 0B runtime policy -> Value+Win ONLY!)
            hipLaunchKernelGGL((othello_v9::eval_lds_v19_kernel<WG>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot]);
            if (need_policy) std::memset(h_policies_[slot], 0, (size_t)B * 64 * sizeof(float));
        }
        if (!zero_copy_) {
            size_t copy_floats = (need_policy && arch_ != 7)
                                 ? ((size_t)out_stride_ * 2 + (size_t)B * 64)
                                 : ((size_t)out_stride_ * 2);
            HIP_CHECK_V7(hipMemcpyAsync(h_out_[slot], d_out_[slot], copy_floats * sizeof(float), hipMemcpyDeviceToHost, st));
        }
        if (spin_wait_) {
            HIP_CHECK_V7(hipEventRecord(events_[slot], st));
        }
    }

    void submit_batch_mixed(int slot, int B_pol, int B_tot) {
        if (!is_v17_arch(arch_)) { base_.submit_batch_mixed(slot, B_pol, B_tot); return; }
        if (B_tot <= 0) return;
        if (arch_ == 7) {
            submit_batch(slot, B_tot, false);
            if (B_pol > 0) std::memset(h_policies_[slot], 0, (size_t)B_pol * 64 * sizeof(float));
            return;
        }
        hipStream_t st = streams_[slot];
        if (!zero_copy_ && !zc_in_) {
            HIP_CHECK_V7(hipMemcpyAsync(d_boards_[slot], h_boards_[slot], (size_t)B_tot * sizeof(othello_v5::BoardInputV5), hipMemcpyHostToDevice, st));
        }
        constexpr int WG = 256;
        int blocks = (B_tot + 7) / 8;
        if (arch_ == 5) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v17_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 8) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v20_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 9) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v22_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 10) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v23_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 11) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v24_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 12) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v25_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 13) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v26_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 14) {
            constexpr int WG27 = 128;
            int blocks27 = (B_tot + 3) / 4;
            const uint8_t* d_blob27 = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v27_mixed_kernel<WG27, othello_v5::BoardInputV5>), dim3(blocks27), dim3(WG27), 0, st,
                               d_blob27, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 15) {
            constexpr int WG27B = 128;
            int blocks27b = (B_tot + 3) / 4;
            const uint8_t* d_blob27b = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v27b_mixed_kernel<WG27B, othello_v5::BoardInputV5>), dim3(blocks27b), dim3(WG27B), 0, st,
                               d_blob27b, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 16) {
            constexpr int WG28 = 128;
            int blocks28 = (B_tot + 3) / 4;
            const uint8_t* d_blob28 = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v28_mixed_kernel<WG28, 96, 1, 32>), dim3(blocks28), dim3(WG28), 0, st,
                               d_blob28, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 17) {
            constexpr int WG28 = 128;
            int blocks28 = (B_tot + 3) / 4;
            const uint8_t* d_blob28 = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v28_mixed_kernel<WG28, 64, 2, 48>), dim3(blocks28), dim3(WG28), 0, st,
                               d_blob28, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (arch_ == 18) {
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            if (B_tot <= v29_wg128_maxb_) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v29b_mixed_kernel<128>), dim3((B_tot + 3) / 4), dim3(128), 0, st,
                                   d_blob29, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v29b_mixed_kernel<256>), dim3((B_tot + 7) / 8), dim3(256), 0, st,
                                   d_blob29, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            }
        } else if (arch_ == 19) {
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            if (B_tot <= v29_wg128_maxb_) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v29c_mixed_kernel<128>), dim3((B_tot + 3) / 4), dim3(128), 0, st,
                                   d_blob29, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v29c_mixed_kernel<256>), dim3((B_tot + 7) / 8), dim3(256), 0, st,
                                   d_blob29, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            }
        } else if (arch_ == 20) {
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            if (B_tot <= v29_wg128_maxb_) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v29n_mixed_kernel<128>), dim3((B_tot + 3) / 4), dim3(128), 0, st,
                                   d_blob29, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v29n_mixed_kernel<256>), dim3((B_tot + 7) / 8), dim3(256), 0, st,
                                   d_blob29, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            }
        } else if (arch_ == 21) {
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            if (B_tot <= v29_wg128_maxb_) {
                hipLaunchKernelGGL((othello_v9::eval_lds_v29p_mixed_kernel<128>), dim3((B_tot + 3) / 4), dim3(128), 0, st,
                                   d_blob29, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            } else {
                hipLaunchKernelGGL((othello_v9::eval_lds_v29p_mixed_kernel<256>), dim3((B_tot + 7) / 8), dim3(256), 0, st,
                                   d_blob29, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            }
        } else {
            hipLaunchKernelGGL((othello_v9::eval_lds_v17_la_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        }
        if (!zero_copy_) {
            size_t copy_floats = (B_pol > 0)
                                 ? ((size_t)out_stride_ * 2 + (size_t)B_pol * 64)
                                 : ((size_t)out_stride_ * 2);
            HIP_CHECK_V7(hipMemcpyAsync(h_out_[slot], d_out_[slot], copy_floats * sizeof(float), hipMemcpyDeviceToHost, st));
        }
        if (spin_wait_) {
            HIP_CHECK_V7(hipEventRecord(events_[slot], st));
        }
    }

    void wait_batch(int slot) {
        if (!is_v17_arch(arch_)) { base_.wait_batch(slot); return; }
        if (spin_wait_) {
            hipError_t st_q = hipEventQuery(events_[slot]);
            if (st_q == hipErrorNotReady) {
                for (int sp = 0; sp < 400000; ++sp) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                    st_q = hipEventQuery(events_[slot]);
                    if (st_q != hipErrorNotReady) break;
                }
                if (st_q == hipErrorNotReady) {
                    HIP_CHECK_V7(hipStreamSynchronize(streams_[slot]));
                    return;
                }
            }
            if (st_q != hipSuccess) HIP_CHECK_V7(st_q);
            return;
        }
        HIP_CHECK_V7(hipStreamSynchronize(streams_[slot]));
    }

    // Async 1-WG B=8 SCLK wakeup ping on streams_[1] (0 H2D/D2H, 0 sync, 0 race with slot 0/1 buffers!)
    void submit_wakeup_ping() {
        if (!inited_ || !is_v17_arch(arch_) || !d_wake_boards_) return;
        constexpr int WG = 256;
        hipStream_t st = streams_[1];
        if (arch_ == 5) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v17_kernel<WG, false>), dim3(1), dim3(WG), 0, st, d_model_, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 6) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v17_la_kernel<WG, false>), dim3(1), dim3(WG), 0, st, d_model_, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 7) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v19_kernel<WG>), dim3(1), dim3(WG), 0, st, d_model_, d_wake_boards_, 8, d_wake_values_, d_wake_wins_);
        } else if (arch_ == 8) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v20_kernel<WG, false>), dim3(1), dim3(WG), 0, st, d_model_, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 9) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v22_kernel<WG, false>), dim3(1), dim3(WG), 0, st, d_model_, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 10) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v23_kernel<WG, false>), dim3(1), dim3(WG), 0, st, d_model_, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 11) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v24_kernel<WG, false>), dim3(1), dim3(WG), 0, st, d_model_, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 12) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v25_kernel<WG, false>), dim3(1), dim3(WG), 0, st, d_model_, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 13) {
            hipLaunchKernelGGL((othello_v9::eval_lds_v26_kernel<WG, false>), dim3(1), dim3(WG), 0, st, d_model_, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 14) {
            const uint8_t* d_blob27 = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v27_kernel<128, false, othello_v5::BoardInputV5>), dim3(2), dim3(128), 0, st, d_blob27, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 15) {
            const uint8_t* d_blob27b = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v27b_kernel<128, false, othello_v5::BoardInputV5>), dim3(2), dim3(128), 0, st, d_blob27b, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 16) {
            const uint8_t* d_blob28 = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v28_kernel<128, 96, 1, 32, false>), dim3(2), dim3(128), 0, st, d_blob28, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 17) {
            const uint8_t* d_blob28 = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v28_kernel<128, 64, 2, 48, false>), dim3(2), dim3(128), 0, st, d_blob28, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 18) {
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v29b_kernel<256, false>), dim3(1), dim3(256), 0, st, d_blob29, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 19) {
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v29c_kernel<256, false>), dim3(1), dim3(256), 0, st, d_blob29, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 20) {
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v29n_kernel<256, false>), dim3(1), dim3(256), 0, st, d_blob29, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        } else if (arch_ == 21) {
            const uint8_t* d_blob29 = reinterpret_cast<const uint8_t*>(d_model_);
            hipLaunchKernelGGL((othello_v9::eval_lds_v29p_kernel<256, false>), dim3(1), dim3(256), 0, st, d_blob29, d_wake_boards_, 8, d_wake_values_, d_wake_wins_, nullptr);
        }
    }

private:
    othello_v9::HipLdsEvaluatorV9 base_;
    bool inited_ = false;
    bool zero_copy_ = false;
    bool zc_in_ = true;
    bool spin_wait_ = true;
    int arch_ = 0;
    int num_pipe_slots_ = 2;
    int v29_wg128_maxb_ = 0;
    int max_batch_ = 2048;
    int out_stride_ = 512;
    int16_t* d_model_ = nullptr;
    hipStream_t streams_[MAX_PIPE_SLOTS] = {};
    hipEvent_t events_[MAX_PIPE_SLOTS] = {};
    othello_v5::BoardInputV5* h_boards_[MAX_PIPE_SLOTS] = {};
    float* h_out_[MAX_PIPE_SLOTS] = {};
    float* d_out_[MAX_PIPE_SLOTS] = {};
    float* h_values_[MAX_PIPE_SLOTS] = {};
    float* h_wins_[MAX_PIPE_SLOTS]   = {};
    float* h_policies_[MAX_PIPE_SLOTS] = {};
    othello_v5::BoardInputV5* d_boards_[MAX_PIPE_SLOTS] = {};
    float* d_values_[MAX_PIPE_SLOTS] = {};
    float* d_wins_[MAX_PIPE_SLOTS]   = {};
    float* d_policies_[MAX_PIPE_SLOTS] = {};
    othello_v5::BoardInputV5* d_wake_boards_ = nullptr;
    float* d_wake_values_ = nullptr;
    float* d_wake_wins_   = nullptr;
};

using namespace othello_v4;
using namespace othello_v5;
using namespace othello_v7;

int main(int argc, char** argv) {
    std::string model_path;
    double default_time_ms = 20.0;
    bool cpu_check = false;
    bool gpvs_cpu_test = false;
    TurboMctsConfigV5 cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--time-ms" && i + 1 < argc) default_time_ms = std::atof(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) cfg.batch_size = std::atoi(argv[++i]);
        else if (a == "--no-solver") cfg.use_solver = false;
        else if (a == "--cpu-check") cpu_check = true;
        else if (a == "--gpvs-cpu-test") gpvs_cpu_test = true;
        else if (a == "--solver-depth" && i + 1 < argc) cfg.solver_depth = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) cfg.solver_threads = std::atoi(argv[++i]);
        else if (a == "--mcts-threads" && i + 1 < argc) cfg.mcts_threads = std::atoi(argv[++i]);
        else if (a == "--scheme" && i + 1 < argc) cfg.scheme = argv[++i][0];
        else if (a == "--split-trees" && i + 1 < argc) { ++i; }
    }

    if (const char* e = std::getenv("OTHELLO_TB_THREADS"))     cfg.mcts_threads = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_WORKERS"))     cfg.mcts_threads = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_BATCH"))       cfg.batch_size = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_VL"))          cfg.virtual_loss = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_KSIB"))        cfg.k_sib = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_PMIN"))        cfg.sib_pmin = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_SIB_MAXV"))    cfg.sib_max_v = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_DAGTT"))       cfg.use_dag_tt = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_ADAPT_MM"))    cfg.adaptive_mm = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_LEAF_SOLVE"))  cfg.leaf_solve_depth = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_MPC_DEPTH"))   cfg.mpc_max_depth = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_MPC_LVL"))     cfg.mpc_min_lvl = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_MPC_LVL2_MIN_EMP")) cfg.mpc_lvl2_min_emp = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_MPC_ANYTIME24")) cfg.mpc_anytime_24 = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_MPC_ANYTIME23")) cfg.mpc_anytime_23 = (std::atoi(e) != 0);
    else if (const char* e = std::getenv("OTHELLO_TB_MPC_ANYTIME23")) cfg.mpc_anytime_23 = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_MPC_CAP_FRAC")) cfg.mpc_cap_frac = std::max(0.0f, std::min(0.95f, (float)std::atof(e)));
    if (const char* e = std::getenv("OTHELLO_TB_MPC_CAP24_FRAC")) cfg.mpc_cap24_frac = std::max(0.0f, std::min(0.95f, (float)std::atof(e)));
    if (const char* e = std::getenv("OTHELLO_TB_TT_SOFT_SEED")) cfg.tt_soft_seed = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_EXACT_BOOST")) cfg.exact_boost = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_H71_CLOCK"))   cfg.h71_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_H82_CLOCK"))   cfg.h82_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_H91_CLOCK"))   cfg.h91_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_H11_CLOCK"))   cfg.h11_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_H19_CLOCK"))   cfg.h19_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_H25_CLOCK"))   cfg.h25_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_S3_CLOCK"))    cfg.s3_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_HETERO23_24")) cfg.hetero_23_24 = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_MPC3_CAP"))    cfg.mpc3_cap = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_PREF_DEEP"))   cfg.pref_deep = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_GPU_ROOT_END")) cfg.gpu_root_end = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_FIX_ARENA"))   cfg.fix_arena = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_DIRECT_EXACT20")) cfg.direct_exact_20 = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_PREFETCH_B"))  cfg.prefetch_b = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_PREFETCH_PMIN")) cfg.prefetch_pmin = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_PREF_CHAIN"))  cfg.pref_chain = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_SEL_THREADS")) cfg.sel_threads = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_PIN_CCD0"))    cfg.pin_ccd0 = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_MIN_MM_V"))    cfg.min_mm_v = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_MM_RAMP"))     cfg.mm_ramp = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_ALPHA_MM"))    cfg.alpha_mm = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_ALPHA_MM_END")) cfg.alpha_mm_end = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_ROOT_MM"))     cfg.root_mm = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_LCB_ROOT"))    cfg.lcb_root = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_LCB_C"))       cfg.lcb_c = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_WIN_W"))       cfg.win_weight = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_CPUCT"))       cfg.c_puct = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_FPU"))         cfg.fpu_reduction = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_DYN_FPU"))     cfg.dyn_fpu = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_CACHE_BITS"))  cfg.cache_bits = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_DAG_BITS"))    cfg.dag_tt_bits = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_VTEMP"))       cfg.value_temp = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_VAL_TEMP"))    cfg.value_temp = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_POLTEMP"))     cfg.pol_temp = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_TTA_ROOT"))    cfg.use_d4_tta_root = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_D4_LEAF"))     cfg.use_d4_leaf_rand = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_FIX_END"))     cfg.fix_end_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_HETERO"))      cfg.hetero_overlap = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_PURE_MAXV"))   cfg.pure_maxv = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_MM_MODE"))     cfg.mm_mode = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_MM_MINV"))     cfg.mm_min_v = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_V9_CLOCK"))    cfg.v9_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_DYN_CLOCK"))   cfg.dyn_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_TWO_PASS"))    cfg.two_pass_collect = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_GPU_ROOT_TTA")) cfg.gpu_root_tta = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_SOLVER_PIN"))  cfg.solver_pin_mode = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_V9_TERM"))     cfg.v9_term_scale = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_ROOT_MINV"))   cfg.root_min_v_frac = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_MM_DAMP"))     cfg.mm_damp = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_SMAB_D"))      cfg.smab_depth = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_SMAB_VMIN"))   cfg.smab_vmin = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_SMAB_W"))      cfg.smab_w = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_SMAB_FEED"))   cfg.smab_feed = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_RSH_K"))       cfg.rsh_k = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_ONEPLY"))      cfg.oneply = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_ONEPLY_LAM"))  cfg.oneply_lam = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_ONEPLY_BETA")) cfg.oneply_beta = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_ONEPLY_SEED")) cfg.oneply_seed = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_ONEPLY_MM"))   cfg.oneply_mm = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_ONEPLY_TAU"))  cfg.oneply_tau = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_ONEPLY_BPOL")) cfg.oneply_bpol = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_CCD1_LEAF"))   cfg.ccd1_leaf_depth = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_V11_CLOCK"))   cfg.v11_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_NH_SEED"))     cfg.nh_seed_plies = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_EXACT_LEAF6")) cfg.exact_leaf_6 = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_SMAB_PRIOR"))  cfg.smab_prior = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_AB_MCTS"))     cfg.ab_mcts = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_AB_BATCH"))    cfg.ab_batch = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_V15_CLOCK"))   cfg.v15_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_V15_ENDMCTS")) cfg.v15_endmcts = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_HETERO_LO"))   cfg.hetero_lo = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_HETERO_HI"))   cfg.hetero_hi = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_HETERO_TTA"))  cfg.hetero_tta = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_HETERO_NH"))   cfg.hetero_nh = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_SOLVER_NH"))   cfg.solver_nh = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_NH_SEED_GPU")) {
        if (std::atoi(e) != 0) {
            cfg.solver_nh = std::max(cfg.solver_nh, 1);
            cfg.gpu_root_end = true;
            cfg.gpu_root_tta = true;
        }
    }
    if (const char* e = std::getenv("OTHELLO_TB_SOLVER_FRAC")) cfg.solver_frac = std::max(0.0f, std::min(0.95f, (float)std::atof(e)));
    if (const char* e = std::getenv("OTHELLO_TB_HETERO_TT_FB")) cfg.hetero_tt_fb = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_V17_CLOCK"))   cfg.v17_clock = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_FAST_LEAF6"))  cfg.fast_leaf_exact = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_SMAB_MINV_FRAC")) cfg.smab_minv_frac = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_FAST_MCTS"))   cfg.fast_mcts = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_PIPE_SLOTS"))  cfg.pipe_slots = std::max(2, std::min(4, std::atoi(e)));
    if (const char* e = std::getenv("OTHELLO_TB_PIPE_MIN_V"))  cfg.pipe_min_v = std::max(0, std::atoi(e));
    if (const char* e = std::getenv("OTHELLO_TB_TT_SEED_MCTS")) cfg.tt_seed_mcts = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_TOPK_VERIFY")) cfg.topk_verify = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_TOPK_LO"))     cfg.topk_lo = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_TOPK_HI"))     cfg.topk_hi = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_TOPK_FRAC"))   cfg.topk_mcts_frac = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_TOPK_LVL"))    cfg.topk_lvl = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_DUAL_TREE"))   cfg.dual_tree = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_DUAL_PUCT"))   cfg.dual_puct_delta = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_DUAL_XCACHE")) cfg.dual_xcache = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_DUAL_PREF"))   cfg.dual_pref_b = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_DRAW_CONTEMPT")) cfg.draw_contempt = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_V24_CLOCK"))   cfg.v24_clock = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_V24_CLOCK_MIN_EMP")) cfg.v24_clock_min_emp = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_FORK_SOLVE_EMP")) cfg.fork_solve_emp = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_FORK_K"))      cfg.fork_k = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_FORK_Z"))      cfg.fork_z = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_LEAF_QUIESCE")) cfg.leaf_quiesce = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_LQ_THRESH"))   cfg.lq_thresh = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_LQ_W"))        cfg.lq_w = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_WDL_BACKUP"))  cfg.wdl_backup = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_WDL_W"))       cfg.wdl_w = std::max(0.0f, std::min(1.0f, (float)std::atof(e)));
    if (const char* e = std::getenv("OTHELLO_TB_DAG_EXACT"))   cfg.dag_exact = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_ROOT_MM_END")) cfg.root_mm_end = std::min(1.0f, (float)std::atof(e));
    if (const char* e = std::getenv("OTHELLO_TB_DYN_CLOCK_V53")) cfg.dyn_clock_v53 = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_DYN_CPUCT"))   cfg.dyn_cpuct = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_CPUCT_STDEV_SCALE")) cfg.cpuct_stdev_scale = std::max(0.0f, std::min(2.0f, (float)std::atof(e)));
    if (const char* e = std::getenv("OTHELLO_TB_KFPU_RAW"))    cfg.kfpu_raw = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_GPU_PVS"))     cfg.gpu_pvs = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_GPVS_WORKERS")) cfg.gpvs_workers = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_GPVS_FIBERS"))  cfg.gpvs_fibers = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_GPVS_BATCH"))   cfg.gpvs_batch = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_GPVS_STAGE1"))  cfg.gpvs_stage1_k = std::atoi(e);
    if (const char* e = std::getenv("OTHELLO_TB_GPVS_MPC"))     cfg.gpvs_mpc = (std::atoi(e) != 0);
    if (const char* e = std::getenv("OTHELLO_TB_GPVS_MPC_ZLO")) cfg.gpvs_mpc_z_lo = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_GPVS_MPC_ZHI")) cfg.gpvs_mpc_z_hi = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_GPVS_OOD"))     cfg.gpvs_ood_clamp = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_GPVS_SOFT_TAU")) cfg.gpvs_soft_tau = std::atof(e);
    if (const char* e = std::getenv("OTHELLO_TB_GPVS_TTA"))     cfg.gpvs_root_tta = (std::atoi(e) != 0);
    double mid_boost = 1.0;
    if (const char* e = std::getenv("OTHELLO_TB_MID_BOOST"))   mid_boost = std::max(0.5, std::min(1.5, std::atof(e)));
    cfg.mid_boost = mid_boost;
    bool gpu_wakeup = false;
    if (const char* e = std::getenv("OTHELLO_TB_GPU_WAKEUP"))  gpu_wakeup = (std::atoi(e) != 0);

    const char* audit_path = std::getenv("OTHELLO_TB_AUDIT_LOG");
    FILE* audit_fp = nullptr;
    if (audit_path && audit_path[0]) {
        cfg.audit_root = true;
        audit_fp = std::fopen(audit_path, "w");
    }
    int audit_game = -1;

    int v7_arch = 0;
    std::vector<int16_t> model;
    othello_v9::Aoi64V27Model  v27_cpu_model;
    othello_v9::Aoi64V27bModel v27b_cpu_model;
    {
        uint32_t peek_magic = 0;
        if (FILE* pf = std::fopen(model_path.c_str(), "rb")) {
            if (std::fread(&peek_magic, 4, 1, pf) != 1) peek_magic = 0;
            std::fclose(pf);
        }
        if (peek_magic == othello_v9::MAGIC_AOI64_V17) {
            model = othello_v9::load_model_file_v17(model_path);
            v7_arch = 5;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V17_LA) {
            model = othello_v9::load_model_file_v17_la(model_path);
            v7_arch = 6;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V19) {
            FILE* f19 = std::fopen(model_path.c_str(), "rb");
            if (!f19) { std::fprintf(stderr, "Cannot open V19 model %s\n", model_path.c_str()); return 1; }
            model.resize(othello_v9::Aoi64V19Layout::TOTAL_I16);
            if (std::fread(model.data(), sizeof(int16_t), model.size(), f19) != model.size()) {
                std::fprintf(stderr, "Short V19 model read: %s\n", model_path.c_str());
                std::fclose(f19); return 1;
            }
            std::fclose(f19);
            v7_arch = 7;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V20) {
            FILE* f20 = std::fopen(model_path.c_str(), "rb");
            if (!f20) { std::fprintf(stderr, "Cannot open V20 model %s\n", model_path.c_str()); return 1; }
            model.resize(othello_v9::Aoi64V20Layout::TOTAL_I16);
            if (std::fread(model.data(), sizeof(int16_t), model.size(), f20) != model.size()) {
                std::fprintf(stderr, "Short V20 model read: %s\n", model_path.c_str());
                std::fclose(f20); return 1;
            }
            std::fclose(f20);
            v7_arch = 8;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V22) {
            FILE* f22 = std::fopen(model_path.c_str(), "rb");
            if (!f22) { std::fprintf(stderr, "Cannot open V22 model %s\n", model_path.c_str()); return 1; }
            model.resize(othello_v9::Aoi64V22Layout::TOTAL_I16);
            if (std::fread(model.data(), sizeof(int16_t), model.size(), f22) != model.size()) {
                std::fprintf(stderr, "Short V22 model read: %s\n", model_path.c_str());
                std::fclose(f22); return 1;
            }
            std::fclose(f22);
            v7_arch = 9;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V23) {
            FILE* f23 = std::fopen(model_path.c_str(), "rb");
            if (!f23) { std::fprintf(stderr, "Cannot open V23 model %s\n", model_path.c_str()); return 1; }
            model.resize(othello_v9::Aoi64V23Layout::TOTAL_I16);
            if (std::fread(model.data(), sizeof(int16_t), model.size(), f23) != model.size()) {
                std::fprintf(stderr, "Short V23 model read: %s\n", model_path.c_str());
                std::fclose(f23); return 1;
            }
            std::fclose(f23);
            v7_arch = 10;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V24) {
            FILE* f24 = std::fopen(model_path.c_str(), "rb");
            if (!f24) { std::fprintf(stderr, "Cannot open V24 model %s\n", model_path.c_str()); return 1; }
            model.resize(othello_v9::Aoi64V24Layout::TOTAL_I16);
            if (std::fread(model.data(), sizeof(int16_t), model.size(), f24) != model.size()) {
                std::fprintf(stderr, "Short V24 model read: %s\n", model_path.c_str());
                std::fclose(f24); return 1;
            }
            std::fclose(f24);
            v7_arch = 11;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V25) {
            FILE* f25 = std::fopen(model_path.c_str(), "rb");
            if (!f25) { std::fprintf(stderr, "Cannot open V25 model %s\n", model_path.c_str()); return 1; }
            model.resize(othello_v9::Aoi64V25Layout::TOTAL_I16);
            if (std::fread(model.data(), sizeof(int16_t), model.size(), f25) != model.size()) {
                std::fprintf(stderr, "Short V25 model read: %s\n", model_path.c_str());
                std::fclose(f25); return 1;
            }
            std::fclose(f25);
            v7_arch = 12;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V26) {
            FILE* f26 = std::fopen(model_path.c_str(), "rb");
            if (!f26) { std::fprintf(stderr, "Cannot open V26 model %s\n", model_path.c_str()); return 1; }
            model.resize(othello_v9::Aoi64V26Layout::TOTAL_I16);
            if (std::fread(model.data(), sizeof(int16_t), model.size(), f26) != model.size()) {
                std::fprintf(stderr, "Short V26 model read: %s\n", model_path.c_str());
                std::fclose(f26); return 1;
            }
            std::fclose(f26);
            v7_arch = 13;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V27) {
            FILE* f27 = std::fopen(model_path.c_str(), "rb");
            if (!f27) { std::fprintf(stderr, "Cannot open V27 model %s\n", model_path.c_str()); return 1; }
            std::vector<uint8_t> raw27(othello_v9::Aoi64V27Layout::FILE_BYTES);
            if (std::fread(raw27.data(), 1, raw27.size(), f27) != raw27.size()) {
                std::fprintf(stderr, "Short V27 model read: %s\n", model_path.c_str());
                std::fclose(f27); return 1;
            }
            std::fclose(f27);
            if (!othello_v9::unpack_model_v27(raw27.data(), raw27.size(), v27_cpu_model)) {
                std::fprintf(stderr, "Invalid V27 (OX27) model: %s\n", model_path.c_str());
                return 1;
            }
            auto blob27 = othello_v9::prebake_v27_model_for_gpu(v27_cpu_model);
            model.resize(blob27.bytes.size() / sizeof(int16_t));
            std::memcpy(model.data(), blob27.bytes.data(), blob27.bytes.size());
            v7_arch = 14;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V27B) {
            FILE* f27b = std::fopen(model_path.c_str(), "rb");
            if (!f27b) { std::fprintf(stderr, "Cannot open V27b model %s\n", model_path.c_str()); return 1; }
            std::vector<uint8_t> raw27b(othello_v9::Aoi64V27bLayout::FILE_BYTES);
            if (std::fread(raw27b.data(), 1, raw27b.size(), f27b) != raw27b.size()) {
                std::fprintf(stderr, "Short V27b model read: %s\n", model_path.c_str());
                std::fclose(f27b); return 1;
            }
            std::fclose(f27b);
            if (!othello_v9::unpack_model_v27b(raw27b.data(), raw27b.size(), v27b_cpu_model)) {
                std::fprintf(stderr, "Invalid V27b (O27B) model: %s\n", model_path.c_str());
                return 1;
            }
            auto blob27b = othello_v9::prebake_v27b_model_for_gpu(v27b_cpu_model);
            model.resize(blob27b.bytes.size() / sizeof(int16_t));
            std::memcpy(model.data(), blob27b.bytes.data(), blob27b.bytes.size());
            v7_arch = 15;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V28C) {
            FILE* f28 = std::fopen(model_path.c_str(), "rb");
            if (!f28) { std::fprintf(stderr, "Cannot open V28C model %s\n", model_path.c_str()); return 1; }
            std::vector<uint8_t> raw28(othello_v9::Aoi64V28CLayout::TOTAL_BYTES);
            if (std::fread(raw28.data(), 1, raw28.size(), f28) != raw28.size()) {
                std::fprintf(stderr, "Short V28C model read: %s\n", model_path.c_str());
                std::fclose(f28); return 1;
            }
            std::fclose(f28);
            if (!othello_v9::validate_v28_blob<96, 1, 32>(raw28.data(), raw28.size())) {
                std::fprintf(stderr, "Invalid V28C (O28C) model: %s\n", model_path.c_str());
                return 1;
            }
            model.resize(raw28.size() / sizeof(int16_t));
            std::memcpy(model.data(), raw28.data(), raw28.size());
            v7_arch = 16;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V28A) {
            FILE* f28 = std::fopen(model_path.c_str(), "rb");
            if (!f28) { std::fprintf(stderr, "Cannot open V28A model %s\n", model_path.c_str()); return 1; }
            std::vector<uint8_t> raw28(othello_v9::Aoi64V28ALayout::TOTAL_BYTES);
            if (std::fread(raw28.data(), 1, raw28.size(), f28) != raw28.size()) {
                std::fprintf(stderr, "Short V28A model read: %s\n", model_path.c_str());
                std::fclose(f28); return 1;
            }
            std::fclose(f28);
            if (!othello_v9::validate_v28_blob<64, 2, 48>(raw28.data(), raw28.size())) {
                std::fprintf(stderr, "Invalid V28A (O28A) model: %s\n", model_path.c_str());
                return 1;
            }
            model.resize(raw28.size() / sizeof(int16_t));
            std::memcpy(model.data(), raw28.data(), raw28.size());
            v7_arch = 17;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V29B) {
            FILE* f29 = std::fopen(model_path.c_str(), "rb");
            if (!f29) { std::fprintf(stderr, "Cannot open V29B model %s\n", model_path.c_str()); return 1; }
            std::vector<uint8_t> raw29(othello_v9::Aoi64V29BLayout::TOTAL_BYTES);
            if (std::fread(raw29.data(), 1, raw29.size(), f29) != raw29.size()) {
                std::fprintf(stderr, "Short V29B model read: %s\n", model_path.c_str());
                std::fclose(f29); return 1;
            }
            std::fclose(f29);
            if (!othello_v9::validate_v29b_blob(raw29.data(), raw29.size())) {
                std::fprintf(stderr, "Invalid V29B (O29B) model: %s\n", model_path.c_str());
                return 1;
            }
            model.resize(raw29.size() / sizeof(int16_t));
            std::memcpy(model.data(), raw29.data(), raw29.size());
            v7_arch = 18;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V29C) {
            FILE* f29 = std::fopen(model_path.c_str(), "rb");
            if (!f29) { std::fprintf(stderr, "Cannot open V29C model %s\n", model_path.c_str()); return 1; }
            std::vector<uint8_t> raw29(othello_v9::Aoi64V29CLayout::TOTAL_BYTES);
            if (std::fread(raw29.data(), 1, raw29.size(), f29) != raw29.size()) {
                std::fprintf(stderr, "Short V29C model read: %s\n", model_path.c_str());
                std::fclose(f29); return 1;
            }
            std::fclose(f29);
            if (!othello_v9::validate_v29c_blob(raw29.data(), raw29.size())) {
                std::fprintf(stderr, "Invalid V29C (O29C) model: %s\n", model_path.c_str());
                return 1;
            }
            model.resize(raw29.size() / sizeof(int16_t));
            std::memcpy(model.data(), raw29.data(), raw29.size());
            v7_arch = 19;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V29N) {
            FILE* f29 = std::fopen(model_path.c_str(), "rb");
            if (!f29) { std::fprintf(stderr, "Cannot open V29N model %s\n", model_path.c_str()); return 1; }
            std::vector<uint8_t> raw29(othello_v9::Aoi64V29NLayout::TOTAL_BYTES);
            if (std::fread(raw29.data(), 1, raw29.size(), f29) != raw29.size()) {
                std::fprintf(stderr, "Short V29N model read: %s\n", model_path.c_str());
                std::fclose(f29); return 1;
            }
            std::fclose(f29);
            if (!othello_v9::validate_v29n_blob(raw29.data(), raw29.size())) {
                std::fprintf(stderr, "Invalid V29N (O29N) model: %s\n", model_path.c_str());
                return 1;
            }
            model.resize(raw29.size() / sizeof(int16_t));
            std::memcpy(model.data(), raw29.data(), raw29.size());
            v7_arch = 20;
        } else if (peek_magic == othello_v9::MAGIC_AOI64_V29P) {
            FILE* f29 = std::fopen(model_path.c_str(), "rb");
            if (!f29) { std::fprintf(stderr, "Cannot open V29P model %s\n", model_path.c_str()); return 1; }
            std::vector<uint8_t> raw29(othello_v9::Aoi64V29PLayout::TOTAL_BYTES);
            if (std::fread(raw29.data(), 1, raw29.size(), f29) != raw29.size()) {
                std::fprintf(stderr, "Short V29P model read: %s\n", model_path.c_str());
                std::fclose(f29); return 1;
            }
            std::fclose(f29);
            if (!othello_v9::validate_v29p_blob(raw29.data(), raw29.size())) {
                std::fprintf(stderr, "Invalid V29P (O29P) model: %s\n", model_path.c_str());
                return 1;
            }
            model.resize(raw29.size() / sizeof(int16_t));
            std::memcpy(model.data(), raw29.data(), raw29.size());
            v7_arch = 21;
        } else {
            model = othello_v9::load_model_file_v9(model_path, v7_arch);
        }
    }
    std::unique_ptr<IPatternOrdererV4> orderer;
    if (v7_arch == 16) {
        auto o = std::make_unique<CpuPatternOrdererO28<othello_v9::Aoi64V28CLayout>>();
        o->init(reinterpret_cast<const uint8_t*>(model.data()));
        orderer = std::move(o);
    } else if (v7_arch == 17) {
        auto o = std::make_unique<CpuPatternOrdererO28<othello_v9::Aoi64V28ALayout>>();
        o->init(reinterpret_cast<const uint8_t*>(model.data()));
        orderer = std::move(o);
    } else if (v7_arch == 18) {
        auto o = std::make_unique<CpuPatternOrdererO28<othello_v9::Aoi64V29BLayout>>();
        o->init(reinterpret_cast<const uint8_t*>(model.data()));
        orderer = std::move(o);
    } else if (v7_arch == 19) {
        auto o = std::make_unique<CpuPatternOrdererO28<othello_v9::Aoi64V29CLayout>>();
        o->init(reinterpret_cast<const uint8_t*>(model.data()));
        orderer = std::move(o);
    } else if (v7_arch == 20) {
        auto o = std::make_unique<CpuPatternOrdererO28<othello_v9::Aoi64V29NLayout>>();
        o->init(reinterpret_cast<const uint8_t*>(model.data()));
        orderer = std::move(o);
    } else if (v7_arch == 21) {
        auto o = std::make_unique<CpuPatternOrdererO28<othello_v9::Aoi64V29PLayout>>();
        o->init(reinterpret_cast<const uint8_t*>(model.data()));
        orderer = std::move(o);
    } else if (v7_arch == 15) {
        auto o = std::make_unique<CpuPatternOrdererO27b>();
        o->init(v27b_cpu_model);
        orderer = std::move(o);
    } else if (v7_arch == 14) {
        orderer = std::make_unique<CpuPatternOrdererOx27>();
    } else if (v7_arch == 7 || v7_arch == 8 || v7_arch == 9 || v7_arch == 10 || v7_arch == 11 || v7_arch == 12 || v7_arch == 13) {
        auto o = std::make_unique<CpuPatternOrdererAoi64P5>();
        o->init(model.data(), model_path);
        orderer = std::move(o);
    } else if (v7_arch == 4) {
        auto o = std::make_unique<CpuPatternOrdererAoi64P7>();
        o->init(model.data(), model_path);
        orderer = std::move(o);
    } else if (v7_arch == 0 || v7_arch == 2 || v7_arch == 3 || v7_arch == 5 || v7_arch == 6) {
        auto o = std::make_unique<CpuPatternOrdererAoi64V7<0>>();
        o->init(model.data(), model_path);
        orderer = std::move(o);
    } else {
        auto o = std::make_unique<CpuPatternOrdererAoi64V7<1>>();
        o->init(model.data(), model_path);
        orderer = std::move(o);
    }

    if (cpu_check) {
        auto* ord5 = dynamic_cast<const IPatternOrdererV5*>(orderer.get());
        uint64_t tP = INIT_BLACK, tO = INIT_WHITE;
        uint64_t mp = legal_moves(tP, tO), mo = legal_moves(tO, tP);
        float eg_d = 0.0f;
        bool ok_eg = ord5 ? ord5->eval_eg_full(tP, tO, mp, mo, 60, eg_d) : false;
        int sf = orderer->score_fast(tP, tO);
        float cv = 0.0f, cw = 0.0f, cp[64] = {0};
        if (v7_arch == 5)      othello_v9::cpu_eval_single_v17(model.data(), tP, tO, cv, cw, cp);
        else if (v7_arch == 6) othello_v9::cpu_eval_single_v17_la(model.data(), tP, tO, cv, cw, cp);
        else if (v7_arch == 7) othello_v9::cpu_eval_single_v19(model.data(), tP, tO, cv, cw);
        else if (v7_arch == 8) othello_v9::cpu_eval_single_v20(model.data(), tP, tO, cv, cw, cp);
        else if (v7_arch == 9) othello_v9::cpu_eval_single_v22(model.data(), tP, tO, cv, cw, cp);
        else if (v7_arch == 10) othello_v9::cpu_eval_single_v23(model.data(), tP, tO, cv, cw, cp);
        else if (v7_arch == 11) othello_v9::cpu_eval_single_v24(model.data(), tP, tO, cv, cw, cp);
        else if (v7_arch == 12) othello_v9::cpu_eval_single_v25(model.data(), tP, tO, cv, cw, cp);
        else if (v7_arch == 13) othello_v9::cpu_eval_single_v26(model.data(), tP, tO, cv, cw, cp);
        else if (v7_arch == 14) othello_v9::cpu_eval_dual_v27(v27_cpu_model, tP, tO, cv, cw, cp);
        else if (v7_arch == 15) othello_v9::cpu_eval_dual_v27b(v27b_cpu_model, tP, tO, cv, cw, cp);
        else if (v7_arch == 16) othello_v9::cpu_eval_dual_v28<96, 1, 32>(reinterpret_cast<const uint8_t*>(model.data()), tP, tO, cv, cw, cp);
        else if (v7_arch == 17) othello_v9::cpu_eval_dual_v28<64, 2, 48>(reinterpret_cast<const uint8_t*>(model.data()), tP, tO, cv, cw, cp);
        else if (v7_arch == 18) othello_v9::cpu_eval_dual_v29b(reinterpret_cast<const uint8_t*>(model.data()), tP, tO, cv, cw, cp);
        else if (v7_arch == 19) othello_v9::cpu_eval_dual_v29c(reinterpret_cast<const uint8_t*>(model.data()), tP, tO, cv, cw, cp);
        else if (v7_arch == 20) othello_v9::cpu_eval_dual_v29n(reinterpret_cast<const uint8_t*>(model.data()), tP, tO, cv, cw, cp);
        else if (v7_arch == 21) othello_v9::cpu_eval_dual_v29p(reinterpret_cast<const uint8_t*>(model.data()), tP, tO, cv, cw, cp);
        std::printf("[CPU_CHECK] path=%s arch=%d bytes=%zu score_fast=%d eval_eg_full=%d(%.4f) cpu_v17=(%.4f,%.4f)\n",
                    model_path.c_str(), v7_arch, model.size() * 2, sf, ok_eg ? 1 : 0, eg_d, cv, cw);
        return 0;
    }

    if (gpvs_cpu_test) {
        // 100% CPU-Only Exact Minimax Parity + Concurrency + MPC Stress Test (ZERO GPU touches!)
        struct MockCpuEval {
            const IPatternOrdererV5* ord5 = nullptr;
            std::vector<othello_v5::BoardInputV5> hb[2];
            std::vector<float> hv[2], hw[2];
            int max_b = 512;
            explicit MockCpuEval(const IPatternOrdererV5* o) : ord5(o) {
                for (int s = 0; s < 2; ++s) { hb[s].resize(max_b); hv[s].resize(max_b); hw[s].resize(max_b); }
            }
            int max_batch() const { return max_b; }
            othello_v5::BoardInputV5* host_boards_ptr(int s) { return hb[s].data(); }
            const float* host_values_ptr(int s) const { return hv[s].data(); }
            const float* host_wins_ptr(int s) const { return hw[s].data(); }
            void submit_batch(int s, int B, bool) {
                for (int i = 0; i < B; ++i) {
                    uint64_t P = hb[s][i].P, O = hb[s][i].O;
                    float d = 0.0f;
                    if (ord5) {
                        uint64_t mp = othello_v6::legal_moves_v6(P, O), mo = othello_v6::legal_moves_v6(O, P);
                        ord5->eval_eg_full(P, O, mp, mo, 64 - popcnt64(P | O), d);
                    }
                    hv[s][i] = d;
                    hw[s][i] = d * 0.25f;
                }
            }
            void wait_batch(int) {}
        };
        auto* ord5 = dynamic_cast<const IPatternOrdererV5*>(orderer.get());
        MockCpuEval mock(ord5);
        GpuPvsEngineV19::Config gc;
        gc.n_workers = 3; // lightweight 3+1=4 threads so we never disturb 16T CPU slot!
        gc.n_fibers = 64;
        gc.batch_size = 256;
        gc.stage1_k = 1;
        gc.pin_ccd0 = false;
        GpuPvsEngineV19 gpvs(gc);
        gpvs.set_pattern_orderer(orderer.get());
        auto backend = GpuPvsEngineV19::make_backend(mock);

        // Reference textbook recursive alpha-beta using exact same leaf formula!
        auto ref_leaf = [&](uint64_t P, uint64_t O) -> int32_t {
            int emp = 64 - popcnt64(P | O);
            if (emp <= 6) return GpuPvsEngineV19::exact_disc_to_q4(GpuPvsEngineV19::fast_exact_le6(P, O, -64, 64, emp, false));
            uint64_t mv = othello_v6::legal_moves_v6(P, O);
            uint64_t eP = P, eO = O; int8_t sgn = +1;
            if (!mv) {
                if (!othello_v6::legal_moves_v6(O, P)) return GpuPvsEngineV19::exact_disc_to_q4(final_score(P, O));
                eP = O; eO = P; sgn = -1;
            }
            float d = 0.0f;
            if (ord5) {
                uint64_t mp = othello_v6::legal_moves_v6(eP, eO), mo = othello_v6::legal_moves_v6(eO, eP);
                ord5->eval_eg_full(eP, eO, mp, mo, 64 - popcnt64(eP | eO), d);
            }
            return (int32_t)sgn * gpvs.eval_leaf_q4(eP, eO, d, d * 0.25f);
        };
        std::function<int32_t(uint64_t,uint64_t,int,int32_t,int32_t)> ref_ab =
            [&](uint64_t P, uint64_t O, int d, int32_t a, int32_t b) -> int32_t {
                int emp = 64 - popcnt64(P | O);
                if (emp <= 6) return GpuPvsEngineV19::exact_disc_to_q4(GpuPvsEngineV19::fast_exact_le6(P, O, -64, 64, emp, false));
                if (d <= 0) return ref_leaf(P, O);
                uint64_t mv = othello_v6::legal_moves_v6(P, O);
                if (!mv) {
                    if (!othello_v6::legal_moves_v6(O, P)) return GpuPvsEngineV19::exact_disc_to_q4(final_score(P, O));
                    return -ref_ab(O, P, d, -b, -a);
                }
                int32_t best = -GpuPvsEngineV19::Q4_INF;
                uint64_t m = mv;
                while (m) {
                    int sq = ctz64(m); m &= m - 1;
                    uint64_t fl = calc_flip_v9(P, O, sq);
                    int32_t v = -ref_ab(O ^ fl, P | fl | (1ULL << sq), d - 1, -b, -a);
                    if (v > best) best = v;
                    if (v > a) a = v;
                    if (a >= b) break;
                }
                return best;
            };

        // Generate 24 diverse positions (emp=46, 36, 28, 22, 10, 8) deterministically
        uint64_t rng = 0x123456789ABCDEFULL;
        auto next_r = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        int targets[6] = {46, 36, 28, 22, 10, 8};
        int tested = 0, mm_1f = 0, mm_64f = 0, ill = 0;
        for (int g = 0; g < 24; ++g) {
            uint64_t P = INIT_BLACK, O = INIT_WHITE;
            int tgt = targets[g % 6];
            while (64 - popcnt64(P | O) > tgt) {
                uint64_t mv = othello_v6::legal_moves_v6(P, O);
                if (!mv) {
                    if (!othello_v6::legal_moves_v6(O, P)) break;
                    std::swap(P, O); continue;
                }
                int cnt = popcnt64(mv), k = (int)(next_r() % (uint64_t)cnt), sq = -1;
                uint64_t m = mv;
                for (int i = 0; i <= k; ++i) { sq = ctz64(m); m &= m - 1; }
                uint64_t fl = calc_flip_v9(P, O, sq);
                uint64_t nP = O ^ fl, nO = P | fl | (1ULL << sq);
                P = nP; O = nO;
            }
            uint64_t mv = othello_v6::legal_moves_v6(P, O);
            if (!mv || (mv & (mv - 1ULL)) == 0ULL) continue;
            for (int d = 2; d <= 4; ++d) {
                int32_t ref_sc = ref_ab(P, O, d, -GpuPvsEngineV19::Q4_INF, GpuPvsEngineV19::Q4_INF);
                int bm1 = -1, bm64 = -1;
                int32_t sc1  = gpvs.search_fixed_depth(P, O, d, 1,  false, backend, bm1,  true);
                int32_t sc64 = gpvs.search_fixed_depth(P, O, d, 64, false, backend, bm64, true);
                if (sc1 != ref_sc)  mm_1f++;
                if (sc64 != ref_sc) mm_64f++;
                if (bm1 < 0 || !((mv >> bm1) & 1ULL)) ill++;
                if (bm64 < 0 || !((mv >> bm64) & 1ULL)) ill++;
                // Also verify chosen move's TRUE exact score == ref_sc (catches root-alpha split-brain bugs!)
                if (bm64 >= 0 && ((mv >> bm64) & 1ULL)) {
                    uint64_t fl = calc_flip_v9(P, O, bm64);
                    int32_t true_bm64 = -ref_ab(O ^ fl, P | fl | (1ULL << bm64), d - 1, -GpuPvsEngineV19::Q4_INF, GpuPvsEngineV19::Q4_INF);
                    if (true_bm64 != ref_sc) mm_64f++;
                }
                tested++;
            }
            // Regression check for Bug #1/#2: d=5..6 fail-low + best_move exactness with inflated prev_score_hint!
            if (g < 4) {
                int d_fl = 5;
                int32_t ref_fl = ref_ab(P, O, d_fl, -GpuPvsEngineV19::Q4_INF, GpuPvsEngineV19::Q4_INF);
                int bm_fl = -1;
                int32_t asp_a = ref_fl - 48, asp_b = ref_fl + 48;
                int32_t sc_fl = gpvs.search_fixed_depth(P, O, d_fl, 48, false, backend, bm_fl, true, asp_a, asp_b, ref_fl + 128);
                if (sc_fl != ref_fl) mm_64f++;
                if (bm_fl < 0 || !((mv >> bm_fl) & 1ULL)) ill++;
                else {
                    uint64_t fl = calc_flip_v9(P, O, bm_fl);
                    if (-ref_ab(O ^ fl, P | fl | (1ULL << bm_fl), d_fl - 1, -GpuPvsEngineV19::Q4_INF, GpuPvsEngineV19::Q4_INF) != ref_fl) mm_64f++;
                }
                tested++;
                if (g < 2) {
                    int32_t ref_6 = ref_ab(P, O, 6, -GpuPvsEngineV19::Q4_INF, GpuPvsEngineV19::Q4_INF);
                    int bm_6 = -1;
                    int32_t sc_6_fl = gpvs.search_fixed_depth(P, O, 6, 48, false, backend, bm_6, true, ref_6 + 32, ref_6 + 128, ref_6 + 80);
                    if (sc_6_fl > ref_6 + 32) mm_64f++;
                    int32_t sc_6_full = gpvs.search_fixed_depth(P, O, 6, 48, false, backend, bm_6, false, -GpuPvsEngineV19::Q4_INF, GpuPvsEngineV19::Q4_INF, ref_6 + 80);
                    if (sc_6_full != ref_6) mm_64f++;
                    if (bm_6 >= 0 && ((mv >> bm_6) & 1ULL)) {
                        uint64_t fl = calc_flip_v9(P, O, bm_6);
                        if (-ref_ab(O ^ fl, P | fl | (1ULL << bm_6), 5, -GpuPvsEngineV19::Q4_INF, GpuPvsEngineV19::Q4_INF) != ref_6) mm_64f++;
                    }
                    tested += 2;
                }
            }
            // Also stress-test timed iterative-deepening with MPC=1 + Root 8x TTA + 64 fibers + hard deadline check!
            TurboMctsStatsV5 st;
            auto t0 = std::chrono::steady_clock::now();
            auto dl = t0 + std::chrono::milliseconds(15);
            gpvs.search_with_backend(P, O, 15.0, 22.0, t0, dl, backend, st, 0ULL);
            double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (el_ms > 28.0) ill++; // hard deadline guard!
            if (st.best_move < 0 || !((mv >> st.best_move) & 1ULL)) ill++;
        }
        const auto& cs = gpvs.cum_stats();
        std::printf("[GPVS_CPU_TEST] parity_cases=%d mm_1f=%d mm_64f=%d illegal=%d | mpc_stress: mv=%lu avg_d=%.2f max_d=%d leaves=%lu batches=%lu dedup=%lu vc_hit=%.1f%% tt_hits=%lu mpc_cuts=%lu ex6=%lu\n",
                    tested, mm_1f, mm_64f, ill, cs.moves,
                    cs.moves ? ((double)cs.total_depth / cs.moves) : 0.0, cs.max_depth,
                    cs.gpu_leaves, cs.gpu_batches, cs.dedup_hits,
                    cs.vc_probes ? (100.0 * (double)cs.vc_hits / cs.vc_probes) : 0.0,
                    cs.tt_hits, cs.mpc_cuts, cs.exact6_hits);
        return (mm_1f == 0 && mm_64f == 0 && ill == 0) ? 0 : 1;
    }

    (void)hipSetDeviceFlags(hipDeviceScheduleSpin);
    HipLdsEvaluatorEngineV17 gpu;
    int gpu_max_b = (cfg.oneply || cfg.gpu_pvs || cfg.ab_mcts)
                    ? std::max(4096, cfg.batch_size)
                    : std::max(512, std::max(cfg.batch_size, cfg.prefetch_b));
    gpu.init(model, v7_arch, gpu_max_b);

    TurboMctsEngineV5 engine(cfg);
    engine.set_pattern_orderer(orderer.get());

    uint64_t cur_P = INIT_BLACK, cur_O = INIT_WHITE;
    double cur_time_ms = default_time_ms;
    bool prof_en = (std::getenv("OTHELLO_TB_PROFILE") && std::atoi(std::getenv("OTHELLO_TB_PROFILE")) != 0);
    bool audit_mm_en = (std::getenv("OTHELLO_TB_AUDIT_MM") && std::atoi(std::getenv("OTHELLO_TB_AUDIT_MM")) != 0);
    uint64_t am_mism = 0, am_chk = 0, am_dag = 0, am_inf = 0, am_q = 0, am_mv = 0;
    uint64_t pm_mv = 0, pm_nodes = 0, pm_b = 0, pm_ch = 0, pm_gl = 0, pm_pf = 0, pm_att = 0, pm_dups = 0, pm_pvd = 0, pm_lds = 0, pm_ldc = 0;
    uint64_t pm_h_ran = 0, pm_h_sol = 0, pm_h_prn = 0, pm_h_veto = 0, pm_fex = 0;
    double pm_ms = 0.0, pm_coll = 0.0, pm_sel = 0.0, pm_drn = 0.0, pm_wait = 0.0, pm_sub = 0.0, pm_fin = 0.0, pm_prep = 0.0, pm_ins = 0.0;

    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd.empty()) continue;

        if (cmd == "quit" || cmd == "exit") break;
        else if (cmd == "reset" || cmd == "newgame") {
            engine.reset_tree(); cur_P = INIT_BLACK; cur_O = INIT_WHITE;
            if (gpu_wakeup && cfg.use_solver) gpu.submit_wakeup_ping();
            if (audit_fp) audit_game++;
        } else if (cmd == "setboard") {
            std::string bstr, turn_s;
            if (iss >> bstr >> turn_s) parse_board64(bstr, turn_s[0], cur_P, cur_O);
        } else if (cmd == "time" || cmd == "remaining") {
            double ms = default_time_ms;
            if (iss >> ms) cur_time_ms = ms;
        } else if (cmd == "go") {
            std::string tok1, tok2;
            double ms = cur_time_ms;
            if (iss >> tok1) {
                if (iss >> tok2) {
                    cur_P = std::strtoull(tok1.c_str(), nullptr, 16);
                    cur_O = std::strtoull(tok2.c_str(), nullptr, 16);
                    double t_arg = 0.0;
                    if (iss >> t_arg) ms = t_arg;
                } else {
                    ms = std::atof(tok1.c_str());
                }
            }
            int emp = 64 - popcnt64(cur_P | cur_O);
            // V17.4: V17_CLOCK>=2 receives true remaining ms so hard 22ms endgame reserve is never breached by mid_boost!
            double eff_ms = (cfg.v17_clock < 2 && cfg.use_solver && emp >= 23 && mid_boost != 1.0) ? (ms * mid_boost) : ms;
            auto st = engine.search(cur_P, cur_O, eff_ms, gpu);
            if (prof_en) {
                if (st.hetero_ran) {
                    pm_h_ran++;
                    if (st.hetero_solved) pm_h_sol++;
                }
                pm_h_prn += (uint64_t)st.hetero_tt_pruned;
                if (st.hetero_tt_veto) pm_h_veto++;
                pm_fex += st.fast_ex_leaves;
            }
            if (audit_mm_en && !st.exact_solved && st.gpu_batches > 0) {
                int mi = 0, ch = 0, dh = 0, si = 0, sq_s = 0;
                engine.audit_tree_invariants(si, sq_s);
                engine.audit_mm_exactness(mi, ch, dh);
                am_mism += (uint64_t)mi; am_chk += (uint64_t)ch; am_dag += (uint64_t)dh;
                am_inf += (uint64_t)si; am_q += (uint64_t)sq_s; am_mv++;
            }
            if (prof_en && emp >= 23 && emp <= 46 && !st.exact_solved && st.gpu_batches > 0) {
                pm_mv++; pm_nodes += st.nodes; pm_b += (uint64_t)st.gpu_batches;
                pm_ch += st.cache_hits; pm_gl += st.gpu_leaves; pm_pf += st.pref_leaves;
                pm_att += st.sel_att; pm_dups += st.sel_dups;
                pm_pvd += (uint64_t)st.pv_depth; pm_lds += st.leaf_depth_sum; pm_ldc += st.leaf_depth_cnt;
                pm_ms += st.elapsed_ms; pm_coll += st.collect_us; pm_sel += st.select_us; pm_drn += st.drain_us;
                pm_wait += st.gpu_wait_us; pm_sub += st.gpu_sub_us; pm_fin += st.finish_us; pm_prep += st.prep_us; pm_ins += st.ins_us;
            }
            if (audit_fp) {
                std::fprintf(audit_fp, "{\"g\":%d,\"P\":\"%016llx\",\"O\":\"%016llx\",\"emp\":%d,\"mv\":%d,\"exact\":%d,\"mpc_lvl\":%d,\"ms\":%.3f,\"nodes\":%llu,\"ch\":[",
                    audit_game, (unsigned long long)cur_P, (unsigned long long)cur_O, emp, st.best_move,
                    st.exact_solved ? 1 : 0, st.solver_mpc_lvl, st.elapsed_ms, (unsigned long long)st.nodes);
                for (size_t ci = 0; ci < st.root_children.size(); ++ci) {
                    const auto& c = st.root_children[ci];
                    std::fprintf(audit_fp, "%s[%d,%d,%.5f,%.5f,%.5f,%.5f,%u,%d]",
                        ci ? "," : "", c.sq, c.visits, c.q_mean, c.q_mm, c.q_blend, c.prior, (unsigned)c.flags, (int)c.exact_disc);
                }
                std::fprintf(audit_fp, "]}\n");
                std::fflush(audit_fp);
            }
            std::cout << sq_to_coord(st.best_move) << " "
                      << st.best_move << " "
                      << std::fixed << std::setprecision(2) << st.score_disc << " "
                      << st.nodes << " "
                      << std::setprecision(3) << st.elapsed_ms << "\n"
                      << std::flush;
        } else if (cmd == "ping") {
            std::cout << "pong\n" << std::flush;
        }
    }
    if (audit_mm_en) {
        std::fprintf(stderr,
            "[MM_AUDIT] mv=%lu checked=%lu mismatches=%lu stray_inf=%lu stray_q=%lu ply3_dag_hits=%lu\n",
            am_mv, am_chk, am_mism, am_inf, am_q, am_dag);
    }
    if (prof_en && pm_mv > 0) {
        double nb = (double)std::max((uint64_t)1, pm_b);
        std::fprintf(stderr,
            "[AX5_PROF] mv=%lu n/mv=%.0f knps=%.1f B_real=%.1f B_pref=%.1f CacheHit=%.1f%% dups=%.1f%% PV_d=%.2f Leaf_d=%.2f T_coll=%.1fus(sel=%.1f/drn=%.1f/prf=%.1f) T_wait=%.1fus(sub=%.1f) T_fin=%.1fus(prep=%.1f/ins=%.1f)\n",
            pm_mv, (double)pm_nodes / pm_mv, (double)pm_nodes / pm_ms,
            (double)pm_gl / nb, (double)pm_pf / nb,
            100.0 * (double)pm_ch / std::max(1.0, (double)(pm_ch + pm_gl)),
            100.0 * (double)pm_dups / std::max(1.0, (double)pm_att),
            (double)pm_pvd / pm_mv, (double)pm_lds / std::max(1.0, (double)pm_ldc),
            pm_coll / nb, pm_sel / nb, pm_drn / nb, (pm_coll - pm_sel - pm_drn) / nb,
            pm_wait / nb, pm_sub / nb, pm_fin / nb, pm_prep / nb, pm_ins / nb);
    }
    if (prof_en && (pm_h_ran > 0 || pm_h_prn > 0 || pm_h_veto > 0 || pm_fex > 0)) {
        std::fprintf(stderr,
            "[V17_HETERO] ran=%lu solved=%lu(%.1f%%) tt_pruned=%lu tt_veto=%lu fast_ex_leaves=%lu\n",
            pm_h_ran, pm_h_sol, 100.0 * (double)pm_h_sol / std::max(1.0, (double)pm_h_ran),
            pm_h_prn, pm_h_veto, pm_fex);
    }
    if (prof_en && engine.gpu_pvs_stats() && engine.gpu_pvs_stats()->moves > 0) {
        const auto& gs = *engine.gpu_pvs_stats();
        double nb = (double)std::max((uint64_t)1, gs.gpu_batches);
        double sec = std::max(1e-6, gs.total_ms * 1e-3);
        std::fprintf(stderr,
            "[GPVS_PROF] mv=%lu avg_d=%.2f max_d=%d leaves/mv=%.0f gpu_lps=%.2fM/s B_avg=%.1f dedup=%lu vc_hit=%.1f%% tt=%lu mpc=%lu ex6=%lu clamp=%lu wait=%.1fus\n",
            gs.moves, (double)gs.total_depth / gs.moves, gs.max_depth,
            (double)gs.gpu_leaves / gs.moves, (double)gs.gpu_leaves / sec * 1e-6,
            (double)gs.gpu_leaves / nb, gs.dedup_hits,
            gs.vc_probes ? (100.0 * (double)gs.vc_hits / gs.vc_probes) : 0.0,
            gs.tt_hits, gs.mpc_cuts, gs.exact6_hits, gs.ood_clamps,
            gs.gpu_wait_us / nb);
    }
    if (audit_fp) std::fclose(audit_fp);
    return 0;
}
