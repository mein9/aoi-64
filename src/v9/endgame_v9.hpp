#pragma once

#include "../v4/bitboard_v4.hpp"
#include "../v4/model_spec_v4.hpp"
#include "../v4/endgame_v4.hpp"
#include "../v6/bitboard_v6.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#endif

namespace othello_v5 {

using namespace othello_v4;

// ============================================================================
// Aoi-64 V17 Solver Engine (Egaroucid 8.0.0-Grade Algorithmic Breakthroughs):
//  (1) Edax/Egaroucid Lazy High+Low Cutoff solve_1_nws + NWS-specialized
//      solve_2..6_nws + true 1-empty isolated square parity (empty1_bb)
//  (2) Depth-indexed L2-private Child-TT (2048 x 7 depths = 336 KB/thread,
//      exact 16B board keys, HW CRC32C hash, zero atomics, zero snoops) with
//      Child-Level Local ETC & immediate nm<=1 search (emp=7..10 simple,
//      emp=11..12 exact w/ fast pattern ordering)
//  (3) Stability cutoff w/ Egaroucid stability_threshold_nws + 1-cycle popcnt
//      pre-filter + 4-dir full-line fixed-point calc_stability_4dir_v9
//  (4) Even-score-midpoint calibrated MPC down to emp=10 + static d0 cut +
//      single parity-matched shallow probe w/ inner MPC nesting + even MTD(f)
//  (5) Cost-weighted 64B 4-way TT replacement + ETC child _mm_prefetch +
//      Egaroucid-calibrated shallow-search move ordering (exact >=26, MPC >=18)
//  (6) Low-contention YBWC: zero-hammer idle_workers_, per-split worker cap
//      with adaptive fallback, retry-split on busy fallback, ALL-node early split
// ============================================================================

struct FlipRayLUTV9 {
    alignas(64) uint64_t hi[64][4]; // +1 (E), +8 (S), +9 (SE), +7 (SW)
    alignas(64) uint64_t lo[64][4]; // -1 (W), -8 (N), -9 (NW), -7 (NE)
};

inline const FlipRayLUTV9& flip_ray_lut_v9() {
    static FlipRayLUTV9 lut = []() {
        FlipRayLUTV9 t{};
        static constexpr int DR_HI[4] = { 0,  1,  1,  1};
        static constexpr int DC_HI[4] = { 1,  0,  1, -1};
        static constexpr int DR_LO[4] = { 0, -1, -1, -1};
        static constexpr int DC_LO[4] = {-1,  0, -1,  1};
        for (int sq = 0; sq < 64; ++sq) {
            int r0 = sq >> 3, c0 = sq & 7;
            for (int d = 0; d < 4; ++d) {
                uint64_t mh = 0ULL;
                for (int r = r0 + DR_HI[d], c = c0 + DC_HI[d]; r >= 0 && r < 8 && c >= 0 && c < 8; r += DR_HI[d], c += DC_HI[d])
                    mh |= (1ULL << (r * 8 + c));
                t.hi[sq][d] = mh;
                uint64_t ml = 0ULL;
                for (int r = r0 + DR_LO[d], c = c0 + DC_LO[d]; r >= 0 && r < 8 && c >= 0 && c < 8; r += DR_LO[d], c += DC_LO[d])
                    ml |= (1ULL << (r * 8 + c));
                t.lo[sq][d] = ml;
            }
        }
        return t;
    }();
    return lut;
}

static inline uint64_t calc_flip_v9(uint64_t P, uint64_t O, int sq) {
#if defined(__AVX512CD__) && defined(__AVX512VL__) && !defined(__HIP_DEVICE_COMPILE__)
    // Okuhara/Egaroucid 8.0.0 AVX-512 vpternlogq + vplzcntq 8-dir flip (~5-cycle parallel dependency chain!)
    const FlipRayLUTV9& lut = flip_ray_lut_v9();
    const __m256i zero = _mm256_setzero_si256();
    const __m256i P_v  = _mm256_set1_epi64x((long long)P);
    const __m256i O_v  = _mm256_set1_epi64x((long long)O);
    const __m256i all1 = _mm256_set1_epi64x(-1LL);

    // 4 low rays (< sq): highest non-O bit is P iff rP > rE (unsigned)
    __m256i rM = _mm256_loadu_si256((const __m256i*)lut.lo[sq]);
    __m256i rP = _mm256_and_si256(P_v, rM);
    __m256i t0 = _mm256_srlv_epi64(all1, _mm256_lzcnt_epi64(rP));
    __m256i rE = _mm256_ternarylogic_epi64(O_v, rM, rP, 0x04); // ~O & rM & ~rP (masked empty)
    __m256i F4 = _mm256_maskz_andnot_epi64(_mm256_cmpgt_epu64_mask(rP, rE), t0, rM);

    // 4 high rays (> sq): lowest non-O bit via blsi + vpternlogq
    __m256i lM  = _mm256_loadu_si256((const __m256i*)lut.hi[sq]);
    __m256i lO  = _mm256_andnot_si256(O_v, lM);
    __m256i hit = _mm256_ternarylogic_epi64(lO, _mm256_sub_epi64(zero, lO), P_v, 0x80); // lO & (-lO) & P
    __m256i lE  = _mm256_sub_epi64(_mm256_cmpeq_epi64(hit, zero), hit);
    F4 = _mm256_ternarylogic_epi64(F4, lE, lM, 0xf2); // F4 | (~lE & lM)

    __m128i f128 = _mm_or_si128(_mm256_castsi256_si128(F4), _mm256_extracti128_si256(F4, 1));
    return (uint64_t)_mm_cvtsi128_si64(f128) | (uint64_t)_mm_extract_epi64(f128, 1);
#else
    return othello_v6::calc_flip_v6(P, O, sq);
#endif
}

struct IPatternOrdererV5 : public IPatternOrdererV4 {
    virtual ~IPatternOrdererV5() = default;
    virtual bool score_eg_pat(uint64_t P, uint64_t O, int emp, float& out_pat) const {
        (void)P; (void)O; (void)emp; (void)out_pat;
        return false;
    }
    virtual bool eval_eg_full(uint64_t P, uint64_t O, uint64_t mp, uint64_t mo, int emp, float& out_disc) const {
        (void)P; (void)O; (void)mp; (void)mo; (void)emp; (void)out_disc;
        return false;
    }
    virtual float eg_sigma_scale() const { return 1.0f; }
};

class CpuPatternOrdererV5 final : public IPatternOrdererV5 {
public:
    struct Pair16 { int16_t lo, hi; };

    void init(const int16_t* model) {
        base_.init(model);
        for (int b = 0; b < 512; ++b) {
            int v = 0, p3 = 1;
            for (int i = 0; i < 9; ++i) { if ((b >> i) & 1) v += p3; p3 *= 3; }
            b2t_[b] = (uint16_t)v;
        }
        static constexpr float W_LO[7] = {-3.01906f, -2.79053f, -2.41303f, -2.12076f, +3.66773f, -1.14423f, -3.96017f};
        static constexpr float W_HI[7] = {-6.75539f, -7.02236f, -1.48290f, +0.19017f, +2.98935f, -1.97083f, -2.93930f};

        for (int inst = 0; inst < 30; ++inst) {
            int len = (inst >= 26) ? 9 : ((inst >= 18 && inst < 22) ? 7 : 8);
            uint64_t mask = 0ULL; int sorted_sqs[9];
            for (int i = 0; i < len; ++i) { mask |= (1ULL << PAT4_SQS[inst][i]); sorted_sqs[i] = PAT4_SQS[inst][i]; }
            std::sort(sorted_sqs, sorted_sqs + len);
            inst_mask_[inst] = mask;
            int perm[9];
            for (int i = 0; i < len; ++i) { int pos = 0; while (sorted_sqs[pos] != PAT4_SQS[inst][i]) ++pos; perm[i] = pos; }
            int off, sc_idx, fam, mode = 1;
            if (inst < 8)       { off = OFF4_PAT_C24;   sc_idx = SC4_PAT_C24;   fam = 0; mode = 0; }
            else if (inst < 12) { off = OFF4_PAT_EDGE;  sc_idx = SC4_PAT_EDGE;  fam = 1; }
            else if (inst < 14) { off = OFF4_PAT_DIAG8; sc_idx = SC4_PAT_DIAG8; fam = 2; }
            else if (inst < 18) { off = OFF4_PAT_ROW2;  sc_idx = SC4_PAT_ROW2;  fam = 3; }
            else if (inst < 22) { off = OFF4_PAT_DIAG7; sc_idx = SC4_PAT_DIAG7; fam = 4; mode = 2; }
            else if (inst < 26) { off = OFF4_PAT_ROW3;  sc_idx = SC4_PAT_ROW3;  fam = 5; }
            else                { off = OFF4_PAT_C33;   sc_idx = SC4_PAT_C33;   fam = 6; mode = 3; }

            int n_states = (len == 9) ? 19683 : ((len == 7) ? 2187 : 6561);
            eg_lut_[inst].resize(n_states, {0, 0});
            float sc_base = get_q115_scale_v4(model, sc_idx) * 256.0f;
            float sc_lo = sc_base * W_LO[fam], sc_hi = sc_base * W_HI[fam];
            for (int s = 0; s < n_states; ++s) {
                int pext_d[9], tmp = s;
                for (int i = 0; i < len; ++i) { pext_d[i] = tmp % 3; tmp /= 3; }
                uint32_t pk = 0u;
                for (int i = 0; i < len; ++i) pk |= ((uint32_t)pext_d[perm[i]] << (i * 2));
                CanonPat cp = (mode == 0) ? canon_nosym_swap_8_packed(pk)
                            : ((mode == 1) ? canon_pal_swap_8_packed(pk)
                            : ((mode == 2) ? canon_pal_swap_7_packed(pk)
                                           : canon_c3x3_swap_packed(pk)));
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

    int score_fast(uint64_t P, uint64_t O) const override { return base_.score_fast(P, O); }

    bool score_eg_pat(uint64_t P, uint64_t O, int emp, float& out_pat) const override {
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
            while (m) { int sq = ctz64(m); m &= m - 1; idx += ((int)((P >> sq) & 1ULL) + (int)(((O >> sq) & 1ULL) << 1)) * p3; p3 *= 3; }
            sum_lo += (int)eg_lut_[inst][idx].lo; sum_hi += (int)eg_lut_[inst][idx].hi;
        }
#endif
        float t = std::max(0.0f, std::min(1.0f, (float)(emp - 10) * (1.0f / 16.0f)));
        out_pat = ((1.0f - t) * (float)sum_lo + t * (float)sum_hi) * (1.0f / 256.0f);
        return true;
    }

    float eg_sigma_scale() const override { return 0.92f; }

private:
    CpuPatternOrdererV4 base_;
    bool ready_ = false;
    uint16_t b2t_[512] = {0};
    uint64_t inst_mask_[30] = {0};
    std::vector<Pair16> eg_lut_[30];
};

// ============================================================================
// High-Performance 16-Thread YBWC + 64B-4Way TT + AVX-512CD Exact & MPC Solver
// ============================================================================
class ExactEndgameSolverV5 {
public:
    // 16 B lockless slot -> 4 slots = EXACTLY 64 B = 1 cache line!
    // 1<<20 buckets x 64 B = 64.0 MB (100% resident in Ryzen 7945HX3D 96 MB 3D V-Cache!)
    // V18b 2-Move Even-Packed 64-bit meta (exact Othello scores are ALWAYS even -> 7 bits each!):
    //   [0..6]=lo_e (7b), [7..13]=hi_e (7b), [14..20]=m1+1 (7b), [21..27]=m2+1 (7b),
    //   [28..33]=emp (6b), [34..36]=mpc_lvl (3b), [37..40]=cost4 (4b), [41..45]=gen (5b, 1..31),
    //   [46..63]=h2_18bit (18b + 64b h1 = 82-bit total key!)
    struct TTSlot {
        std::atomic<uint64_t> key_xor; // h1 ^ meta
        std::atomic<uint64_t> meta;
    };
    struct alignas(64) TTBucket4 {
        TTSlot e[4];
    };
    static_assert(sizeof(TTBucket4) == 64, "TTBucket4 must be exactly 64 bytes!");

    struct ShallowTTEntry {
        uint64_t P = 0;
        uint64_t O = 0;
        int16_t  lo = -300;
        int16_t  hi =  300;
        int8_t   depth = -1;
        int8_t   best_m = -1;
        uint8_t  gen = 0;
        uint8_t  mpc = 0;
    };
    // 2-way set-associative L2-resident STT: 8192 buckets x 2 ways (slot 0 = depth-preferred, slot 1 = always-replace) = 384 KB/thread!
    static constexpr size_t STT_BUCKETS = 8192;
    static constexpr size_t STT_BMASK   = STT_BUCKETS - 1;
    static constexpr size_t STT_SIZE    = STT_BUCKETS * 2;

    // V17 Depth-Indexed Exact-Key L2-Private Child-TT (2048 x 7 depths = 336 KB/thread in Zen4 1MB L2!)
    // Zero hash collisions, zero atomics, zero cross-CCD snoops!
    struct LocalTTEntry {
        uint64_t P = 0;
        uint64_t O = 0;
        int8_t   lo = -64;
        int8_t   hi =  64;
        uint16_t pad = 0;
        uint32_t gen = 0;
    };
    static_assert(sizeof(LocalTTEntry) == 24, "LocalTTEntry must be 24 bytes!");
    static constexpr size_t LTT_SIZE = 2048;
    static constexpr size_t LTT_MASK = LTT_SIZE - 1;
    static constexpr int LTT_MIN_CHILD_EMP = 6;
    static constexpr int LTT_MAX_CHILD_EMP = 9; // handles parent emp=7..10 (child emp=6..9) -> 192 KB/thread in Zen4 1MB L2!
    static constexpr int LTT_N_DEPTHS = LTT_MAX_CHILD_EMP - LTT_MIN_CHILD_EMP + 1;

    struct NeuralHintEntry {
        uint64_t key = 0;
        int16_t  val_q4 = 0;
        int8_t   best_sq = -1;
        int8_t   sec_sq = -1;
        uint32_t gen = 0;
    };
    static_assert(sizeof(NeuralHintEntry) == 16, "NeuralHintEntry must be 16 bytes!");
    static constexpr size_t NH_SIZE = 16384;
    static constexpr size_t NH_MASK = NH_SIZE - 1;

    struct SolveResult {
        int best_move;
        int exact_score;
        bool completed;
        bool exact_disc;
        uint64_t nodes;
        int mpc_level = 7; // 2=z1.75, 3=z2.05, 7=EXACT
    };

    struct Cand {
        int sq;
        uint64_t nP, nO, om;
        int prio;
        int16_t cv0 = -9999;
    };

    // Lock-free cache-line-aligned YBWC split node (max 64 concurrent splits!)
    static constexpr int MAX_SPLITS = 64;
    struct alignas(64) SplitNode {
        Cand cands[32];
        int n = 0;
        int empties = 0;
        int beta = 0;
        int req_mpc = 7;
        int max_workers = 4;
        uint8_t child_expected = 0; // 0=unknown, 1=ALL, 2=CUT
        std::atomic<int> alpha{-64};
        std::atomic<int> best{-SCORE_INF};
        std::atomic<int> best_m{-1};
        std::atomic<int> next_idx{0};
        std::atomic<int> active_workers{0};
        std::atomic<bool> cutoff{false};
        const std::atomic<bool>* parent_cut = nullptr;
    };

    // Notice: default tt_bits = 20 -> 1<<20 buckets x 4 slots = 4M entries = 64.0 MB (fits 100% in 96MB 3D V-Cache!)
    explicit ExactEndgameSolverV5(size_t /*ignored_old_bits*/ = 20, int num_threads = 16, bool pin_ccd1 = false, int pin_mode = 1)
        : num_threads_(std::max(1, num_threads)), pin_ccd1_(pin_ccd1), pin_mode_(pin_mode) {
        constexpr size_t TT_BITS = 20;
        tt_size_ = 1ULL << TT_BITS;
        tt_mask_ = tt_size_ - 1ULL;
        tt_ = std::make_unique<TTBucket4[]>(tt_size_);
        stt_.resize((size_t)num_threads_);
        ltt_.resize((size_t)num_threads_);
        for (int t = 0; t < num_threads_; ++t) {
            stt_[t].resize(STT_SIZE);
            ltt_[t].resize(LTT_N_DEPTHS * LTT_SIZE);
        }
        t_nodes_ = std::make_unique<PaddedU64[]>((size_t)num_threads_);
        for (int t = 0; t < num_threads_; ++t) t_nodes_[t].val.store(0, std::memory_order_relaxed);
        if (const char* ms_env = std::getenv("OTHELLO_TB_MPC_SIGMA"); ms_env && ms_env[0]) {
            mpc_sigma_override_ = std::max(0.35f, std::min(1.5f, (float)std::atof(ms_env)));
        }
        if (const char* mz_env = std::getenv("OTHELLO_TB_MPC_Z3"); mz_env && mz_env[0]) {
            mpc_z3_override_ = std::max(1.20f, std::min(3.00f, (float)std::atof(mz_env)));
        }
        if (const char* nhs_env = std::getenv("OTHELLO_TB_NH_SIGMA"); nhs_env && nhs_env[0]) {
            nh_sigma_ = std::max(2.50f, std::min(6.00f, (float)std::atof(nhs_env)));
        }
        if (const char* pw_env = std::getenv("OTHELLO_TB_PERSIST_WAKE"); pw_env && pw_env[0]) {
            persist_wake_ = (std::atoi(pw_env) != 0);
        }
        if (const char* ma_env = std::getenv("OTHELLO_TB_MPC_ANYTIME24"); ma_env && ma_env[0]) {
            mpc_anytime_24_ = (std::atoi(ma_env) != 0);
        }
        if (const char* ma23_env = std::getenv("OTHELLO_MPC_ANYTIME23"); ma23_env && ma23_env[0]) {
            mpc_anytime_23_ = (std::atoi(ma23_env) != 0);
        } else if (const char* ma23_tb = std::getenv("OTHELLO_TB_MPC_ANYTIME23"); ma23_tb && ma23_tb[0]) {
            mpc_anytime_23_ = (std::atoi(ma23_tb) != 0);
        }
        update_inner_mpc_margins();
        othello_v6::edge_corner_stab_lut();
        othello_v6::sq_adj_mask_lut();
        flip_ray_lut_v9();
        nh_tt_.resize(NH_SIZE);
        clear_tt();
        start_workers();
    }

    void set_mpc_anytime_23(bool v) { mpc_anytime_23_ = v; }

    void abort_now() {
        time_up_.store(true, std::memory_order_relaxed);
        stop_flag_.store(true, std::memory_order_relaxed);
    }

    ~ExactEndgameSolverV5() { stop_workers(); }
    ExactEndgameSolverV5(const ExactEndgameSolverV5&) = delete;
    ExactEndgameSolverV5& operator=(const ExactEndgameSolverV5&) = delete;

    void set_pattern_orderer(const IPatternOrdererV4* ord) {
        orderer_ = ord;
        orderer_v5_ = dynamic_cast<const IPatternOrdererV5*>(ord);
        update_inner_mpc_margins();
    }

    void set_gpu_root_priors(bool en, const float* p64 = nullptr, const float* child_v64 = nullptr) {
        use_gpu_root_ = en;
        use_gpu_child_v_ = (en && child_v64 != nullptr);
        if (en && p64) {
            for (int i = 0; i < 64; ++i) gpu_root_priors_[i] = p64[i];
        }
        if (use_gpu_child_v_) {
            for (int i = 0; i < 64; ++i) gpu_child_vals_[i] = child_v64[i];
        }
    }

    // V11 Phase 2: Lockless Read-Only GPU-Seeded Top-Tree NeuralHintTT (256 KB in 3D V-Cache!)
    void clear_neural_hints() {
        nh_gen_++;
        if (nh_gen_ == 0) {
            for (auto& e : nh_tt_) e.gen = 0;
            nh_gen_ = 1;
        }
        nh_active_ = false;
    }
    void set_neural_hints_active(bool en) { nh_active_ = en; }
    inline bool has_neural_hint(uint64_t P, uint64_t O) const {
        uint64_t h = hash_pos(P, O);
        const auto& e = nh_tt_[h & NH_MASK];
        return (e.gen == nh_gen_ && e.key == h);
    }
    inline void insert_neural_hint(uint64_t P, uint64_t O, float v_disc, int best_sq, int sec_sq) {
        uint64_t h = hash_pos(P, O);
        int q4 = std::max(-256, std::min(256, (int)std::lround(v_disc * 4.0f)));
        nh_tt_[h & NH_MASK] = {h, (int16_t)q4, (int8_t)best_sq, (int8_t)sec_sq, nh_gen_};
    }
    inline bool probe_neural_hint(uint64_t P, uint64_t O, int16_t& val_q4, int8_t& best_sq, int8_t& sec_sq) const {
        uint64_t h = hash_pos(P, O);
        const auto& e = nh_tt_[h & NH_MASK];
        if (e.gen == nh_gen_ && e.key == h) {
            val_q4 = e.val_q4; best_sq = e.best_sq; sec_sq = e.sec_sq;
            return true;
        }
        return false;
    }

    void clear_tt() {
        for (size_t i = 0; i < tt_size_; ++i) {
            for (int s = 0; s < 4; ++s) tt_[i].e[s].meta.store(0, std::memory_order_relaxed);
        }
        gen_ = 1;
        sgen_++;
        if (sgen_ == 0) {
            for (auto& tab : stt_) for (auto& e : tab) e.gen = 0;
            sgen_ = 1;
        }
        ltt_gen_++;
        if (ltt_gen_ == 0) {
            for (auto& tab : ltt_) for (auto& e : tab) e.gen = 0;
            ltt_gen_ = 1;
        }
    }

    // Read-only lockless TT probe for MCTS / hetero synergy (requested by search-eng #9)
    bool probe_tt_bounds(uint64_t P, uint64_t O, int min_mpc_lvl, int& out_lo, int& out_hi, int& out_best_m) const {
        size_t idx; uint64_t h1; uint32_t h2;
        return tt_probe_4way(P, O, idx, h1, h2, out_lo, out_hi, out_best_m, min_mpc_lvl);
    }

    void new_search() {
        gen_ = (uint8_t)((gen_ >= 31) ? 1 : (gen_ + 1));
        sgen_++;
        if (sgen_ == 0) {
            for (auto& tab : stt_) for (auto& e : tab) e.gen = 0;
            sgen_ = 1;
        }
    }

    bool solve_shallow_exact(uint64_t P, uint64_t O, int& out_score, int& out_move, double max_ms = 0.5) {
        cur_mpc_lvl_ = 7;
        stop_flag_.store(false, std::memory_order_relaxed);
        deadline_ = std::chrono::steady_clock::now() +
                    std::chrono::microseconds((int64_t)(max_ms * 1000.0));
        uint64_t moves = othello_v6::legal_moves_v6(P, O);
        if (!moves) {
            if (!othello_v6::legal_moves_v6(O, P)) { out_move = -1; out_score = final_score(P, O); return true; }
            int om = -1, os = 0;
            bool ok = solve_shallow_exact(O, P, os, om, max_ms);
            out_move = -1; out_score = -os;
            return ok;
        }
        int empties = 64 - popcnt64(P | O);
        uint64_t local_nodes = 0;
        int bm = ctz64(moves);
        int sc = solve_root_seq(P, O, -64, 64, empties, -1, 0, local_nodes, bm, false);
        if (stop_flag_.load(std::memory_order_relaxed)) return false;
        out_score = sc; out_move = bm;
        return true;
    }

    // Even-aligned helpers: every exact Othello score is strictly EVEN (-64, -62, ..., 64)!
    static inline int even_ceil(int x)  { return (x >= 0) ? ((x + 1) & ~1) : -((-x) & ~1); }
    static inline int even_floor(int x) { return (x >= 0) ? (x & ~1)       : -(((-x) + 1) & ~1); }

    // Calibrated Multi-Depth Iterative MPC Widening Solver (emp = 15..30, EXACT up to emp <= 25!)
    // Optional allowed_moves restricts root candidates (e.g. Top-3 MCTS verification at emp=28..30) w/ zero root-TT pollution!
    // Optional z_override (> 0) overrides the active MPC z-threshold cleanly with RAII restoration & zero TT level corruption.
    SolveResult solve_mpc(uint64_t P, uint64_t O, double max_ms, int hint_score = 0, int hint_move = -1,
                          int min_mpc_lvl = 2, int max_mpc_lvl = 7, uint64_t allowed_moves = ~0ULL,
                          float z_override = -1.0f) {
        struct ScopedRootMask {
            uint64_t& dst; uint64_t prev;
            ~ScopedRootMask() { dst = prev; }
        } root_mask_guard{root_allowed_moves_, root_allowed_moves_};
        struct ScopedZOverride {
            float& dst; float prev;
            ~ScopedZOverride() { dst = prev; }
        } z_guard{mpc_z_call_override_, mpc_z_call_override_};
        if (z_override > 0.0f) {
            mpc_z_call_override_ = std::max(1.30f, std::min(2.80f, z_override));
        }

        stop_flag_.store(false, std::memory_order_relaxed);
        const auto t_start = std::chrono::steady_clock::now();
        const auto orig_deadline = t_start + std::chrono::microseconds((int64_t)(max_ms * 1000.0));
        deadline_ = orig_deadline;

        uint64_t moves = othello_v6::legal_moves_v6(P, O);
        if (moves == 0ULL) {
            uint64_t omoves = othello_v6::legal_moves_v6(O, P);
            if (omoves == 0ULL) return {-1, final_score(P, O), true, true, 1, 7};
            SolveResult r = solve_mpc(O, P, max_ms, -hint_score, -1, min_mpc_lvl, max_mpc_lvl, ~0ULL, z_override);
            return {-1, -r.exact_score, r.completed, r.exact_disc, r.nodes, r.mpc_level};
        }

        int empties = 64 - popcnt64(P | O);
        if (empties <= 17) {
            return solve(P, O, max_ms, hint_score, hint_move, allowed_moves);
        }

        // V42 Persistent-Wake Session: 1 wake on entry, atomic win_epoch_ spin across all MTD(f) windows, RAII park on exit!
        ScopedWorkerSession worker_session(*this, persist_wake_ && empties >= 13 && num_threads_ > 1);

        uint64_t eff_moves = (allowed_moves != ~0ULL && (moves & allowed_moves)) ? (moves & allowed_moves) : moves;
        root_allowed_moves_ = (eff_moves != moves) ? eff_moves : ~0ULL;

        uint64_t total_nodes = 0;
        int best_m = (hint_move >= 0 && ((eff_moves >> hint_move) & 1ULL)) ? hint_move : ctz64(eff_moves);
        int best_sc = even_floor(hint_score);
        // If caller passed no score hint (0), do a 0.05us d0 sign check so losing positions test (-1,0) FIRST (saving a full ALL-node (0,1) sweep!)
        if (hint_score == 0 && empties >= 18) {
            int s0 = eval_eg_mpc_q4(P, O, empties, moves);
            if (s0 <= -12) best_sc = -2;
        }
        int best_lvl = 0;
        bool any_completed = false;
        bool any_exact_disc = false;
        int lvl1_loss_hint = 0;       // V18e/V28: prior-level loss estimate (seeds sharp MTD(f) aspiration!)
        bool lvl1_proved_draw = false; // V18e: if lvl=1 proved draw, test (-1,0) CUT-node first at lvl=3!

        // V19/V28 Multi-Stage Progressive Anytime Ladder:
        //  - emp >= 26: lvl=1 (~3ms warmup) -> lvl=2 (z=1.80, Egaroucid MPC_93 anytime floor!) -> lvl=3 (z=2.22 upgrade)
        //  - emp 24..25: lvl=1 (~3ms warmup) -> lvl=3 (z=2.22) -> lvl=7 (emp<=25)
        //  - emp == 23: lvl=2 (WDL warmup) -> lvl=3 -> lvl=7
        //  - emp 18..22 (max=7): fast lvl=3 (~0.3-1.0ms warmup + safe loss fallback!) -> lvl=7 exact (ZERO 0-visit MCTS fallbacks!)
        static constexpr int LEVELS[4] = {1, 2, 3, 7};
        int start_i = (empties >= 24) ? 0
                    : ((empties == 23) ? 1
                    : ((empties >= 18 && max_mpc_lvl >= 3 && min_mpc_lvl <= 3) ? 2
                    : ((min_mpc_lvl <= 1) ? 0 : ((min_mpc_lvl == 2) ? 1 : ((min_mpc_lvl == 3) ? 2 : 3)))));
        for (int li = start_i; li < 4; ++li) {
            int lvl = LEVELS[li];
            if (lvl > max_mpc_lvl) break;
            // Skip lvl=2 at emp=24..25 unless mpc_anytime_24_/23_ is enabled (keeps lvl=2 z=1.78 anytime floor when lvl=3 times out!);
            // at emp>=26 run lvl=2 anytime floor when min_mpc_lvl<=2 or mpc_anytime_24_/23_!
            if (lvl == 2 && max_mpc_lvl >= 3 && empties <= 25 && empties != 23 && !((mpc_anytime_24_ || mpc_anytime_23_) && empties >= 24)) continue;
            if (lvl == 2 && min_mpc_lvl >= 3 && empties >= 26 && !(mpc_anytime_24_ || mpc_anytime_23_)) continue;
            if (lvl == 7 && empties > 25) break;
            if (std::chrono::steady_clock::now() >= orig_deadline) break;
            // Enforce lvl>=3 quality floor at emp<=25 unless mpc_anytime_24_ (emp>=24) or mpc_anytime_23_ (emp>=23) allows lvl=2 anytime fallback!
            const int eff_min_lvl = ((mpc_anytime_23_ && empties >= 23) || (mpc_anytime_24_ && empties >= 24))
                                    ? std::min(min_mpc_lvl, 2)
                                    : ((empties <= 25 && max_mpc_lvl >= 3) ? std::max(min_mpc_lvl, 3) : min_mpc_lvl);
            const bool meets_min = (lvl >= eff_min_lvl);

            // Give lvl=1 WDL pass full deadline so it always finishes finding best_m; only cap optional extra losing-bracket probes!
            deadline_ = orig_deadline;
            stop_flag_.store(false, std::memory_order_relaxed);

            cur_mpc_lvl_ = lvl;
            int low = -64, high = 64; // Always strictly EVEN!
            int cur_m = best_m;
            bool wdl_ok = false;
            bool has_fail_high = false;

            // V19: At lvl=2/3 with clear prior-level loss (<= -6), probe beta = lvl1_loss_hint + 2 FIRST!
            // If it fails low, we prove LOSS AND tighten high <= lvl1_loss_hint in ONE window (skipping wasted (-1,0)!)
            if (meets_min && (lvl == 2 || lvl == 3) && empties >= 24 && lvl1_loss_hint <= -6) {
                int pb0 = std::min(-2, even_floor(lvl1_loss_hint + 2));
                int wm = cur_m;
                int vp = run_ybwc_window(P, O, pb0 - 1, pb0, empties, cur_m, total_nodes, wm);
                if (stop_flag_.load(std::memory_order_relaxed)) break;
                if (vp < pb0) {
                    high = std::min(pb0 - 2, even_floor(vp));
                    cur_m = wm;
                } else {
                    low = std::max(pb0, even_ceil(vp));
                    cur_m = wm; has_fail_high = true;
                    // Unexpected fail-high above loss estimate -> verify WDL cleanly via (-1,0)
                    int v0 = run_ybwc_window(P, O, -1, 0, empties, cur_m, total_nodes, wm);
                    if (stop_flag_.load(std::memory_order_relaxed)) {
                        if (has_fail_high && (high - low <= 6)) { best_m = cur_m; best_sc = low; best_lvl = lvl; any_completed = true; any_exact_disc = false; }
                        break;
                    }
                    if (v0 < 0) {
                        high = std::min(-2, even_floor(v0));
                        if (high < low) { low = -64; has_fail_high = false; }
                    } else {
                        low = std::max(0, even_ceil(v0));
                        cur_m = wm; wdl_ok = true;
                        if (low == 0) {
                            int v1 = run_ybwc_window(P, O, 0, 1, empties, cur_m, total_nodes, wm);
                            if (stop_flag_.load(std::memory_order_relaxed)) {
                                best_m = cur_m; best_sc = 0; best_lvl = lvl; any_completed = true; any_exact_disc = false;
                                break;
                            }
                            if (v1 < 1) {
                                best_m = cur_m; best_sc = 0; best_lvl = lvl; any_completed = true; any_exact_disc = true;
                                lvl1_proved_draw = true;
                                continue;
                            }
                            low = std::max(2, even_ceil(v1));
                            cur_m = wm;
                        }
                    }
                }
            } else if (best_sc >= 0 && !(meets_min && (lvl == 2 || lvl == 3) && lvl1_proved_draw)) {
                int wm = cur_m;
                // Test S >= 2 vs S <= 0 (NWS window (0, 1))
                int v1 = run_ybwc_window(P, O, 0, 1, empties, cur_m, total_nodes, wm);
                if (stop_flag_.load(std::memory_order_relaxed)) {
                    if (!meets_min && lvl == 1) { stop_flag_.store(false, std::memory_order_relaxed); continue; }
                    break;
                }
                if (v1 >= 1) {
                    low = std::max(2, even_ceil(v1));
                    cur_m = wm; wdl_ok = true; has_fail_high = true;
                } else {
                    high = std::min(0, even_floor(v1));
                    if (high == 0) {
                        // Test S >= 0 vs S <= -2 (NWS window (-1, 0))
                        int v0 = run_ybwc_window(P, O, -1, 0, empties, cur_m, total_nodes, wm);
                        if (stop_flag_.load(std::memory_order_relaxed)) {
                            if (!meets_min && lvl == 1) { stop_flag_.store(false, std::memory_order_relaxed); continue; }
                            break;
                        }
                        if (v0 >= 0) {
                            best_m = wm; best_sc = 0;
                            if (lvl <= 2) lvl1_proved_draw = true;
                            if (meets_min) { best_lvl = lvl; any_completed = true; any_exact_disc = true; }
                            if (lvl == 7) break;
                            continue;
                        }
                        high = std::min(-2, even_floor(v0));
                        cur_m = wm;
                    }
                }
            } else {
                int wm = cur_m;
                int v0 = run_ybwc_window(P, O, -1, 0, empties, cur_m, total_nodes, wm);
                if (stop_flag_.load(std::memory_order_relaxed)) {
                    if (!meets_min && lvl == 1) { stop_flag_.store(false, std::memory_order_relaxed); continue; }
                    break;
                }
                if (v0 < 0) {
                    high = std::min(-2, even_floor(v0));
                    cur_m = wm;
                } else {
                    low = std::max(0, even_ceil(v0));
                    cur_m = wm; wdl_ok = true; has_fail_high = true;
                    if (low == 0) {
                        int v1 = run_ybwc_window(P, O, 0, 1, empties, cur_m, total_nodes, wm);
                        if (stop_flag_.load(std::memory_order_relaxed)) {
                            if (!meets_min && lvl == 1) {
                                best_m = cur_m; best_sc = 0; lvl1_proved_draw = true;
                                stop_flag_.store(false, std::memory_order_relaxed);
                                continue;
                            }
                            // Already proved S >= 0 with verified lvl>=3 move cur_m -> keep it!
                            if (meets_min) { best_m = cur_m; best_sc = 0; best_lvl = lvl; any_completed = true; any_exact_disc = false; }
                            break;
                        }
                        if (v1 < 1) {
                            best_m = cur_m; best_sc = 0;
                            if (lvl <= 2) lvl1_proved_draw = true;
                            if (meets_min) { best_lvl = lvl; any_completed = true; any_exact_disc = true; }
                            if (lvl == 7) break;
                            continue;
                        }
                        low = std::max(2, even_ceil(v1));
                        cur_m = wm;
                    }
                }
            }

            // Warmup-only lvl=1/2 when min_mpc_lvl >= 3: WDL+bracket warms PV+TT, jump straight to lvl=3!
            if (!meets_min && lvl <= 2) {
                // V22: If lvl=1 proved a LOSS at emp>=24, quick bracket (max 2 probes within 12% budget) to seed lvl1_loss_hint + best_m!
                auto now_t = std::chrono::steady_clock::now();
                auto brk_dl = t_start + std::chrono::microseconds((int64_t)(max_ms * 120.0));
                auto min_left_t = orig_deadline - std::chrono::microseconds((int64_t)(max_ms * 450.0));
                if (now_t < min_left_t) {
                    auto grace_dl = now_t + std::chrono::microseconds((int64_t)(max_ms * 50.0));
                    if (grace_dl > brk_dl) brk_dl = grace_dl;
                }
                if (brk_dl > orig_deadline) brk_dl = orig_deadline;
                if (lvl == 1 && empties >= 24 && !wdl_ok && high <= -2 && now_t < brk_dl) {
                    deadline_ = brk_dl;
                    uint64_t est_n = 0;
                    const int est_d = 4 - (empties & 1); // parity-matched: 4 for even, 3 for odd!
                    int est_q4 = shallow_mpc_ab(P, O, -260, 260, est_d, empties, false, 0, est_n, nullptr, moves, est_d >= 4);
                    if (empties & 1) est_q4 -= 7;
                    total_nodes += est_n;
                    int g1 = std::max(-62, std::min(high, even_floor(floor_div4(est_q4 + 2)) - ((empties >= 25) ? 6 : 4)));
                    for (int p_it = 0; p_it < 2 && low < high && (high - low) > 4; ++p_it) {
                        if (std::chrono::steady_clock::now() >= deadline_) break;
                        int pb = std::max(low + 2, std::min(high, g1));
                        if (pb & 1) pb++;
                        int dm = cur_m;
                        int dv = run_ybwc_window(P, O, pb - 1, pb, empties, dm, total_nodes, dm);
                        if (stop_flag_.load(std::memory_order_relaxed)) break;
                        if (dv >= pb) {
                            low = std::max(pb, even_ceil(dv));
                            if (dm >= 0) cur_m = dm;
                            g1 = even_floor((low + high + 2) / 2);
                        } else {
                            high = std::min(pb - 2, even_floor(dv));
                            g1 = (low > -64) ? even_floor((low + high + 2) / 2) : std::max(-62, high - 10);
                        }
                    }
                    deadline_ = orig_deadline;
                    stop_flag_.store(false, std::memory_order_relaxed);
                    if (low > -64) lvl1_loss_hint = even_floor((low + high) / 2);
                    else if (high <= -6) lvl1_loss_hint = std::max(-62, high - 4);
                }
                best_m = cur_m;
                best_sc = (low > -64 && high < 64) ? even_floor((low + high) / 2)
                        : (wdl_ok ? std::max(low, best_sc) : std::min(high, best_sc));
                continue;
            }
            if (empties <= 22 && lvl == 2 && wdl_ok && low >= 2) {
                best_m = cur_m; best_sc = low;
                if (meets_min) { best_lvl = lvl; any_completed = true; }
                continue;
            }
            // V19/V28 emp=18..22 Exact Accelerator (when max_mpc_lvl==7):
            //  - On lvl=3 WIN: save verified lvl=3 WIN fallback and jump STRAIGHT to lvl=7 exact!
            //  - On lvl=3 LOSS: stop MTD(f) as soon as bracketed within <=4d (saves safe lvl=3 fallback AND seeds lvl=7 loss_hint!)
            if (empties >= 18 && empties <= 22 && lvl == 3 && max_mpc_lvl >= 7 && wdl_ok && low >= 2) {
                best_m = cur_m; best_sc = low;
                if (meets_min) { best_lvl = lvl; any_completed = true; any_exact_disc = false; }
                continue;
            }
            // V19/V46/V62 Anytime lvl=2 WIN -> save lvl=2 WIN fallback and upgrade straight to lvl=3!
            if ((empties >= 26 || (mpc_anytime_23_ && empties >= 23) || (mpc_anytime_24_ && empties >= 24)) && lvl == 2 && wdl_ok && low >= 2) {
                best_m = cur_m; best_sc = low;
                if (meets_min) { best_lvl = 2; any_completed = true; any_exact_disc = false; }
                continue;
            }
            // WDL Early-Exit on emp >= 24: once lvl>=3 proves a WIN (low >= 2), lock in the win!
            if (empties >= 24 && lvl >= 3 && wdl_ok && low >= 2) {
                best_m = cur_m; best_sc = low; best_lvl = lvl; any_completed = true; any_exact_disc = false;
                break;
            }

            // Even-aligned MTD(f): use sharp prior-level loss_hint aspiration when available, else fast parity-matched CUT-node jump!
            int g = best_sc;
            if (low == -64 && high <= -2 && lvl1_loss_hint <= -2) {
                int loff = (empties >= 26) ? 6 : ((empties >= 25) ? 4 : 2);
                g = std::max(-62, std::min(high, std::min(lvl1_loss_hint - loff, high - 2)));
            } else if (has_fail_high && low <= -4 && high == -2 && (high - low) >= 8 && lvl1_loss_hint <= -4) {
                g = std::min(high, std::max(low + 2, low + 4));
            } else if ((low == -64 && high <= -2) || (high == 64 && low >= 2)) {
                uint64_t est_n = 0;
                const int est_d = (empties >= 22) ? (4 - (empties & 1)) : 3;
                int est_q4 = shallow_mpc_ab(P, O, -260, 260, est_d, empties, false, 0, est_n, nullptr, moves, est_d >= 4);
                if (est_d & 1) est_q4 -= 7;
                total_nodes += est_n;
                if (!stop_flag_.load(std::memory_order_relaxed)) {
                    int est_d_val = even_floor(floor_div4(est_q4 + 2));
                    if (low == -64) g = std::max(-62, std::min(high, est_d_val - ((empties >= 25) ? 6 : 4)));
                    else            g = std::max(low + 2, std::min(64, est_d_val));
                }
            }
            g = even_floor(std::max(low + 2, std::min(high, g)));
            bool finished_disc = true;
            // Fast anytime bracketing (stop within <=4..6d with proved fail-high move!):
            //  - emp >= 27 lvl=2 -> lvl=3 (gap <= 6)
            //  - emp == 26 lvl=2 -> lvl=3 (gap <= 4), emp >= 26 lvl=3 loss (gap <= 4), emp 18..22 lvl=3 -> lvl=7 (gap <= 4)
            const int early_gap = (empties >= 27 && lvl == 2 && max_mpc_lvl >= 3) ? 6
                                : (((empties >= 26 && lvl == 3) ||
                                    ((empties == 26 ||
                                      (mpc_anytime_23_ && empties >= 23 && (wdl_ok || high <= -2)) ||
                                      (mpc_anytime_24_ && empties >= 24 && wdl_ok)) && lvl == 2 && max_mpc_lvl >= 3) ||
                                    (empties >= 18 && empties <= 22 && lvl == 3 && max_mpc_lvl >= 7)) ? 4 : 0);
            while (low < high) {
                if (early_gap > 0 && has_fail_high && (high - low <= early_gap)) break;
                if (std::chrono::steady_clock::now() >= deadline_) { finished_disc = false; break; }
                int beta = std::max(low + 2, std::min(high, g));
                if (beta & 1) beta++;
                int cm = cur_m;
                int v = run_ybwc_window(P, O, beta - 1, beta, empties, cm, total_nodes, cm);
                if (stop_flag_.load(std::memory_order_relaxed)) { finished_disc = false; break; }
                if (v < beta) {
                    high = std::min(beta - 2, even_floor(v));
                    if (low > -64) g = even_floor((low + high + 2) / 2);
                    else           g = std::max(-62, high - ((empties >= 26) ? 8 : 6));
                } else {
                    low = std::max(beta, even_ceil(v));
                    has_fail_high = true;
                    if (cm >= 0) cur_m = cm;
                    if (high < 64) {
                        // Avoid bisecting far away from known prior-level loss_hint (e.g. [-24,-2] -> step to -20 instead of -12!)
                        if ((lvl == 2 || lvl == 3) && lvl1_loss_hint <= -4 && (high - low) > 6 && lvl1_loss_hint >= low && lvl1_loss_hint < high) {
                            g = std::min(high, std::max(low + 2, lvl1_loss_hint + 2));
                        } else {
                            g = even_floor((low + high + 2) / 2);
                        }
                    } else {
                        g = std::min(62, low + 6);
                    }
                }
            }

            if (finished_disc) {
                best_m = cur_m; best_sc = (low == high) ? low : even_floor((low + high) / 2);
                if ((lvl == 2 && (empties >= 24 || (mpc_anytime_23_ && empties >= 23)) && high <= -2) ||
                    (lvl == 3 && empties <= 22 && high <= -2)) {
                    lvl1_loss_hint = best_sc;
                }
                if (meets_min) { best_lvl = lvl; any_completed = true; any_exact_disc = (low == high); }
                if (lvl == 7) break;
            } else if (wdl_ok && low >= 0) {
                best_m = cur_m; best_sc = low;
                if (meets_min) { best_lvl = lvl; any_completed = true; any_exact_disc = false; }
                break;
            } else if (has_fail_high && (high - low <= ((any_completed) ? 2 : ((!wdl_ok && high <= -2 && lvl == 2 && empties <= 25) ? ((mpc_anytime_23_ && empties >= 23) ? 4 : 2) : 6)))) {
                best_m = cur_m; best_sc = low;
                if (meets_min) { best_lvl = lvl; any_completed = true; any_exact_disc = false; }
                break;
            } else {
                break;
            }
        }
        cur_mpc_lvl_ = 7;
        return {best_m, best_sc, any_completed, any_exact_disc, total_nodes, best_lvl};
    }

    // V24 Bimodal-Fork Top-2/3 Terminal MPC Solver (emp=28..30, zero root-TT pollution, nh_active=false!)
    // Strictly restricts root search to (legal(P,O) & allowed_mask) at z_target (e.g. 1.85) without polluting shared TT.
    SolveResult solve_fork_mpc(uint64_t P, uint64_t O, uint64_t allowed_mask,
                               float z_target, double max_ms,
                               int hint_score = 0, int hint_move = -1) {
        uint64_t moves = othello_v6::legal_moves_v6(P, O);
        uint64_t valid_mask = moves & allowed_mask;
        if (!valid_mask || max_ms <= 0.1) return {-1, 0, false, false, 0, 0};
        if ((valid_mask & (valid_mask - 1ULL)) == 0ULL) {
            return {ctz64(valid_mask), hint_score, true, false, 0, 2};
        }
        struct ScopedNhOff {
            bool& dst; bool prev;
            ~ScopedNhOff() { dst = prev; }
        } nh_guard{nh_active_, nh_active_};
        nh_active_ = false; // Strictly disable 0-ply static neural cuts during fork verification!

        float zc = std::max(1.30f, std::min(2.80f, z_target));
        int min_l = (zc >= 2.15f) ? 3 : ((zc >= 1.80f) ? 2 : 1);
        int max_l = (zc >= 1.80f) ? 3 : 1;
        SolveResult r = solve_mpc(P, O, max_ms, hint_score, hint_move, min_l, max_l, valid_mask, zc);
        if (r.completed && (r.best_move < 0 || !((valid_mask >> r.best_move) & 1ULL))) {
            r.completed = false;
        }
        return r;
    }

    SolveResult solve(uint64_t P, uint64_t O, double max_ms, int hint_score = 0, int hint_move = -1,
                      uint64_t allowed_moves = ~0ULL) {
        struct ScopedRootMask {
            uint64_t& dst; uint64_t prev;
            ~ScopedRootMask() { dst = prev; }
        } root_mask_guard{root_allowed_moves_, root_allowed_moves_};

        cur_mpc_lvl_ = 7;
        stop_flag_.store(false, std::memory_order_relaxed);
        deadline_ = std::chrono::steady_clock::now() +
                    std::chrono::microseconds((int64_t)(max_ms * 1000.0));

        uint64_t moves = othello_v6::legal_moves_v6(P, O);
        if (moves == 0ULL) {
            uint64_t omoves = othello_v6::legal_moves_v6(O, P);
            if (omoves == 0ULL) return {-1, final_score(P, O), true, true, 1, 7};
            SolveResult r = solve(O, P, max_ms, -hint_score, -1, ~0ULL);
            return {-1, -r.exact_score, r.completed, r.exact_disc, r.nodes, 7};
        }

        uint64_t eff_moves = (allowed_moves != ~0ULL && (moves & allowed_moves)) ? (moves & allowed_moves) : moves;
        root_allowed_moves_ = (eff_moves != moves) ? eff_moves : ~0ULL;

        int empties = 64 - popcnt64(P | O);
        uint64_t total_nodes = 0;
        int best_m = (hint_move >= 0 && ((eff_moves >> hint_move) & 1ULL)) ? hint_move : ctz64(eff_moves);

        if (empties <= 12) {
            int low = -64, high = 64;
            int g = even_floor(std::max(-62, std::min(64, hint_score)));
            while (low < high) {
                int beta = std::max(low + 2, std::min(high, g));
                if (beta & 1) beta++;
                int cm = best_m;
                int v = solve_root_seq(P, O, beta - 1, beta, empties, cm, 0, total_nodes, cm, false);
                if (stop_flag_.load(std::memory_order_relaxed)) {
                    return {best_m, g, false, false, total_nodes, 7};
                }
                if (v < beta) {
                    high = std::min(beta - 2, even_floor(v));
                    g = (high - low > 8) ? even_floor((low + high + 2) / 2) : high;
                } else {
                    low = std::max(beta, even_ceil(v));
                    if (cm >= 0) best_m = cm;
                    g = (high - low > 8) ? even_floor((low + high + 2) / 2) : (low + 2);
                }
            }
            return {best_m, low, true, true, total_nodes, 7};
        }

        // Strict even-aligned WDL search: (0, 1) -> S>=2 vs S<=0; (-1, 0) -> S>=0 vs S<=-2
        ScopedWorkerSession worker_session(*this, persist_wake_ && empties >= 13 && num_threads_ > 1);
        int low = -64, high = 64;
        bool wdl_win_or_draw = false;
        if (hint_score >= 0) {
            int wm = best_m;
            int v1 = run_ybwc_window(P, O, 0, 1, empties, best_m, total_nodes, wm);
            if (stop_flag_.load(std::memory_order_relaxed)) return {best_m, hint_score, false, false, total_nodes, 7};
            if (v1 >= 1) {
                low = std::max(2, even_ceil(v1));
                best_m = wm; wdl_win_or_draw = true;
            } else {
                high = std::min(0, even_floor(v1));
                if (high == 0) {
                    int v0 = run_ybwc_window(P, O, -1, 0, empties, best_m, total_nodes, wm);
                    if (stop_flag_.load(std::memory_order_relaxed)) return {best_m, hint_score, false, false, total_nodes, 7};
                    if (v0 >= 0) return {wm, 0, true, true, total_nodes, 7};
                    high = std::min(-2, even_floor(v0));
                    best_m = wm;
                }
            }
        } else {
            int wm = best_m;
            int v0 = run_ybwc_window(P, O, -1, 0, empties, best_m, total_nodes, wm);
            if (stop_flag_.load(std::memory_order_relaxed)) return {best_m, hint_score, false, false, total_nodes, 7};
            if (v0 < 0) {
                high = std::min(-2, even_floor(v0));
                best_m = wm;
            } else {
                low = std::max(0, even_ceil(v0));
                best_m = wm; wdl_win_or_draw = true;
                if (low == 0) {
                    int v1 = run_ybwc_window(P, O, 0, 1, empties, best_m, total_nodes, wm);
                    if (stop_flag_.load(std::memory_order_relaxed)) return {best_m, low, true, false, total_nodes, 7};
                    if (v1 < 1) return {best_m, 0, true, true, total_nodes, 7};
                    low = std::max(2, even_ceil(v1));
                    best_m = wm;
                }
            }
        }

        int g = even_floor(std::max(low + 2, std::min(high, hint_score)));
        // V28: On proved LOSS (low==-64, high<=-2) at emp>=13, jump directly to 0.03ms d=3 OLS5 estimate
        // instead of wasting fail-low windows stepping blindly from 0 -> -2 -> -8 -> -14!
        if (low == -64 && high <= -2 && empties >= 13 && (hint_score >= -2 || hint_score == 0)) {
            uint64_t est_n = 0;
            int est_q4 = shallow_mpc_ab(P, O, -260, 260, 3, empties, false, 0, est_n, nullptr, eff_moves, false);
            total_nodes += est_n;
            if (!stop_flag_.load(std::memory_order_relaxed)) {
                int est_d = even_floor(floor_div4(est_q4 + 2)) - 4;
                g = even_floor(std::max(low + 2, std::min(high, est_d)));
            }
        }
        bool has_fail_high = wdl_win_or_draw;
        // V28: At emp<=16 require <=2d gap on timeout (prevents G8 emp=14 returning -14 vs -10 in 0.7ms!).
        const int max_keep_gap = (empties <= 16) ? 2 : 6;

        while (low < high) {
            if (std::chrono::steady_clock::now() >= deadline_) {
                bool keep = wdl_win_or_draw || (has_fail_high && (high - low <= max_keep_gap));
                return {best_m, keep ? low : g, keep, false, total_nodes, 7};
            }
            int beta = std::max(low + 2, std::min(high, g));
            if (beta & 1) beta++;
            int cm = best_m;
            int v = run_ybwc_window(P, O, beta - 1, beta, empties, cm, total_nodes, cm);
            if (stop_flag_.load(std::memory_order_relaxed)) {
                bool keep = wdl_win_or_draw || (has_fail_high && (high - low <= max_keep_gap));
                return {best_m, keep ? low : g, keep, false, total_nodes, 7};
            }
            if (v < beta) {
                high = std::min(beta - 2, even_floor(v));
                g = (low > -64) ? even_floor((low + high + 2) / 2)
                                : std::max(-62, high - 6);
            } else {
                low = std::max(beta, even_ceil(v));
                has_fail_high = true;
                if (cm >= 0) best_m = cm;
                g = (high < 64) ? even_floor((low + high + 2) / 2)
                                : std::min(62, low + 6);
            }
        }
        return {best_m, low, true, true, total_nodes, 7};
    }

    // Diagnostic helper: measure shallow_mpc_ab(depth) vs true score for sigma calibration!
    int debug_shallow_eval_q4(uint64_t P, uint64_t O, int depth, int emp) {
        stop_flag_.store(false, std::memory_order_relaxed);
        deadline_ = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        uint64_t n = 0;
        return shallow_mpc_ab(P, O, -260, 260, depth, emp, false, 0, n, nullptr, ~0ULL, false);
    }

private:
    struct alignas(64) PaddedU64 {
        std::atomic<uint64_t> val{0};
    };

    // Egaroucid 8.0.0 / Edax stability cutoff thresholds indexed by n_discs (0..64)
    static constexpr int STABILITY_THR_NWS[65] = {
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 64, 64, 64, 64, 64, 64, 64,
        64, 62, 62, 60, 60, 58, 58, 56,
        56, 54, 54, 52, 52, 50, 50, 48,
        48, 46, 44, 42, 40, 38, 36, 34,
        32, 30, 28, 26, 24, 22, 20, 16,
        14, 12, 10,  8,  6, 99, 99, 99,
        99
    };

    // True 1-empty isolated hole bitboard (Edax/Egaroucid empty1_bb)
    static inline uint64_t empty1_bb(uint64_t P, uint64_t O) {
        uint64_t bn = ~(P | O);
        uint64_t t0 = (bn & 0x7F7F7F7F7F7F7F7FULL) << 1;
        uint64_t t1 = (bn & 0xFEFEFEFEFEFEFEFEULL) >> 1;
        uint64_t e1 = t0 | t1;
        t0 = bn | e1;
        return ~(e1 | (t0 << 8) | (t0 >> 8)) & bn;
    }

    // Edax-style 100%-sound 4-direction full-line + edge-LUT fixed-point stability (~6 ns on Zen4 BMI2!)
    static inline uint64_t calc_stability_4dir_v9(uint64_t P, uint64_t O) {
        const uint8_t* lut = othello_v6::edge_corner_stab_lut();
        uint64_t occ = P | O;
        uint8_t tp = (uint8_t)(P & 0xFFULL), to = (uint8_t)(occ & 0xFFULL);
        uint8_t ts = (to == 0xFFu) ? tp : lut[tp];
        uint8_t bp = (uint8_t)(P >> 56), bo = (uint8_t)(occ >> 56);
        uint8_t bs = (bo == 0xFFu) ? bp : lut[bp];
#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
        uint8_t lp = (uint8_t)_pext_u64(P,   0x0101010101010101ULL);
        uint8_t lo = (uint8_t)_pext_u64(occ, 0x0101010101010101ULL);
        uint8_t rp = (uint8_t)_pext_u64(P,   0x8080808080808080ULL);
        uint8_t ro = (uint8_t)_pext_u64(occ, 0x8080808080808080ULL);
        uint8_t ls = (lo == 0xFFu) ? lp : lut[lp];
        uint8_t rs = (ro == 0xFFu) ? rp : lut[rp];
        uint64_t S = (uint64_t)ts | ((uint64_t)bs << 56)
                   | _pdep_u64(ls, 0x0101010101010101ULL)
                   | _pdep_u64(rs, 0x8080808080808080ULL);
#else
        uint8_t lp = (uint8_t)(((P   & 0x0101010101010101ULL) * 0x0102040810204080ULL) >> 56);
        uint8_t lo = (uint8_t)(((occ & 0x0101010101010101ULL) * 0x0102040810204080ULL) >> 56);
        uint8_t rp = (uint8_t)((((P   & 0x8080808080808080ULL) >> 7) * 0x0102040810204080ULL) >> 56);
        uint8_t ro = (uint8_t)((((occ & 0x8080808080808080ULL) >> 7) * 0x0102040810204080ULL) >> 56);
        uint8_t ls = (lo == 0xFFu) ? lp : lut[lp];
        uint8_t rs = (ro == 0xFFu) ? rp : lut[rp];
        uint64_t S = (uint64_t)ts | ((uint64_t)bs << 56);
        for (int r = 0; r < 8; ++r) {
            if ((ls >> r) & 1u) S |= (1ULL << (r * 8));
            if ((rs >> r) & 1u) S |= (1ULL << (r * 8 + 7));
        }
#endif
        uint64_t fh = occ & (occ >> 4); fh &= (fh >> 2); fh &= (fh >> 1);
        fh = (fh & 0x0101010101010101ULL) * 0xFFULL;
        uint64_t fv = occ & (occ >> 32); fv &= (fv >> 16); fv &= (fv >> 8);
        fv = (fv & 0xFFULL) * 0x0101010101010101ULL;

        uint64_t a = occ;
        a &= (a >> 9)  | 0xFF80808080808080ULL;
        a &= (a >> 18) | 0xFFFFC0C0C0C0C0C0ULL;
        a &= (a >> 36) | 0xFFFFFFFFF0F0F0F0ULL;
        uint64_t b = occ;
        b &= (b << 9)  | 0x01010101010101FFULL;
        b &= (b << 18) | 0x030303030303FFFFULL;
        b &= (b << 36) | 0x0F0F0F0FFFFFFFFFULL;
        uint64_t fd1 = a & b;

        uint64_t c = occ;
        c &= (c >> 7)  | 0xFF01010101010101ULL;
        c &= (c >> 14) | 0xFFFF030303030303ULL;
        c &= (c >> 28) | 0xFFFFFFFF0F0F0F0FULL;
        uint64_t d = occ;
        d &= (d << 7)  | 0x80808080808080FFULL;
        d &= (d << 14) | 0xC0C0C0C0C0C0FFFFULL;
        d &= (d << 28) | 0xF0F0F0F0FFFFFFFFULL;
        uint64_t fd2 = c & d;

        S |= P & fh & fv & fd1 & fd2;
        if (!S) return 0ULL;
        constexpr uint64_t NOT_A = 0xFEFEFEFEFEFEFEFEULL, NOT_H = 0x7F7F7F7F7F7F7F7FULL;
        uint64_t prev = 0ULL;
        while (S != prev) {
            prev = S;
            uint64_t sh  = fh  | ((S & NOT_H) << 1) | ((S & NOT_A) >> 1);
            uint64_t sv  = fv  | (S << 8) | (S >> 8);
            uint64_t sd1 = fd1 | ((S & NOT_H) << 9) | ((S & NOT_A) >> 9);
            uint64_t sd2 = fd2 | ((S & NOT_A) << 7) | ((S & NOT_H) >> 7);
            S |= P & sh & sv & sd1 & sd2;
        }
        return S;
    }

    // Fast Egaroucid-style NWS stability cutoff (1-cycle threshold + 1-cycle popcnt pre-filter!)
    static inline bool stability_cut_nws_fast(uint64_t P, uint64_t O, int alpha, int empties, int& out_val) {
        const int n_discs = 64 - empties;
        const int thr = STABILITY_THR_NWS[n_discs];
        if (alpha >= thr) {
            if (64 - 2 * popcnt64(O) <= alpha) {
                int ub = 64 - 2 * popcnt64(calc_stability_4dir_v9(O, P));
                if (ub <= alpha) { out_val = ub; return true; }
            }
        } else if (alpha < -thr) {
            if (2 * popcnt64(P) - 64 > alpha) {
                int lb = 2 * popcnt64(calc_stability_4dir_v9(P, O)) - 64;
                if (lb > alpha) { out_val = lb; return true; }
            }
        }
        return false;
    }

    static inline uint32_t ltt_hash(uint64_t P, uint64_t O) {
#if defined(__SSE4_2__) && !defined(__HIP_DEVICE_COMPILE__)
        uint64_t h = _mm_crc32_u64(0ULL, P);
        h = _mm_crc32_u64(h, O);
        return (uint32_t)(h & LTT_MASK);
#else
        return (uint32_t)(((P * 0x9dda1c54cfe6b6e9ULL) ^ (O * 0xa2e6c0300831e05aULL)) >> 53) & LTT_MASK;
#endif
    }

    // Independent SplitMix64 avalanches on P and O BEFORE combining
    static inline uint64_t splitmix64_eg(uint64_t z) {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    static inline void hash_pos2(uint64_t P, uint64_t O, uint64_t& h1, uint32_t& h2_18) {
        uint64_t a = splitmix64_eg(P + 0x9E3779B97F4A7C15ULL);
        uint64_t b = splitmix64_eg(O + 0x517CC1B727220A95ULL);
        h1 = a ^ ((b << 17) | (b >> 47));
        uint64_t y = splitmix64_eg((a ^ 0xD6E8FEB86659FD93ULL) + b * 0xA24BAED4963EE407ULL);
        h2_18 = (uint32_t)((y >> 46) & 0x3FFFFu);
    }

    static inline uint64_t hash_pos(uint64_t P, uint64_t O) {
        uint64_t a = splitmix64_eg(P + 0x9E3779B97F4A7C15ULL);
        uint64_t b = splitmix64_eg(O + 0x517CC1B727220A95ULL);
        return a ^ ((b << 17) | (b >> 47));
    }

    static inline uint64_t pack_meta(int lower, int upper, int m1, int m2, uint8_t gen, int empties, int mpc_lvl, int cost4, uint32_t h2_18) {
        int lo_e = std::max(0, std::min(64, (even_floor(std::max(-64, std::min(64, lower))) + 64) >> 1));
        int hi_e = std::max(0, std::min(64, (even_ceil(std::max(-64, std::min(64, upper))) + 64) >> 1));
        if (m1 < -1 || m1 > 63) m1 = -1;
        if (m2 < -1 || m2 > 63 || m2 == m1) m2 = -1;
        uint64_t m = 0;
        m |= (uint64_t)((uint32_t)lo_e & 0x7Fu);               // [0..6]
        m |= (uint64_t)((uint32_t)hi_e & 0x7Fu) << 7;          // [7..13]
        m |= (uint64_t)((uint32_t)(m1 + 1) & 0x7Fu) << 14;     // [14..20]
        m |= (uint64_t)((uint32_t)(m2 + 1) & 0x7Fu) << 21;     // [21..27]
        m |= (uint64_t)((uint32_t)empties & 0x3Fu) << 28;      // [28..33]
        m |= (uint64_t)((uint32_t)mpc_lvl & 0x7u) << 34;       // [34..36]
        m |= (uint64_t)((uint32_t)cost4 & 0xFu) << 37;         // [37..40]
        m |= (uint64_t)((uint32_t)(gen & 0x1Fu)) << 41;        // [41..45] (gen in 1..31 -> meta != 0)
        m |= (uint64_t)(h2_18 & 0x3FFFFu) << 46;               // [46..63]
        return m;
    }

    static inline int node_cost5(uint64_t dn) {
        if (dn <= 4ULL) return 0;
        int bw = (64 - __builtin_clzll(dn)) >> 1; // 0..15 (4 bits!)
        return (bw > 15) ? 15 : bw;
    }

    inline bool tt_probe_4way(uint64_t P, uint64_t O, size_t& out_idx, uint64_t& out_h1, uint32_t& out_h2,
                              int& out_lower, int& out_upper, int& out_move, int req_mpc,
                              int* any_lo = nullptr, int* any_hi = nullptr, int* out_move2 = nullptr) const {
        hash_pos2(P, O, out_h1, out_h2);
        out_idx = (size_t)(out_h1 & tt_mask_);
        return tt_probe_4way_pre(out_idx, out_h1, out_h2, out_lower, out_upper, out_move, req_mpc, any_lo, any_hi, out_move2);
    }

    inline bool tt_probe_4way_pre(size_t idx, uint64_t h1, uint32_t h2,
                                  int& out_lower, int& out_upper, int& out_move, int req_mpc,
                                  int* any_lo = nullptr, int* any_hi = nullptr, int* out_move2 = nullptr) const {
        const TTBucket4& b = tt_[idx];
        for (int s = 0; s < 4; ++s) {
            uint64_t meta = b.e[s].meta.load(std::memory_order_relaxed);
            if (meta == 0ULL) continue;
            if ((uint32_t)((meta >> 46) & 0x3FFFFu) != h2) continue;
            std::atomic_signal_fence(std::memory_order_acquire);
            uint64_t kx = b.e[s].key_xor.load(std::memory_order_relaxed);
            if ((kx ^ meta) == h1) {
                int tmpc = (int)((meta >> 34) & 7u);
                int lo = (int)((meta & 0x7Fu) << 1) - 64;
                int hi = (int)(((meta >> 7) & 0x7Fu) << 1) - 64;
                out_move = (int)((meta >> 14) & 0x7Fu) - 1;
                if (out_move2) *out_move2 = (int)((meta >> 21) & 0x7Fu) - 1;
                if (any_lo) *any_lo = lo;
                if (any_hi) *any_hi = hi;
                if (tmpc >= req_mpc) {
                    out_lower = lo;
                    out_upper = hi;
                } else {
                    out_lower = -64;
                    out_upper = 64;
                }
                return true;
            }
        }
        return false;
    }

    inline void tt_store_4way(size_t idx, uint64_t h1, uint32_t h2,
                              int orig_alpha, int beta, int best, int best_m, int empties, int mpc_lvl, int cost4 = 0) {
        TTBucket4& b = tt_[idx];
        int target = -1;
        int cur_l = -64, cur_u = 64, cur_m1 = -1, cur_m2 = -1, cur_mp = -1, cur_cost = 0;

        for (int s = 0; s < 4; ++s) {
            uint64_t meta = b.e[s].meta.load(std::memory_order_relaxed);
            if (meta == 0ULL) continue;
            if ((uint32_t)((meta >> 46) & 0x3FFFFu) == h2) {
                uint64_t kx = b.e[s].key_xor.load(std::memory_order_relaxed);
                if ((kx ^ meta) == h1) {
                    target   = s;
                    cur_l    = (int)((meta & 0x7Fu) << 1) - 64;
                    cur_u    = (int)(((meta >> 7) & 0x7Fu) << 1) - 64;
                    cur_m1   = (int)((meta >> 14) & 0x7Fu) - 1;
                    cur_m2   = (int)((meta >> 21) & 0x7Fu) - 1;
                    cur_mp   = (int)((meta >> 34) & 7u);
                    cur_cost = (int)((meta >> 37) & 0xFu);
                    break;
                }
            }
        }

        int store_m = (best > orig_alpha) ? best_m : -1;
        int nl = cur_l, nu = cur_u, nm1 = cur_m1, nm2 = cur_m2;
        if (store_m >= 0) {
            if (store_m != cur_m1) { nm2 = cur_m1; nm1 = store_m; }
        }
        int nc = cost4;
        if (target >= 0) {
            if (mpc_lvl < cur_mp) return;
            if (mpc_lvl == cur_mp) {
                if (best <= orig_alpha) { if (best < nu) nu = best; }
                else if (best >= beta)  { if (best > nl) nl = best; }
                else                    { nl = nu = best; }
                nc = std::max(cur_cost, cost4);
            } else {
                nl = (best >= beta) ? best : ((best > orig_alpha) ? best : -64);
                nu = (best <= orig_alpha) ? best : ((best < beta) ? best : 64);
            }
        } else {
            int worst_s = 3, worst_score = 999999;
            for (int s = 0; s < 3; ++s) {
                uint64_t meta = b.e[s].meta.load(std::memory_order_relaxed);
                if (meta == 0ULL) { worst_s = s; worst_score = -1; break; }
                int eg = (int)((meta >> 41) & 0x1Fu);
                int ee = (int)((meta >> 28) & 0x3Fu);
                int em = (int)((meta >> 34) & 7u);
                int ec = (int)((meta >> 37) & 0xFu);
                int sc = ((eg == (int)gen_) ? 256 : 0) + ee * 4 + ec * 16 + em;
                if (sc < worst_score) { worst_score = sc; worst_s = s; }
            }
            int my_sc = 256 + empties * 4 + cost4 * 16 + mpc_lvl;
            target = (my_sc >= worst_score) ? worst_s : 3;
            nl = (best >= beta) ? best : ((best > orig_alpha) ? best : -64);
            nu = (best <= orig_alpha) ? best : ((best < beta) ? best : 64);
            nm1 = store_m; nm2 = -1;
        }

        uint64_t new_meta = pack_meta(nl, nu, nm1, nm2, gen_, empties, mpc_lvl, nc, h2);
        b.e[target].key_xor.store(h1 ^ new_meta, std::memory_order_relaxed);
        std::atomic_signal_fence(std::memory_order_release);
        b.e[target].meta.store(new_meta, std::memory_order_relaxed);
    }

    inline int eval_eg_mpc_q4(uint64_t P, uint64_t O, int emp, uint64_t pre_mp = ~0ULL) const {
        uint64_t mp = (pre_mp == ~0ULL) ? othello_v6::legal_moves_v6(P, O) : pre_mp;
        uint64_t mo = othello_v6::legal_moves_v6(O, P);
        if (!mp) {
            if (!mo) return final_score(P, O) * 4;
            return -eval_eg_mpc_q4(O, P, emp, mo);
        }
        if (nh_active_) {
            int16_t vq4; int8_t b1, b2;
            if (probe_neural_hint(P, O, vq4, b1, b2)) return (int)vq4;
        }
        float pat_v = 0.0f;
        if (orderer_v5_ && orderer_v5_->eval_eg_full(P, O, mp, mo, emp, pat_v)) {
            int q = (int)std::lround(pat_v * 4.0f);
            return std::max(-256, std::min(256, q));
        }
        if (orderer_v5_ && orderer_v5_->score_eg_pat(P, O, emp, pat_v)) {
            uint64_t empty = ~(P | O);
            float dd   = (float)(popcnt64(P) - popcnt64(O));
            float md   = (float)(popcnt64(mp) - popcnt64(mo));
            float st2d = (float)(popcnt64(stable_discs_2d(P)) - popcnt64(stable_discs_2d(O)));
            float frd  = (float)(popcnt64(frontier_discs(P, empty)) - popcnt64(frontier_discs(O, empty)));
            float cor  = (float)(popcnt64(P & CORNERS_MASK) - popcnt64(O & CORNERS_MASK));
            float par  = (emp & 1) ? 1.0f : -1.0f;
            float t = std::max(0.0f, std::min(1.0f, (float)(emp - 10) * (1.0f / 16.0f)));
            float w_dd   = 0.09202f + t * (-0.10748f - 0.09202f);
            float w_md   = 0.51765f + t * ( 0.54587f - 0.51765f);
            float w_st2d = 0.52224f + t * ( 1.15017f - 0.52224f);
            float w_frd  = -0.68073f + t * (-0.76179f + 0.68073f);
            float w_cor  = 1.69039f + t * ( 1.47840f - 1.69039f);
            float w_par  = 1.68963f + t * ( 1.59865f - 1.68963f);
            float w_bias = -1.21797f + t * (-3.27374f + 1.21797f);
            float v = pat_v + w_dd * dd + w_md * md + w_st2d * st2d + w_frd * frd + w_cor * cor + w_par * par + w_bias;
            return std::max(-256, std::min(256, (int)std::lround(v * 4.0f)));
        }
        float sf = orderer_ ? (float)orderer_->score_fast(P, O) : 0.0f;
        float dd = (float)(popcnt64(P) - popcnt64(O));
        float md = (float)(popcnt64(mp) - popcnt64(mo));
        float st = (float)(popcnt64(stable_discs_2d(P)) - popcnt64(stable_discs_2d(O)));
        float par = (emp & 1) ? 1.0f : -1.0f;
        float v = 0.4675f * sf - 0.2500f * dd + 0.8500f * md + 0.8200f * st + 1.5500f * par - 1.7500f;
        return std::max(-256, std::min(256, (int)std::lround(v * 4.0f)));
    }

    static inline int floor_div4(int x) { return (x >= 0) ? (x >> 2) : -(((-x) + 3) >> 2); }
    static inline int ceil_div4(int x)  { return (x >= 0) ? ((x + 3) >> 2) : -((-x) >> 2); }

    static inline uint32_t stt_hash(uint64_t P, uint64_t O) {
#if defined(__SSE4_2__) && !defined(__HIP_DEVICE_COMPILE__)
        uint64_t h = _mm_crc32_u64(0ULL, P);
        h = _mm_crc32_u64(h, O);
        return (uint32_t)(h & STT_BMASK) << 1;
#else
        return (uint32_t)((((P * 0x9dda1c54cfe6b6e9ULL) ^ (O * 0xa2e6c0300831e05aULL)) >> 51) & STT_BMASK) << 1;
#endif
    }

    inline const ShallowTTEntry* stt_probe_2way(int tid, uint64_t P, uint64_t O, uint8_t req_s_mpc) const {
        const ShallowTTEntry* b = &stt_[tid][stt_hash(P, O)];
        if (b[0].gen == sgen_ && b[0].P == P && b[0].O == O && b[0].mpc >= req_s_mpc) return &b[0];
        if (b[1].gen == sgen_ && b[1].P == P && b[1].O == O && b[1].mpc >= req_s_mpc) return &b[1];
        return nullptr;
    }

    // V22c Fast Shallow MPC Probe: 2-way L2 CRC32C STT + cached pre_v0 + recursive inner MPC (d=4->2, d=5->1, d=6..11->d-4)!
    int shallow_mpc_ab(uint64_t P, uint64_t O, int alpha, int beta, int depth, int emp, bool passed,
                       int tid, uint64_t& nodes, const std::atomic<bool>* cut_ptr = nullptr,
                       uint64_t pre_moves = ~0ULL, bool allow_inner_mpc = true, int pre_v0 = -9999) {
        if (depth <= 0) {
            nodes++;
            return (pre_v0 != -9999) ? pre_v0 : eval_eg_mpc_q4(P, O, emp, pre_moves);
        }
        if (emp <= 4) {
            int ad = std::max(-64, floor_div4(alpha));
            int bd = std::min( 64, ceil_div4(beta));
            if (ad >= bd) bd = std::min(64, ad + 1);
            return solve_4(P, O, ad, bd, passed, nodes) * 4;
        }
        nodes++;
        if (check_abort(nodes, tid, cut_ptr)) return 0;

        int orig_alpha = alpha;
        int tt_m = -1;
        ShallowTTEntry* stb = nullptr;
        const uint8_t req_s_mpc = allow_inner_mpc ? (uint8_t)cur_mpc_lvl_ : 7u;
        if (depth >= 2) {
            stb = &stt_[tid][stt_hash(P, O)];
            for (int w = 0; w < 2; ++w) {
                ShallowTTEntry* ste = &stb[w];
                if (ste->gen == sgen_ && ste->P == P && ste->O == O) {
                    if (tt_m < 0) tt_m = ste->best_m;
                    if ((int)ste->depth >= depth && ste->mpc >= req_s_mpc) {
                        if ((int)ste->lo >= beta) return ste->lo;
                        if ((int)ste->hi <= alpha) return ste->hi;
                        if ((int)ste->lo > alpha) alpha = ste->lo;
                        if ((int)ste->hi < beta)  beta  = ste->hi;
                        if (alpha >= beta) return alpha;
                        tt_m = ste->best_m;
                    }
                    break;
                }
            }
        }

        uint64_t moves = (pre_moves == ~0ULL) ? othello_v6::legal_moves_v6(P, O) : pre_moves;
        if (!moves) {
            if (passed) return final_score(P, O) * 4;
            return -shallow_mpc_ab(O, P, -beta, -alpha, depth, emp, true, tid, nodes, cut_ptr, ~0ULL, allow_inner_mpc);
        }

        // V22c Recursive Inner Midgame MPC inside NWS shallow probes (d=3+ static, d=4->2, d=5->1, d=6..11->d-4)!
        if (allow_inner_mpc && depth >= 3 && alpha + 1 >= beta && alpha >= -216 && beta <= 216) {
            int v0 = (pre_v0 != -9999) ? pre_v0 : eval_eg_mpc_q4(P, O, emp, moves);
            int mar_in = (depth == 3) ? inner_mar_d3_ : ((depth == 4) ? inner_mar_d4_ : inner_mar_d5_);
            if (v0 >= beta + mar_in) return beta;
            if (v0 <= alpha - mar_in) return alpha;
            if (depth == 4) {
                int m4 = inner_mar_d4_sub_;
                if (v0 >= beta + 28 && beta + m4 <= 256) {
                    int vin = shallow_mpc_ab(P, O, beta + m4 - 1, beta + m4, 2, emp, false, tid, nodes, cut_ptr, moves, false);
                    if (is_aborted(cut_ptr)) return 0;
                    if (vin >= beta + m4) return beta;
                } else if (v0 <= alpha - 28 && alpha - m4 >= -256) {
                    int vin = shallow_mpc_ab(P, O, alpha - m4, alpha - m4 + 1, 2, emp, false, tid, nodes, cut_ptr, moves, false);
                    if (is_aborted(cut_ptr)) return 0;
                    if (vin <= alpha - m4) return alpha;
                }
            } else if (depth == 5) {
                int m5 = inner_mar_d5_sub_;
                if (v0 >= beta + 32 && beta + m5 <= 256) {
                    int vin = shallow_mpc_ab(P, O, beta + m5 - 1, beta + m5, 1, emp, false, tid, nodes, cut_ptr, moves, false);
                    if (is_aborted(cut_ptr)) return 0;
                    if (vin >= beta + m5) return beta;
                } else if (v0 <= alpha - 32 && alpha - m5 >= -256) {
                    int vin = shallow_mpc_ab(P, O, alpha - m5, alpha - m5 + 1, 1, emp, false, tid, nodes, cut_ptr, moves, false);
                    if (is_aborted(cut_ptr)) return 0;
                    if (vin <= alpha - m5) return alpha;
                }
            } else if (depth >= 6) {
                const int d_in = depth - 4; // 2 for d=6, 3 for d=7, 4 for d=8, 5 for d=9
                const bool sub_mpc = (depth >= 8);
                int mar2 = inner_mar2_;
                if (v0 >= beta + 28 && beta + mar2 <= 256) {
                    int vin = shallow_mpc_ab(P, O, beta + mar2 - 1, beta + mar2, d_in, emp, false, tid, nodes, cut_ptr, moves, sub_mpc, v0);
                    if (is_aborted(cut_ptr)) return 0;
                    if (vin >= beta + mar2) return beta;
                } else if (v0 <= alpha - 28 && alpha - mar2 >= -256) {
                    int vin = shallow_mpc_ab(P, O, alpha - mar2, alpha - mar2 + 1, d_in, emp, false, tid, nodes, cut_ptr, moves, sub_mpc, v0);
                    if (is_aborted(cut_ptr)) return 0;
                    if (vin <= alpha - mar2) return alpha;
                }
            }
        }

        int best = -300;
        int best_m = -1;

        if (depth == 1) {
            uint64_t buckets[3] = {
                moves & CORNERS_MASK,
                moves & ~(CORNERS_MASK | X_SQUARES_MASK | C_SQUARES_MASK),
                moves & (X_SQUARES_MASK | C_SQUARES_MASK)
            };
            for (int b = 0; b < 3; ++b) {
                uint64_t m = buckets[b];
                while (m) {
                    int sq = ctz64(m); m &= m - 1;
                    uint64_t f = calc_flip_v9(P, O, sq);
                    if (f == O) return 256;
                    int v = -eval_eg_mpc_q4(O ^ f, P | f | (1ULL << sq), emp - 1, ~0ULL);
                    nodes++;
                    if (v > best) { best = v; best_m = sq; }
                    if (v > alpha) alpha = v;
                    if (alpha >= beta) return best;
                }
            }
            return best;
        } else if (depth == 2) {
            if (tt_m >= 0 && ((moves >> tt_m) & 1ULL)) {
                moves &= ~(1ULL << tt_m);
                uint64_t f = calc_flip_v9(P, O, tt_m);
                if (f == O) return 256;
                int v = -shallow_mpc_ab(O ^ f, P | f | (1ULL << tt_m), -beta, -alpha, 1, emp - 1, false, tid, nodes, cut_ptr, ~0ULL, allow_inner_mpc);
                if (is_aborted(cut_ptr)) return 0;
                best = v; best_m = tt_m;
                if (v > alpha) alpha = v;
                if (alpha >= beta) goto stt_store;
            }
            if ((moves & (moves - 1ULL)) == 0ULL) {
                if (moves) {
                    int sq = ctz64(moves);
                    uint64_t f = calc_flip_v9(P, O, sq);
                    if (f == O) return 256;
                    int v = -shallow_mpc_ab(O ^ f, P | f | (1ULL << sq), -beta, -alpha, 1, emp - 1, false, tid, nodes, cut_ptr, ~0ULL, allow_inner_mpc);
                    if (is_aborted(cut_ptr)) return 0;
                    if (v > best) { best = v; best_m = sq; }
                }
                goto stt_store;
            }
            // V18c: Mobility-ordered depth=2 passing precomputed om into depth=1 (no PVS at d=2 since d=1 has no TT!)
            struct S2Cand { int sq; uint64_t nP, nO, om; int pr; };
            S2Cand c2[32]; int n2 = 0;
            uint64_t m = moves;
            while (m) {
                int sq = ctz64(m); m &= m - 1;
                uint64_t f = calc_flip_v9(P, O, sq);
                if (f == O) return 256;
                uint64_t nP = O ^ f, nO = P | f | (1ULL << sq);
                uint64_t om = othello_v6::legal_moves_v6(nP, nO);
                int pr = (om == 0ULL) ? 10000 : (-popcnt64(om) * 32 - popcnt64(om & CORNERS_MASK) * 48 + sq_static_prio(sq));
                c2[n2++] = {sq, nP, nO, om, pr};
            }
            for (int i = 0; i < n2; ++i) {
                int bi = i;
                for (int j = i + 1; j < n2; ++j) if (c2[j].pr > c2[bi].pr) bi = j;
                if (bi != i) std::swap(c2[i], c2[bi]);
                int v = -shallow_mpc_ab(c2[i].nP, c2[i].nO, -beta, -alpha, 1, emp - 1, false, tid, nodes, cut_ptr, c2[i].om, allow_inner_mpc);
                if (is_aborted(cut_ptr)) return 0;
                if (v > best) { best = v; best_m = c2[i].sq; }
                if (v > alpha) alpha = v;
                if (alpha >= beta) break;
            }
        } else {
            bool first_m = true;
            if (tt_m >= 0 && ((moves >> tt_m) & 1ULL)) {
                moves &= ~(1ULL << tt_m);
                uint64_t f = calc_flip_v9(P, O, tt_m);
                if (f == O) return 256;
                int v = -shallow_mpc_ab(O ^ f, P | f | (1ULL << tt_m), -beta, -alpha, depth - 1, emp - 1, false, tid, nodes, cut_ptr, ~0ULL, allow_inner_mpc);
                if (is_aborted(cut_ptr)) return 0;
                best = v; best_m = tt_m; first_m = false;
                if (v > alpha) alpha = v;
                if (alpha >= beta) goto stt_store;
            }
            struct SCand { int sq; uint64_t nP, nO, om; int pr; int cv0; };
            SCand cands[32]; int n = 0;
            uint64_t m = moves;
            const bool eval_child_v0 = (depth >= 4 && allow_inner_mpc);
            while (m) {
                int sq = ctz64(m); m &= m - 1;
                uint64_t f = calc_flip_v9(P, O, sq);
                if (f == O) return 256;
                uint64_t nP = O ^ f, nO = P | f | (1ULL << sq);
                uint64_t om = othello_v6::legal_moves_v6(nP, nO);
                int pr = -popcnt64(om) * 40 - popcnt64(om & CORNERS_MASK) * 64 + sq_static_prio(sq);
                int cv0 = -9999;
                if (eval_child_v0) {
                    cv0 = eval_eg_mpc_q4(nP, nO, emp - 1, om);
                    pr -= cv0 * 4;
                } else if (orderer_ && depth >= 4) {
                    pr -= orderer_->score_fast(nP, nO) * 2;
                }
                cands[n++] = {sq, nP, nO, om, pr, cv0};
            }
            for (int i = 0; i < n; ++i) {
                int bi = i;
                for (int j = i + 1; j < n; ++j) if (cands[j].pr > cands[bi].pr) bi = j;
                if (bi != i) std::swap(cands[i], cands[bi]);
                int v;
                if (first_m || beta - alpha <= 1) {
                    v = -shallow_mpc_ab(cands[i].nP, cands[i].nO, -beta, -alpha, depth - 1, emp - 1, false, tid, nodes, cut_ptr, cands[i].om, allow_inner_mpc, cands[i].cv0);
                    first_m = false;
                } else {
                    v = -shallow_mpc_ab(cands[i].nP, cands[i].nO, -alpha - 1, -alpha, depth - 1, emp - 1, false, tid, nodes, cut_ptr, cands[i].om, allow_inner_mpc, cands[i].cv0);
                    if (!is_aborted(cut_ptr) && v > alpha && v < beta) {
                        v = -shallow_mpc_ab(cands[i].nP, cands[i].nO, -beta, -alpha, depth - 1, emp - 1, false, tid, nodes, cut_ptr, cands[i].om, allow_inner_mpc, cands[i].cv0);
                    }
                }
                if (is_aborted(cut_ptr)) return 0;
                if (v > best) { best = v; best_m = cands[i].sq; }
                if (v > alpha) alpha = v;
                if (alpha >= beta) break;
            }
        }

    stt_store:
        if (stb && !is_aborted(cut_ptr)) {
            // 2-way depth-preferred (slot 0) + always-replace (slot 1)
            ShallowTTEntry* ste = nullptr;
            if (stb[0].gen == sgen_ && stb[0].P == P && stb[0].O == O) ste = &stb[0];
            else if (stb[1].gen == sgen_ && stb[1].P == P && stb[1].O == O) ste = &stb[1];
            else if (stb[0].gen != sgen_ || depth >= (int)stb[0].depth) {
                if (stb[0].gen == sgen_) stb[1] = stb[0]; // demote old slot 0 -> slot 1
                ste = &stb[0];
            } else {
                ste = &stb[1];
            }
            const bool same_pos = (ste->gen == sgen_ && ste->P == P && ste->O == O);
            if (same_pos && (int)ste->depth > depth && ste->mpc >= req_s_mpc) {
                // Keep deeper cached entry!
            } else if (same_pos && (int)ste->depth == depth && ste->mpc == req_s_mpc) {
                if (best_m >= 0) ste->best_m = (int8_t)best_m;
                if (best <= orig_alpha) { if (best < (int)ste->hi) ste->hi = (int16_t)best; }
                else if (best >= beta)  { if (best > (int)ste->lo) ste->lo = (int16_t)best; }
                else                    { ste->lo = ste->hi = (int16_t)best; }
            } else {
                ste->P = P; ste->O = O; ste->depth = (int8_t)depth; ste->best_m = (int8_t)best_m; ste->gen = sgen_; ste->mpc = req_s_mpc;
                if (best <= orig_alpha) { ste->lo = -300; ste->hi = (int16_t)best; }
                else if (best >= beta)  { ste->lo = (int16_t)best; ste->hi = 300; }
                else                    { ste->lo = ste->hi = (int16_t)best; }
            }
        }
        return best;
    }

    inline bool is_aborted(const std::atomic<bool>* cut_ptr) const {
        return stop_flag_.load(std::memory_order_relaxed) ||
               (cut_ptr && cut_ptr->load(std::memory_order_relaxed));
    }

    inline bool check_abort(uint64_t nodes, int tid, const std::atomic<bool>* cut_ptr) {
        if ((nodes & 255ULL) == 0ULL) {
            if (stop_flag_.load(std::memory_order_relaxed)) return true;
            if (cut_ptr && cut_ptr->load(std::memory_order_relaxed)) return true;
            if (tid == 0 && (nodes & 1023ULL) == 0ULL && std::chrono::steady_clock::now() >= deadline_) {
                time_up_.store(true, std::memory_order_relaxed);
                stop_flag_.store(true, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

    static inline uint32_t quadrant_parity(uint64_t empty) {
        uint32_t p = 0;
        if (popcnt64(empty & 0x000000000F0F0F0FULL) & 1) p |= 1u;
        if (popcnt64(empty & 0x00000000F0F0F0F0ULL) & 1) p |= 2u;
        if (popcnt64(empty & 0x0F0F0F0F00000000ULL) & 1) p |= 4u;
        if (popcnt64(empty & 0xF0F0F0F000000000ULL) & 1) p |= 8u;
        return p;
    }

    static inline int sq_quadrant(int sq) { return ((sq >> 5) << 1) | ((sq & 7) >> 2); }

    static inline int sq_static_prio(int sq) {
        static constexpr int8_t PRIO[64] = {
            100, -25,  15,  10,  10,  15, -25, 100,
            -25, -40,  -5,  -2,  -2,  -5, -40, -25,
             15,  -5,   8,   2,   2,   8,  -5,  15,
             10,  -2,   2,   0,   0,   2,  -2,  10,
             10,  -2,   2,   0,   0,   2,  -2,  10,
             15,  -5,   8,   2,   2,   8,  -5,  15,
            -25, -40,  -5,  -2,  -2,  -5, -40, -25,
            100, -25,  15,  10,  10,  15, -25, 100
        };
        return PRIO[sq];
    }

    // ========================================================================
    // Pillar 1: Edax/Egaroucid Lazy High+Low Cutoff solve_1_nws + solve_2..6_nws
    // ========================================================================
    inline int solve_1_nws(uint64_t P, uint64_t O, int alpha, int sq, uint64_t& nodes) {
        nodes++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        const int base = 2 * popcnt64(P) - 62; // = (p+1) - (63-p), always EVEN!
        if (base > alpha) {
            // Lazy HIGH cutoff: if P can move at all, score >= base + 2 > alpha (no popcnt needed!)
            if ((adj[sq] & O) && calc_flip_v9(P, O, sq) != 0ULL) {
                return base + 2;
            }
            // P must pass: check O
            if (adj[sq] & P) {
                uint64_t of = calc_flip_v9(O, P, sq);
                if (of) return base - 2 - 2 * popcnt64(of);
            }
            return (base > 0) ? base : (base - 2);
        } else {
            // Lazy LOW cutoff: if P cannot move, true score <= base <= alpha (NEVER check O!)
            if (adj[sq] & O) {
                uint64_t f = calc_flip_v9(P, O, sq);
                if (f) return base + 2 * popcnt64(f);
            }
            return base;
        }
    }

    inline int solve_2_nws(uint64_t P, uint64_t O, int alpha, int sq1, int sq2, bool passed, uint64_t& nodes) {
        nodes++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF;
        if (adj[sq1] & O) {
            uint64_t f1 = calc_flip_v9(P, O, sq1);
            if (f1) {
                int v = -solve_1_nws(O ^ f1, P | f1 | (1ULL << sq1), -alpha - 1, sq2, nodes);
                if (v > alpha) return v;
                best = v;
            }
        }
        if (adj[sq2] & O) {
            uint64_t f2 = calc_flip_v9(P, O, sq2);
            if (f2) {
                int v = -solve_1_nws(O ^ f2, P | f2 | (1ULL << sq2), -alpha - 1, sq1, nodes);
                if (v > best) best = v;
                return best;
            }
        }
        if (best > -SCORE_INF) return best;
        if (passed) return final_score(P, O);
        return -solve_2_nws(O, P, -alpha - 1, sq1, sq2, true, nodes);
    }

    inline int solve_3_nws(uint64_t P, uint64_t O, int alpha, int s0, int s1, int s2, bool passed, uint64_t& nodes) {
        nodes++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF;
        if (adj[s0] & O) {
            uint64_t f0 = calc_flip_v9(P, O, s0);
            if (f0) {
                int v = -solve_2_nws(O ^ f0, P | f0 | (1ULL << s0), -alpha - 1, s1, s2, false, nodes);
                if (v > alpha) return v;
                best = v;
            }
        }
        if (adj[s1] & O) {
            uint64_t f1 = calc_flip_v9(P, O, s1);
            if (f1) {
                int v = -solve_2_nws(O ^ f1, P | f1 | (1ULL << s1), -alpha - 1, s0, s2, false, nodes);
                if (v > alpha) return v;
                if (v > best) best = v;
            }
        }
        if (adj[s2] & O) {
            uint64_t f2 = calc_flip_v9(P, O, s2);
            if (f2) {
                int v = -solve_2_nws(O ^ f2, P | f2 | (1ULL << s2), -alpha - 1, s0, s1, false, nodes);
                if (v > best) best = v;
                return best;
            }
        }
        if (best > -SCORE_INF) return best;
        if (passed) return final_score(P, O);
        return -solve_3_nws(O, P, -alpha - 1, s0, s1, s2, true, nodes);
    }

    inline int solve_4_nws_known(uint64_t P, uint64_t O, int alpha, int s0, int s1, int s2, int s3, uint64_t empties, bool passed, uint64_t& nodes) {
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        // Order isolated 1-empty squares first in ~4 cycles (no empty1_bb / ctz64!)
        int raw[4] = {s0, s1, s2, s3};
        int s[4], n = 0;
        for (int i = 0; i < 4; ++i) if ((adj[raw[i]] & empties) == 0ULL) s[n++] = raw[i];
        if (n < 4) {
            for (int i = 0; i < 4; ++i) if ((adj[raw[i]] & empties) != 0ULL) s[n++] = raw[i];
        }
        nodes++;
        int best = -SCORE_INF;
        for (int i = 0; i < 4; ++i) {
            int sq = s[i];
            if (!(adj[sq] & O)) continue;
            uint64_t f = calc_flip_v9(P, O, sq);
            if (!f) continue;
            int r0 = s[(i == 0) ? 1 : 0];
            int r1 = s[(i <= 1) ? 2 : 1];
            int r2 = s[(i <= 2) ? 3 : 2];
            int v = -solve_3_nws(O ^ f, P | f | (1ULL << sq), -alpha - 1, r0, r1, r2, false, nodes);
            if (v > alpha) return v;
            if (v > best) best = v;
        }
        if (best > -SCORE_INF) return best;
        if (passed) return final_score(P, O);
        return -solve_4_nws_known(O, P, -alpha - 1, s[0], s[1], s[2], s[3], empties, true, nodes);
    }

    inline int solve_4_nws(uint64_t P, uint64_t O, int alpha, bool passed, uint64_t& nodes) {
        uint64_t empties = ~(P | O);
        uint64_t e = empties;
        int s0 = ctz64(e); e &= e - 1; int s1 = ctz64(e); e &= e - 1;
        int s2 = ctz64(e); e &= e - 1; int s3 = ctz64(e);
        return solve_4_nws_known(P, O, alpha, s0, s1, s2, s3, empties, passed, nodes);
    }

    inline int solve_5_nws(uint64_t P, uint64_t O, int alpha, bool passed, uint64_t& nodes) {
        nodes++;
        if (!passed) {
            int sv;
            if (stability_cut_nws_fast(P, O, alpha, 5, sv)) return sv;
        }
        uint64_t empties = ~(P | O);
        uint64_t e1 = empty1_bb(P, O);
        uint64_t rem = empties & ~e1;
        int s[5], n = 0;
        while (e1) { s[n++] = ctz64(e1); e1 &= e1 - 1; }
        if (rem) {
            uint32_t qp = quadrant_parity(rem);
            if (qp) {
                uint64_t r = rem;
                while (r) { int sq = ctz64(r); r &= r - 1; if (qp & (1u << sq_quadrant(sq))) s[n++] = sq; }
                r = rem;
                while (r) { int sq = ctz64(r); r &= r - 1; if (!(qp & (1u << sq_quadrant(sq)))) s[n++] = sq; }
            } else {
                while (rem) { s[n++] = ctz64(rem); rem &= rem - 1; }
            }
        }
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF;
        for (int i = 0; i < 5; ++i) {
            int sq = s[i];
            if (!(adj[sq] & O)) continue;
            uint64_t f = calc_flip_v9(P, O, sq);
            if (!f) continue;
            int r0 = s[(i == 0) ? 1 : 0];
            int r1 = s[(i <= 1) ? 2 : 1];
            int r2 = s[(i <= 2) ? 3 : 2];
            int r3 = s[(i <= 3) ? 4 : 3];
            int v = -solve_4_nws_known(O ^ f, P | f | (1ULL << sq), -alpha - 1, r0, r1, r2, r3, empties ^ (1ULL << sq), false, nodes);
            if (v > alpha) return v;
            if (v > best) best = v;
        }
        if (best > -SCORE_INF) return best;
        if (passed) return final_score(P, O);
        return -solve_5_nws(O, P, -alpha - 1, true, nodes);
    }

    inline int solve_6_nws(uint64_t P, uint64_t O, int alpha, bool passed, uint64_t& nodes, uint64_t pre_moves = ~0ULL) {
        nodes++;
        if (!passed) {
            int sv;
            if (stability_cut_nws_fast(P, O, alpha, 6, sv)) return sv;
        }
        uint64_t legal = (pre_moves == ~0ULL) ? othello_v6::legal_moves_v6(P, O) : pre_moves;
        if (!legal) {
            if (passed) return final_score(P, O);
            return -solve_6_nws(O, P, -alpha - 1, true, nodes, ~0ULL);
        }
        uint64_t e1 = empty1_bb(P, O);
        uint64_t prio = legal & e1;
        if (!prio) {
            uint32_t qp = quadrant_parity(~(P | O));
            static constexpr uint64_t QMASK[16] = {
                0x0000000000000000ULL, 0x000000000F0F0F0FULL, 0x00000000F0F0F0F0ULL, 0x00000000FFFFFFFFULL,
                0x0F0F0F0F00000000ULL, 0x0F0F0F0F0F0F0F0FULL, 0x0F0F0F0FF0F0F0F0ULL, 0x0F0F0F0FFFFFFFFFULL,
                0xF0F0F0F000000000ULL, 0xF0F0F0F00F0F0F0FULL, 0xF0F0F0F0F0F0F0F0ULL, 0xF0F0F0F0FFFFFFFFULL,
                0xFFFFFFFF00000000ULL, 0xFFFFFFFF0F0F0F0FULL, 0xFFFFFFFFF0F0F0F0ULL, 0xFFFFFFFFFFFFFFFFULL
            };
            prio = legal & QMASK[qp];
            if (!prio) prio = legal;
        }
        int best = -SCORE_INF;
        do {
            legal ^= prio;
            while (prio) {
                int sq = ctz64(prio); prio &= prio - 1;
                uint64_t f = calc_flip_v9(P, O, sq);
                int v = -solve_5_nws(O ^ f, P | f | (1ULL << sq), -alpha - 1, false, nodes);
                if (v > alpha) return v;
                if (v > best) best = v;
            }
        } while ((prio = legal) != 0ULL);
        return best;
    }

    // Wide-window exact fallback (used by shallow_mpc_ab at emp<=4 and solve_shallow_exact)
    inline int solve_1(uint64_t P, uint64_t O, int alpha, int sq, uint64_t& nodes) {
        nodes++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int p_cnt = popcnt64(P);
        if (adj[sq] & O) {
            uint64_t f = calc_flip_v9(P, O, sq);
            if (f) return 2 * (p_cnt + popcnt64(f) + 1) - 64;
        }
        int diff = 2 * p_cnt - 63;
        int pass_ub = (diff > 0) ? (diff + 1) : ((diff < 0) ? (diff - 1) : 0);
        if (pass_ub <= alpha || !(adj[sq] & P)) return pass_ub;
        uint64_t of = calc_flip_v9(O, P, sq);
        if (of) return 2 * (p_cnt - popcnt64(of)) - 64;
        return pass_ub;
    }

    inline int solve_2(uint64_t P, uint64_t O, int alpha, int beta, int sq1, int sq2, bool passed, uint64_t& nodes) {
        if (alpha + 1 >= beta) return solve_2_nws(P, O, alpha, sq1, sq2, passed, nodes);
        nodes++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF; bool moved = false;
        if (adj[sq1] & O) {
            uint64_t f1 = calc_flip_v9(P, O, sq1);
            if (f1) {
                moved = true;
                int v = -solve_1(O ^ f1, P | f1 | (1ULL << sq1), -beta, sq2, nodes);
                if (v >= beta) return v;
                if (v > best) best = v;
                if (v > alpha) alpha = v;
            }
        }
        if (adj[sq2] & O) {
            uint64_t f2 = calc_flip_v9(P, O, sq2);
            if (f2) {
                moved = true;
                int v = -solve_1(O ^ f2, P | f2 | (1ULL << sq2), -beta, sq1, nodes);
                if (v > best) best = v;
            }
        }
        if (moved) return best;
        if (passed) return final_score(P, O);
        return -solve_2(O, P, -beta, -alpha, sq1, sq2, true, nodes);
    }

    inline int solve_3(uint64_t P, uint64_t O, int alpha, int beta, int s0, int s1, int s2, bool passed, uint64_t& nodes) {
        if (alpha + 1 >= beta) return solve_3_nws(P, O, alpha, s0, s1, s2, passed, nodes);
        nodes++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF; bool moved = false;
        if (adj[s0] & O) {
            uint64_t f0 = calc_flip_v9(P, O, s0);
            if (f0) {
                moved = true;
                int v = -solve_2(O ^ f0, P | f0 | (1ULL << s0), -beta, -alpha, s1, s2, false, nodes);
                if (v >= beta) return v;
                if (v > best) best = v;
                if (v > alpha) alpha = v;
            }
        }
        if (adj[s1] & O) {
            uint64_t f1 = calc_flip_v9(P, O, s1);
            if (f1) {
                moved = true;
                int v = -solve_2(O ^ f1, P | f1 | (1ULL << s1), -beta, -alpha, s0, s2, false, nodes);
                if (v >= beta) return v;
                if (v > best) best = v;
                if (v > alpha) alpha = v;
            }
        }
        if (adj[s2] & O) {
            uint64_t f2 = calc_flip_v9(P, O, s2);
            if (f2) {
                moved = true;
                int v = -solve_2(O ^ f2, P | f2 | (1ULL << s2), -beta, -alpha, s0, s1, false, nodes);
                if (v > best) best = v;
            }
        }
        if (moved) return best;
        if (passed) return final_score(P, O);
        return -solve_3(O, P, -beta, -alpha, s0, s1, s2, true, nodes);
    }

    inline int solve_4(uint64_t P, uint64_t O, int alpha, int beta, bool passed, uint64_t& nodes) {
        if (alpha + 1 >= beta) return solve_4_nws(P, O, alpha, passed, nodes);
        uint64_t empty = ~(P | O);
        uint64_t e1 = empty1_bb(P, O);
        uint64_t rem = empty & ~e1;
        int s[4], n = 0;
        while (e1)  { s[n++] = ctz64(e1);  e1  &= e1  - 1; }
        while (rem) { s[n++] = ctz64(rem); rem &= rem - 1; }
        nodes++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF; bool moved = false;
        for (int i = 0; i < 4; ++i) {
            int sq = s[i];
            if (!(adj[sq] & O)) continue;
            uint64_t f = calc_flip_v9(P, O, sq);
            if (!f) continue;
            moved = true;
            int r0 = s[(i == 0) ? 1 : 0];
            int r1 = s[(i <= 1) ? 2 : 1];
            int r2 = s[(i <= 2) ? 3 : 2];
            int v = -solve_3(O ^ f, P | f | (1ULL << sq), -beta, -alpha, r0, r1, r2, false, nodes);
            if (v >= beta) return v;
            if (v > best) best = v;
            if (v > alpha) alpha = v;
        }
        if (moved) return best;
        if (passed) return final_score(P, O);
        return -solve_4(O, P, -beta, -alpha, true, nodes);
    }

    inline int solve_5(uint64_t P, uint64_t O, int alpha, int beta, bool passed, uint64_t& nodes) {
        if (alpha + 1 >= beta) return solve_5_nws(P, O, alpha, passed, nodes);
        uint64_t empty = ~(P | O);
        uint64_t e1 = empty1_bb(P, O);
        uint64_t rem = empty & ~e1;
        int s[5], n = 0;
        while (e1)  { s[n++] = ctz64(e1);  e1  &= e1  - 1; }
        while (rem) { s[n++] = ctz64(rem); rem &= rem - 1; }
        nodes++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF; bool moved = false;
        for (int i = 0; i < 5; ++i) {
            int sq = s[i];
            if (!(adj[sq] & O)) continue;
            uint64_t f = calc_flip_v9(P, O, sq);
            if (!f) continue;
            moved = true;
            int v = -solve_4(O ^ f, P | f | (1ULL << sq), -beta, -alpha, false, nodes);
            if (v >= beta) return v;
            if (v > best) best = v;
            if (v > alpha) alpha = v;
        }
        if (moved) return best;
        if (passed) return final_score(P, O);
        return -solve_5(O, P, -beta, -alpha, true, nodes);
    }

    inline int solve_6(uint64_t P, uint64_t O, int alpha, int beta, bool passed, uint64_t& nodes, uint64_t pre_moves = ~0ULL) {
        if (alpha + 1 >= beta) return solve_6_nws(P, O, alpha, passed, nodes, pre_moves);
        uint64_t legal = (pre_moves == ~0ULL) ? othello_v6::legal_moves_v6(P, O) : pre_moves;
        if (!legal) {
            if (passed) return final_score(P, O);
            return -solve_6(O, P, -beta, -alpha, true, nodes, ~0ULL);
        }
        uint64_t prio = legal & empty1_bb(P, O);
        if (!prio) prio = legal;
        nodes++;
        int best = -SCORE_INF;
        do {
            legal ^= prio;
            while (prio) {
                int sq = ctz64(prio); prio &= prio - 1;
                uint64_t f = calc_flip_v9(P, O, sq);
                int v = -solve_5(O ^ f, P | f | (1ULL << sq), -beta, -alpha, false, nodes);
                if (v >= beta) return v;
                if (v > best) best = v;
                if (v > alpha) alpha = v;
            }
        } while ((prio = legal) != 0ULL);
        return best;
    }

    // ========================================================================
    // Pillar 2: Egaroucid-Style L2 Depth-Indexed Child-TT + Child-Level ETC
    //  - UsePat=false: emp=7..10 (END_SIMPLE_DEPTH, zero pattern eval!)
    //  - UsePat=true : emp=11..12 exact (MID_TO_END_DEPTH=12, fast pattern eval!)
    //  - Zero global atomics, zero cross-CCD snoops, 100% exact 16B board keys!
    // ========================================================================
    template<bool UsePat>
    int nws_end_ltt(uint64_t P, uint64_t O, int alpha, int empties, uint64_t moves, bool passed,
                    int tid, uint64_t& nodes, const std::atomic<bool>* cut_ptr) {
        if (empties == 6) return solve_6_nws(P, O, alpha, passed, nodes, moves);

        nodes++;
        if (check_abort(nodes, tid, cut_ptr)) return 0;

        if (!passed) {
            int sv;
            if (stability_cut_nws_fast(P, O, alpha, empties, sv)) return sv;
        }

        if (moves == 0ULL) {
            if (passed) return final_score(P, O);
            uint64_t om = othello_v6::legal_moves_v6(O, P);
            if (om == 0ULL) return final_score(P, O);
            return -nws_end_ltt<UsePat>(O, P, -alpha - 1, empties, om, true, tid, nodes, cut_ptr);
        }

        // Single-move fast path (zero LTT probe / zero sorting!)
        if ((moves & (moves - 1ULL)) == 0ULL) {
            int sq = ctz64(moves);
            uint64_t f = calc_flip_v9(P, O, sq);
            if (f == O) return 64;
            uint64_t nP = O ^ f, nO = P | f | (1ULL << sq);
            int v;
            if (empties == 7) {
                v = -solve_6_nws(nP, nO, -alpha - 1, false, nodes, ~0ULL);
            } else {
                uint64_t om = othello_v6::legal_moves_v6(nP, nO);
                v = (empties - 1 <= 10)
                    ? -nws_end_ltt<false>(nP, nO, -alpha - 1, empties - 1, om, false, tid, nodes, cut_ptr)
                    : -nws_end_ltt<true>(nP, nO, -alpha - 1, empties - 1, om, false, tid, nodes, cut_ptr);
            }
            return v;
        }

        const int child_emp = empties - 1;
        LocalTTEntry* const child_ltt = &ltt_[tid][(size_t)(child_emp - LTT_MIN_CHILD_EMP) * LTT_SIZE];
        const uint32_t g_now = ltt_gen_;

        struct LCand { int sq; uint64_t nP, nO, om; uint32_t lidx; int pr; };
        LCand cands[32];
        int nc = 0;
        int best = -SCORE_INF;
        const uint32_t qp = UsePat ? 0u : quadrant_parity(~(P | O));

        uint64_t m = moves;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            uint64_t f = calc_flip_v9(P, O, sq);
            if (f == O) return 64; // instant wipeout!
            uint64_t nP = O ^ f, nO = P | f | (1ULL << sq);

            // 1. Child-level L2 Local ETC probe (exact 16B board match!)
            uint32_t lidx = ltt_hash(nP, nO);
            LocalTTEntry* te = child_ltt + lidx;
            if (te->gen == g_now && te->P == nP && te->O == nO) {
                int child_lb_for_me = -(int)te->hi;
                if (child_lb_for_me > alpha) return child_lb_for_me;
                int child_ub_for_me = -(int)te->lo;
                if (child_ub_for_me <= alpha) {
                    if (child_ub_for_me > best) best = child_ub_for_me;
                    continue; // mathematically proved fail-low -> skip!
                }
            }

            // 2. Immediate nm <= 1 search (pass / forced non-corner reply) before sorting!
            uint64_t om = othello_v6::legal_moves_v6(nP, nO);
            int nm = popcnt64(om) + popcnt64(om & CORNERS_MASK);
            if (nm <= 1) {
                int cv = (child_emp == 6)
                    ? solve_6_nws(nP, nO, -alpha - 1, false, nodes, om)
                    : ((child_emp <= 10)
                        ? nws_end_ltt<false>(nP, nO, -alpha - 1, child_emp, om, false, tid, nodes, cut_ptr)
                        : nws_end_ltt<true>(nP, nO, -alpha - 1, child_emp, om, false, tid, nodes, cut_ptr));
                if (is_aborted(cut_ptr)) return 0;
                int g = -cv;
                // Store child bound in L2 LTT (update existing entry cleanly!)
                if (te->gen == g_now && te->P == nP && te->O == nO) {
                    if (g > alpha) { if (cv < (int)te->hi) te->hi = (int8_t)cv; }
                    else           { if (cv > (int)te->lo) te->lo = (int8_t)cv; }
                } else {
                    te->P = nP; te->O = nO; te->gen = g_now;
                    if (g > alpha) { te->lo = -64; te->hi = (int8_t)cv; }
                    else           { te->lo = (int8_t)cv; te->hi = 64; }
                }
                if (g > alpha) return g;
                if (g > best) best = g;
                continue;
            }

            // 3. Fast ordering score
            int pr;
            if constexpr (UsePat) {
                pr = (38 - nm) * 40;
                if (orderer_) pr -= orderer_->score_fast(nP, nO) * 20;
            } else {
                pr = (38 - nm) * 32 + ((qp & (1u << sq_quadrant(sq))) ? 32 : 0) + (sq_static_prio(sq) >> 2);
            }
            cands[nc++] = {sq, nP, nO, om, lidx, pr};
        }

        // 4. On-demand selection sort (swap_next_best_move) + L2 Child-TT store!
        for (int i = 0; i < nc; ++i) {
            int bi = i;
            for (int j = i + 1; j < nc; ++j) if (cands[j].pr > cands[bi].pr) bi = j;
            if (bi != i) std::swap(cands[i], cands[bi]);

            const LCand& c = cands[i];
            int cv = (child_emp == 6)
                ? solve_6_nws(c.nP, c.nO, -alpha - 1, false, nodes, c.om)
                : ((child_emp <= 10)
                    ? nws_end_ltt<false>(c.nP, c.nO, -alpha - 1, child_emp, c.om, false, tid, nodes, cut_ptr)
                    : nws_end_ltt<true>(c.nP, c.nO, -alpha - 1, child_emp, c.om, false, tid, nodes, cut_ptr));
            if (is_aborted(cut_ptr)) return 0;
            int g = -cv;
            LocalTTEntry* te = child_ltt + c.lidx;
            if (te->gen == g_now && te->P == c.nP && te->O == c.nO) {
                if (g > alpha) { if (cv < (int)te->hi) te->hi = (int8_t)cv; }
                else           { if (cv > (int)te->lo) te->lo = (int8_t)cv; }
            } else {
                te->P = c.nP; te->O = c.nO; te->gen = g_now;
                if (g > alpha) { te->lo = -64; te->hi = (int8_t)cv; }
                else           { te->lo = (int8_t)cv; te->hi = 64; }
            }
            if (g > alpha) return g;
            if (g > best) best = g;
        }
        return best;
    }

    // ========================================================================
    // Pillar 6: Low-Contention Lock-Free YBWC Split Helpers
    // ========================================================================
    inline int alloc_split_slot() {
        uint64_t mask = free_split_mask_.load(std::memory_order_relaxed);
        while (mask) {
            int idx = ctz64(mask);
            uint64_t bit = 1ULL << idx;
            if (free_split_mask_.compare_exchange_weak(mask, mask ^ bit, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                return idx;
            }
        }
        return -1;
    }

    inline void free_split_slot(int idx) {
        free_split_mask_.fetch_or(1ULL << idx, std::memory_order_release);
    }

    void work_on_split(int s_idx, int tid, uint64_t& nodes) {
        SplitNode& sp = splits_[s_idx];
        while (true) {
            if (stop_flag_.load(std::memory_order_relaxed) || sp.cutoff.load(std::memory_order_relaxed)) {
                break;
            }
            if (sp.parent_cut && sp.parent_cut->load(std::memory_order_relaxed)) {
                sp.cutoff.store(true, std::memory_order_relaxed);
                break;
            }
            int i = sp.next_idx.fetch_add(1, std::memory_order_relaxed);
            if (i >= sp.n) {
                active_split_mask_.fetch_and(~(1ULL << s_idx), std::memory_order_relaxed);
                break;
            }
            int cur_a = sp.alpha.load(std::memory_order_relaxed);
            int cur_b = sp.beta;
            if (cur_a >= cur_b) {
                sp.cutoff.store(true, std::memory_order_relaxed);
                active_split_mask_.fetch_and(~(1ULL << s_idx), std::memory_order_relaxed);
                break;
            }
            int v = -negamax(sp.cands[i].nP, sp.cands[i].nO, -cur_b, -cur_a, sp.empties - 1, false,
                             tid, nodes, &sp.cutoff, sp.cands[i].om, sp.child_expected, sp.cands[i].cv0);
            if (stop_flag_.load(std::memory_order_relaxed) || sp.cutoff.load(std::memory_order_relaxed) ||
                (sp.parent_cut && sp.parent_cut->load(std::memory_order_relaxed))) {
                break;
            }
            int prev_best = sp.best.load(std::memory_order_relaxed);
            while (v > prev_best) {
                if (sp.best.compare_exchange_weak(prev_best, v, std::memory_order_relaxed)) {
                    sp.best_m.store(sp.cands[i].sq, std::memory_order_relaxed);
                    break;
                }
            }
            int prev_a = sp.alpha.load(std::memory_order_relaxed);
            while (v > prev_a) {
                if (sp.alpha.compare_exchange_weak(prev_a, v, std::memory_order_relaxed)) break;
            }
            if (v >= cur_b) {
                sp.cutoff.store(true, std::memory_order_relaxed);
                active_split_mask_.fetch_and(~(1ULL << s_idx), std::memory_order_relaxed);
                break;
            }
        }
    }

    // Steal HIGHEST-empties active YBWC split respecting worker cap (with adaptive second pass!)
    bool try_steal_once(int tid, uint64_t& nodes, int avoid_idx = -1, bool track_idle = false) {
        uint64_t mask = active_split_mask_.load(std::memory_order_acquire);
        if (avoid_idx >= 0) mask &= ~(1ULL << avoid_idx);
        if (!mask) return false;

        int best_s = -1, best_emp = -1;
        int fb_s = -1, fb_emp = -1;
        uint64_t scan = mask;
        while (scan) {
            int idx = ctz64(scan);
            scan &= scan - 1;
            const SplitNode& sp = splits_[idx];
            int aw = sp.active_workers.load(std::memory_order_relaxed);
            if (aw <= 0 || sp.cutoff.load(std::memory_order_relaxed) || sp.next_idx.load(std::memory_order_relaxed) >= sp.n) continue;
            int e = sp.empties;
            if (aw < sp.max_workers) {
                if (e > best_emp) { best_emp = e; best_s = idx; }
            } else if (aw < std::max(sp.max_workers * 2, 8)) {
                if (e > fb_emp) { fb_emp = e; fb_s = idx; }
            }
        }
        int chosen = (best_s >= 0) ? best_s : fb_s;
        if (chosen < 0) return false;
        int cap = (best_s >= 0) ? splits_[chosen].max_workers : std::max(splits_[chosen].max_workers * 2, 8);
        SplitNode& sp = splits_[chosen];
        int aw = sp.active_workers.load(std::memory_order_acquire);
        while (aw > 0 && aw < cap) {
            if (sp.active_workers.compare_exchange_weak(aw, aw + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                if (track_idle) idle_workers_.fetch_sub(1, std::memory_order_relaxed);
                if (sp.next_idx.load(std::memory_order_relaxed) < sp.n && !sp.cutoff.load(std::memory_order_relaxed)) {
                    work_on_split(chosen, tid, nodes);
                }
                if (track_idle) idle_workers_.fetch_add(1, std::memory_order_relaxed);
                sp.active_workers.fetch_sub(1, std::memory_order_release);
                return true;
            }
        }
        return false;
    }

    int solve_root_seq(uint64_t P, uint64_t O, int alpha, int beta, int empties,
                       int hint_move, int tid, uint64_t& nodes, int& out_best_move, bool allow_ybwc) {
        uint64_t all_moves = othello_v6::legal_moves_v6(P, O);
        if (!all_moves) return -negamax(O, P, -beta, -alpha, empties, true, tid, nodes, nullptr);
        uint64_t moves = (root_allowed_moves_ != ~0ULL && (all_moves & root_allowed_moves_)) ? (all_moves & root_allowed_moves_) : all_moves;
        const bool is_restricted = (moves != all_moves);

        const uint64_t nodes_before = nodes;
        size_t ridx; uint64_t rh1; uint32_t rh2; int rl, ru, rtm = -1;
        if (empties >= 7 && tt_probe_4way(P, O, ridx, rh1, rh2, rl, ru, rtm, cur_mpc_lvl_)) {
            if (rtm >= 0 && !((moves >> rtm) & 1ULL)) rtm = -1;
            if (hint_move < 0 && rtm >= 0) hint_move = rtm;
        }
        if (hint_move >= 0 && !((moves >> hint_move) & 1ULL)) hint_move = -1;

        Cand cands[32]; int n = 0;
        int etc_best = -SCORE_INF, etc_best_m = -1;
        const bool do_root_etc = (empties >= 10);
        uint32_t qp = quadrant_parity(~(P | O));
        int root_ord_d = (empties >= 22) ? 3 : ((empties >= 18) ? 2 : ((empties >= 15) ? 1 : 0));
        if (root_ord_P_ != P || root_ord_O_ != O) {
            root_ord_P_ = P; root_ord_O_ = O;
            for (int k = 0; k < 64; ++k) root_ord_sv_[k] = -9999;
        }
        uint64_t m = moves;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            uint64_t f = calc_flip_v9(P, O, sq);
            if (f == O) { out_best_move = sq; return 64; }
            uint64_t nP = O ^ f, nO = P | f | (1ULL << sq);
            int etc_bonus = 0;
            if (do_root_etc) {
                size_t cidx; uint64_t ch1; uint32_t ch2; int cl, cu, cm, cal = -64, cah = 64;
                if (tt_probe_4way(nP, nO, cidx, ch1, ch2, cl, cu, cm, cur_mpc_lvl_, &cal, &cah)) {
                    int child_lb = -cu;
                    if (child_lb >= beta) {
                        out_best_move = sq;
                        if (!is_restricted) {
                            hash_pos2(P, O, rh1, rh2);
                            tt_store_4way((size_t)(rh1 & tt_mask_), rh1, rh2, alpha, beta, child_lb, sq, empties, cur_mpc_lvl_, node_cost5(nodes - nodes_before));
                        }
                        return child_lb;
                    }
                    int child_ub = -cl;
                    if (child_ub <= alpha) {
                        if (child_ub > etc_best) { etc_best = child_ub; etc_best_m = sq; }
                        continue;
                    }
                    etc_bonus = 400 - (cal + cah) * 16;
                }
            }
            uint64_t om = othello_v6::legal_moves_v6(nP, nO);
            int pr = etc_bonus;
            if (use_gpu_root_) {
                pr += (int)std::lround(gpu_root_priors_[sq] * 1000.0f)
                   - popcnt64(om) * 48 - popcnt64(om & CORNERS_MASK) * 64
                   + ((qp & (1u << sq_quadrant(sq))) ? 24 : 0);
                if (use_gpu_child_v_) {
                    pr += (int)std::lround(gpu_child_vals_[sq] * 180.0f);
                }
                if (om == 0ULL) pr += (othello_v6::legal_moves_v6(nO, nP) != 0ULL) ? 60000 : (final_score(nO, nP) * 500);
            } else {
                pr += -popcnt64(om) * 64 - popcnt64(om & CORNERS_MASK) * 96 + sq_static_prio(sq)
                   + ((qp & (1u << sq_quadrant(sq))) ? 36 : 0);
                if (om == 0ULL) pr += (othello_v6::legal_moves_v6(nO, nP) != 0ULL) ? 6000 : (final_score(nO, nP) * 64);
                else if (sq != hint_move && sq != rtm) {
                    int16_t c_vq4 = 0; int8_t c_b1 = -1, c_b2 = -1;
                    if (nh_active_ && empties >= 17 && probe_neural_hint(nP, nO, c_vq4, c_b1, c_b2)) {
                        pr += -(int)c_vq4 * 24;
                    } else if (root_ord_d > 0) {
                        int sv = root_ord_sv_[sq];
                        if (sv == -9999) {
                            sv = -shallow_mpc_ab(nP, nO, -260, 260, root_ord_d, empties - 1, false, tid, nodes, nullptr, om, cur_mpc_lvl_ < 7);
                            if (stop_flag_.load(std::memory_order_relaxed)) return -SCORE_INF;
                            root_ord_sv_[sq] = (int16_t)sv;
                        }
                        pr += sv * 16;
                    } else if (orderer_ && empties >= 10) {
                        pr -= orderer_->score_fast(nP, nO) * 2;
                    }
                }
            }
            if (sq == hint_move) pr += 200000;
            else if (sq == rtm)  pr += 150000;
            cands[n++] = {sq, nP, nO, om, pr};
        }
        if (n == 0) {
            if (etc_best_m >= 0) out_best_move = etc_best_m;
            if (!is_restricted && empties >= 7 && !stop_flag_.load(std::memory_order_relaxed)) {
                hash_pos2(P, O, rh1, rh2);
                tt_store_4way((size_t)(rh1 & tt_mask_), rh1, rh2, alpha, beta, etc_best, out_best_move, empties, cur_mpc_lvl_, node_cost5(nodes - nodes_before));
            }
            return etc_best;
        }
        std::sort(cands, cands + n, [](const Cand& a, const Cand& b) { return a.prio > b.prio; });

        // 1. Search cands[0] FIRST sequentially (Young Brothers Wait Concept!)
        int orig_alpha = alpha;
        out_best_move = cands[0].sq;
        int best = -negamax(cands[0].nP, cands[0].nO, -beta, -alpha, empties - 1, false, tid, nodes, nullptr, cands[0].om, 0);
        if (stop_flag_.load(std::memory_order_relaxed)) return best;
        if (etc_best > best) { best = etc_best; out_best_move = etc_best_m; }
        if (best > alpha) alpha = best;
        if (alpha >= beta || n == 1) {
            if (!is_restricted && empties >= 7 && !stop_flag_.load(std::memory_order_relaxed)) {
                hash_pos2(P, O, rh1, rh2);
                tt_store_4way((size_t)(rh1 & tt_mask_), rh1, rh2, orig_alpha, beta, best, out_best_move, empties, cur_mpc_lvl_, node_cost5(nodes - nodes_before));
            }
            return best;
        }

        // 2. Dispatch siblings 1..n-1 into YBWC parallel pool!
        const bool is_nws = (alpha + 1 >= beta);
        if (allow_ybwc && is_nws && num_threads_ > 1 && empties >= 13 && n >= 2) {
            int s_idx = alloc_split_slot();
            if (s_idx >= 0) {
                SplitNode& sp = splits_[s_idx];
                sp.n = n - 1;
                for (int i = 1; i < n; ++i) sp.cands[i - 1] = cands[i];
                sp.empties = empties;
                sp.beta = beta;
                sp.req_mpc = cur_mpc_lvl_;
                sp.max_workers = std::min(num_threads_, (empties >= 24) ? 10 : 8);
                sp.child_expected = 2; // root siblings after cands[0] fail-low -> predict child CUT
                sp.alpha.store(alpha, std::memory_order_relaxed);
                sp.best.store(best, std::memory_order_relaxed);
                sp.best_m.store(out_best_move, std::memory_order_relaxed);
                sp.next_idx.store(0, std::memory_order_relaxed);
                sp.cutoff.store(false, std::memory_order_relaxed);
                sp.parent_cut = nullptr;
                sp.active_workers.store(1, std::memory_order_release);

                active_split_mask_.fetch_or(1ULL << s_idx, std::memory_order_release);
                work_on_split(s_idx, tid, nodes);
                active_split_mask_.fetch_and(~(1ULL << s_idx), std::memory_order_release);
                int exp_one = 1;
                while (!sp.active_workers.compare_exchange_weak(exp_one, 0, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    exp_one = 1;
                    if (!try_steal_once(tid, nodes, s_idx, false)) {
                        if (tid == 0 && std::chrono::steady_clock::now() >= deadline_) {
                            time_up_.store(true, std::memory_order_relaxed);
                            stop_flag_.store(true, std::memory_order_relaxed);
                        }
                        #if defined(__x86_64__)
                        __builtin_ia32_pause();
                        #endif
                    }
                }
                best = sp.best.load(std::memory_order_relaxed);
                out_best_move = sp.best_m.load(std::memory_order_relaxed);
                free_split_slot(s_idx);

                if (!is_restricted && empties >= 7 && !stop_flag_.load(std::memory_order_relaxed)) {
                    hash_pos2(P, O, rh1, rh2);
                    tt_store_4way((size_t)(rh1 & tt_mask_), rh1, rh2, orig_alpha, beta, best, out_best_move, empties, cur_mpc_lvl_, node_cost5(nodes - nodes_before));
                }
                return best;
            }
        }

        // Sequential fallback
        for (int i = 1; i < n; ++i) {
            int v;
            if (is_nws) {
                v = -negamax(cands[i].nP, cands[i].nO, -beta, -alpha, empties - 1, false, tid, nodes, nullptr, cands[i].om, 0);
            } else {
                v = -negamax(cands[i].nP, cands[i].nO, -alpha - 1, -alpha, empties - 1, false, tid, nodes, nullptr, cands[i].om, 0);
                if (!stop_flag_.load(std::memory_order_relaxed) && v > alpha && v < beta) {
                    v = -negamax(cands[i].nP, cands[i].nO, -beta, -alpha, empties - 1, false, tid, nodes, nullptr, cands[i].om, 0);
                }
            }
            if (stop_flag_.load(std::memory_order_relaxed)) return best;
            if (v > best) { best = v; out_best_move = cands[i].sq; }
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }
        if (!is_restricted && empties >= 7 && !stop_flag_.load(std::memory_order_relaxed)) {
            hash_pos2(P, O, rh1, rh2);
            tt_store_4way((size_t)(rh1 & tt_mask_), rh1, rh2, orig_alpha, beta, best, out_best_move, empties, cur_mpc_lvl_, node_cost5(nodes - nodes_before));
        }
        return best;
    }

#ifndef OTH9_ETC_MIN
#define OTH9_ETC_MIN 10
#endif
#ifndef OTH6_MIN_SPLIT
#define OTH6_MIN_SPLIT 14
#endif

    int negamax(uint64_t P, uint64_t O, int alpha, int beta, int empties, bool passed,
                int tid, uint64_t& nodes, const std::atomic<bool>* cut_ptr,
                uint64_t pre_moves = ~0ULL, uint8_t expected = 0, int pre_v0 = -9999) {
        if (!P) return -64;
        if (!O) return 64;
        const int req_mpc = cur_mpc_lvl_;
        const bool is_nws = (alpha + 1 >= beta);

        // Fast exact dispatch into zero-atomic L2 Child-TT (emp<=12 exact, emp<=9 MPC) & solve_1..6_nws!
        if (empties <= 6) {
            if (is_nws) {
                if (empties == 6) return solve_6_nws(P, O, alpha, passed, nodes, pre_moves);
                if (empties == 5) return solve_5_nws(P, O, alpha, passed, nodes);
                if (empties == 4) return solve_4_nws(P, O, alpha, passed, nodes);
                uint64_t e = ~(P | O);
                if (empties == 0) return final_score(P, O);
                if (empties == 1) return solve_1_nws(P, O, alpha, ctz64(e), nodes);
                int s0 = ctz64(e); e &= e - 1; int s1 = ctz64(e); e &= e - 1;
                if (empties == 2) return solve_2_nws(P, O, alpha, s0, s1, passed, nodes);
                return solve_3_nws(P, O, alpha, s0, s1, ctz64(e), passed, nodes);
            } else {
                if (empties == 6) return solve_6(P, O, alpha, beta, passed, nodes, pre_moves);
                if (empties == 5) return solve_5(P, O, alpha, beta, passed, nodes);
                if (empties == 4) return solve_4(P, O, alpha, beta, passed, nodes);
                uint64_t e = ~(P | O);
                if (empties == 0) return final_score(P, O);
                if (empties == 1) return solve_1(P, O, alpha, ctz64(e), nodes);
                int s0 = ctz64(e); e &= e - 1; int s1 = ctz64(e); e &= e - 1;
                if (empties == 2) return solve_2(P, O, alpha, beta, s0, s1, passed, nodes);
                return solve_3(P, O, alpha, beta, s0, s1, ctz64(e), passed, nodes);
            }
        }
        if (is_nws && empties <= 10) {
            uint64_t mv = (pre_moves == ~0ULL) ? othello_v6::legal_moves_v6(P, O) : pre_moves;
            return nws_end_ltt<false>(P, O, alpha, empties, mv, passed, tid, nodes, cut_ptr);
        }

        const uint64_t nodes_before = nodes;
        nodes++;
        if (check_abort(nodes, tid, cut_ptr)) return 0;

        // Pillar 3: Egaroucid-style 1-cycle threshold + popcnt pre-filtered 4-dir stability cutoff!
        if (!passed) {
            if (is_nws) {
                int sv;
                if (stability_cut_nws_fast(P, O, alpha, empties, sv)) return sv;
            } else {
                const int thr = STABILITY_THR_NWS[64 - empties] - 2;
                if (beta >= thr && (64 - 2 * popcnt64(O)) < beta) {
                    int ub = 64 - 2 * popcnt64(calc_stability_4dir_v9(O, P));
                    if (ub <= alpha) return ub;
                    if (ub < beta) beta = ub;
                }
                if (alpha <= -thr && (2 * popcnt64(P) - 64) > alpha) {
                    int lb = 2 * popcnt64(calc_stability_4dir_v9(P, O)) - 64;
                    if (lb >= beta) return lb;
                    if (lb > alpha) alpha = lb;
                }
            }
        }

        int tt_move = -1, tt_move2 = -1;
        size_t idx = 0; uint64_t h1 = 0; uint32_t h2 = 0;
        int any_lo = -64, any_hi = 64;
        bool tt_confirmed_all = false;
        bool tt_confirmed_cut = false;
        const bool use_tt = (empties >= 10);
        if (use_tt) {
            int tl, tu, tm, tm2 = -1;
            if (tt_probe_4way(P, O, idx, h1, h2, tl, tu, tm, req_mpc, &any_lo, &any_hi, &tm2)) {
                if (tl >= beta) return tl;
                if (tu <= alpha) return tu;
                if (tl > alpha) alpha = tl;
                if (tu < beta)  beta  = tu;
                if (alpha >= beta) return alpha;
                tt_move = tm;
                tt_move2 = tm2;
                if (any_hi <= alpha + 2) { expected = 1; tt_confirmed_all = true; }
                else if (any_lo > alpha) { expected = 2; tt_confirmed_cut = true; }
            }
        }
        const int orig_alpha = alpha;

        uint64_t moves = (pre_moves == ~0ULL) ? othello_v6::legal_moves_v6(P, O) : pre_moves;
        if (moves == 0ULL) {
            if (passed) return final_score(P, O);
            return -negamax(O, P, -beta, -alpha, empties, true, tid, nodes, cut_ptr, ~0ULL,
                            (expected == 1) ? 2 : ((expected == 2) ? 1 : 0));
        }

        // V11 Phase 2: One-shot read-only NeuralHintTT probe for top-tree MPC + policy move ordering!
        bool nh_hit = false; int16_t nh_vq4 = 0; int8_t nh_b1 = -1, nh_b2 = -1;
        if (nh_active_ && empties >= 16) {
            nh_hit = probe_neural_hint(P, O, nh_vq4, nh_b1, nh_b2);
        }

        // ====================================================================
        // Pillar 4: V22 Egaroucid-Grade Multi-Stage Calibrated MPC (emp >= 11!)
        //   - Stage 0 (emp >= 11): ZERO-NODE asymmetric static d0 cutoff
        //   - Stage 1 (emp >= 11): parity-matched d=2/3 w/ 3-band safe sigma
        //   - Stage 2 (emp >= 14): parity-matched d=4/5 w/ 3-band safe sigma
        //   - Stage 3 (emp >= 19): parity-matched d=6/7 w/ recursive inner MPC
        //   - Stage 4 (emp >= 23): deep Egaroucid d=8/9 w/ recursive inner MPC
        // ====================================================================
        if (req_mpc < 7 && is_nws && empties >= 11 && alpha >= -60 && beta <= 60) {
            const int mid = (alpha & 1) ? alpha : beta; // unique odd midpoint!
            const int mid4 = mid * 4;
            const int ret_hi = mid + 1;
            const int ret_lo = mid - 1;

            float z;
            if (req_mpc <= 1) {
                z = (mpc_z_call_override_ > 0.0f && mpc_z_call_override_ < 1.80f) ? mpc_z_call_override_ : 1.35f;
            } else if (req_mpc == 2) {
                z = (mpc_z_call_override_ >= 1.80f) ? mpc_z_call_override_ : 1.86f;
            } else {
                float z3_base = (mpc_z3_override_ > 0.0f) ? mpc_z3_override_ : 2.22f;
                z = (mpc_z_call_override_ > z3_base) ? mpc_z_call_override_ : z3_base;
            }
            float sc_sig = orderer_v5_ ? orderer_v5_->eg_sigma_scale() : 1.0f;
            if (mpc_sigma_override_ > 0.0f) sc_sig *= mpc_sigma_override_;

            // V22 Final: Proven 4-Stage Egaroucid-Calibrated MPC (Stage 0 >=11, Stage 1 >=12, Stage 2 >=14, Stage 3 >=19, Stage 4 >=23)!
            // - Odd emp: positive +1.5..+2.0d bias -> bias_hi=+6/+5, bias_lo=+4/+2
            // - Even emp >=16: negative -0.8..-1.2d bias -> bias_lo=-2 (protects even emp low cuts!)
            // - nh_hit ONLY scales Stage 0 (v0 = nh_vq4); Stage 1..4 use pattern eval_eg_mpc_q4 and NEVER inherit 0.82x!
            const int par_bit = empties & 1;
            const int bias_hi = par_bit ? ((empties >= 20) ? 6 : 5) : 0;
            const int bias_lo = par_bit ? ((empties >= 20) ? 4 : 2) : ((empties >= 16) ? -2 : 0);
            const ShallowTTEntry* mste = stt_probe_2way(tid, P, O, (uint8_t)req_mpc);
            const bool mste_hit = (mste != nullptr);

            int v0 = nh_hit ? (int)nh_vq4 : ((pre_v0 != -9999) ? pre_v0 : eval_eg_mpc_q4(P, O, empties, moves));

            // Stage 0 (emp >= 11): Calibrated Neural Cut (nh_hit: sig0_nh=3.70d!) or Asymmetric Static Pattern Cut!
            if (nh_hit) {
                float sig0_nh = nh_sigma_;
                int mar_nh_hi = (int)std::ceil((z + 0.30f) * sig0_nh * 4.0f);
                int mar_nh_lo = (int)std::ceil((z + 0.55f) * sig0_nh * 4.0f);
                if (v0 >= mid4 + mar_nh_hi) {
                    if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_hi, -1, empties, req_mpc, 1);
                    return ret_hi;
                } else if (v0 <= mid4 - mar_nh_lo) {
                    if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_lo, -1, empties, req_mpc, 1);
                    return ret_lo;
                }
                if (expected == 0 && !tt_confirmed_cut && v0 <= alpha * 4 - 22) expected = 1;
            } else {
                float sig0 = 6.15f * sc_sig;
                int mar0_hi = (int)std::ceil((z + ((empties >= 17) ? 1.05f : 1.35f)) * sig0 * 4.0f);
                int mar0_lo = (int)std::ceil((z + ((empties >= 17) ? 2.25f : 2.45f)) * sig0 * 4.0f);
                if (v0 >= mid4 + mar0_hi) {
                    if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_hi, -1, empties, req_mpc, 1);
                    return ret_hi;
                } else if (v0 <= mid4 - mar0_lo) {
                    if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_lo, -1, empties, req_mpc, 1);
                    return ret_lo;
                }
            }

            // Fail-soft stage-to-stage hints (de-biased onto true/d0 scale): skips doomed deeper probes after shallower refutation!
            int hi_hint = v0, lo_hint = v0;

            // Stage 1 (emp >= 12): parity-matched d=2/3 pre-check (emp=11 Stage 0 only -> 0 emp=24 WDL errors!)
            if (empties >= 12) {
                const int d1 = 2 + par_bit;
                float sig1 = ((empties >= 20) ? ((d1 == 2) ? 5.15f : 5.00f)
                            : ((empties >= 16) ? ((d1 == 2) ? 5.65f : 5.70f)
                                               : ((d1 == 2) ? 6.45f : 6.50f))) * sc_sig;
                int mar1 = (int)std::ceil(z * sig1 * 4.0f);
                int eb1 = mid4 + mar1 + bias_hi;
                int ea1 = mid4 - mar1 + bias_lo;
                if (mste_hit && (int)mste->depth >= d1) {
                    if (eb1 <= 256 && (int)mste->lo >= eb1) {
                        if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_hi, -1, empties, req_mpc, 2);
                        return ret_hi;
                    }
                    if (ea1 >= -256 && (int)mste->hi <= ea1) {
                        if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_lo, -1, empties, req_mpc, 2);
                        return ret_lo;
                    }
                }
                int gate1 = std::max(4, mar1 - ((empties >= 16) ? 8 : 16));
                if (hi_hint >= mid4 + gate1) {
                    if (eb1 <= 256) {
                        int v1 = shallow_mpc_ab(P, O, eb1 - 1, eb1, d1, empties, false, tid, nodes, cut_ptr, moves, true, v0);
                        if (is_aborted(cut_ptr)) return 0;
                        if (v1 >= eb1) {
                            if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_hi, -1, empties, req_mpc, node_cost5(nodes - nodes_before));
                            return ret_hi;
                        }
                        if (v1 - bias_hi < hi_hint) hi_hint = v1 - bias_hi;
                    }
                } else if (lo_hint <= mid4 - gate1) {
                    if (ea1 >= -256) {
                        int v1 = shallow_mpc_ab(P, O, ea1, ea1 + 1, d1, empties, false, tid, nodes, cut_ptr, moves, true, v0);
                        if (is_aborted(cut_ptr)) return 0;
                        if (v1 <= ea1) {
                            if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_lo, -1, empties, req_mpc, node_cost5(nodes - nodes_before));
                            return ret_lo;
                        }
                        if (v1 - bias_lo > lo_hint) lo_hint = v1 - bias_lo;
                    }
                }
            }

            // Stage 2 (emp >= 14): parity-matched d=4/5 probe w/ 3-band calibrated sigma + fail-soft gating
            if (empties >= 14) {
                const int d_s = 4 + par_bit;
                float sig_s = ((empties >= 20) ? ((d_s == 4) ? 4.80f : 4.65f)
                             : ((empties >= 16) ? ((d_s == 4) ? 5.20f : 5.25f)
                                                : ((d_s == 4) ? 5.55f : 5.55f))) * sc_sig;
                int mar = (int)std::ceil(z * sig_s * 4.0f);
                int eb = mid4 + mar + bias_hi;
                int ea = mid4 - mar + bias_lo;
                if (mste_hit && (int)mste->depth >= d_s) {
                    if (eb <= 256 && (int)mste->lo >= eb) {
                        if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_hi, -1, empties, req_mpc, 2);
                        return ret_hi;
                    }
                    if (ea >= -256 && (int)mste->hi <= ea) {
                        if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_lo, -1, empties, req_mpc, 2);
                        return ret_lo;
                    }
                }
                int gate = std::max(4, mar - 16);
                if (hi_hint >= mid4 + gate) {
                    if (eb <= 256) {
                        int v2 = shallow_mpc_ab(P, O, eb - 1, eb, d_s, empties, false, tid, nodes, cut_ptr, moves, true, v0);
                        if (is_aborted(cut_ptr)) return 0;
                        if (v2 >= eb) {
                            if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_hi, -1, empties, req_mpc, node_cost5(nodes - nodes_before));
                            return ret_hi;
                        }
                        if (v2 - bias_hi < hi_hint) hi_hint = v2 - bias_hi;
                    }
                } else if (lo_hint <= mid4 - gate) {
                    if (ea >= -256) {
                        int v2 = shallow_mpc_ab(P, O, ea, ea + 1, d_s, empties, false, tid, nodes, cut_ptr, moves, true, v0);
                        if (is_aborted(cut_ptr)) return 0;
                        if (v2 <= ea) {
                            if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_lo, -1, empties, req_mpc, node_cost5(nodes - nodes_before));
                            return ret_lo;
                        }
                        if (v2 - bias_lo > lo_hint) lo_hint = v2 - bias_lo;
                    }
                }
            }

            // Stage 3 (emp >= 19 for lvl>=2, emp >= 22 for lvl=1): empirically calibrated d=6/7 probe!
            if ((empties >= 19 && req_mpc >= 2) || (empties >= 22 && req_mpc == 1)) {
                const int d3 = 6 + par_bit;
                float sig3 = ((empties >= 25) ? ((d3 == 6) ? 4.35f : 4.20f)
                                              : ((d3 == 6) ? 4.65f : 4.50f)) * sc_sig;
                int mar3 = (int)std::ceil(z * sig3 * 4.0f);
                int eb3 = mid4 + mar3 + bias_hi;
                int ea3 = mid4 - mar3 + bias_lo;
                if (mste_hit && (int)mste->depth >= d3) {
                    if (eb3 <= 256 && (int)mste->lo >= eb3) {
                        if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_hi, -1, empties, req_mpc, 2);
                        return ret_hi;
                    }
                    if (ea3 >= -256 && (int)mste->hi <= ea3) {
                        if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_lo, -1, empties, req_mpc, 2);
                        return ret_lo;
                    }
                }
                int gate3 = std::max(4, mar3 - 14);
                if (hi_hint >= mid4 + gate3) {
                    if (eb3 <= 256) {
                        int v3 = shallow_mpc_ab(P, O, eb3 - 1, eb3, d3, empties, false, tid, nodes, cut_ptr, moves, true, v0);
                        if (is_aborted(cut_ptr)) return 0;
                        if (v3 >= eb3) {
                            if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_hi, -1, empties, req_mpc, node_cost5(nodes - nodes_before));
                            return ret_hi;
                        }
                        if (v3 - bias_hi < hi_hint) hi_hint = v3 - bias_hi;
                    }
                } else if (lo_hint <= mid4 - gate3) {
                    if (ea3 >= -256) {
                        int v3 = shallow_mpc_ab(P, O, ea3, ea3 + 1, d3, empties, false, tid, nodes, cut_ptr, moves, true, v0);
                        if (is_aborted(cut_ptr)) return 0;
                        if (v3 <= ea3) {
                            if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_lo, -1, empties, req_mpc, node_cost5(nodes - nodes_before));
                            return ret_lo;
                        }
                        if (v3 - bias_lo > lo_hint) lo_hint = v3 - bias_lo;
                    }
                }
            }

            // Stage 4 (emp >= 23 && req_mpc >= 2, or emp >= 26 && req_mpc == 1): deep Egaroucid-grade d=8/9 ProbCut w/ 2-way-STT recursive inner MPC!
            if ((empties >= 23 && req_mpc >= 2) || (empties >= 26 && req_mpc == 1)) {
                const int d4 = 8 + par_bit;
                float sig4 = ((d4 == 8) ? 3.85f : 3.75f) * sc_sig;
                int mar4 = (int)std::ceil(z * sig4 * 4.0f);
                int eb4 = mid4 + mar4 + bias_hi;
                int ea4 = mid4 - mar4 + bias_lo;
                if (mste_hit && (int)mste->depth >= d4) {
                    if (eb4 <= 256 && (int)mste->lo >= eb4) {
                        if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_hi, -1, empties, req_mpc, 2);
                        return ret_hi;
                    }
                    if (ea4 >= -256 && (int)mste->hi <= ea4) {
                        if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_lo, -1, empties, req_mpc, 2);
                        return ret_lo;
                    }
                }
                int gate4 = std::max(4, mar4 - 12);
                if (hi_hint >= mid4 + gate4) {
                    if (eb4 <= 256) {
                        int v4 = shallow_mpc_ab(P, O, eb4 - 1, eb4, d4, empties, false, tid, nodes, cut_ptr, moves, true, v0);
                        if (is_aborted(cut_ptr)) return 0;
                        if (v4 >= eb4) {
                            if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_hi, -1, empties, req_mpc, node_cost5(nodes - nodes_before));
                            return ret_hi;
                        }
                    }
                } else if (lo_hint <= mid4 - gate4) {
                    if (ea4 >= -256) {
                        int v4 = shallow_mpc_ab(P, O, ea4, ea4 + 1, d4, empties, false, tid, nodes, cut_ptr, moves, true, v0);
                        if (is_aborted(cut_ptr)) return 0;
                        if (v4 <= ea4) {
                            if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, ret_lo, -1, empties, req_mpc, node_cost5(nodes - nodes_before));
                            return ret_lo;
                        }
                    }
                }
            }
        }

        int best = -SCORE_INF;
        int best_m = -1;
        bool searched_first = false;

        // 1. Try TT move (or V11 GPU NeuralHint top-1 policy move) IMMEDIATELY unless predicted ALL-node early split!
        if (tt_move < 0 && nh_hit && nh_b1 >= 0 && ((moves >> nh_b1) & 1ULL)) {
            tt_move = (int)nh_b1;
        }
        const bool want_all_early_split = ((tt_confirmed_all || (expected == 1 && !tt_confirmed_cut && empties >= 19)) &&
                                           is_nws && num_threads_ > 1 && empties >= 17 &&
                                           idle_workers_.load(std::memory_order_relaxed) > 0 &&
                                           free_split_mask_.load(std::memory_order_relaxed) != 0ULL &&
                                           popcnt64(moves) >= 3);
        if (!want_all_early_split && tt_move >= 0 && ((moves >> tt_move) & 1ULL)) {
            uint64_t f = calc_flip_v9(P, O, tt_move);
            if (f == O) {
                if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, 64, tt_move, empties, req_mpc, 1);
                return 64;
            }
            uint8_t c1_exp = (expected == 2) ? 1 : ((expected == 1) ? 2 : 0);
            int v = -negamax(O ^ f, P | f | (1ULL << tt_move), -beta, -alpha, empties - 1, false, tid, nodes, cut_ptr, ~0ULL, c1_exp);
            if (is_aborted(cut_ptr)) return 0;
            best = v; best_m = tt_move; searched_first = true;
            if (v > alpha) alpha = v;
            if (alpha >= beta) {
                if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, best, best_m, empties, req_mpc, node_cost5(nodes - nodes_before));
                return best;
            }
            moves &= ~(1ULL << tt_move);
            if (moves == 0ULL) {
                if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, best, best_m, empties, req_mpc, node_cost5(nodes - nodes_before));
                return best;
            }
            // V18b Egaroucid EGAROUCID_END_TT2_MODE: try 2nd TT move before paying for sibling shallow-AB ordering!
            if (empties >= 14 && tt_move2 >= 0 && ((moves >> tt_move2) & 1ULL)) {
                uint64_t f2 = calc_flip_v9(P, O, tt_move2);
                if (f2 == O) {
                    if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, 64, tt_move2, empties, req_mpc, 1);
                    return 64;
                }
                int v2 = -negamax(O ^ f2, P | f2 | (1ULL << tt_move2), -beta, -alpha, empties - 1, false, tid, nodes, cut_ptr, ~0ULL, 0);
                if (is_aborted(cut_ptr)) return 0;
                if (v2 > best) { best = v2; best_m = tt_move2; }
                if (v2 > alpha) alpha = v2;
                if (alpha >= beta) {
                    if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, best, best_m, empties, req_mpc, node_cost5(nodes - nodes_before));
                    return best;
                }
                moves &= ~(1ULL << tt_move2);
                if (moves == 0ULL) {
                    if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, best, best_m, empties, req_mpc, node_cost5(nodes - nodes_before));
                    return best;
                }
            }
        }

        // 2. Generate remaining siblings with Prefetched ETC + Egaroucid-Calibrated Move Ordering!
        const bool only_one = ((moves & (moves - 1ULL)) == 0ULL);
        const bool do_etc = (empties >= OTH9_ETC_MIN);

        struct RawChild { int sq; uint64_t nP, nO; size_t cidx; uint64_t ch1; uint32_t ch2; };
        RawChild raw[32];
        int nr = 0;
        {
            uint64_t m = moves;
            while (m) {
                int sq = ctz64(m); m &= m - 1;
                uint64_t f = calc_flip_v9(P, O, sq);
                if (f == O) {
                    if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, 64, sq, empties, req_mpc, 1);
                    return 64;
                }
                uint64_t nP = O ^ f, nO = P | f | (1ULL << sq);
                size_t cidx = 0; uint64_t ch1 = 0; uint32_t ch2 = 0;
                if (do_etc) {
                    hash_pos2(nP, nO, ch1, ch2);
                    cidx = (size_t)(ch1 & tt_mask_);
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
                    if (!only_one) _mm_prefetch((const char*)&tt_[cidx], _MM_HINT_T0);
#endif
                }
                raw[nr++] = {sq, nP, nO, cidx, ch1, ch2};
            }
        }

        // V22b Egaroucid-calibrated shallow ordering depth + child TT bound reuse + pre_v0 caching!
        int ord_d_child = -1;
        if (req_mpc == 7) {
            if (empties >= 24) ord_d_child = 3;
            else if (empties >= 19) ord_d_child = 2;
            else if (empties >= 16) ord_d_child = 1;
            else if (empties >= 14) ord_d_child = 0;
        } else if (req_mpc <= 1) {
            if (empties >= 25) ord_d_child = 2;
            else if (empties >= 21) ord_d_child = 1;
            else if (empties >= 15) ord_d_child = 0;
        } else {
            if (empties >= 24) ord_d_child = 3;
            else if (empties >= 20) ord_d_child = 2;
            else if (empties >= 17) ord_d_child = 1;
            else if (empties >= 13) ord_d_child = 0;
        }
        const bool do_pat = (ord_d_child < 0 && orderer_ != nullptr && empties >= 10);

        Cand cands[32]; int n = 0;
        uint32_t qp = quadrant_parity(~(P | O));
        for (int r = 0; r < nr; ++r) {
            const int sq = raw[r].sq;
            const uint64_t nP = raw[r].nP, nO = raw[r].nO;

            int etc_bonus = 0;
            bool has_child_tt_est = false;
            int child_tt_est = 0;
            if (do_etc) {
                int cl, cu, cm, cal = -64, cah = 64;
                if (tt_probe_4way_pre(raw[r].cidx, raw[r].ch1, raw[r].ch2, cl, cu, cm, req_mpc, &cal, &cah)) {
                    int child_lb_for_me = -cu;
                    if (child_lb_for_me >= beta) {
                        if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, child_lb_for_me, sq, empties, req_mpc, node_cost5(nodes - nodes_before));
                        return child_lb_for_me;
                    }
                    int child_ub_for_me = -cl;
                    if (child_ub_for_me <= alpha) {
                        if (child_ub_for_me > best) { best = child_ub_for_me; best_m = sq; }
                        continue;
                    }
                    etc_bonus = 200;
                    if (cal > -64 || cah < 64) {
                        has_child_tt_est = true;
                        child_tt_est = -(cal + cah) * 2; // q4 scale midpoint estimate from prior-level TT!
                    }
                }
            }

            uint64_t om = ~0ULL;
            int pr = 0;
            int16_t cv0 = -9999;
            if (!only_one) {
                om = othello_v6::legal_moves_v6(nP, nO);
                if (om == 0ULL) {
                    if (othello_v6::legal_moves_v6(nO, nP) == 0ULL) {
                        int tv = final_score(nO, nP);
                        if (tv >= beta) {
                            if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, tv, sq, empties, req_mpc, node_cost5(nodes - nodes_before));
                            return tv;
                        }
                        if (tv > best) { best = tv; best_m = sq; }
                        if (tv > alpha) alpha = tv;
                        continue;
                    }
                    pr = 12000;
                } else {
                    int nm = popcnt64(om) + popcnt64(om & CORNERS_MASK);
                    // Immediate search on forced reply (nm <= 1) at emp <= 14 when NWS!
                    if (is_nws && empties <= 14 && nm <= 1 && !want_all_early_split) {
                        int v = -negamax(nP, nO, -beta, -alpha, empties - 1, false, tid, nodes, cut_ptr, om, 0);
                        if (is_aborted(cut_ptr)) return 0;
                        if (v > best) { best = v; best_m = sq; }
                        if (v > alpha) alpha = v;
                        if (alpha >= beta) {
                            if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, best, best_m, empties, req_mpc, node_cost5(nodes - nodes_before));
                            return best;
                        }
                        continue;
                    }
                    pr = (38 - nm) * 64 + sq_static_prio(sq)
                       + ((qp & (1u << sq_quadrant(sq))) ? 36 : 0) + etc_bonus;
                    if (sq == tt_move) pr += 200000;
                    if (nh_hit && sq == (int)nh_b2) pr += 2400;
                    if (ord_d_child >= 0) {
                        int sv;
                        int16_t c_vq4 = 0; int8_t c_b1 = -1, c_b2 = -1;
                        if (nh_active_ && empties >= 17 && probe_neural_hint(nP, nO, c_vq4, c_b1, c_b2)) {
                            sv = -(int)c_vq4;
                        } else if (has_child_tt_est && ord_d_child <= 1) {
                            sv = child_tt_est;
                        } else if (ord_d_child == 0) {
                            int e0 = eval_eg_mpc_q4(nP, nO, empties - 1, om);
                            cv0 = (int16_t)e0;
                            sv = -e0;
                        } else {
                            int sa = std::max(-260, -beta * 4 - 32);
                            int sb = std::min( 260, -alpha * 4 + 32);
                            if (sa >= sb) { sa = -260; sb = 260; }
                            sv = -shallow_mpc_ab(nP, nO, sa, sb, ord_d_child, empties - 1, false, tid, nodes, cut_ptr, om, ord_d_child >= 3);
                            if (is_aborted(cut_ptr)) return 0;
                            if (has_child_tt_est) sv = (sv + child_tt_est) >> 1;
                        }
                        pr += sv * 16;
                    } else if (do_pat) {
                        pr -= orderer_->score_fast(nP, nO) * 4;
                    }
                }
            }
            cands[n++] = {sq, nP, nO, om, pr, cv0};
        }

        if (n == 0) {
            if (use_tt && !is_aborted(cut_ptr)) {
                tt_store_4way(idx, h1, h2, orig_alpha, beta, best, best_m, empties, req_mpc, node_cost5(nodes - nodes_before));
            }
            return best;
        }

        // Sort best-first (insertion sort for small n)
        if (n > 1) {
            for (int i = 1; i < n; ++i) {
                Cand key = cands[i];
                int j = i - 1;
                while (j >= 0 && cands[j].prio < key.prio) { cands[j + 1] = cands[j]; --j; }
                cands[j + 1] = key;
            }
        }

        auto run_split_from = [&](int from_idx, int max_w, uint8_t c_exp) -> bool {
            int rem_n = n - from_idx;
            if (rem_n < 2) return false;
            int s_idx = alloc_split_slot();
            if (s_idx < 0) return false;
            SplitNode& sp = splits_[s_idx];
            sp.n = rem_n;
            for (int i = 0; i < rem_n; ++i) sp.cands[i] = cands[from_idx + i];
            sp.empties = empties;
            sp.beta = beta;
            sp.req_mpc = req_mpc;
            sp.max_workers = max_w;
            sp.child_expected = c_exp;
            sp.alpha.store(alpha, std::memory_order_relaxed);
            sp.best.store(best, std::memory_order_relaxed);
            sp.best_m.store(best_m, std::memory_order_relaxed);
            sp.next_idx.store(0, std::memory_order_relaxed);
            sp.cutoff.store(false, std::memory_order_relaxed);
            sp.parent_cut = cut_ptr;
            sp.active_workers.store(1, std::memory_order_release);

            active_split_mask_.fetch_or(1ULL << s_idx, std::memory_order_release);
            work_on_split(s_idx, tid, nodes);
            active_split_mask_.fetch_and(~(1ULL << s_idx), std::memory_order_release);
            int exp_one = 1;
            while (!sp.active_workers.compare_exchange_weak(exp_one, 0, std::memory_order_acq_rel, std::memory_order_acquire)) {
                exp_one = 1;
                if (!try_steal_once(tid, nodes, s_idx, false)) {
                    if (tid == 0 && std::chrono::steady_clock::now() >= deadline_) {
                        time_up_.store(true, std::memory_order_relaxed);
                        stop_flag_.store(true, std::memory_order_relaxed);
                    }
                    #if defined(__x86_64__)
                    __builtin_ia32_pause();
                    #endif
                }
            }
            best = sp.best.load(std::memory_order_relaxed);
            best_m = sp.best_m.load(std::memory_order_relaxed);
            free_split_slot(s_idx);
            return true;
        };

        // Pillar 6: ALL-node early split (split immediately from cands[0] when predicted ALL!)
        if (want_all_early_split && !searched_first && n >= 3 && run_split_from(0, std::min(num_threads_, 6), 2)) {
            if (use_tt && !is_aborted(cut_ptr)) {
                tt_store_4way(idx, h1, h2, orig_alpha, beta, best, best_m, empties, req_mpc, node_cost5(nodes - nodes_before));
            }
            return best;
        }

        int start_i = 0;
        if (!searched_first) {
            uint8_t c0_exp = (expected == 2) ? 1 : ((expected == 1) ? 2 : 0);
            int v = -negamax(cands[0].nP, cands[0].nO, -beta, -alpha, empties - 1, false, tid, nodes, cut_ptr, cands[0].om, c0_exp, cands[0].cv0);
            if (is_aborted(cut_ptr)) return 0;
            if (v > best) { best = v; best_m = cands[0].sq; }
            if (v > alpha) alpha = v;
            if (alpha >= beta) {
                if (use_tt) tt_store_4way(idx, h1, h2, orig_alpha, beta, best, best_m, empties, req_mpc, node_cost5(nodes - nodes_before));
                return best;
            }
            start_i = 1;
        }

        // Sequential loop with YBWC split + Retry-Split (YBWC_RETRY_SHARED_SPLIT) whenever idle workers appear!
        const int split_min = (req_mpc < 7) ? (OTH6_MIN_SPLIT + 1) : OTH6_MIN_SPLIT;
        const int sp_w = (empties >= 22) ? 8 : ((empties >= 18) ? 6 : 4);
        const uint8_t sib_exp = (expected == 1) ? 2 : 0;
        for (int i = start_i; i < n; ++i) {
            if (is_nws && num_threads_ > 1 && empties >= split_min && (n - i) >= 2 &&
                idle_workers_.load(std::memory_order_relaxed) > 0 &&
                free_split_mask_.load(std::memory_order_relaxed) != 0ULL) {
                if (run_split_from(i, sp_w, sib_exp)) break;
            }
            int v;
            if (is_nws) {
                v = -negamax(cands[i].nP, cands[i].nO, -beta, -alpha, empties - 1, false, tid, nodes, cut_ptr, cands[i].om, sib_exp, cands[i].cv0);
            } else {
                v = -negamax(cands[i].nP, cands[i].nO, -alpha - 1, -alpha, empties - 1, false, tid, nodes, cut_ptr, cands[i].om, 0, cands[i].cv0);
                if (!is_aborted(cut_ptr) && v > alpha && v < beta) {
                    v = -negamax(cands[i].nP, cands[i].nO, -beta, -alpha, empties - 1, false, tid, nodes, cut_ptr, cands[i].om, 0, cands[i].cv0);
                }
            }
            if (is_aborted(cut_ptr)) return 0;
            if (v > best) { best = v; best_m = cands[i].sq; }
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }

        if (use_tt && !is_aborted(cut_ptr)) {
            tt_store_4way(idx, h1, h2, orig_alpha, beta, best, best_m, empties, req_mpc, node_cost5(nodes - nodes_before));
        }
        return best;
    }

    void start_workers() {
        int n_helpers = num_threads_ - 1;
        if (n_helpers <= 0) return;
        workers_.reserve(n_helpers);
        for (int i = 0; i < n_helpers; ++i) {
            workers_.emplace_back([this, tid = i + 1]() {
#if defined(__linux__)
                if (pin_ccd1_) {
                    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(8 + (tid & 7), &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
                } else if (pin_mode_ == 1) {
                    int cpu = (tid < 8) ? tid : (16 + (tid - 8));
                    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpu, &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
                } else if (pin_mode_ == 2) {
                    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(tid & 15, &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
                }
#endif
                uint64_t seen_session = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_start_.wait(lk, [&]() { return shutdown_ || job_epoch_ > seen_session; });
                        if (shutdown_) return;
                        seen_session = job_epoch_;
                    }
                    uint64_t seen_win = session_start_win_.load(std::memory_order_acquire);
                    while (session_active_.load(std::memory_order_acquire)) {
                        uint64_t cur_win = win_epoch_.load(std::memory_order_acquire);
                        if (cur_win == seen_win) {
                            #if defined(__x86_64__)
                            __builtin_ia32_pause();
                            #endif
                            continue;
                        }
                        seen_win = cur_win;
                        uint64_t ln = 0;
                        while (!window_done_.load(std::memory_order_relaxed) && !stop_flag_.load(std::memory_order_relaxed)) {
                            if (active_split_mask_.load(std::memory_order_relaxed) != 0ULL) {
                                if (!try_steal_once(tid, ln, -1, true)) {
                                    #if defined(__x86_64__)
                                    __builtin_ia32_pause();
                                    #endif
                                }
                            } else {
                                #if defined(__x86_64__)
                                __builtin_ia32_pause();
                                #endif
                            }
                        }
                        t_nodes_[tid].val.store(ln, std::memory_order_relaxed);
                        win_active_.fetch_sub(1, std::memory_order_release);
                    }
                    if (active_helpers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(mtx_);
                        cv_done_.notify_one();
                    }
                }
            });
        }
    }

    void stop_workers() {
        if (workers_.empty()) return;
        session_active_.store(false, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(mtx_); shutdown_ = true; cv_start_.notify_all(); }
        for (auto& w : workers_) if (w.joinable()) w.join();
        workers_.clear();
    }

    void begin_worker_session() {
        int n_helpers = (int)workers_.size();
        if (n_helpers <= 0) return;
        if (session_depth_++ > 0) return;
        session_start_win_.store(win_epoch_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            session_active_.store(true, std::memory_order_release);
            active_helpers_.store(n_helpers, std::memory_order_relaxed);
            job_epoch_++;
        }
        cv_start_.notify_all();
    }

    void end_worker_session() {
        int n_helpers = (int)workers_.size();
        if (n_helpers <= 0 || session_depth_ <= 0) return;
        if (--session_depth_ > 0) return;
        session_active_.store(false, std::memory_order_release);
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return active_helpers_.load(std::memory_order_acquire) == 0; });
        }
    }

    struct ScopedWorkerSession {
        ExactEndgameSolverV5& s;
        bool on;
        ScopedWorkerSession(ExactEndgameSolverV5& solver, bool enable) : s(solver), on(enable) {
            if (on) s.begin_worker_session();
        }
        ~ScopedWorkerSession() {
            if (on) s.end_worker_session();
        }
    };

    int run_ybwc_window(uint64_t P, uint64_t O, int alpha, int beta, int empties,
                        int hint_move, uint64_t& total_nodes, int& out_best_move) {
        time_up_.store(false, std::memory_order_relaxed);
        int n_helpers = (int)workers_.size();
        if (n_helpers <= 0 || empties < 13) {
            return solve_root_seq(P, O, alpha, beta, empties, hint_move, 0, total_nodes, out_best_move, false);
        }

        ScopedWorkerSession fallback_session(*this, session_depth_ == 0);

        active_split_mask_.store(0ULL, std::memory_order_relaxed);
        free_split_mask_.store(~0ULL, std::memory_order_relaxed);
        idle_workers_.store(n_helpers, std::memory_order_relaxed);
        window_done_.store(false, std::memory_order_relaxed);
        stop_flag_.store(false, std::memory_order_relaxed);
        win_active_.store(n_helpers, std::memory_order_relaxed);
        win_epoch_.fetch_add(1, std::memory_order_release);

        uint64_t main_nodes = 0;
        int bm = hint_move;
        int v = solve_root_seq(P, O, alpha, beta, empties, hint_move, 0, main_nodes, bm, true);

        window_done_.store(true, std::memory_order_release);
        while (win_active_.load(std::memory_order_acquire) > 0) {
            #if defined(__x86_64__)
            __builtin_ia32_pause();
            #endif
        }

        total_nodes += main_nodes;
        for (int i = 1; i <= n_helpers; ++i) total_nodes += t_nodes_[i].val.load(std::memory_order_relaxed);

        if (!time_up_.load(std::memory_order_relaxed)) {
            stop_flag_.store(false, std::memory_order_relaxed);
            out_best_move = bm;
        }
        return v;
    }

    void update_inner_mpc_margins() {
        float rel_sc = orderer_v5_ ? (orderer_v5_->eg_sigma_scale() * (1.0f / 0.90f)) : 1.0f;
        if (mpc_sigma_override_ > 0.0f) rel_sc *= mpc_sigma_override_;
        if (std::fabs(rel_sc - 1.0f) < 1e-4f) {
            inner_mar_d3_ = 52; inner_mar_d4_ = 56; inner_mar_d5_ = 60;
            inner_mar_d4_sub_ = 48; inner_mar_d5_sub_ = 52; inner_mar2_ = 46;
        } else {
            float isc = std::max(0.75f, std::min(1.15f, rel_sc));
            inner_mar_d3_     = std::max(40, (int)std::lround(52.0f * isc));
            inner_mar_d4_     = std::max(43, (int)std::lround(56.0f * isc));
            inner_mar_d5_     = std::max(46, (int)std::lround(60.0f * isc));
            inner_mar_d4_sub_ = std::max(38, (int)std::lround(48.0f * isc));
            inner_mar_d5_sub_ = std::max(40, (int)std::lround(52.0f * isc));
            inner_mar2_       = std::max(36, (int)std::lround(46.0f * isc));
        }
    }

    int num_threads_ = 16;
    bool pin_ccd1_ = false;
    int pin_mode_ = 1;
    bool use_gpu_root_ = false;
    bool use_gpu_child_v_ = false;
    float gpu_root_priors_[64] = {};
    float gpu_child_vals_[64] = {};
    int cur_mpc_lvl_ = 7;
    uint64_t root_allowed_moves_ = ~0ULL;
    uint64_t root_ord_P_ = 0ULL, root_ord_O_ = 0ULL;
    int16_t root_ord_sv_[64] = {};
    float mpc_sigma_override_ = 0.0f;
    float mpc_z3_override_ = 0.0f;
    float mpc_z_call_override_ = -1.0f;
    float nh_sigma_ = 3.70f;
    int inner_mar_d3_ = 52, inner_mar_d4_ = 56, inner_mar_d5_ = 60;
    int inner_mar_d4_sub_ = 40, inner_mar_d5_sub_ = 44, inner_mar2_ = 44;
    const IPatternOrdererV4* orderer_ = nullptr;
    const IPatternOrdererV5* orderer_v5_ = nullptr;
    std::unique_ptr<TTBucket4[]> tt_;
    std::vector<NeuralHintEntry> nh_tt_;
    uint32_t nh_gen_ = 1;
    bool nh_active_ = false;
    std::vector<std::vector<ShallowTTEntry>> stt_;
    std::vector<std::vector<LocalTTEntry>> ltt_;
    size_t tt_size_ = 0;
    uint64_t tt_mask_ = 0;
    uint8_t gen_ = 1;
    uint8_t sgen_ = 1;
    uint32_t ltt_gen_ = 1;
    std::chrono::steady_clock::time_point deadline_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> time_up_{false};

    SplitNode splits_[MAX_SPLITS];
    std::atomic<uint64_t> active_split_mask_{0ULL};
    std::atomic<uint64_t> free_split_mask_{~0ULL};
    std::atomic<int> idle_workers_{0};

    std::vector<std::thread> workers_;
    std::unique_ptr<PaddedU64[]> t_nodes_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t job_epoch_ = 0;
    bool shutdown_ = false;
    int session_depth_ = 0;
    bool persist_wake_ = true;
    bool mpc_anytime_24_ = false;
    bool mpc_anytime_23_ = false;
    std::atomic<int> active_helpers_{0};
    std::atomic<bool> session_active_{false};
    std::atomic<uint64_t> session_start_win_{0};
    std::atomic<uint64_t> win_epoch_{0};
    std::atomic<int> win_active_{0};
    std::atomic<bool> window_done_{false};
};

// ============================================================================
// V10/V17 Lightweight 1-Thread L2-Resident Exact Leaf Solver (128 KB/thread)
// ============================================================================
class FastExactLeafSolver1T {
public:
    struct alignas(16) LTE {
        uint64_t key = 0;
        int8_t lo = -64, hi = 64, best_m = -1;
        uint8_t emp = 0;
        uint32_t gen = 0;
    };
    static constexpr size_t SZ = 8192;
    static constexpr size_t MASK = SZ - 1;

    FastExactLeafSolver1T() : ltt_(SZ) {
        othello_v6::edge_corner_stab_lut();
        othello_v6::sq_adj_mask_lut();
        flip_ray_lut_v9();
    }

    void reset_gen() {
        gen_++;
        if (gen_ == 0) { for (auto& e : ltt_) e.gen = 0; gen_ = 1; }
    }

    bool solve_exact(uint64_t P, uint64_t O, int& out_score, uint64_t node_cap = 35000, const std::atomic<bool>* abort_flag = nullptr) {
        uint64_t mv = othello_v6::legal_moves_v6(P, O);
        if (!mv) {
            if (!othello_v6::legal_moves_v6(O, P)) { out_score = final_score(P, O); return true; }
            int os = 0;
            bool ok = solve_exact(O, P, os, node_cap, abort_flag);
            out_score = -os;
            return ok;
        }
        int emp = 64 - popcnt64(P | O);
        if (emp > 14) return false;
        nodes_ = 0;
        cap_ = node_cap;
        aborted_ = false;
        abort_ptr_ = abort_flag;
        int low = -64, high = 64, g = 0;
        while (low < high) {
            int beta = std::max(low + 2, std::min(high, g));
            if (beta & 1) beta++;
            int v = nws(P, O, beta - 1, emp, mv, false);
            if (aborted_) return false;
            if (v < beta) {
                high = std::min(beta - 2, (v >= 0) ? (v & ~1) : -(((-v) + 1) & ~1));
                g = (low > -64) ? (((low + high + 2) / 2) & ~1) : std::max(-62, high - 6);
            } else {
                low = std::max(beta, (v >= 0) ? ((v + 1) & ~1) : -((-v) & ~1));
                g = (high < 64) ? (((low + high + 2) / 2) & ~1) : std::min(62, low + 6);
            }
        }
        out_score = low;
        return true;
    }

private:
    static inline uint64_t empty1_bb(uint64_t P, uint64_t O) {
        uint64_t bn = ~(P | O);
        uint64_t t0 = (bn & 0x7F7F7F7F7F7F7F7FULL) << 1;
        uint64_t t1 = (bn & 0xFEFEFEFEFEFEFEFEULL) >> 1;
        uint64_t e1 = t0 | t1;
        t0 = bn | e1;
        return ~(e1 | (t0 << 8) | (t0 >> 8)) & bn;
    }
    static inline uint64_t sm64(uint64_t z) {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    static inline uint64_t hpos(uint64_t P, uint64_t O) {
        uint64_t a = sm64(P + 0x9E3779B97F4A7C15ULL);
        uint64_t b = sm64(O + 0x517CC1B727220A95ULL);
        return a ^ ((b << 17) | (b >> 47));
    }
    static inline uint32_t qpar(uint64_t e) {
        uint32_t p = 0;
        if (popcnt64(e & 0x000000000F0F0F0FULL) & 1) p |= 1u;
        if (popcnt64(e & 0x00000000F0F0F0F0ULL) & 1) p |= 2u;
        if (popcnt64(e & 0x0F0F0F0F00000000ULL) & 1) p |= 4u;
        if (popcnt64(e & 0xF0F0F0F000000000ULL) & 1) p |= 8u;
        return p;
    }
    static inline int sqq(int sq) { return ((sq >> 5) << 1) | ((sq & 7) >> 2); }
    static inline int sprio(int sq) {
        static constexpr int8_t PR[64] = {
            100,-25,15,10,10,15,-25,100,-25,-40,-5,-2,-2,-5,-40,-25,
             15, -5, 8, 2, 2, 8, -5, 15, 10, -2, 2, 0, 0, 2, -2, 10,
             10, -2, 2, 0, 0, 2, -2, 10, 15, -5, 8, 2, 2, 8, -5, 15,
            -25,-40,-5,-2,-2,-5,-40,-25,100,-25,15,10,10,15,-25,100
        };
        return PR[sq];
    }

    inline bool chk() {
        if ((nodes_ & 127ULL) == 0ULL) {
            if (nodes_ >= cap_ || (abort_ptr_ && abort_ptr_->load(std::memory_order_relaxed))) {
                aborted_ = true;
                return true;
            }
        }
        return false;
    }

    inline int s1(uint64_t P, uint64_t O, int alpha, int sq) {
        nodes_++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        const int base = 2 * popcnt64(P) - 62;
        if (base > alpha) {
            if ((adj[sq] & O) && calc_flip_v9(P, O, sq) != 0ULL) return base + 2;
            if (adj[sq] & P) { uint64_t of = calc_flip_v9(O, P, sq); if (of) return base - 2 - 2 * popcnt64(of); }
            return (base > 0) ? base : (base - 2);
        } else {
            if (adj[sq] & O) { uint64_t f = calc_flip_v9(P, O, sq); if (f) return base + 2 * popcnt64(f); }
            return base;
        }
    }
    inline int s2(uint64_t P, uint64_t O, int a, int q1, int q2, bool p) {
        nodes_++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF;
        if (adj[q1] & O) { uint64_t f = calc_flip_v9(P, O, q1); if (f) { int v = -s1(O ^ f, P | f | (1ULL << q1), -a - 1, q2); if (v > a) return v; best = v; } }
        if (adj[q2] & O) { uint64_t f = calc_flip_v9(P, O, q2); if (f) { int v = -s1(O ^ f, P | f | (1ULL << q2), -a - 1, q1); if (v > best) best = v; return best; } }
        if (best > -SCORE_INF) return best;
        return p ? final_score(P, O) : -s2(O, P, -a - 1, q1, q2, true);
    }
    inline int s3(uint64_t P, uint64_t O, int a, int q0, int q1, int q2, bool p) {
        nodes_++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF;
        if (adj[q0] & O) { uint64_t f = calc_flip_v9(P, O, q0); if (f) { int v = -s2(O ^ f, P | f | (1ULL << q0), -a - 1, q1, q2, false); if (v > a) return v; best = v; } }
        if (adj[q1] & O) { uint64_t f = calc_flip_v9(P, O, q1); if (f) { int v = -s2(O ^ f, P | f | (1ULL << q1), -a - 1, q0, q2, false); if (v > a) return v; if (v > best) best = v; } }
        if (adj[q2] & O) { uint64_t f = calc_flip_v9(P, O, q2); if (f) { int v = -s2(O ^ f, P | f | (1ULL << q2), -a - 1, q0, q1, false); if (v > best) best = v; return best; } }
        if (best > -SCORE_INF) return best;
        return p ? final_score(P, O) : -s3(O, P, -a - 1, q0, q1, q2, true);
    }
    inline int s4(uint64_t P, uint64_t O, int a, bool p) {
        uint64_t e = ~(P | O), e1 = empty1_bb(P, O), rem = e & ~e1;
        int s[4], n = 0;
        while (e1)  { s[n++] = ctz64(e1);  e1  &= e1  - 1; }
        while (rem) { s[n++] = ctz64(rem); rem &= rem - 1; }
        nodes_++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF;
        for (int i = 0; i < 4; ++i) {
            int sq = s[i]; if (!(adj[sq] & O)) continue;
            uint64_t f = calc_flip_v9(P, O, sq); if (!f) continue;
            int v = -s3(O ^ f, P | f | (1ULL << sq), -a - 1, s[i==0?1:0], s[i<=1?2:1], s[i<=2?3:2], false);
            if (v > a) return v;
            if (v > best) best = v;
        }
        if (best > -SCORE_INF) return best;
        return p ? final_score(P, O) : -s4(O, P, -a - 1, true);
    }
    inline int s5(uint64_t P, uint64_t O, int a, bool p) {
        uint64_t e = ~(P | O), e1 = empty1_bb(P, O), rem = e & ~e1;
        int s[5], n = 0;
        while (e1)  { s[n++] = ctz64(e1);  e1  &= e1  - 1; }
        while (rem) { s[n++] = ctz64(rem); rem &= rem - 1; }
        nodes_++;
        const uint64_t* adj = othello_v6::sq_adj_mask_lut();
        int best = -SCORE_INF;
        for (int i = 0; i < 5; ++i) {
            int sq = s[i]; if (!(adj[sq] & O)) continue;
            uint64_t f = calc_flip_v9(P, O, sq); if (!f) continue;
            int v = -s4(O ^ f, P | f | (1ULL << sq), -a - 1, false);
            if (v > a) return v;
            if (v > best) best = v;
        }
        if (best > -SCORE_INF) return best;
        return p ? final_score(P, O) : -s5(O, P, -a - 1, true);
    }
    inline int s6(uint64_t P, uint64_t O, int a, bool p) {
        if ((O & CORNERS_MASK) && (64 - 2 * popcnt64(O)) <= a) { int ub = 64 - 2 * othello_v6::fast_edge_stable_count(O, P); if (ub <= a) return ub; }
        if ((P & CORNERS_MASK) && (2 * popcnt64(P) - 64) > a)  { int lb = 2 * othello_v6::fast_edge_stable_count(P, O) - 64; if (lb > a) return lb; }
        uint64_t legal = othello_v6::legal_moves_v6(P, O);
        if (!legal) return p ? final_score(P, O) : -s6(O, P, -a - 1, true);
        uint64_t prio = legal & empty1_bb(P, O);
        if (!prio) prio = legal;
        nodes_++;
        int best = -SCORE_INF;
        do {
            legal ^= prio;
            while (prio) {
                int sq = ctz64(prio); prio &= prio - 1;
                uint64_t f = calc_flip_v9(P, O, sq);
                int v = -s5(O ^ f, P | f | (1ULL << sq), -a - 1, false);
                if (v > a) return v;
                if (v > best) best = v;
            }
        } while ((prio = legal) != 0ULL);
        return best;
    }

    int nws(uint64_t P, uint64_t O, int a, int emp, uint64_t moves, bool p) {
        if (!P) return -64;
        if (!O) return 64;
        if (emp <= 6) {
            if (emp == 6) return s6(P, O, a, p);
            if (emp == 5) return s5(P, O, a, p);
            if (emp == 4) return s4(P, O, a, p);
            uint64_t e = ~(P | O), ee = e;
            if (emp == 3) { int q0=ctz64(ee);ee&=ee-1;int q1=ctz64(ee);ee&=ee-1;return s3(P,O,a,q0,q1,ctz64(ee),p); }
            if (emp == 2) { int q0=ctz64(ee);ee&=ee-1;return s2(P,O,a,q0,ctz64(ee),p); }
            if (emp == 1) return s1(P, O, a, ctz64(ee));
            return final_score(P, O);
        }
        nodes_++;
        if (chk()) return 0;

        if ((O & CORNERS_MASK) && (64 - 2 * popcnt64(O)) <= a) { int ub = 64 - 2 * othello_v6::fast_edge_stable_count(O, P); if (ub <= a) return ub; }
        if ((P & CORNERS_MASK) && (2 * popcnt64(P) - 64) > a)  { int lb = 2 * othello_v6::fast_edge_stable_count(P, O) - 64; if (lb > a) return lb; }

        const bool use_tt = (emp >= 8);
        LTE* te = nullptr; uint64_t hk = 0; int ttm = -1;
        if (use_tt) {
            hk = hpos(P, O); te = &ltt_[hk & MASK];
            if (te->gen == gen_ && te->key == hk && te->emp == (uint8_t)emp) {
                ttm = te->best_m;
                if ((int)te->lo > a) return te->lo;
                if ((int)te->hi <= a) return te->hi;
            }
        }
        if (!moves) {
            if (p) return final_score(P, O);
            uint64_t om = othello_v6::legal_moves_v6(O, P);
            if (!om) return final_score(P, O);
            return -nws(O, P, -a - 1, emp, om, true);
        }

        int best = -SCORE_INF, best_m = -1;
        if (ttm >= 0 && ((moves >> ttm) & 1ULL)) {
            uint64_t f = calc_flip_v9(P, O, ttm);
            if (f == O) return 64;
            uint64_t nP = O ^ f, nO = P | f | (1ULL << ttm);
            int v = (emp == 7) ? -s6(nP, nO, -a - 1, false) : -nws(nP, nO, -a - 1, emp - 1, othello_v6::legal_moves_v6(nP, nO), false);
            if (aborted_) return 0;
            best = v; best_m = ttm;
            if (v > a) { if (use_tt) { te->key=hk; te->emp=(uint8_t)emp; te->gen=gen_; te->best_m=(int8_t)best_m; te->lo=(int8_t)best; te->hi=64; } return best; }
            moves &= ~(1ULL << ttm);
        }
        struct FC { int sq; uint64_t nP, nO, om; int pr; };
        FC fc[32]; int nf = 0; uint32_t qp = qpar(~(P | O));
        uint64_t m = moves;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            uint64_t f = calc_flip_v9(P, O, sq);
            if (f == O) return 64;
            uint64_t nP = O ^ f, nO = P | f | (1ULL << sq);
            uint64_t om = othello_v6::legal_moves_v6(nP, nO);
            if ((om & (om - 1ULL)) == 0ULL) {
                int v = (emp == 7) ? -s6(nP, nO, -a - 1, false) : -nws(nP, nO, -a - 1, emp - 1, om, false);
                if (aborted_) return 0;
                if (v > best) { best = v; best_m = sq; }
                if (v > a) { if (use_tt) { te->key=hk; te->emp=(uint8_t)emp; te->gen=gen_; te->best_m=(int8_t)best_m; te->lo=(int8_t)best; te->hi=64; } return best; }
                continue;
            }
            int pr = -popcnt64(om) * 64 - popcnt64(om & CORNERS_MASK) * 96 + sprio(sq) + ((qp & (1u << sqq(sq))) ? 48 : 0);
            fc[nf++] = {sq, nP, nO, om, pr};
        }
        for (int i = 0; i < nf; ++i) {
            int bi = i;
            for (int j = i + 1; j < nf; ++j) if (fc[j].pr > fc[bi].pr) bi = j;
            if (bi != i) std::swap(fc[i], fc[bi]);
            int v = (emp == 7) ? -s6(fc[i].nP, fc[i].nO, -a - 1, false) : -nws(fc[i].nP, fc[i].nO, -a - 1, emp - 1, fc[i].om, false);
            if (aborted_) return 0;
            if (v > best) { best = v; best_m = fc[i].sq; }
            if (v > a) break;
        }
        if (use_tt && !aborted_) {
            te->key = hk; te->emp = (uint8_t)emp; te->gen = gen_;
            te->best_m = (int8_t)((best > a) ? best_m : -1);
            te->lo = (int8_t)((best > a) ? best : -64);
            te->hi = (int8_t)((best <= a) ? best : 64);
        }
        return best;
    }

    std::vector<LTE> ltt_;
    uint32_t gen_ = 1;
    uint64_t nodes_ = 0, cap_ = 35000;
    bool aborted_ = false;
    const std::atomic<bool>* abort_ptr_ = nullptr;
};

} // namespace othello_v5
