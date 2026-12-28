#pragma once
// ============================================================================
// Aoi-64 V19 Path 2: GPU-Leaf Batched Alpha-Beta / PVS + Calibrated MPC
// (Incorporates full Carbon #73 Audit: H6.3 OOD Antidote + CUT Move-#1 +
//  80 MB 3D-VCache Footprint + 4096-Slot In-Flight Dedup + Root 8x D4-TTA)
//
// Key Architectural Invariants:
//   - Strict <= 16 CPU cores (default: 7 CCD0 search workers + 1 CCD0 GPU
//     dispatcher = 8 CCD0 threads on cpu 0..7 -> ZERO cross-CCD snoops!).
//   - 128-192 lightweight explicit-stack search fibers (4 KB each, ~15 ns yield)
//     saturate double-buffered HIP streams at B = 256..512 (need_policy=false,
//     8 B/board D2H -> 5.4-6.4M neural leaves/s on 64/64 RX 9070 XT CUs!).
//   - Memory fits inside 96 MB 3D V-Cache:
//       * 64 MB 4-way lockless TT (2^20 buckets x 4 x 16B = 1 cache line/probe)
//       * 16 MB lockless ValueCache (2^20 x 16B, 96-bit collision resistance)
//       * 64 KB ABDADA in_search table + 4096-slot in-flight batch dedup table
//   - CUT-Node Bandwidth Preservation (depth == 1):
//       * Expected-CUT null-window nodes submit Move #1 ONLY (5x-12x GPU BW
//         savings on beta cutoffs; expands remaining moves only on fail-low).
//       * PV and expected-ALL nodes submit all uncached children in 1 shot.
//   - H6.3 OOD Hallucination Antidote (Unified Q4 = 1/16 disc, exact*16):
//       * q4 = lround((0.85*val_d + 0.15*16*tanh(0.45*win_l)) * 16),
//         soft-clamped within +-14 d of linear BMI2 eval_eg_full!
//   - Same-Parity Calibrated MPC ONLY (OFF on PV, OFF at root, OFF nested):
//       * d = 5..6 -> d_s = d - 2 (z = 2.05)
//       * d = 7..8 -> d_s = d - 4 (z = 2.05)
//       * d >= 9   -> d_s = d - 4 (z = 1.65)
//   - Root 8x D4-TTA Value-Only Batch (<= 256 boards, ~0.06 ms) for sharp
//     1-ply root move ordering + optional Boltzmann soft-minimax root guard.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace othello_v5 {

struct GpuPvsStatsV19 {
    uint64_t moves = 0;
    uint64_t total_depth = 0;
    int      max_depth = 0;
    uint64_t nodes = 0;
    uint64_t gpu_leaves = 0;
    uint64_t gpu_batches = 0;
    uint64_t dedup_hits = 0;
    uint64_t vc_hits = 0;
    uint64_t vc_probes = 0;
    uint64_t tt_hits = 0;
    uint64_t mpc_cuts = 0;
    uint64_t exact6_hits = 0;
    uint64_t ood_clamps = 0;
    double   total_ms = 0.0;
    double   gpu_wait_us = 0.0;
};

class GpuPvsEngineV19 {
public:
    static constexpr int MAX_WORKERS = 15;   // <= 15 CPU workers + 1 GPU thread = <= 16 cores!
    static constexpr int MAX_FIBERS  = 256;
    static constexpr int MAX_PLY     = 40;
    static constexpr int MAX_BATCH   = 512;

    // Unified Q4 scale: 16 units = 1.00 disc (exact_disc * 16 in [-1024, +1024])
    static constexpr int32_t Q4_SCALE   = 16;
    static constexpr int32_t Q4_INF     = 20000;
    static constexpr int32_t Q4_MAX_VAL = 1024;  // +-64.0 discs

    enum : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

    // 16 MB lockless 3D-VCache ValueCache (1,048,576 x 16B, 96-bit collision resistance)
    static constexpr size_t VC_BITS = 20;
    static constexpr size_t VC_SIZE = 1ULL << VC_BITS;
    static constexpr size_t VC_MASK = VC_SIZE - 1ULL;

    struct alignas(16) ValCacheEntry {
        std::atomic<uint64_t> key_xor;
        std::atomic<uint64_t> data;   // [0..31]: sig32 | [32..47]: q4 (int16) | [48..63]: raw_val_f16
    };

    // 64 MB 4-way lockless TT (2^20 buckets x 4 x 16B = 64 MB; 1 cache line = 1 4-way bucket!)
    static constexpr size_t TT_BITS = 20;
    static constexpr size_t TT_SIZE = 1ULL << TT_BITS;
    static constexpr size_t TT_MASK = TT_SIZE - 1ULL;

    struct alignas(16) TTEntry {
        std::atomic<uint64_t> key_xor;
        std::atomic<uint64_t> data;
    };
    struct alignas(64) TTBucket {
        TTEntry e[4];
    };
    static_assert(sizeof(TTBucket) == 64, "4-way TTBucket must be exactly 1 cache line (64B)!");

    // 64 KB ABDADA in-search table + 4096-slot In-Flight Batch Dedup table
    static constexpr size_t IS_SIZE    = 65536;
    static constexpr size_t IS_MASK    = IS_SIZE - 1ULL;
    static constexpr size_t DEDUP_SIZE = 4096;
    static constexpr size_t DEDUP_MASK = DEDUP_SIZE - 1ULL;

    // Type-erased GPU backend (0 virtual overhead; supports HIP GPU + CPU mock parity test!)
    struct GpuBackend {
        void* ctx = nullptr;
        int max_batch = 512;
        othello_v5::BoardInputV5* (*host_boards)(void*, int) = nullptr;
        const float* (*host_values)(void*, int) = nullptr;
        const float* (*host_wins)(void*, int)   = nullptr;
        void (*submit_val)(void*, int, int)     = nullptr;
        void (*wait_slot)(void*, int)           = nullptr;
    };

    struct Config {
        int   n_workers   = 7;      // 7 CCD0 workers + 1 CCD0 GPU thread = 8 CCD0 threads (cpu 0..7)!
        int   n_fibers    = 64;     // 48-96 stackless fibers: optimal ABDADA efficiency + 64-CU saturation!
        int   batch_size  = 384;    // target val-only GPU batch (256..512)
        int   stage1_k    = 2;      // Top-2 children at expected-CUT depth==1 (0us extra GPU cost, cuts Stage-2 trips 2x!)
        bool  use_mpc     = true;   // Same-parity calibrated MPC (OFF on PV)
        float mpc_z_lo    = 1.65f;  // d = 4..8 MPC z-threshold (calibrated for 3.5d neural leaves; Egaroucid d20 uses 1.13!)
        float mpc_z_hi    = 1.45f;  // d >= 9 MPC z-threshold
        float ood_clamp_d = 14.0f;  // Carbon Rule 2: soft-clamp neural eval within +-14 d of eval_eg_full!
        float soft_tau_d  = 0.0f;   // Optional Boltzmann soft-minimax root guard (0=pure PVS, e.g. 1.5 d)
        bool  root_tta    = true;   // 0.06ms 8x D4-TTA Value-Only root child ordering
        int   max_depth   = 24;
        bool  dyn_clock   = true;
        bool  pin_ccd0    = true;   // Pin to 96 MB 3D V-Cache CCD0 cores 0..7!
    };

    explicit GpuPvsEngineV19(Config cfg) : cfg_(cfg) {
        cfg_.n_workers  = std::max(1, std::min(MAX_WORKERS, cfg_.n_workers));
        cfg_.n_fibers   = std::max(1, std::min(MAX_FIBERS, cfg_.n_fibers));
        cfg_.batch_size = std::max(32, std::min(MAX_BATCH, cfg_.batch_size));
        cfg_.stage1_k   = std::max(1, std::min(32, cfg_.stage1_k));

        vc_ = std::make_unique<ValCacheEntry[]>(VC_SIZE);
        tt_ = std::make_unique<TTBucket[]>(TT_SIZE);
        in_search_ = std::make_unique<std::atomic<uint8_t>[]>(IS_SIZE);
        fibers_ = std::make_unique<Fiber[]>(MAX_FIBERS);

        clear_tables();
        start_pool();
    }

    ~GpuPvsEngineV19() { stop_pool(); }
    GpuPvsEngineV19(const GpuPvsEngineV19&) = delete;
    GpuPvsEngineV19& operator=(const GpuPvsEngineV19&) = delete;

    void set_pattern_orderer(const othello_v4::IPatternOrdererV4* ord) {
        orderer_  = ord;
        orderer5_ = dynamic_cast<const othello_v5::IPatternOrdererV5*>(ord);
    }

    void reset_game() {
        tt_gen_++;
        if (tt_gen_ == 0) { clear_tt(); tt_gen_ = 1; }
        for (int i = 0; i < 64; ++i) history_[i].store(0, std::memory_order_relaxed);
    }

    void clear_tables() {
        for (size_t i = 0; i < VC_SIZE; ++i) {
            vc_[i].key_xor.store(0, std::memory_order_relaxed);
            vc_[i].data.store(0, std::memory_order_relaxed);
        }
        clear_tt();
        for (size_t i = 0; i < IS_SIZE; ++i) in_search_[i].store(0, std::memory_order_relaxed);
        for (int i = 0; i < 64; ++i) history_[i].store(0, std::memory_order_relaxed);
    }

    void clear_tt() {
        for (size_t i = 0; i < TT_SIZE; ++i) {
            for (int w = 0; w < 4; ++w) {
                tt_[i].e[w].key_xor.store(0, std::memory_order_relaxed);
                tt_[i].e[w].data.store(0, std::memory_order_relaxed);
            }
        }
    }

    const GpuPvsStatsV19& cum_stats() const { return cum_; }
    void reset_cum_stats() { cum_ = GpuPvsStatsV19{}; }

    template <typename GpuEval>
    static GpuBackend make_backend(GpuEval& gpu) {
        GpuBackend b;
        b.ctx = &gpu;
        b.max_batch = std::min(MAX_BATCH, gpu.max_batch());
        b.host_boards = [](void* c, int s) -> othello_v5::BoardInputV5* {
            return static_cast<GpuEval*>(c)->host_boards_ptr(s);
        };
        b.host_values = [](void* c, int s) -> const float* {
            return static_cast<GpuEval*>(c)->host_values_ptr(s);
        };
        b.host_wins = [](void* c, int s) -> const float* {
            return static_cast<GpuEval*>(c)->host_wins_ptr(s);
        };
        b.submit_val = [](void* c, int s, int B) {
            static_cast<GpuEval*>(c)->submit_batch(s, B, false);
        };
        b.wait_slot = [](void* c, int s) {
            static_cast<GpuEval*>(c)->wait_batch(s);
        };
        return b;
    }

    template <typename GpuEval>
    void search(uint64_t P, uint64_t O, double budget_ms, double max_ext_ms,
                const std::chrono::steady_clock::time_point& t0,
                const std::chrono::steady_clock::time_point& deadline,
                GpuEval& gpu, TurboMctsStatsV5& stats,
                uint64_t prune_loss_mask = 0ULL) {
        GpuBackend backend = make_backend(gpu);
        search_with_backend(P, O, budget_ms, max_ext_ms, t0, deadline, backend, stats, prune_loss_mask);
    }

    // Exact fixed-depth search helper for deterministic CPU-only parity & soundness verification!
    int32_t search_fixed_depth(uint64_t P, uint64_t O, int depth, int n_fibers, bool use_mpc,
                               const GpuBackend& backend, int& out_best_move, bool clear_caches = false,
                               int32_t alpha = -Q4_INF, int32_t beta = Q4_INF, int32_t prev_score_hint = 0) {
        bool saved_mpc = cfg_.use_mpc;
        cfg_.use_mpc = use_mpc;
        if (clear_caches) clear_tables();
        backend_ = backend;
        effective_batch_ = std::min(cfg_.batch_size, backend.max_batch);
        tt_gen_++;
        if (tt_gen_ == 0) { clear_tt(); tt_gen_ = 1; }
        for (size_t i = 0; i < IS_SIZE; ++i) in_search_[i].store(0, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
        iter_stop_.store(false, std::memory_order_relaxed);
        root_prune_mask_ = 0ULL;
        has_root_tta_ = false;
        use_deadline_ = false;

        int32_t sc = run_iteration(P, O, depth, alpha, beta, std::max(1, std::min(MAX_FIBERS, n_fibers)), prev_score_hint);
        out_best_move = iter_best_move_;
        cfg_.use_mpc = saved_mpc;
        return sc;
    }

    // Fast OOD soft-clamp using precomputed cpu_d (phase-scaled above emp=28 since eval_eg_full is fitted on emp=10..26!)
    inline int32_t eval_leaf_q4_fast(float val_d, float win_l, float cpu_d, bool has_cpu_d, int emp, bool* clamped_out = nullptr) const {
        float raw_d = 0.85f * val_d + 0.15f * 16.0f * std::tanh(0.45f * win_l);
        if (has_cpu_d && cfg_.ood_clamp_d > 0.0f) {
            float eff_clamp = cfg_.ood_clamp_d + std::max(0.0f, (float)(emp - 28) * 0.50f);
            float lo = cpu_d - eff_clamp;
            float hi = cpu_d + eff_clamp;
            if (raw_d > hi) {
                raw_d = hi + 0.25f * (raw_d - hi);
                if (clamped_out) *clamped_out = true;
            } else if (raw_d < lo) {
                raw_d = lo + 0.25f * (raw_d - lo);
                if (clamped_out) *clamped_out = true;
            }
        }
        int32_t q4 = (int32_t)std::lround(raw_d * (float)Q4_SCALE);
        return std::max(-Q4_MAX_VAL, std::min(Q4_MAX_VAL, q4));
    }

    inline bool compute_cpu_d(uint64_t eP, uint64_t eO, float& out_d) const {
        if (cfg_.ood_clamp_d <= 0.0f || !orderer5_) return false;
        uint64_t mp = othello_v6::legal_moves_v6(eP, eO);
        uint64_t mo = othello_v6::legal_moves_v6(eO, eP);
        return orderer5_->eval_eg_full(eP, eO, mp, mo, 64 - othello_v4::popcnt64(eP | eO), out_d);
    }

    // Public helper so CPU parity test uses the EXACT same leaf scoring formula
    inline int32_t eval_leaf_q4(uint64_t eP, uint64_t eO, float val_d, float win_l, bool* clamped_out = nullptr) const {
        float cpu_d = 0.0f;
        bool has_c = compute_cpu_d(eP, eO, cpu_d);
        int emp = 64 - othello_v4::popcnt64(eP | eO);
        return eval_leaf_q4_fast(val_d, win_l, cpu_d, has_c, emp, clamped_out);
    }

    void search_with_backend(uint64_t P, uint64_t O, double budget_ms, double max_ext_ms,
                             const std::chrono::steady_clock::time_point& t0,
                             const std::chrono::steady_clock::time_point& deadline,
                             const GpuBackend& backend, TurboMctsStatsV5& stats,
                             uint64_t prune_loss_mask = 0ULL) {
        uint64_t moves = othello_v6::legal_moves_v6(P, O);
        if (!moves) { stats.best_move = -1; return; }
        if ((moves & (moves - 1ULL)) == 0ULL) {
            stats.best_move = othello_v4::ctz64(moves);
            stats.nodes += 1;
            return;
        }
        if ((moves & ~prune_loss_mask) == 0ULL) prune_loss_mask = 0ULL;
        root_prune_mask_ = prune_loss_mask;
        uint64_t active_moves = moves & ~prune_loss_mask;
        if ((active_moves & (active_moves - 1ULL)) == 0ULL) {
            stats.best_move = othello_v4::ctz64(active_moves);
            stats.nodes += 1;
            return;
        }

        int empties = 64 - othello_v4::popcnt64(P | O);

        // Ultra-low-time safe fallback (< 0.45 ms)
        if (remaining_ms(deadline) < 0.45) {
            int best_sq = othello_v4::ctz64(active_moves);
            int best_sc = -10000000;
            uint64_t m = active_moves;
            while (m) {
                int sq = othello_v4::ctz64(m); m &= m - 1;
                uint64_t fl = calc_flip_v9(P, O, sq);
                uint64_t cP = O ^ fl, cO = P | fl | (1ULL << sq);
                int sc = orderer_ ? -orderer_->score_fast(cP, cO) : 0;
                if (sc > best_sc) { best_sc = sc; best_sq = sq; }
            }
            stats.best_move = best_sq;
            stats.nodes += 1;
            return;
        }

        backend_ = backend;
        effective_batch_ = std::min(cfg_.batch_size, backend.max_batch);
        tt_gen_++;
        if (tt_gen_ == 0) { clear_tt(); tt_gen_ = 1; }
        for (int i = 0; i < 64; ++i) {
            int32_t h = history_[i].load(std::memory_order_relaxed);
            history_[i].store(h >> 1, std::memory_order_relaxed);
        }

        mv_nodes_.store(0, std::memory_order_relaxed);
        mv_gpu_leaves_.store(0, std::memory_order_relaxed);
        mv_gpu_batches_.store(0, std::memory_order_relaxed);
        mv_dedup_hits_.store(0, std::memory_order_relaxed);
        mv_vc_hits_.store(0, std::memory_order_relaxed);
        mv_vc_probes_.store(0, std::memory_order_relaxed);
        mv_tt_hits_.store(0, std::memory_order_relaxed);
        mv_mpc_cuts_.store(0, std::memory_order_relaxed);
        mv_exact6_hits_.store(0, std::memory_order_relaxed);
        mv_ood_clamps_.store(0, std::memory_order_relaxed);
        mv_gpu_wait_us_ = 0.0;

        stop_.store(false, std::memory_order_relaxed);
        iter_stop_.store(false, std::memory_order_relaxed);
        search_deadline_ = deadline;
        use_deadline_ = true;

        // Carbon Rule 2: ONE 8x D4-TTA Value-Only launch (<= 256 boards, ~0.06ms) for exact 1-ply root ordering!
        has_root_tta_ = false;
        for (int sq = 0; sq < 64; ++sq) root_tta_q4_[sq] = -Q4_INF;
        int completed_best = othello_v4::ctz64(active_moves);
        int32_t completed_score = 0;
        int completed_depth = 0;

        if (cfg_.root_tta && remaining_ms(deadline) >= 1.2) {
            run_root_tta8_val_only(P, O, active_moves, completed_best, completed_score);
            completed_depth = 1;
        }

        int stable_move = completed_best;
        int stable_streak = 0;
        bool panic_extended = false;
        int K_root = othello_v4::popcnt64(active_moves);

        // Iterative Deepening: 2, 4, 6, 7, 8, 9, ... up to min(cfg_.max_depth, empties)
        int max_d = std::min(cfg_.max_depth, empties);
        int d = 2;

        while (d <= max_d) {
            if (d > 2 && remaining_ms(search_deadline_) < 0.8) break;

            int nf = 1;
            if (d <= 2)      nf = 1;
            else if (d <= 4) nf = std::min(cfg_.n_fibers, std::max(8, std::min(K_root * 2, 16)));
            else if (d <= 6) nf = std::min(cfg_.n_fibers, 32);
            else             nf = cfg_.n_fibers;

            // Carbon Rule 2: Root aspiration +-48 Q4 (+-3.0 d), 2x widening; widen BOTH bounds on try >= 2!
            int32_t asp_a = -Q4_INF, asp_b = Q4_INF;
            int32_t delta = 48; // +-3.0 d in Q4
            if (d >= 6 && completed_depth >= 4 && std::abs(completed_score) < Q4_MAX_VAL - 64) {
                asp_a = std::max(-Q4_INF, completed_score - delta);
                asp_b = std::min( Q4_INF, completed_score + delta);
            }

            int32_t iter_sc = 0;
            bool iter_ok = false;
            for (int asp_try = 0; asp_try < 4; ++asp_try) {
                iter_stop_.store(false, std::memory_order_relaxed);
                stop_.store(false, std::memory_order_relaxed);
                iter_sc = run_iteration(P, O, d, asp_a, asp_b, nf, completed_score);

                if (stop_.load(std::memory_order_acquire)) {
                    if (cfg_.dyn_clock && !panic_extended && d >= 8 && max_ext_ms > budget_ms * 1.08 &&
                        elapsed_since_ms(t0) < max_ext_ms * 0.92) {
                        bool unstable = (stable_streak < 2) || (iter_best_move_ >= 0 && iter_best_move_ != completed_best);
                        if (unstable) {
                            panic_extended = true;
                            search_deadline_ = t0 + std::chrono::microseconds((int64_t)(max_ext_ms * 1000.0));
                            stop_.store(false, std::memory_order_relaxed);
                            continue;
                        }
                    }
                    break;
                }

                if (iter_sc <= asp_a && asp_a > -Q4_INF) {
                    if (asp_try >= 2) { asp_a = -Q4_INF; asp_b = Q4_INF; }
                    else { delta *= 2; asp_a = std::max(-Q4_INF, iter_sc - delta); }
                    continue;
                }
                if (iter_sc >= asp_b && asp_b < Q4_INF) {
                    if (asp_try >= 2) { asp_a = -Q4_INF; asp_b = Q4_INF; }
                    else { delta *= 2; asp_b = std::min(Q4_INF, iter_sc + delta); }
                    continue;
                }
                iter_ok = true;
                break;
            }

            if (!iter_ok) break;

            if (iter_best_move_ >= 0 && ((active_moves >> iter_best_move_) & 1ULL)) {
                int pick_mv = iter_best_move_;
                // Optional Boltzmann Soft-Minimax root guard (Carbon Rule 3, OFF by default)
                if (cfg_.soft_tau_d > 0.0f && d >= 6 && has_root_tta_) {
                    pick_mv = apply_soft_root_guard(P, O, active_moves, d, iter_best_move_, iter_sc);
                }
                if (pick_mv == stable_move) stable_streak++;
                else { stable_move = pick_mv; stable_streak = 1; }
                completed_best = pick_mv;
                completed_score = iter_sc;
                completed_depth = d;
            }

            // Easy-move early stop at d >= 10 when best move is stable & >= 3.5 d ahead!
            if (cfg_.dyn_clock && d >= 10 && stable_streak >= 3 &&
                elapsed_since_ms(t0) >= budget_ms * 0.48 &&
                root_second_gap_q4_ >= 56) {
                break;
            }

            double el = elapsed_since_ms(t0);
            if (d >= 8 && el >= budget_ms * 0.72 && stable_streak >= 2 && !panic_extended) {
                break;
            }

            // Even-depth iterative deepening (2, 4, 6, 8, 10, 12, ...): avoids odd/even parity aspiration thrash
            // and keeps depth==1 as expected-CUT (2x fewer GPU batches than odd depths!).
            d += 2;
        }

        stats.best_move = completed_best;
        stats.score_disc = (float)completed_score / (float)Q4_SCALE;
        stats.nodes += mv_nodes_.load(std::memory_order_relaxed);
        stats.gpu_leaves += mv_gpu_leaves_.load(std::memory_order_relaxed);
        stats.gpu_batches += (int)mv_gpu_batches_.load(std::memory_order_relaxed);
        stats.cache_hits += mv_vc_hits_.load(std::memory_order_relaxed);
        stats.tt_hits += mv_tt_hits_.load(std::memory_order_relaxed);
        stats.pv_depth = completed_depth;
        stats.leaf_depth_sum += (uint64_t)completed_depth;
        stats.leaf_depth_cnt += 1;
        stats.ab_depth = completed_depth;
        stats.ab_nodes = mv_nodes_.load(std::memory_order_relaxed);
        stats.gpu_wait_us += mv_gpu_wait_us_;

        cum_.moves++;
        cum_.total_depth += (uint64_t)completed_depth;
        if (completed_depth > cum_.max_depth) cum_.max_depth = completed_depth;
        cum_.nodes       += mv_nodes_.load(std::memory_order_relaxed);
        cum_.gpu_leaves  += mv_gpu_leaves_.load(std::memory_order_relaxed);
        cum_.gpu_batches += mv_gpu_batches_.load(std::memory_order_relaxed);
        cum_.dedup_hits  += mv_dedup_hits_.load(std::memory_order_relaxed);
        cum_.vc_hits     += mv_vc_hits_.load(std::memory_order_relaxed);
        cum_.vc_probes   += mv_vc_probes_.load(std::memory_order_relaxed);
        cum_.tt_hits     += mv_tt_hits_.load(std::memory_order_relaxed);
        cum_.mpc_cuts    += mv_mpc_cuts_.load(std::memory_order_relaxed);
        cum_.exact6_hits += mv_exact6_hits_.load(std::memory_order_relaxed);
        cum_.ood_clamps  += mv_ood_clamps_.load(std::memory_order_relaxed);
        cum_.total_ms    += elapsed_since_ms(t0);
        cum_.gpu_wait_us += mv_gpu_wait_us_;
    }

    // ---- Verified emp<=6 unrolled exact solver (3,869/3,869 exact parity!) ----
    static inline int fast_exact_1(uint64_t P, uint64_t O, int sq) {
        int pc = othello_v4::popcnt64(P);
        uint64_t f = calc_flip_v9(P, O, sq);
        if (f) return 2 * (pc + othello_v4::popcnt64(f) + 1) - 64;
        uint64_t of = calc_flip_v9(O, P, sq);
        if (of) return 2 * (pc - othello_v4::popcnt64(of)) - 64;
        int d = 2 * pc - 63;
        return (d > 0) ? (d + 1) : ((d < 0) ? (d - 1) : 0);
    }

    static int fast_exact_2(uint64_t P, uint64_t O, int alpha, int beta, int s0, int s1, bool passed) {
        int best = -65;
        uint64_t f0 = calc_flip_v9(P, O, s0);
        if (f0) {
            int v = -fast_exact_1(O ^ f0, P | f0 | (1ULL << s0), s1);
            if (v >= beta) return v;
            best = v; if (v > alpha) alpha = v;
        }
        uint64_t f1 = calc_flip_v9(P, O, s1);
        if (f1) {
            int v = -fast_exact_1(O ^ f1, P | f1 | (1ULL << s1), s0);
            if (v > best) best = v;
            return best;
        }
        if (best > -65) return best;
        if (passed) return othello_v4::final_score(P, O);
        return -fast_exact_2(O, P, -beta, -alpha, s0, s1, true);
    }

    static int fast_exact_3(uint64_t P, uint64_t O, int alpha, int beta, int s0, int s1, int s2, bool passed) {
        int best = -65;
        uint64_t f0 = calc_flip_v9(P, O, s0);
        if (f0) {
            int v = -fast_exact_2(O ^ f0, P | f0 | (1ULL << s0), -beta, -alpha, s1, s2, false);
            if (v >= beta) return v;
            best = v; if (v > alpha) alpha = v;
        }
        uint64_t f1 = calc_flip_v9(P, O, s1);
        if (f1) {
            int v = -fast_exact_2(O ^ f1, P | f1 | (1ULL << s1), -beta, -alpha, s0, s2, false);
            if (v >= beta) return v;
            if (v > best) best = v; if (v > alpha) alpha = v;
        }
        uint64_t f2 = calc_flip_v9(P, O, s2);
        if (f2) {
            int v = -fast_exact_2(O ^ f2, P | f2 | (1ULL << s2), -beta, -alpha, s0, s1, false);
            if (v > best) best = v;
            return best;
        }
        if (best > -65) return best;
        if (passed) return othello_v4::final_score(P, O);
        return -fast_exact_3(O, P, -beta, -alpha, s0, s1, s2, true);
    }

    static int fast_exact_4(uint64_t P, uint64_t O, int alpha, int beta, int s0, int s1, int s2, int s3, bool passed) {
        int best = -65;
        uint64_t f0 = calc_flip_v9(P, O, s0);
        if (f0) {
            int v = -fast_exact_3(O ^ f0, P | f0 | (1ULL << s0), -beta, -alpha, s1, s2, s3, false);
            if (v >= beta) return v;
            best = v; if (v > alpha) alpha = v;
        }
        uint64_t f1 = calc_flip_v9(P, O, s1);
        if (f1) {
            int v = -fast_exact_3(O ^ f1, P | f1 | (1ULL << s1), -beta, -alpha, s0, s2, s3, false);
            if (v >= beta) return v;
            if (v > best) best = v; if (v > alpha) alpha = v;
        }
        uint64_t f2 = calc_flip_v9(P, O, s2);
        if (f2) {
            int v = -fast_exact_3(O ^ f2, P | f2 | (1ULL << s2), -beta, -alpha, s0, s1, s3, false);
            if (v >= beta) return v;
            if (v > best) best = v; if (v > alpha) alpha = v;
        }
        uint64_t f3 = calc_flip_v9(P, O, s3);
        if (f3) {
            int v = -fast_exact_3(O ^ f3, P | f3 | (1ULL << s3), -beta, -alpha, s0, s1, s2, false);
            if (v > best) best = v;
            return best;
        }
        if (best > -65) return best;
        if (passed) return othello_v4::final_score(P, O);
        return -fast_exact_4(O, P, -beta, -alpha, s0, s1, s2, s3, true);
    }

    static inline uint64_t odd_quad_mask(uint64_t empty) {
        static constexpr uint64_t Q[4] = {
            0x000000000F0F0F0FULL, 0x00000000F0F0F0F0ULL,
            0x0F0F0F0F00000000ULL, 0xF0F0F0F000000000ULL
        };
        uint64_t om = 0ULL;
        for (int q = 0; q < 4; ++q) if (othello_v4::popcnt64(empty & Q[q]) & 1) om |= Q[q];
        return om;
    }

    static int fast_exact_le6(uint64_t P, uint64_t O, int alpha, int beta, int emp, bool passed) {
        if (emp <= 4) {
            if (emp == 0) return othello_v4::final_score(P, O);
            uint64_t e = ~(P | O);
            int s0 = othello_v4::ctz64(e);
            if (emp == 1) return fast_exact_1(P, O, s0);
            e &= e - 1; int s1 = othello_v4::ctz64(e);
            if (emp == 2) return fast_exact_2(P, O, alpha, beta, s0, s1, passed);
            e &= e - 1; int s2 = othello_v4::ctz64(e);
            if (emp == 3) return fast_exact_3(P, O, alpha, beta, s0, s1, s2, passed);
            e &= e - 1; int s3 = othello_v4::ctz64(e);
            uint64_t om = odd_quad_mask(~(P | O));
            int sqs[4] = {s0, s1, s2, s3};
            int ord[4], n_o = 0;
            for (int i = 0; i < 4; ++i) if ((om >> sqs[i]) & 1ULL) ord[n_o++] = sqs[i];
            for (int i = 0; i < 4; ++i) if (!((om >> sqs[i]) & 1ULL)) ord[n_o++] = sqs[i];
            return fast_exact_4(P, O, alpha, beta, ord[0], ord[1], ord[2], ord[3], passed);
        }
        uint64_t mv = othello_v6::legal_moves_v6(P, O);
        if (!mv) {
            if (passed) return othello_v4::final_score(P, O);
            return -fast_exact_le6(O, P, -beta, -alpha, emp, true);
        }
        uint64_t om = odd_quad_mask(~(P | O));
        uint64_t m_odd = mv & om, m_even = mv & ~om;
        int best = -65;
        for (int pass = 0; pass < 2; ++pass) {
            uint64_t m = (pass == 0) ? m_odd : m_even;
            while (m) {
                int sq = othello_v4::ctz64(m); m &= m - 1;
                uint64_t f = calc_flip_v9(P, O, sq);
                int v = -fast_exact_le6(O ^ f, P | f | (1ULL << sq), -beta, -alpha, emp - 1, false);
                if (v > best) best = v;
                if (v > alpha) alpha = v;
                if (alpha >= beta) return best;
            }
        }
        return best;
    }

    static inline int32_t exact_disc_to_q4(int sc) {
        return (int32_t)sc * Q4_SCALE;
    }

private:
    enum class FState : uint8_t {
        ENTER = 0,
        D0_WAIT,
        AFTER_MPC_HI,
        AFTER_MPC_LO,
        AFTER_PASS,
        D1_STAGE1_WAIT,
        D1_STAGE2_WAIT,
        GEN_MOVES,
        NEXT_MOVE,
        AFTER_CHILD_NULL,
        AFTER_CHILD_FULL,
    };

    struct Frame {
        uint64_t P = 0, O = 0;
        uint64_t hash = 0;
        uint32_t sig32 = 0;
        int32_t  alpha = -Q4_INF;
        int32_t  beta = Q4_INF;
        int32_t  orig_alpha = -Q4_INF;
        int32_t  best_score = -Q4_INF;
        int32_t  second_best_score = -Q4_INF;
        int32_t  mpc_bound = 0;
        uint32_t deferred_mask = 0;
        uint32_t in_search_slot = UINT32_MAX;
        int8_t   depth = 0;
        int8_t   tt_move = -1;
        int8_t   best_move = -1;
        int8_t   cur_move = -1;
        int8_t   d0_sign = +1;
        uint8_t  in_mpc = 0;
        uint8_t  req_mpc_lvl = 0; // 0=MPC allowed, 1=full/no-MPC required
        uint8_t  is_cut = 0;      // Carbon Rule 1: expected-CUT vs expected-ALL!
        uint8_t  pass = 0;
        uint8_t  n_moves = 0;
        uint8_t  move_idx = 0;
        uint8_t  searched_cnt = 0;
        uint8_t  d1_stage1_n = 0;
        uint8_t  d1_total_u = 0;
        uint8_t  skipped_incomplete = 0;
        FState   state = FState::ENTER;

        int8_t   moves[34];
        uint64_t d1_eP[34];
        uint64_t d1_eO[34];
        int8_t   d1_sq[34];
        int8_t   d1_sign[34];
    };

    struct alignas(64) Fiber {
        int id = 0;
        int sp = -1;
        int32_t ret_val = 0;
        uint32_t clk_ticks = 0;
        bool aborted = false;
        bool is_master = false;
        bool finished = false;

        int      req_n = 0;
        uint64_t req_P[34];
        uint64_t req_O[34];
        uint64_t req_h[34];
        uint32_t req_sig[34];
        float    req_cpu_d[34];
        uint8_t  req_has_cd[34];
        int32_t  res_q4[34];

        int8_t killer[MAX_PLY][2];
        Frame stack[MAX_PLY];
    };

    struct AliasRef {
        int16_t fid;
        int8_t  k;
        int16_t bi;
    };

    struct GpuSlot {
        int count = 0;
        bool in_flight = false;
        uint64_t bP[MAX_BATCH];
        uint64_t bO[MAX_BATCH];
        uint64_t hashes[MAX_BATCH];
        uint32_t sigs[MAX_BATCH];
        float    cpu_d[MAX_BATCH];
        uint8_t  has_cd[MAX_BATCH];
        int16_t  owner_fid[MAX_BATCH];
        int8_t   owner_k[MAX_BATCH];
        AliasRef aliases[MAX_BATCH * 3];
        int      n_aliases = 0;
        int      wait_fids[MAX_FIBERS];
        int      n_wait = 0;
    };

    struct DedupEntry {
        uint64_t hash = 0;
        uint32_t sig32 = 0;
        uint32_t gen = 0;
        int16_t  bi = -1;
    };

    static inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    static double elapsed_since_ms(const std::chrono::steady_clock::time_point& t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    static double remaining_ms(const std::chrono::steady_clock::time_point& dl) {
        return std::chrono::duration<double, std::milli>(dl - std::chrono::steady_clock::now()).count();
    }

    static inline void pos_hash_sig(uint64_t P, uint64_t O, uint64_t& h, uint32_t& sig32) {
        h = hash_pos_tb(P, O);
        if (h == 0ULL) h = 1ULL;
        sig32 = (uint32_t)splitmix64_tb((P ^ 0xA5A5A5A55A5A5A5AULL) + O * 0x9E3779B97F4A7C15ULL);
    }

    inline bool vc_probe(uint64_t h, uint32_t sig32, int32_t& out_q4) const {
        const ValCacheEntry& e = vc_[h & VC_MASK];
        uint64_t kx = e.key_xor.load(std::memory_order_acquire);
        uint64_t d  = e.data.load(std::memory_order_relaxed);
        if ((kx ^ d) != h || (uint32_t)d != sig32) return false;
        out_q4 = (int32_t)(int16_t)(uint16_t)((d >> 32) & 0xFFFFu);
        return true;
    }

    inline void vc_store(uint64_t h, uint32_t sig32, int32_t q4) {
        uint16_t q4_u = (uint16_t)(int16_t)std::max(-Q4_MAX_VAL, std::min(Q4_MAX_VAL, q4));
        uint64_t d = (uint64_t)sig32 | ((uint64_t)q4_u << 32);
        ValCacheEntry& e = vc_[h & VC_MASK];
        e.data.store(d, std::memory_order_relaxed);
        e.key_xor.store(h ^ d, std::memory_order_release);
    }

    static inline uint64_t pack_tt_data(int32_t score_q4, int depth, uint8_t bound, uint8_t mpc_lvl,
                                        int best_move, uint8_t gen, uint32_t sig32) {
        uint16_t sc_u = (uint16_t)(int16_t)std::max(-30000, std::min(30000, score_q4));
        uint64_t d_u  = (uint64_t)(uint8_t)std::max(0, std::min(127, depth));
        uint64_t b_u  = (uint64_t)(bound & 3u);
        uint64_t m_u  = (uint64_t)(mpc_lvl & 7u);
        uint64_t mv_u = (uint64_t)((best_move >= 0 && best_move < 64) ? (best_move + 1) : 0) & 0x7Fu;
        uint64_t g_u  = (uint64_t)gen;
        uint64_t s20  = (uint64_t)(sig32 >> 12) & 0xFFFFFu;
        return (uint64_t)sc_u | (d_u << 16) | (b_u << 24) | (m_u << 26)
             | (mv_u << 29) | (g_u << 36) | (s20 << 44);
    }

    // 4-way 1-cache-line TT probe
    inline bool tt_probe(uint64_t h, uint32_t sig32, int& out_score, int& out_depth,
                         uint8_t& out_bound, uint8_t& out_mpc, int8_t& out_move) const {
        const TTBucket& bk = tt_[h & TT_MASK];
        uint32_t s20 = (sig32 >> 12) & 0xFFFFFu;
        for (int w = 0; w < 4; ++w) {
            uint64_t kx = bk.e[w].key_xor.load(std::memory_order_acquire);
            uint64_t d  = bk.e[w].data.load(std::memory_order_relaxed);
            if ((kx ^ d) == h && ((uint32_t)((d >> 44) & 0xFFFFFu) == s20)) {
                out_score = (int)(int16_t)(uint16_t)(d & 0xFFFFu);
                out_depth = (int)((d >> 16) & 0xFFu);
                out_bound = (uint8_t)((d >> 24) & 3u);
                out_mpc   = (uint8_t)((d >> 26) & 7u);
                int mv_enc = (int)((d >> 29) & 0x7Fu);
                out_move  = (mv_enc > 0) ? (int8_t)(mv_enc - 1) : (int8_t)-1;
                return true;
            }
        }
        return false;
    }

    // 4-way depth/generation replacement TT store
    inline void tt_store(uint64_t h, uint32_t sig32, int32_t score_q4, int depth,
                         uint8_t bound, uint8_t mpc_lvl, int best_move) {
        TTBucket& bk = tt_[h & TT_MASK];
        uint64_t nd = pack_tt_data(score_q4, depth, bound, mpc_lvl, best_move, tt_gen_, sig32);
        uint32_t s20 = (sig32 >> 12) & 0xFFFFFu;

        int victim = 0;
        int victim_prio = 1000000;
        for (int w = 0; w < 4; ++w) {
            uint64_t kx = bk.e[w].key_xor.load(std::memory_order_relaxed);
            uint64_t d  = bk.e[w].data.load(std::memory_order_relaxed);
            if (kx == 0ULL && d == 0ULL) { victim = w; break; }
            bool same = ((kx ^ d) == h) && ((uint32_t)((d >> 44) & 0xFFFFFu) == s20);
            int old_d = (int)((d >> 16) & 0xFFu);
            uint8_t old_m = (uint8_t)((d >> 26) & 7u);
            uint8_t old_g = (uint8_t)((d >> 36) & 0xFFu);
            if (same) {
                if (depth >= old_d || mpc_lvl > old_m || bound == TT_EXACT || old_g != tt_gen_) {
                    victim = w; break;
                }
                return;
            }
            int prio = ((old_g == tt_gen_) ? 1000 : 0) + old_d * 8 + (int)old_m * 4;
            if (prio < victim_prio) { victim_prio = prio; victim = w; }
        }
        bk.e[victim].data.store(nd, std::memory_order_relaxed);
        bk.e[victim].key_xor.store(h ^ nd, std::memory_order_release);
    }

    // Carbon Rule 2: 0.06 ms 8x D4-TTA Value-Only root child ordering!
    void run_root_tta8_val_only(uint64_t P, uint64_t O, uint64_t active_moves,
                                int& out_best_mv, int32_t& out_best_q4) {
        int sqs[34]; uint64_t cP[34], cO[34]; int K = 0;
        uint64_t m = active_moves;
        while (m && K < 34) {
            int sq = othello_v4::ctz64(m); m &= m - 1;
            uint64_t fl = calc_flip_v9(P, O, sq);
            sqs[K] = sq; cP[K] = O ^ fl; cO[K] = P | fl | (1ULL << sq); K++;
        }
        int max_k = std::min(K, std::min(256, backend_.max_batch) / 8);
        if (max_k <= 0) return;

        othello_v5::BoardInputV5* hb = backend_.host_boards(backend_.ctx, 0);
        int B = 0;
        int8_t k_sign[34];
        bool   k_exact[34];
        int32_t k_ex_q4[34];
        int    k_base[34];
        uint64_t k_eP[34], k_eO[34];

        for (int i = 0; i < max_k; ++i) {
            uint64_t eP, eO; int8_t opp_sgn; bool is_ex; int32_t ex_q4;
            canonicalize_leaf(cP[i], cO[i], eP, eO, opp_sgn, is_ex, ex_q4);
            k_exact[i] = is_ex;
            k_ex_q4[i] = -ex_q4;
            k_sign[i]  = (int8_t)(-opp_sgn);
            k_eP[i] = eP; k_eO[i] = eO;
            if (!is_ex) {
                k_base[i] = B;
                for (int sym = 0; sym < 8; ++sym) {
                    hb[B++] = {d4_transform_bb_v5(eP, sym), d4_transform_bb_v5(eO, sym)};
                }
            } else {
                k_base[i] = -1;
            }
        }
        if (B > 0) {
            auto tw0 = std::chrono::steady_clock::now();
            backend_.submit_val(backend_.ctx, 0, B);
            backend_.wait_slot(backend_.ctx, 0);
            mv_gpu_wait_us_ += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw0).count();
            mv_gpu_leaves_.fetch_add((uint64_t)B, std::memory_order_relaxed);
            mv_gpu_batches_.fetch_add(1, std::memory_order_relaxed);
        }
        const float* vals = backend_.host_values(backend_.ctx, 0);
        const float* wins = backend_.host_wins(backend_.ctx, 0);

        int32_t best_q4 = -Q4_INF;
        int best_sq = sqs[0];
        for (int i = 0; i < max_k; ++i) {
            int32_t my_q4;
            if (k_exact[i]) {
                my_q4 = k_ex_q4[i];
            } else {
                float sv = 0.0f, sw = 0.0f;
                int base = k_base[i];
                for (int sym = 0; sym < 8; ++sym) { sv += vals[base + sym]; sw += wins[base + sym]; }
                int32_t leaf_q4 = eval_leaf_q4(k_eP[i], k_eO[i], sv * 0.125f, sw * 0.125f);
                uint64_t eh; uint32_t esig;
                pos_hash_sig(k_eP[i], k_eO[i], eh, esig);
                vc_store(eh, esig, leaf_q4);
                my_q4 = (int32_t)k_sign[i] * leaf_q4;
            }
            root_tta_q4_[sqs[i]] = my_q4;
            if (my_q4 > best_q4) { best_q4 = my_q4; best_sq = sqs[i]; }
        }
        has_root_tta_ = true;
        out_best_mv = best_sq;
        out_best_q4 = best_q4;
    }

    // Optional Boltzmann Soft-Minimax root guard (Carbon Rule 3, only if soft_tau_d > 0)
    int apply_soft_root_guard(uint64_t P, uint64_t O, uint64_t active_moves, int d,
                              int pvs_best, int32_t pvs_sc) const {
        float inv_tau = 1.0f / (cfg_.soft_tau_d * (float)Q4_SCALE);
        int best_sq = pvs_best;
        double best_comb = -1e30;
        uint64_t m = active_moves;
        while (m) {
            int sq = othello_v4::ctz64(m); m &= m - 1;
            uint64_t fl = calc_flip_v9(P, O, sq);
            uint64_t cP = O ^ fl, cO = P | fl | (1ULL << sq);
            uint64_t ch; uint32_t csig;
            pos_hash_sig(cP, cO, ch, csig);
            int t_sc = 0, t_d = 0; uint8_t t_b = 0, t_m = 0; int8_t t_mv = -1;
            int32_t sc = (sq == pvs_best) ? pvs_sc : root_tta_q4_[sq];
            if (tt_probe(ch, csig, t_sc, t_d, t_b, t_m, t_mv) && t_d >= d - 2) {
                sc = -t_sc;
            }
            // Soft-minimax over opponent replies in TT if available
            uint64_t om = othello_v6::legal_moves_v6(cP, cO);
            double soft_opp = 0.0;
            if (om) {
                double max_o = -1e30;
                double ovs[34]; int no = 0;
                uint64_t mm = om;
                while (mm && no < 34) {
                    int osq = othello_v4::ctz64(mm); mm &= mm - 1;
                    uint64_t ofl = calc_flip_v9(cP, cO, osq);
                    uint64_t gP = cO ^ ofl, gO = cP | ofl | (1ULL << osq);
                    uint64_t gh; uint32_t gsig;
                    pos_hash_sig(gP, gO, gh, gsig);
                    int32_t oq = -sc;
                    int gt_sc = 0, gt_d = 0; uint8_t gt_b = 0, gt_m = 0; int8_t gt_mv = -1;
                    if (tt_probe(gh, gsig, gt_sc, gt_d, gt_b, gt_m, gt_mv) && gt_d >= d - 3) oq = -gt_sc;
                    else if (vc_probe(gh, gsig, oq)) oq = -oq;
                    else continue;
                    ovs[no++] = (double)oq;
                    if ((double)oq > max_o) max_o = (double)oq;
                }
                if (no >= 2) {
                    double ws = 0.0, vs = 0.0;
                    for (int k = 0; k < no; ++k) {
                        double w = std::exp((ovs[k] - max_o) * (double)inv_tau);
                        ws += w; vs += w * ovs[k];
                    }
                    soft_opp = -(vs / ws);
                    double comb = 0.70 * (double)sc + 0.30 * soft_opp;
                    if (comb > best_comb) { best_comb = comb; best_sq = sq; }
                    continue;
                }
            }
            if ((double)sc > best_comb) { best_comb = (double)sc; best_sq = sq; }
        }
        return best_sq;
    }

    inline void canonicalize_leaf(uint64_t P, uint64_t O, uint64_t& eP, uint64_t& eO,
                                  int8_t& sign, bool& is_exact, int32_t& exact_q4) {
        int emp = 64 - othello_v4::popcnt64(P | O);
        if (emp <= 6) {
            int sc = fast_exact_le6(P, O, -64, 64, emp, false);
            is_exact = true;
            exact_q4 = exact_disc_to_q4(sc);
            mv_exact6_hits_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        uint64_t mv = othello_v6::legal_moves_v6(P, O);
        if (mv == 0ULL) {
            if (othello_v6::legal_moves_v6(O, P) == 0ULL) {
                is_exact = true;
                exact_q4 = exact_disc_to_q4(othello_v4::final_score(P, O));
                return;
            }
            eP = O; eO = P; sign = -1; is_exact = false;
            return;
        }
        eP = P; eO = O; sign = +1; is_exact = false;
    }

    static inline int max_helpers_for_depth(int d) {
        if (d >= 10) return 48;
        if (d >= 8)  return 32;
        if (d >= 6)  return 16;
        if (d >= 4)  return 6;
        return 2;
    }

    inline void release_in_search(Frame& f) {
        if (f.in_search_slot != UINT32_MAX) {
            in_search_[f.in_search_slot].fetch_sub(1, std::memory_order_relaxed);
            f.in_search_slot = UINT32_MAX;
        }
    }

    inline void unwind_fiber(Fiber& fb) {
        while (fb.sp >= 0) {
            release_in_search(fb.stack[fb.sp]);
            fb.sp--;
        }
        fb.aborted = true;
        fb.finished = true;
    }

    // Strict Same-Parity Calibrated MPC Schedule (OFF on PV, OFF at root, OFF nested!):
    //   d = 4    -> d_s = 0 (1 cached GPU leaf, sigma ~ 2.6 d)
    //   d = 5    -> d_s = 1 (sigma ~ 2.5 d)
    //   d = 6    -> d_s = 2 (same parity!, sigma ~ 2.6 d)
    //   d = 7    -> d_s = 3 (same parity!, sigma ~ 2.5 d)
    //   d = 8..9 -> d_s = d - 4 (8->4, 9->5, same parity!)
    //   d >= 10  -> d_s = d - 4 (10->6, 12->8, ...; z = mpc_z_hi)
    inline bool get_mpc_params(int depth, int& d_s, int32_t& margin_q4) const {
        if (depth < 4) return false;
        float sigma_d = 2.6f;
        float z = cfg_.mpc_z_lo;
        if (depth == 4) {
            d_s = 0; sigma_d = 2.65f; z = cfg_.mpc_z_lo;
        } else if (depth <= 7) {
            d_s = depth - 4; if (d_s < 1) d_s = depth - 2; // 5->1, 6->2, 7->3 (same parity!)
            sigma_d = 2.60f; z = cfg_.mpc_z_lo;
        } else if (depth <= 8) {
            d_s = 4; sigma_d = 2.55f; z = cfg_.mpc_z_lo;
        } else {
            d_s = depth - 4;
            sigma_d = 2.60f; z = cfg_.mpc_z_hi;
        }
        margin_q4 = (int32_t)std::lround(z * sigma_d * (float)Q4_SCALE);
        return true;
    }

    inline int32_t fast_cpu_est_q4(uint64_t P, uint64_t O) const {
        if (orderer5_) {
            uint64_t mp = othello_v6::legal_moves_v6(P, O);
            uint64_t mo = othello_v6::legal_moves_v6(O, P);
            float d = 0.0f;
            if (orderer5_->eval_eg_full(P, O, mp, mo, 64 - othello_v4::popcnt64(P | O), d)) {
                return (int32_t)std::lround(d * (float)Q4_SCALE);
            }
        }
        return orderer_ ? (orderer_->score_fast(P, O) * Q4_SCALE) : 0;
    }

    inline void push_frame(Fiber& fb, uint64_t P, uint64_t O, int depth, int32_t alpha, int32_t beta,
                           uint8_t in_mpc, uint8_t req_mpc_lvl, uint8_t is_cut) {
        fb.sp++;
        Frame& nf = fb.stack[fb.sp];
        nf.P = P; nf.O = O;
        pos_hash_sig(P, O, nf.hash, nf.sig32);
        nf.alpha = alpha; nf.beta = beta; nf.orig_alpha = alpha;
        nf.best_score = -Q4_INF; nf.second_best_score = -Q4_INF;
        nf.mpc_bound = 0;
        nf.deferred_mask = 0;
        nf.in_search_slot = UINT32_MAX;
        nf.depth = (int8_t)depth;
        nf.tt_move = -1; nf.best_move = -1; nf.cur_move = -1;
        nf.d0_sign = +1;
        nf.in_mpc = in_mpc;
        nf.req_mpc_lvl = req_mpc_lvl;
        nf.is_cut = is_cut;
        nf.pass = 0; nf.n_moves = 0; nf.move_idx = 0; nf.searched_cnt = 0;
        nf.d1_stage1_n = 0; nf.d1_total_u = 0;
        nf.skipped_incomplete = 0;
        nf.state = FState::ENTER;
    }

    // Step fiber until GPU yield (returns true) or completion/abort (returns false)
    bool step_fiber(Fiber& fb) {
        uint64_t local_nodes = 0;
        uint64_t local_vc_hits = 0, local_vc_probes = 0;
        uint64_t local_tt_hits = 0, local_mpc_cuts = 0;

        auto flush_counters = [&]() {
            if (local_nodes)     mv_nodes_.fetch_add(local_nodes, std::memory_order_relaxed);
            if (local_vc_hits)   mv_vc_hits_.fetch_add(local_vc_hits, std::memory_order_relaxed);
            if (local_vc_probes) mv_vc_probes_.fetch_add(local_vc_probes, std::memory_order_relaxed);
            if (local_tt_hits)   mv_tt_hits_.fetch_add(local_tt_hits, std::memory_order_relaxed);
            if (local_mpc_cuts)  mv_mpc_cuts_.fetch_add(local_mpc_cuts, std::memory_order_relaxed);
        };

        while (fb.sp >= 0) {
            if (stop_.load(std::memory_order_relaxed) || iter_stop_.load(std::memory_order_relaxed)) {
                unwind_fiber(fb);
                flush_counters();
                return false;
            }
            if (use_deadline_ && ((++fb.clk_ticks & 127u) == 0u)) {
                if (std::chrono::steady_clock::now() >= search_deadline_) {
                    stop_.store(true, std::memory_order_release);
                    unwind_fiber(fb);
                    flush_counters();
                    return false;
                }
            }

            Frame& f = fb.stack[fb.sp];

            switch (f.state) {
                case FState::ENTER: {
                    local_nodes++;
                    int emp = 64 - othello_v4::popcnt64(f.P | f.O);
                    if (emp <= 6) {
                        int sc = fast_exact_le6(f.P, f.O, -64, 64, emp, false);
                        mv_exact6_hits_.fetch_add(1, std::memory_order_relaxed);
                        fb.ret_val = exact_disc_to_q4(sc);
                        fb.sp--;
                        break;
                    }
                    if (f.depth <= 0) {
                        uint64_t eP, eO; int8_t sgn; bool is_ex; int32_t ex_q4;
                        canonicalize_leaf(f.P, f.O, eP, eO, sgn, is_ex, ex_q4);
                        if (is_ex) { fb.ret_val = ex_q4; fb.sp--; break; }
                        uint64_t eh; uint32_t esig;
                        pos_hash_sig(eP, eO, eh, esig);
                        int32_t vq4 = 0;
                        local_vc_probes++;
                        if (vc_probe(eh, esig, vq4)) {
                            local_vc_hits++;
                            fb.ret_val = (int32_t)sgn * vq4;
                            fb.sp--;
                            break;
                        }
                        f.d0_sign = sgn;
                        f.state = FState::D0_WAIT;
                        fb.req_n = 1;
                        fb.req_P[0] = eP; fb.req_O[0] = eO;
                        fb.req_h[0] = eh; fb.req_sig[0] = esig;
                        fb.req_has_cd[0] = compute_cpu_d(eP, eO, fb.req_cpu_d[0]) ? 1u : 0u;
                        flush_counters();
                        return true;
                    }

                    // 4-way TT probe
                    {
                        int t_sc = 0, t_d = 0; uint8_t t_b = 0, t_m = 0; int8_t t_mv = -1;
                        if (tt_probe(f.hash, f.sig32, t_sc, t_d, t_b, t_m, t_mv)) {
                            f.tt_move = t_mv;
                            if (fb.sp > 0 && t_d >= (int)f.depth && t_m >= f.req_mpc_lvl) {
                                local_tt_hits++;
                                if (t_b == TT_EXACT) { fb.ret_val = t_sc; fb.sp--; break; }
                                if (t_b == TT_LOWER && t_sc >= f.beta)  { fb.ret_val = t_sc; fb.sp--; break; }
                                if (t_b == TT_UPPER && t_sc <= f.alpha) { fb.ret_val = t_sc; fb.sp--; break; }
                                if (t_b == TT_LOWER && t_sc > f.alpha) f.alpha = t_sc;
                                if (t_b == TT_UPPER && t_sc < f.beta)  f.beta  = t_sc;
                                if (f.alpha >= f.beta) { fb.ret_val = t_sc; fb.sp--; break; }
                            }
                        }
                    }

                    uint64_t mv = othello_v6::legal_moves_v6(f.P, f.O);
                    if (fb.sp == 0 && root_prune_mask_ != 0ULL && (mv & ~root_prune_mask_) != 0ULL) {
                        mv &= ~root_prune_mask_;
                    }
                    if (mv == 0ULL) {
                        if (othello_v6::legal_moves_v6(f.O, f.P) == 0ULL) {
                            fb.ret_val = exact_disc_to_q4(othello_v4::final_score(f.P, f.O));
                            fb.sp--;
                            break;
                        }
                        if (fb.sp + 1 >= MAX_PLY) {
                            fb.ret_val = fast_cpu_est_q4(f.P, f.O);
                            fb.sp--;
                            break;
                        }
                        f.state = FState::AFTER_PASS;
                        push_frame(fb, f.O, f.P, f.depth, -f.beta, -f.alpha, f.in_mpc, f.req_mpc_lvl, f.is_cut ^ 1u);
                        break;
                    }

                    // ---- DEPTH == 1 FRONTIER BATCHING (Carbon Rule 1: CUT Move-#1 ONLY, PV/ALL Full Batch!) ----
                    if (f.depth == 1) {
                        f.best_score = -Q4_INF;
                        f.best_move = (int8_t)othello_v4::ctz64(mv);
                        f.orig_alpha = f.alpha;

                        struct UChild { uint64_t eP, eO; int8_t sq, sgn; int ord; };
                        UChild uc[34];
                        int nu = 0;
                        bool cutoff = false;

                        uint64_t m = mv;
                        while (m) {
                            int sq = othello_v4::ctz64(m); m &= m - 1;
                            uint64_t fl = calc_flip_v9(f.P, f.O, sq);
                            uint64_t cP = f.O ^ fl, cO = f.P | fl | (1ULL << sq);
                            uint64_t eP, eO; int8_t opp_sgn; bool is_ex; int32_t ex_q4;
                            canonicalize_leaf(cP, cO, eP, eO, opp_sgn, is_ex, ex_q4);
                            if (is_ex) {
                                int32_t my_sc = -ex_q4;
                                if (my_sc > f.best_score) { f.best_score = my_sc; f.best_move = (int8_t)sq; }
                                if (my_sc > f.alpha) f.alpha = my_sc;
                                if (f.alpha >= f.beta) { cutoff = true; break; }
                                continue;
                            }
                            uint64_t eh; uint32_t esig;
                            pos_hash_sig(eP, eO, eh, esig);
                            int32_t vq4 = 0;
                            local_vc_probes++;
                            if (vc_probe(eh, esig, vq4)) {
                                local_vc_hits++;
                                int32_t my_sc = -(int32_t)opp_sgn * vq4;
                                if (my_sc > f.best_score) { f.best_score = my_sc; f.best_move = (int8_t)sq; }
                                if (my_sc > f.alpha) f.alpha = my_sc;
                                if (f.alpha >= f.beta) { cutoff = true; break; }
                                continue;
                            }
                            int opp_mob = othello_v4::popcnt64(othello_v6::legal_moves_v6(cP, cO));
                            int ord = (sq == f.tt_move) ? 1000000 : ((orderer_ ? -orderer_->score_fast(cP, cO) * 4 : 0) - opp_mob * 16);
                            if ((1ULL << sq) & othello_v4::CORNERS_MASK) ord += 80;
                            if ((1ULL << sq) & othello_v4::X_SQUARES_MASK) ord -= 36;
                            uc[nu++] = {eP, eO, (int8_t)sq, (int8_t)(-opp_sgn), ord};
                        }

                        if (cutoff || nu == 0) {
                            uint8_t bnd = (f.best_score >= f.beta) ? TT_LOWER
                                        : ((f.best_score > f.orig_alpha) ? TT_EXACT : TT_UPPER);
                            tt_store(f.hash, f.sig32, f.best_score, 1, bnd, 1, f.best_move);
                            fb.ret_val = f.best_score;
                            fb.sp--;
                            break;
                        }

                        for (int i = 1; i < nu; ++i) {
                            UChild key = uc[i];
                            int j = i - 1;
                            while (j >= 0 && uc[j].ord < key.ord) { uc[j + 1] = uc[j]; j--; }
                            uc[j + 1] = key;
                        }
                        for (int i = 0; i < nu; ++i) {
                            f.d1_eP[i] = uc[i].eP;
                            f.d1_eO[i] = uc[i].eO;
                            f.d1_sq[i] = uc[i].sq;
                            f.d1_sign[i] = uc[i].sgn;
                        }
                        f.d1_total_u = (uint8_t)nu;

                        // Carbon Rule 1: Expected-CUT null-window submits Move #1 ONLY; PV/ALL submits ALL nu!
                        bool is_nw = (f.beta - f.alpha == 1);
                        int m1 = (is_nw && f.is_cut && nu > cfg_.stage1_k) ? cfg_.stage1_k : nu;
                        f.d1_stage1_n = (uint8_t)m1;
                        f.state = FState::D1_STAGE1_WAIT;

                        fb.req_n = m1;
                        for (int i = 0; i < m1; ++i) {
                            fb.req_P[i] = f.d1_eP[i];
                            fb.req_O[i] = f.d1_eO[i];
                            pos_hash_sig(f.d1_eP[i], f.d1_eO[i], fb.req_h[i], fb.req_sig[i]);
                            fb.req_has_cd[i] = compute_cpu_d(f.d1_eP[i], f.d1_eO[i], fb.req_cpu_d[i]) ? 1u : 0u;
                        }
                        flush_counters();
                        return true;
                    }

                    // ---- SAME-PARITY CALIBRATED MPC (OFF on PV, OFF at root, OFF nested!) ----
                    if (cfg_.use_mpc && fb.sp > 0 && !f.in_mpc && f.req_mpc_lvl == 0 &&
                        f.depth >= 4 && (f.beta - f.alpha == 1) && fb.sp + 2 < MAX_PLY) {
                        int d_s = 0; int32_t margin = 0;
                        if (get_mpc_params(f.depth, d_s, margin)) {
                            int32_t est = 0;
                            if (!vc_probe(f.hash, f.sig32, est)) est = fast_cpu_est_q4(f.P, f.O);
                            if (est >= f.beta - 24) {
                                int32_t b_s = std::min(Q4_MAX_VAL + 16, f.beta + margin);
                                if (b_s <= Q4_MAX_VAL) {
                                    f.mpc_bound = b_s;
                                    f.state = FState::AFTER_MPC_HI;
                                    push_frame(fb, f.P, f.O, d_s, b_s - 1, b_s, 1, 0, 1);
                                    break;
                                }
                            } else if (est <= f.alpha + 24) {
                                int32_t a_s = std::max(-Q4_MAX_VAL - 16, f.alpha - margin);
                                if (a_s >= -Q4_MAX_VAL) {
                                    f.mpc_bound = a_s;
                                    f.state = FState::AFTER_MPC_LO;
                                    push_frame(fb, f.P, f.O, d_s, a_s, a_s + 1, 1, 0, 0);
                                    break;
                                }
                            }
                        }
                    }

                    f.state = FState::GEN_MOVES;
                    break;
                }

                case FState::D0_WAIT: {
                    fb.ret_val = (int32_t)f.d0_sign * fb.res_q4[0];
                    fb.sp--;
                    break;
                }

                case FState::AFTER_MPC_HI: {
                    if (fb.ret_val >= f.mpc_bound) {
                        local_mpc_cuts++;
                        tt_store(f.hash, f.sig32, f.beta, f.depth, TT_LOWER, 0, f.tt_move);
                        fb.ret_val = f.beta; fb.sp--; break;
                    }
                    f.state = FState::GEN_MOVES;
                    break;
                }

                case FState::AFTER_MPC_LO: {
                    if (fb.ret_val <= f.mpc_bound) {
                        local_mpc_cuts++;
                        tt_store(f.hash, f.sig32, f.alpha, f.depth, TT_UPPER, 0, f.tt_move);
                        fb.ret_val = f.alpha; fb.sp--; break;
                    }
                    f.state = FState::GEN_MOVES;
                    break;
                }

                case FState::AFTER_PASS: {
                    fb.ret_val = -fb.ret_val;
                    fb.sp--;
                    break;
                }

                case FState::D1_STAGE1_WAIT: {
                    int m1 = (int)f.d1_stage1_n;
                    int nu = (int)f.d1_total_u;
                    bool cutoff = false;
                    for (int i = 0; i < m1; ++i) {
                        int32_t my_sc = (int32_t)f.d1_sign[i] * fb.res_q4[i];
                        if (my_sc > f.best_score) { f.best_score = my_sc; f.best_move = f.d1_sq[i]; }
                        if (my_sc > f.alpha) f.alpha = my_sc;
                        if (f.alpha >= f.beta) { cutoff = true; break; }
                    }
                    if (cutoff || m1 >= nu) {
                        uint8_t bnd = (f.best_score >= f.beta) ? TT_LOWER
                                    : ((f.best_score > f.orig_alpha) ? TT_EXACT : TT_UPPER);
                        tt_store(f.hash, f.sig32, f.best_score, 1, bnd, 1, f.best_move);
                        fb.ret_val = f.best_score;
                        fb.sp--;
                        break;
                    }
                    int rem = nu - m1;
                    f.state = FState::D1_STAGE2_WAIT;
                    fb.req_n = rem;
                    for (int i = 0; i < rem; ++i) {
                        int idx = m1 + i;
                        fb.req_P[i] = f.d1_eP[idx];
                        fb.req_O[i] = f.d1_eO[idx];
                        pos_hash_sig(f.d1_eP[idx], f.d1_eO[idx], fb.req_h[i], fb.req_sig[i]);
                        fb.req_has_cd[i] = compute_cpu_d(f.d1_eP[idx], f.d1_eO[idx], fb.req_cpu_d[i]) ? 1u : 0u;
                    }
                    flush_counters();
                    return true;
                }

                case FState::D1_STAGE2_WAIT: {
                    int m1 = (int)f.d1_stage1_n;
                    int rem = (int)f.d1_total_u - m1;
                    for (int i = 0; i < rem; ++i) {
                        int32_t my_sc = (int32_t)f.d1_sign[m1 + i] * fb.res_q4[i];
                        if (my_sc > f.best_score) { f.best_score = my_sc; f.best_move = f.d1_sq[m1 + i]; }
                        if (my_sc > f.alpha) f.alpha = my_sc;
                        if (f.alpha >= f.beta) break;
                    }
                    uint8_t bnd = (f.best_score >= f.beta) ? TT_LOWER
                                : ((f.best_score > f.orig_alpha) ? TT_EXACT : TT_UPPER);
                    tt_store(f.hash, f.sig32, f.best_score, 1, bnd, 1, f.best_move);
                    fb.ret_val = f.best_score;
                    fb.sp--;
                    break;
                }

                case FState::GEN_MOVES: {
                    uint64_t mv = othello_v6::legal_moves_v6(f.P, f.O);
                    if (fb.sp == 0 && root_prune_mask_ != 0ULL && (mv & ~root_prune_mask_) != 0ULL) {
                        mv &= ~root_prune_mask_;
                    }
                    int scs[34]; int nm = 0;
                    int8_t k0 = fb.killer[fb.sp][0], k1 = fb.killer[fb.sp][1];
                    uint64_t m = mv;
                    while (m) {
                        int sq = othello_v4::ctz64(m); m &= m - 1;
                        int ord = 0;
                        if (sq == f.tt_move) {
                            ord = 2000000;
                        } else if (fb.sp == 0 && has_root_tta_ && root_tta_q4_[sq] > -Q4_INF / 2) {
                            ord = 100000 + root_tta_q4_[sq] * 64;
                        } else {
                            uint64_t fl = calc_flip_v9(f.P, f.O, sq);
                            uint64_t cP = f.O ^ fl, cO = f.P | fl | (1ULL << sq);
                            int opp_mob = othello_v4::popcnt64(othello_v6::legal_moves_v6(cP, cO));
                            int32_t vq4 = 0;
                            uint64_t ch; uint32_t csig;
                            pos_hash_sig(cP, cO, ch, csig);
                            if (vc_probe(ch, csig, vq4)) ord = -vq4 * 24 - opp_mob * 350;
                            else                         ord = (orderer_ ? -orderer_->score_fast(cP, cO) * 256 : 0) - opp_mob * 600;
                            if (sq == k0) ord += 500000;
                            else if (sq == k1) ord += 350000;
                            ord += history_[sq].load(std::memory_order_relaxed);
                            if ((1ULL << sq) & othello_v4::CORNERS_MASK) ord += 18000;
                            if ((1ULL << sq) & othello_v4::X_SQUARES_MASK) ord -= 4000;
                            if (!fb.is_master) ord += (int)(((fb.id * 13 + sq * 5) & 7) * 64);
                        }
                        f.moves[nm] = (int8_t)sq;
                        scs[nm] = ord;
                        nm++;
                    }
                    for (int i = 1; i < nm; ++i) {
                        int ks = scs[i]; int8_t km = f.moves[i];
                        int j = i - 1;
                        while (j >= 0 && scs[j] < ks) { scs[j + 1] = scs[j]; f.moves[j + 1] = f.moves[j]; j--; }
                        scs[j + 1] = ks; f.moves[j + 1] = km;
                    }
                    f.n_moves = (uint8_t)nm;
                    f.best_score = -Q4_INF;
                    f.second_best_score = -Q4_INF;
                    f.best_move = f.moves[0];
                    f.orig_alpha = f.alpha;
                    f.pass = 0;
                    f.move_idx = 0;
                    f.deferred_mask = 0;
                    f.searched_cnt = 0;

                    if (fb.sp == 0 && !fb.is_master && nm > 1 && active_iter_fibers_ > 1) {
                        int pv_cap = std::max(1, active_iter_fibers_ / 3);
                        if (fb.id >= pv_cap) {
                            f.move_idx = (uint8_t)(1 + ((fb.id - pv_cap) % (nm - 1)));
                            f.searched_cnt = 1;
                            // Speculative scout alpha STRICTLY local to non-master root helpers (NEVER applied to master!)
                            int32_t sa = std::max(shared_root_alpha_.load(std::memory_order_relaxed), helper_scout_alpha_);
                            if (sa > f.alpha) f.alpha = sa;
                        }
                    }

                    f.state = FState::NEXT_MOVE;
                    break;
                }

                case FState::NEXT_MOVE: {
                    // Bug #1 ROOT-CAUSE FIX: ONLY non-master helpers read shared_root_alpha_!
                    // Master fiber (fb.is_master) has 100% single-writer (f.alpha, f.best_score, f.best_move) ->
                    // ZERO split-brain where a blunder fails low at a helper's alpha and gets picked as best_move!
                    if (fb.sp == 0 && !fb.is_master) {
                        int32_t sa = shared_root_alpha_.load(std::memory_order_relaxed);
                        if (sa > f.alpha) f.alpha = sa;
                        if (f.alpha >= f.beta) {
                            fb.ret_val = f.alpha; fb.sp--; break;
                        }
                    }

                    int pick = -1;
                    while (true) {
                        if (f.pass == 0) {
                            if (f.move_idx >= f.n_moves) { f.pass = 1; continue; }
                            int idx = f.move_idx++;
                            int sq = f.moves[idx];
                            uint64_t fl = calc_flip_v9(f.P, f.O, sq);
                            uint64_t cP = f.O ^ fl, cO = f.P | fl | (1ULL << sq);
                            uint64_t ch; uint32_t csig;
                            pos_hash_sig(cP, cO, ch, csig);

                            if (active_iter_fibers_ > 1 && f.depth >= 3) {
                                uint32_t slot = (uint32_t)(ch & IS_MASK);
                                int cur_h = (int)in_search_[slot].load(std::memory_order_relaxed);
                                int cap = (idx == 0)
                                          ? max_helpers_for_depth(f.depth)
                                          : std::max(1, max_helpers_for_depth(f.depth) / 2);
                                bool must_run = (fb.sp == 0 && fb.is_master && idx == 0);
                                if (!must_run && cur_h >= cap) {
                                    f.deferred_mask |= (1u << idx);
                                    continue;
                                }
                            }
                            pick = idx;
                            break;
                        } else {
                            if (f.deferred_mask == 0u) break;
                            int idx = __builtin_ctz(f.deferred_mask);
                            f.deferred_mask &= ~(1u << idx);
                            int sq = f.moves[idx];
                            uint64_t fl = calc_flip_v9(f.P, f.O, sq);
                            uint64_t cP = f.O ^ fl, cO = f.P | fl | (1ULL << sq);
                            uint64_t ch; uint32_t csig;
                            pos_hash_sig(cP, cO, ch, csig);
                            int t_sc = 0, t_d = 0; uint8_t t_b = 0, t_m = 0; int8_t t_mv = -1;
                            if (tt_probe(ch, csig, t_sc, t_d, t_b, t_m, t_mv) &&
                                t_d >= (int)f.depth - 1 && t_m >= f.req_mpc_lvl) {
                                int32_t my_sc = -t_sc;
                                if ((t_b == TT_LOWER && my_sc <= f.alpha) || (t_b == TT_EXACT && my_sc <= f.alpha)) {
                                    local_tt_hits++;
                                    if (my_sc > f.best_score) {
                                        f.second_best_score = f.best_score;
                                        f.best_score = my_sc;
                                        f.best_move = (int8_t)sq;
                                    } else if (my_sc > f.second_best_score) {
                                        f.second_best_score = my_sc;
                                    }
                                    f.searched_cnt++;
                                    continue;
                                }
                            }
                            pick = idx;
                            break;
                        }
                    }

                    if (pick < 0) {
                        // Bug #2 + soundness fix: NEVER store TT_EXACT/TT_UPPER if partial-move root helper OR skipped busy move!
                        if (!(fb.sp == 0 && !fb.is_master) && !f.skipped_incomplete && f.best_score > -Q4_INF) {
                            uint8_t bnd = (f.best_score >= f.beta) ? TT_LOWER
                                        : ((f.best_score > f.orig_alpha) ? TT_EXACT : TT_UPPER);
                            uint8_t store_mpc = (cfg_.use_mpc && f.req_mpc_lvl == 0) ? 0 : 1;
                            tt_store(f.hash, f.sig32, f.best_score, f.depth, bnd, store_mpc, f.best_move);
                        }
                        if (f.skipped_incomplete && fb.sp > 0) {
                            fb.stack[fb.sp - 1].skipped_incomplete = 1;
                        }
                        if (fb.sp == 0 && fb.is_master) {
                            iter_best_move_ = f.best_move;
                            root_second_gap_q4_ = (f.second_best_score > -Q4_INF / 2)
                                                  ? (f.best_score - f.second_best_score) : 80;
                        }
                        fb.ret_val = f.best_score;
                        fb.sp--;
                        break;
                    }

                    int sq = f.moves[pick];
                    f.cur_move = (int8_t)sq;
                    uint64_t fl = calc_flip_v9(f.P, f.O, sq);
                    uint64_t cP = f.O ^ fl, cO = f.P | fl | (1ULL << sq);
                    uint64_t ch; uint32_t csig;
                    pos_hash_sig(cP, cO, ch, csig);

                    if (active_iter_fibers_ > 1 && f.depth >= 3) {
                        uint32_t slot = (uint32_t)(ch & IS_MASK);
                        in_search_[slot].fetch_add(1, std::memory_order_relaxed);
                        f.in_search_slot = slot;
                    }

                    bool is_pv = (f.beta - f.alpha > 1);
                    if (f.searched_cnt == 0 && is_pv) {
                        // First child of PV node is PV (is_cut = 0)
                        f.state = FState::AFTER_CHILD_FULL;
                        push_frame(fb, cP, cO, f.depth - 1, -f.beta, -f.alpha, f.in_mpc, f.req_mpc_lvl, 0);
                    } else {
                        // Null-window scout: child of PV/ALL is expected-CUT (1); child of CUT is expected-ALL (0)!
                        uint8_t child_cut = is_pv ? 1u : (f.is_cut ^ 1u);
                        f.state = FState::AFTER_CHILD_NULL;
                        push_frame(fb, cP, cO, f.depth - 1, -f.alpha - 1, -f.alpha, f.in_mpc, f.req_mpc_lvl, child_cut);
                    }
                    break;
                }

                case FState::AFTER_CHILD_NULL: {
                    release_in_search(f);
                    int32_t sc = -fb.ret_val;
                    bool is_pv = (f.beta - f.alpha > 1);
                    if (sc > f.alpha && sc < f.beta && is_pv) {
                        int sq = f.cur_move;
                        uint64_t fl = calc_flip_v9(f.P, f.O, sq);
                        uint64_t cP = f.O ^ fl, cO = f.P | fl | (1ULL << sq);
                        if (active_iter_fibers_ > 1 && f.depth >= 3) {
                            uint64_t ch; uint32_t csig;
                            pos_hash_sig(cP, cO, ch, csig);
                            uint32_t slot = (uint32_t)(ch & IS_MASK);
                            in_search_[slot].fetch_add(1, std::memory_order_relaxed);
                            f.in_search_slot = slot;
                        }
                        f.state = FState::AFTER_CHILD_FULL;
                        push_frame(fb, cP, cO, f.depth - 1, -f.beta, -f.alpha, f.in_mpc, f.req_mpc_lvl, 0);
                        break;
                    }
                    f.searched_cnt++;
                    if (sc > f.best_score) {
                        f.second_best_score = f.best_score;
                        f.best_score = sc;
                        f.best_move = f.cur_move;
                    } else if (sc > f.second_best_score) {
                        f.second_best_score = sc;
                    }
                    if (sc > f.alpha) {
                        f.alpha = sc;
                        if (fb.sp == 0 && fb.is_master) update_shared_root_alpha(sc);
                    }
                    if (f.alpha >= f.beta) {
                        record_cutoff_heuristics(fb, f.cur_move, f.depth);
                        if (!f.skipped_incomplete) {
                            uint8_t store_mpc = (cfg_.use_mpc && f.req_mpc_lvl == 0) ? 0 : 1;
                            tt_store(f.hash, f.sig32, f.best_score, f.depth, TT_LOWER, store_mpc, f.best_move);
                        }
                        if (fb.sp == 0 && fb.is_master) iter_best_move_ = f.best_move;
                        fb.ret_val = f.best_score;
                        fb.sp--;
                        break;
                    }
                    f.state = FState::NEXT_MOVE;
                    break;
                }

                case FState::AFTER_CHILD_FULL: {
                    release_in_search(f);
                    int32_t sc = -fb.ret_val;
                    f.searched_cnt++;
                    if (sc > f.best_score) {
                        f.second_best_score = f.best_score;
                        f.best_score = sc;
                        f.best_move = f.cur_move;
                    } else if (sc > f.second_best_score) {
                        f.second_best_score = sc;
                    }
                    if (sc > f.alpha) {
                        f.alpha = sc;
                        if (fb.sp == 0 && fb.is_master) update_shared_root_alpha(sc);
                    }
                    if (f.alpha >= f.beta) {
                        record_cutoff_heuristics(fb, f.cur_move, f.depth);
                        if (!f.skipped_incomplete) {
                            uint8_t store_mpc = (cfg_.use_mpc && f.req_mpc_lvl == 0) ? 0 : 1;
                            tt_store(f.hash, f.sig32, f.best_score, f.depth, TT_LOWER, store_mpc, f.best_move);
                        }
                        if (fb.sp == 0 && fb.is_master) iter_best_move_ = f.best_move;
                        fb.ret_val = f.best_score;
                        fb.sp--;
                        break;
                    }
                    f.state = FState::NEXT_MOVE;
                    break;
                }
            }
        }

        fb.finished = true;
        flush_counters();
        return false;
    }

    inline void update_shared_root_alpha(int32_t sc) {
        int32_t cur = shared_root_alpha_.load(std::memory_order_relaxed);
        while (sc > cur && !shared_root_alpha_.compare_exchange_weak(cur, sc, std::memory_order_relaxed)) {}
    }

    inline void record_cutoff_heuristics(Fiber& fb, int8_t mv, int depth) {
        if (mv < 0 || mv >= 64) return;
        if (fb.killer[fb.sp][0] != mv) {
            fb.killer[fb.sp][1] = fb.killer[fb.sp][0];
            fb.killer[fb.sp][0] = mv;
        }
        int32_t bonus = depth * depth * 4;
        int32_t h = history_[mv].load(std::memory_order_relaxed);
        if (h < 200000) history_[mv].store(h + bonus, std::memory_order_relaxed);
    }

    int32_t run_iteration(uint64_t P, uint64_t O, int depth, int32_t alpha, int32_t beta,
                          int n_fibers, int32_t prev_score) {
        active_iter_fibers_ = n_fibers;
        iter_best_move_ = -1;
        root_second_gap_q4_ = 80;
        // Bug #1 fix: shared_root_alpha_ starts strictly at `alpha` and ONLY advances from real proved scores!
        shared_root_alpha_.store(alpha, std::memory_order_relaxed);
        helper_scout_alpha_ = alpha;
        if (depth >= 6 && std::abs(prev_score) < Q4_MAX_VAL - 64) {
            helper_scout_alpha_ = std::max(alpha, std::min(beta - 1, prev_score - 24));
        }

        for (size_t i = 0; i < IS_SIZE; ++i) in_search_[i].store(0, std::memory_order_relaxed);

        uint8_t req_mpc = cfg_.use_mpc ? 0 : 1;
        for (int i = 0; i < n_fibers; ++i) {
            Fiber& fb = fibers_[i];
            fb.id = i;
            fb.sp = -1;
            fb.ret_val = 0;
            fb.clk_ticks = 0;
            fb.aborted = false;
            fb.finished = false;
            fb.is_master = (i == 0);
            fb.req_n = 0;
            std::memset(fb.killer, -1, sizeof(fb.killer));
            push_frame(fb, P, O, depth, alpha, beta, 0, req_mpc, 0);
        }

        {
            std::lock_guard<std::mutex> lk(sched_mtx_);
            ready_q_.clear();
            overflow_q_.clear();
            for (int i = 0; i < n_fibers; ++i) ready_q_.push_back(i);
            n_fibers_remaining_ = n_fibers;
            n_fibers_running_   = 0;
            for (int s = 0; s < 2; ++s) {
                slots_[s].count = 0;
                slots_[s].n_aliases = 0;
                slots_[s].in_flight = false;
                slots_[s].n_wait = 0;
            }
            staging_slot_ = 0;
            reset_staging_dedup_locked();
            flight_order_[0] = flight_order_[1] = -1;
            n_in_flight_ = 0;
            iter_running_ = true;
        }
        worker_cv_.notify_all();
        gpu_cv_.notify_one();

        {
            std::unique_lock<std::mutex> lk(sched_mtx_);
            done_cv_.wait(lk, [&]() { return !iter_running_; });
        }

        return fibers_[0].ret_val;
    }

    // ---- Pool Lifecycle: 7 CCD0 Workers + 1 CCD0 GPU Thread (default 8 CCD0 threads <= 16 cores!) ----
    void start_pool() {
        shutdown_.store(false, std::memory_order_release);
        for (int w = 0; w < cfg_.n_workers; ++w) {
            workers_.emplace_back([this, wid = w]() {
#if defined(__linux__)
                if (cfg_.pin_ccd0) {
                    int core = (cfg_.n_workers <= 7) ? (wid & 7) : (wid % 15);
                    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(core, &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
                }
#endif
                worker_loop();
            });
        }
        gpu_thread_ = std::thread([this]() {
#if defined(__linux__)
            if (cfg_.pin_ccd0) {
                int core = (cfg_.n_workers <= 7) ? 7 : 15;
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(core, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
            }
#endif
            gpu_loop();
        });
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(sched_mtx_);
            shutdown_.store(true, std::memory_order_release);
        }
        worker_cv_.notify_all();
        gpu_cv_.notify_one();
        for (auto& w : workers_) if (w.joinable()) w.join();
        workers_.clear();
        if (gpu_thread_.joinable()) gpu_thread_.join();
    }

    inline void reset_staging_dedup_locked() {
        dedup_gen_++;
        if (dedup_gen_ == 0) {
            for (size_t i = 0; i < DEDUP_SIZE; ++i) dedup_[i].gen = 0;
            dedup_gen_ = 1;
        }
    }

    // 4096-slot In-Flight Batch Dedup lookup/insert (called under sched_mtx_!)
    inline int16_t dedup_find_or_insert_locked(uint64_t h, uint32_t sig32, int16_t new_bi) {
        size_t pos = (size_t)(h & DEDUP_MASK);
        for (size_t probe = 0; probe < 8; ++probe) {
            DedupEntry& e = dedup_[(pos + probe) & DEDUP_MASK];
            if (e.gen != dedup_gen_) {
                e.gen = dedup_gen_;
                e.hash = h;
                e.sig32 = sig32;
                e.bi = new_bi;
                return -1; // newly inserted!
            }
            if (e.hash == h && e.sig32 == sig32) {
                return e.bi; // duplicate of existing board bi in staging slot!
            }
        }
        return -1;
    }

    void enqueue_fiber_gpu_locked(int fid) {
        Fiber& fb = fibers_[fid];
        int s = staging_slot_;
        if (s >= 0 && !slots_[s].in_flight &&
            (slots_[s].count + fb.req_n <= effective_batch_) &&
            (slots_[s].n_aliases + fb.req_n <= MAX_BATCH * 3)) {
            GpuSlot& sl = slots_[s];
            othello_v5::BoardInputV5* hb = backend_.host_boards(backend_.ctx, s);
            uint64_t d_hits = 0;
            for (int k = 0; k < fb.req_n; ++k) {
                int16_t dup_bi = dedup_find_or_insert_locked(fb.req_h[k], fb.req_sig[k], (int16_t)sl.count);
                if (dup_bi >= 0) {
                    sl.aliases[sl.n_aliases++] = {(int16_t)fid, (int8_t)k, dup_bi};
                    d_hits++;
                } else {
                    int bi = sl.count++;
                    hb[bi].P = fb.req_P[k];
                    hb[bi].O = fb.req_O[k];
                    sl.bP[bi] = fb.req_P[k];
                    sl.bO[bi] = fb.req_O[k];
                    sl.hashes[bi] = fb.req_h[k];
                    sl.sigs[bi]   = fb.req_sig[k];
                    sl.cpu_d[bi]  = fb.req_cpu_d[k];
                    sl.has_cd[bi] = fb.req_has_cd[k];
                    sl.owner_fid[bi] = (int16_t)fid;
                    sl.owner_k[bi]   = (int8_t)k;
                }
            }
            if (d_hits) mv_dedup_hits_.fetch_add(d_hits, std::memory_order_relaxed);
            sl.wait_fids[sl.n_wait++] = fid;
        } else {
            overflow_q_.push_back(fid);
        }
    }

    void drain_overflow_locked() {
        int s = staging_slot_;
        if (s < 0 || slots_[s].in_flight) return;
        GpuSlot& sl = slots_[s];
        othello_v5::BoardInputV5* hb = backend_.host_boards(backend_.ctx, s);
        size_t keep = 0;
        uint64_t d_hits = 0;
        for (size_t i = 0; i < overflow_q_.size(); ++i) {
            int fid = overflow_q_[i];
            Fiber& fb = fibers_[fid];
            if ((sl.count + fb.req_n <= effective_batch_) &&
                (sl.n_aliases + fb.req_n <= MAX_BATCH * 3)) {
                for (int k = 0; k < fb.req_n; ++k) {
                    int16_t dup_bi = dedup_find_or_insert_locked(fb.req_h[k], fb.req_sig[k], (int16_t)sl.count);
                    if (dup_bi >= 0) {
                        sl.aliases[sl.n_aliases++] = {(int16_t)fid, (int8_t)k, dup_bi};
                        d_hits++;
                    } else {
                        int bi = sl.count++;
                        hb[bi].P = fb.req_P[k];
                        hb[bi].O = fb.req_O[k];
                        sl.bP[bi] = fb.req_P[k];
                        sl.bO[bi] = fb.req_O[k];
                        sl.hashes[bi] = fb.req_h[k];
                        sl.sigs[bi]   = fb.req_sig[k];
                        sl.cpu_d[bi]  = fb.req_cpu_d[k];
                        sl.has_cd[bi] = fb.req_has_cd[k];
                        sl.owner_fid[bi] = (int16_t)fid;
                        sl.owner_k[bi]   = (int8_t)k;
                    }
                }
                sl.wait_fids[sl.n_wait++] = fid;
            } else {
                overflow_q_[keep++] = fid;
            }
        }
        if (d_hits) mv_dedup_hits_.fetch_add(d_hits, std::memory_order_relaxed);
        overflow_q_.resize(keep);
    }

    void worker_loop() {
        while (true) {
            int fid = -1;
            {
                std::unique_lock<std::mutex> lk(sched_mtx_);
                worker_cv_.wait(lk, [&]() {
                    return shutdown_.load(std::memory_order_acquire) || (iter_running_ && !ready_q_.empty());
                });
                if (shutdown_.load(std::memory_order_acquire)) return;
                fid = ready_q_.back();
                ready_q_.pop_back();
                n_fibers_running_++;
            }

            Fiber& fb = fibers_[fid];
            bool yielded = step_fiber(fb);

            {
                std::lock_guard<std::mutex> lk(sched_mtx_);
                n_fibers_running_--;
                if (yielded) {
                    enqueue_fiber_gpu_locked(fid);
                    int s = staging_slot_;
                    bool full = (s >= 0 && slots_[s].count >= effective_batch_ - 16) || !overflow_q_.empty();
                    bool all_blocked = (ready_q_.empty() && n_fibers_running_ == 0);
                    bool gpu_idle_ready = (n_in_flight_ == 0 && s >= 0 && slots_[s].count >= std::min(160, effective_batch_));
                    if (full || all_blocked || gpu_idle_ready) {
                        gpu_cv_.notify_one();
                    }
                } else {
                    n_fibers_remaining_--;
                    if (fb.is_master) {
                        iter_stop_.store(true, std::memory_order_release);
                        gpu_cv_.notify_one();
                    }
                    if (n_fibers_remaining_ == 0) {
                        if (n_in_flight_ == 0) {
                            iter_running_ = false;
                            done_cv_.notify_one();
                        } else {
                            gpu_cv_.notify_one();
                        }
                    } else if (ready_q_.empty() && n_fibers_running_ == 0) {
                        gpu_cv_.notify_one();
                    }
                }
            }
        }
    }

    void gpu_loop() {
        int32_t batch_q4[MAX_BATCH];
        while (true) {
            int launch_slot = -1;
            int launch_B = 0;
            int wait_slot = -1;

            {
                std::unique_lock<std::mutex> lk(sched_mtx_);
                auto can_act = [&]() -> bool {
                    if (shutdown_.load(std::memory_order_acquire)) return true;
                    if (!iter_running_) return false;
                    if (n_in_flight_ > 0) return true; // Reap in-flight GPU stream immediately (0 futex slack!)
                    bool stopping = stop_.load(std::memory_order_relaxed) || iter_stop_.load(std::memory_order_relaxed);
                    if (stopping) {
                        if (staging_slot_ >= 0 && !slots_[staging_slot_].in_flight && slots_[staging_slot_].n_wait > 0) return true;
                        if (!overflow_q_.empty()) return true;
                        if (n_fibers_remaining_ == 0) return true;
                    }
                    if (staging_slot_ >= 0 && !slots_[staging_slot_].in_flight && slots_[staging_slot_].count > 0) {
                        bool full = (slots_[staging_slot_].count >= effective_batch_ - 16) || !overflow_q_.empty();
                        bool all_blocked = (ready_q_.empty() && n_fibers_running_ == 0);
                        bool idle_min = (slots_[staging_slot_].count >= std::min(160, effective_batch_));
                        if (full || all_blocked || idle_min) return true;
                    }
                    return false;
                };

                while (!can_act()) {
                    gpu_cv_.wait(lk);
                }
                if (shutdown_.load(std::memory_order_acquire)) return;
                if (!iter_running_) continue;

                // Hard deadline check inside GPU dispatcher (<= 0.1 ms precision, prevents open_47+ clock blowouts!)
                if (use_deadline_ && !stop_.load(std::memory_order_relaxed) &&
                    std::chrono::steady_clock::now() >= search_deadline_) {
                    stop_.store(true, std::memory_order_release);
                }
                if (stop_.load(std::memory_order_relaxed) || iter_stop_.load(std::memory_order_relaxed)) {
                    bool woke = false;
                    if (staging_slot_ >= 0 && !slots_[staging_slot_].in_flight && slots_[staging_slot_].n_wait > 0) {
                        GpuSlot& sl = slots_[staging_slot_];
                        for (int i = 0; i < sl.n_wait; ++i) ready_q_.push_back(sl.wait_fids[i]);
                        sl.count = 0; sl.n_aliases = 0; sl.n_wait = 0;
                        reset_staging_dedup_locked();
                        woke = true;
                    }
                    if (!overflow_q_.empty()) {
                        for (int fid : overflow_q_) ready_q_.push_back(fid);
                        overflow_q_.clear();
                        woke = true;
                    }
                    if (woke) worker_cv_.notify_all();
                    if (n_fibers_remaining_ == 0 && n_in_flight_ == 0) {
                        iter_running_ = false;
                        done_cv_.notify_one();
                    }
                }

                if (!stop_.load(std::memory_order_relaxed) && !iter_stop_.load(std::memory_order_relaxed) &&
                    staging_slot_ >= 0 && !slots_[staging_slot_].in_flight && slots_[staging_slot_].count > 0) {
                    bool full = (slots_[staging_slot_].count >= effective_batch_ - 16) || !overflow_q_.empty();
                    bool all_blocked = (ready_q_.empty() && n_fibers_running_ == 0);
                    bool idle_go = (n_in_flight_ == 0 && slots_[staging_slot_].count >= std::min(160, effective_batch_));
                    if (full || all_blocked || idle_go) {
                        launch_slot = staging_slot_;
                        launch_B = slots_[launch_slot].count;
                        slots_[launch_slot].in_flight = true;
                        flight_order_[n_in_flight_++] = launch_slot;
                        int other = launch_slot ^ 1;
                        staging_slot_ = slots_[other].in_flight ? -1 : other;
                        if (staging_slot_ >= 0) {
                            reset_staging_dedup_locked();
                            if (!overflow_q_.empty()) drain_overflow_locked();
                        }
                    }
                }
                if (n_in_flight_ > 0) {
                    wait_slot = flight_order_[0];
                }
            }

            if (launch_slot >= 0 && launch_B > 0) {
                backend_.submit_val(backend_.ctx, launch_slot, launch_B);
                mv_gpu_leaves_.fetch_add((uint64_t)launch_B, std::memory_order_relaxed);
                mv_gpu_batches_.fetch_add(1, std::memory_order_relaxed);
            }

            if (wait_slot >= 0) {
                auto tw0 = std::chrono::steady_clock::now();
                backend_.wait_slot(backend_.ctx, wait_slot);
                mv_gpu_wait_us_ += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw0).count();

                // Check deadline right after wait_slot too so we never launch an extra batch past deadline!
                if (use_deadline_ && !stop_.load(std::memory_order_relaxed) &&
                    std::chrono::steady_clock::now() >= search_deadline_) {
                    stop_.store(true, std::memory_order_release);
                }

                // Immediately launch ready staging slot BEFORE unpacking wait_slot (<1 us GPU inter-kernel gap!)
                int follow_slot = -1, follow_B = 0;
                {
                    std::lock_guard<std::mutex> lk(sched_mtx_);
                    if (!stop_.load(std::memory_order_relaxed) &&
                        staging_slot_ >= 0 && !slots_[staging_slot_].in_flight && slots_[staging_slot_].count > 0) {
                        bool full = (slots_[staging_slot_].count >= effective_batch_ / 2) || !overflow_q_.empty();
                        bool all_blocked = (ready_q_.empty() && n_fibers_running_ == 0);
                        if (full || all_blocked) {
                            follow_slot = staging_slot_;
                            follow_B = slots_[follow_slot].count;
                            slots_[follow_slot].in_flight = true;
                            flight_order_[n_in_flight_++] = follow_slot;
                            staging_slot_ = -1;
                        }
                    }
                }
                if (follow_slot >= 0 && follow_B > 0) {
                    backend_.submit_val(backend_.ctx, follow_slot, follow_B);
                    mv_gpu_leaves_.fetch_add((uint64_t)follow_B, std::memory_order_relaxed);
                    mv_gpu_batches_.fetch_add(1, std::memory_order_relaxed);
                }

                GpuSlot& sl = slots_[wait_slot];
                const float* vals = backend_.host_values(backend_.ctx, wait_slot);
                const float* wins = backend_.host_wins(backend_.ctx, wait_slot);

                uint64_t n_clamps = 0;
                for (int bi = 0; bi < sl.count; ++bi) {
                    bool cl = false;
                    int emp = 64 - othello_v4::popcnt64(sl.bP[bi] | sl.bO[bi]);
                    int32_t q4 = eval_leaf_q4_fast(vals[bi], wins[bi], sl.cpu_d[bi], sl.has_cd[bi] != 0u, emp, &cl);
                    if (cl) n_clamps++;
                    batch_q4[bi] = q4;
                    vc_store(sl.hashes[bi], sl.sigs[bi], q4);
                    fibers_[sl.owner_fid[bi]].res_q4[sl.owner_k[bi]] = q4;
                }
                if (n_clamps) mv_ood_clamps_.fetch_add(n_clamps, std::memory_order_relaxed);
                for (int ai = 0; ai < sl.n_aliases; ++ai) {
                    const AliasRef& ar = sl.aliases[ai];
                    fibers_[ar.fid].res_q4[ar.k] = batch_q4[ar.bi];
                }

                {
                    std::lock_guard<std::mutex> lk(sched_mtx_);
                    for (int i = 0; i < sl.n_wait; ++i) ready_q_.push_back(sl.wait_fids[i]);
                    sl.count = 0;
                    sl.n_aliases = 0;
                    sl.n_wait = 0;
                    sl.in_flight = false;
                    if (n_in_flight_ == 2) {
                        flight_order_[0] = flight_order_[1];
                        flight_order_[1] = -1;
                        n_in_flight_ = 1;
                    } else {
                        flight_order_[0] = -1;
                        n_in_flight_ = 0;
                    }
                    if (staging_slot_ < 0) {
                        staging_slot_ = wait_slot;
                        reset_staging_dedup_locked();
                        if (!overflow_q_.empty()) drain_overflow_locked();
                    }
                    if (stop_.load(std::memory_order_relaxed) || iter_stop_.load(std::memory_order_relaxed)) {
                        if (staging_slot_ >= 0 && !slots_[staging_slot_].in_flight && slots_[staging_slot_].n_wait > 0) {
                            GpuSlot& st = slots_[staging_slot_];
                            for (int i = 0; i < st.n_wait; ++i) ready_q_.push_back(st.wait_fids[i]);
                            st.count = 0; st.n_aliases = 0; st.n_wait = 0;
                            reset_staging_dedup_locked();
                        }
                        for (int fid : overflow_q_) ready_q_.push_back(fid);
                        overflow_q_.clear();
                    }
                    if (n_fibers_remaining_ == 0 && n_in_flight_ == 0) {
                        iter_running_ = false;
                        done_cv_.notify_one();
                    }
                }
                worker_cv_.notify_all();
            }
        }
    }

    Config cfg_;
    const othello_v4::IPatternOrdererV4* orderer_  = nullptr;
    const othello_v5::IPatternOrdererV5* orderer5_ = nullptr;
    GpuBackend backend_;
    int effective_batch_ = 384;

    std::unique_ptr<ValCacheEntry[]> vc_;
    std::unique_ptr<TTBucket[]> tt_;
    std::unique_ptr<std::atomic<uint8_t>[]> in_search_;
    std::unique_ptr<Fiber[]> fibers_;
    std::atomic<int32_t> history_[64];

    DedupEntry dedup_[DEDUP_SIZE];
    uint32_t dedup_gen_ = 1;

    uint8_t tt_gen_ = 1;
    uint64_t root_prune_mask_ = 0ULL;
    bool has_root_tta_ = false;
    int32_t root_tta_q4_[64] = {0};
    int active_iter_fibers_ = 1;
    int iter_best_move_ = -1;
    int32_t root_second_gap_q4_ = 80;
    bool use_deadline_ = false;
    std::chrono::steady_clock::time_point search_deadline_;

    alignas(64) std::atomic<int32_t> shared_root_alpha_{-Q4_INF};
    int32_t helper_scout_alpha_ = -Q4_INF;
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<bool> iter_stop_{false};
    alignas(64) std::atomic<bool> shutdown_{false};

    std::mutex sched_mtx_;
    std::condition_variable worker_cv_;
    std::condition_variable gpu_cv_;
    std::condition_variable done_cv_;
    std::vector<int> ready_q_;
    std::vector<int> overflow_q_;
    GpuSlot slots_[2];
    int staging_slot_ = 0;
    int flight_order_[2] = {-1, -1};
    int n_in_flight_ = 0;
    int n_fibers_remaining_ = 0;
    int n_fibers_running_ = 0;
    bool iter_running_ = false;

    std::vector<std::thread> workers_;
    std::thread gpu_thread_;

    std::atomic<uint64_t> mv_nodes_{0};
    std::atomic<uint64_t> mv_gpu_leaves_{0};
    std::atomic<uint64_t> mv_gpu_batches_{0};
    std::atomic<uint64_t> mv_dedup_hits_{0};
    std::atomic<uint64_t> mv_vc_hits_{0};
    std::atomic<uint64_t> mv_vc_probes_{0};
    std::atomic<uint64_t> mv_tt_hits_{0};
    std::atomic<uint64_t> mv_mpc_cuts_{0};
    std::atomic<uint64_t> mv_exact6_hits_{0};
    std::atomic<uint64_t> mv_ood_clamps_{0};
    double mv_gpu_wait_us_ = 0.0;

    GpuPvsStatsV19 cum_;
};

} // namespace othello_v5
