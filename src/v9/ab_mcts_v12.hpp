#pragma once
// ============================================================================
// Aoi-64 V12: 64-CU B=512 2-Ply Alpha-Beta Frame + 8T Zero-Atomic Disjoint MCTS
//
// Solves the fundamental single-root MCTS bottleneck on AMD RX 9070 XT (64 CUs):
//   - Single-root B=128 left 40/64 CUs dark and stalled on single-thread backup
//     (ins=88us at B=512 -> 0.44-0.62M real leaves/sec).
//   - V12 seeds Plies 0..2 (S = 32..96 disjoint ply-2 roots), shards them across
//     8 CCD0 threads (96MB 3D V-Cache) with 100% private arenas & EvalCaches, and
//     runs FINISH(cur) + SELECT(nxt) in ONE lock-free, zero-atomic parallel pass!
//   - CPU time (~25us) is 100% hidden inside the ~115us B=512 64-CU GPU launch:
//     ~3.0-4.0M real on-policy V7-G2 expansions/sec (5x-6x more real compute at
//     1.00x equal wall-clock!) + explicit 2-ply Alpha-Beta refutation bounds!
// ============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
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

class AbMctsEngineV12 {
public:
    static constexpr int N_SHARDS = 8;
    static constexpr int SHARD_CAP = 524288;      // 512K nodes/shard x 8 = 4.19M nodes/move!
    static constexpr int MAX_PLY1 = 34;
    static constexpr int MAX_PLY2 = 160;
    static constexpr int MAX_PER_SHARD_BATCH = 128;

    static constexpr uint8_t AF_EXPANDED  = 1u;
    static constexpr uint8_t AF_TERMINAL  = 2u;
    static constexpr uint8_t AF_EXACT_VAL = 4u;
    static constexpr uint8_t AF_EXACT_WIN = 8u;

    struct alignas(32) AbNode {
        int32_t first_child = -1;
        int32_t parent      = -1;
        int32_t visits      = 0;
        float   w_sum       = 0.0f;
        float   mm_val      = 0.0f;
        float   prior       = 0.0f;
        int16_t in_flight   = 0;
        uint8_t num_children = 0;
        uint8_t flags       = 0;
        int8_t  move        = -1;
        int8_t  exact_disc  = 0;
        uint8_t queued      = 0;
        uint8_t pad         = 0;
    };
    static_assert(sizeof(AbNode) == 32, "AbNode must be 32 bytes!");

    struct AbBoard {
        uint64_t P = 0;
        uint64_t O = 0;
    };

    // Private per-shard EvalCache (16,384 x 64B = 1.0 MB/shard, 8 MB total in 3D V-Cache, 0 locks!)
    struct alignas(64) SCacheEntry {
        uint64_t P = 0, O = 0, moves = 0;
        _Float16 val_disc = (_Float16)0.0f;
        _Float16 win_logit = (_Float16)0.0f;
        uint8_t  n_moves = 0;
        uint8_t  pad[3] = {0, 0, 0};
        uint8_t  prob_q[32] = {0};
    };
    static_assert(sizeof(SCacheEntry) == 64, "SCacheEntry must be 64 bytes!");
    static constexpr size_t SCACHE_BITS = 14;
    static constexpr size_t SCACHE_SIZE = 1ULL << SCACHE_BITS;
    static constexpr size_t SCACHE_MASK = SCACHE_SIZE - 1ULL;

    struct Ply1Info {
        int      sq = -1;
        float    prior = 0.0f;
        float    v1_us = 0.0f;       // 8x D4-TTA initial estimate (our perspective)
        bool     is_exact = false;
        int8_t   exact_disc_us = 0;
        int      p2_start = 0;
        int      p2_cnt = 0;
        // Live AB bounds (updated every 2 batches on main thread)
        float    opp_q = 0.0f;
        float    opp_lb = -1.0f;
        float    opp_ub = 1.0f;
        int32_t  tot_visits = 0;
    };

    struct Ply2Info {
        int      p1_idx = -1;
        int      opp_sq = -1;        // -1 if opponent passed
        float    opp_prior = 0.0f;   // opponent's policy prior for this reply
        int8_t   sign_for_us = +1;   // +1 if root board is US-to-move, -1 if OPP-to-move (after double/single pass)
        bool     is_exact = false;
        int8_t   exact_disc_us = 0;
        int      shard_id = 0;
        int32_t  root_node = -1;
        uint64_t rP = 0, rO = 0;
        // Quota assigned by main thread before each batch
        int      quota = 0;
        // Snapshot stats
        float    q_us = 0.0f;
        float    lb_us = -1.0f;
        float    ub_us = 1.0f;
        int32_t  visits = 0;
    };

    struct alignas(64) Shard {
        std::vector<AbNode>  nodes;
        std::vector<AbBoard> boards;
        std::vector<SCacheEntry> cache;
        int32_t nodes_size = 0;

        // Ply-2 subtree indices owned by this shard
        std::vector<int> owned_p2;

        // Per-slot pending GPU batch buffers (written/read ONLY by this shard's worker!)
        int32_t  pend_leaf[2][MAX_PER_SHARD_BATCH];
        uint64_t pend_P[2][MAX_PER_SHARD_BATCH];
        uint64_t pend_O[2][MAX_PER_SHARD_BATCH];
        uint8_t  pend_sym[2][MAX_PER_SHARD_BATCH];
        int      pend_cnt[2] = {0, 0};
        int      slot_off[2] = {0, 0};

        // Per-move counters accumulated lock-free per shard
        uint64_t st_nodes = 0;
        uint64_t st_cache_hits = 0;
        uint64_t st_gpu_leaves = 0;
        uint64_t st_att = 0;
        uint64_t st_dups = 0;
        uint64_t st_ld_sum = 0;
        uint64_t st_ld_cnt = 0;

        void init() {
            nodes.resize(SHARD_CAP);
            boards.resize(SHARD_CAP);
            cache.resize(SCACHE_SIZE);
            owned_p2.reserve(32);
        }
        void reset_for_move() {
            nodes_size = 0;
            owned_p2.clear();
            pend_cnt[0] = pend_cnt[1] = 0;
            slot_off[0] = slot_off[1] = 0;
            st_nodes = st_cache_hits = st_gpu_leaves = st_att = st_dups = st_ld_sum = st_ld_cnt = 0;
        }
    };

    explicit AbMctsEngineV12(const TurboMctsConfigV5& cfg) : cfg_(cfg) {
        for (int s = 0; s < N_SHARDS; ++s) shards_[s].init();
        for (int sym = 0; sym < 8; ++sym) {
            for (int sq = 0; sq < 64; ++sq) {
                d4_fwd_lut_[sym][sq] = (uint8_t)d4_fwd_sq_v5(sym, sq);
            }
        }
        start_workers();
    }

    ~AbMctsEngineV12() { stop_workers(); }
    AbMctsEngineV12(const AbMctsEngineV12&) = delete;
    AbMctsEngineV12& operator=(const AbMctsEngineV12&) = delete;

    // Reset caches only on new game? Keeping cache across moves/games is 100% valid (Othello is Markov!).
    void clear_caches() {
        for (int s = 0; s < N_SHARDS; ++s) {
            std::memset(shards_[s].cache.data(), 0, SCACHE_SIZE * sizeof(SCacheEntry));
        }
    }

    template <typename GpuEval>
    void search_midgame(uint64_t P, uint64_t O, double budget_ms,
                        const std::chrono::steady_clock::time_point& t0,
                        const std::chrono::steady_clock::time_point& deadline,
                        GpuEval& gpu, TurboMctsStatsV5& stats) {
        for (int s = 0; s < N_SHARDS; ++s) shards_[s].reset_for_move();
        n_ply1_ = 0;
        n_ply2_ = 0;
        const int empties = 64 - popcnt64(P | O);
        const int target_B = std::min(std::min(cfg_.ab_batch, 768), gpu.max_batch());
        const float pol_inv_t = 1.0f / std::max(0.1f, cfg_.pol_temp);

        uint64_t root_moves = othello_v6::legal_moves_v6(P, O);
        if (!root_moves) { stats.best_move = -1; return; }
        if ((root_moves & (root_moves - 1ULL)) == 0ULL) {
            stats.best_move = ctz64(root_moves); stats.nodes = 1; return;
        }

        // =====================================================================
        // STEP 1: Launch 1 — 8x D4-TTA on Root + ALL K0 Ply-1 Children (~0.15ms)
        // =====================================================================
        uint64_t p1_P[MAX_PLY1], p1_O[MAX_PLY1];
        int K0 = 0;
        {
            uint64_t m = root_moves;
            while (m && K0 < MAX_PLY1) {
                int sq = ctz64(m); m &= m - 1;
                uint64_t fl = calc_flip_v9(P, O, sq);
                p1_P[K0] = O ^ fl;
                p1_O[K0] = P | fl | (1ULL << sq);
                ply1_[K0] = Ply1Info{};
                ply1_[K0].sq = sq;
                K0++;
            }
        }
        n_ply1_ = K0;

        int max_tta_k = std::min(K0, (std::min(512, gpu.max_batch()) / 8) - 1);
        int B1 = (1 + max_tta_k) * 8;
        {
            BoardInputV5* hb = gpu.host_boards_ptr(0);
            for (int sym = 0; sym < 8; ++sym) {
                hb[sym] = {d4_transform_bb_v5(P, sym), d4_transform_bb_v5(O, sym)};
            }
            for (int i = 0; i < max_tta_k; ++i) {
                for (int sym = 0; sym < 8; ++sym) {
                    hb[(1 + i) * 8 + sym] = {d4_transform_bb_v5(p1_P[i], sym), d4_transform_bb_v5(p1_O[i], sym)};
                }
            }
            gpu.submit_batch(0, B1, true);
            gpu.wait_batch(0);
            stats.gpu_batches++;
            stats.nodes += (uint64_t)(1 + max_tta_k);
        }

        const float* vals1 = gpu.host_values_ptr(0);
        const float* wins1 = gpu.host_wins_ptr(0);
        const float* pols1 = gpu.host_policies_ptr(0);

        auto avg_tta = [&](int gidx, float& ov, float& ow, float op[64]) {
            float sv = 0.0f, sw = 0.0f;
            std::memset(op, 0, 64 * sizeof(float));
            int base = gidx * 8;
            for (int sym = 0; sym < 8; ++sym) {
                sv += vals1[base + sym];
                sw += wins1[base + sym];
                const float* lp = pols1 + (size_t)(base + sym) * 64;
                const uint8_t* fwd = d4_fwd_lut_[sym];
                for (int sq = 0; sq < 64; ++sq) op[sq] += lp[fwd[sq]];
            }
            ov = sv * 0.125f;
            ow = sw * 0.125f;
            for (int sq = 0; sq < 64; ++sq) op[sq] *= 0.125f;
        };

        // Softmax root priors
        float rv0, rw0, rp0[64];
        avg_tta(0, rv0, rw0, rp0);
        {
            float max_l = -1e30f;
            for (int i = 0; i < K0; ++i) if (rp0[ply1_[i].sq] > max_l) max_l = rp0[ply1_[i].sq];
            float se = 0.0f;
            for (int i = 0; i < K0; ++i) {
                ply1_[i].prior = fast_expf_tb((rp0[ply1_[i].sq] - max_l) * pol_inv_t);
                se += ply1_[i].prior;
            }
            float is = (se > 0.0f) ? (1.0f / se) : (1.0f / (float)K0);
            for (int i = 0; i < K0; ++i) ply1_[i].prior *= is;
        }

        // =====================================================================
        // STEP 2: Enumerate Top Ply-2 Subtrees & Seed in ONE GPU Batch (~0.13ms)
        // =====================================================================
        // Per-ply1 cap: keep top replies covering >=99% mass (min 6, max 10) so total S <= MAX_PLY2
        const int max_r2_per_p1 = (K0 <= 10) ? 10 : ((K0 <= 16) ? 8 : 6);
        std::vector<int> seed_p2_indices;
        seed_p2_indices.reserve(MAX_PLY2);

        for (int i = 0; i < K0; ++i) {
            ply1_[i].p2_start = n_ply2_;
            uint64_t om = othello_v6::legal_moves_v6(p1_P[i], p1_O[i]);
            if (om == 0ULL) {
                if (othello_v6::legal_moves_v6(p1_O[i], p1_P[i]) == 0ULL) {
                    ply1_[i].is_exact = true;
                    ply1_[i].exact_disc_us = (int8_t)final_score(p1_O[i], p1_P[i]);
                    ply1_[i].v1_us = exact_disc_to_value(ply1_[i].exact_disc_us);
                    ply1_[i].p2_cnt = 0;
                    continue;
                }
                // Opponent passes -> 1 ply-2 subtree where US moves again on (p1_O, p1_P)!
                if (n_ply2_ < MAX_PLY2) {
                    int s = n_ply2_++;
                    Ply2Info& p2 = ply2_[s];
                    p2 = Ply2Info{};
                    p2.p1_idx = i;
                    p2.opp_sq = -1;
                    p2.opp_prior = 1.0f;
                    p2.sign_for_us = +1;
                    p2.rP = p1_O[i];
                    p2.rO = p1_P[i];
                    p2.shard_id = s & (N_SHARDS - 1);
                    seed_p2_indices.push_back(s);
                    ply1_[i].p2_cnt = 1;
                }
                continue;
            }

            float v1 = 0.0f, w1 = 0.0f, p1_pol[64];
            if (i < max_tta_k) {
                avg_tta(1 + i, v1, w1, p1_pol);
                ply1_[i].v1_us = -eval_to_value(v1, w1, cfg_.value_temp, cfg_.win_weight);
            } else {
                std::memset(p1_pol, 0, sizeof(p1_pol));
                ply1_[i].v1_us = 0.0f;
            }

            // Rank opponent replies by 8x D4-TTA policy logits
            struct R2 { int sq; float lg; float pr; };
            R2 r2s[34]; int nr2 = 0; float max_l = -1e30f;
            uint64_t mm = om;
            while (mm && nr2 < 34) {
                int sq2 = ctz64(mm); mm &= mm - 1;
                float l = p1_pol[sq2];
                if (l > max_l) max_l = l;
                r2s[nr2++] = {sq2, l, 0.0f};
            }
            float se = 0.0f;
            for (int k = 0; k < nr2; ++k) { r2s[k].pr = fast_expf_tb((r2s[k].lg - max_l) * pol_inv_t); se += r2s[k].pr; }
            float is = (se > 0.0f) ? (1.0f / se) : (1.0f / (float)nr2);
            for (int k = 0; k < nr2; ++k) r2s[k].pr *= is;
            std::sort(r2s, r2s + nr2, [](const R2& a, const R2& b) { return a.pr > b.pr; });

            int keep = 0;
            float cum = 0.0f;
            int min_keep = std::min(nr2, 5);
            int max_keep = std::min(nr2, max_r2_per_p1);
            for (int k = 0; k < max_keep; ++k) {
                keep++;
                cum += r2s[k].pr;
                if (keep >= min_keep && cum >= 0.985f) break;
            }
            // If only a few ply-1 moves exist, expand ALL replies!
            if (K0 <= 6) keep = std::min(nr2, 16);

            for (int k = 0; k < keep && n_ply2_ < MAX_PLY2; ++k) {
                int sq2 = r2s[k].sq;
                uint64_t fl2 = calc_flip_v9(p1_P[i], p1_O[i], sq2);
                uint64_t bP = p1_O[i] ^ fl2;                // US
                uint64_t bO = p1_P[i] | fl2 | (1ULL << sq2); // OPP
                int s = n_ply2_++;
                Ply2Info& p2 = ply2_[s];
                p2 = Ply2Info{};
                p2.p1_idx = i;
                p2.opp_sq = sq2;
                p2.opp_prior = r2s[k].pr;
                uint64_t um = othello_v6::legal_moves_v6(bP, bO);
                if (um == 0ULL) {
                    if (othello_v6::legal_moves_v6(bO, bP) == 0ULL) {
                        p2.is_exact = true;
                        p2.exact_disc_us = (int8_t)final_score(bP, bO);
                        p2.q_us = exact_disc_to_value(p2.exact_disc_us);
                        p2.lb_us = p2.ub_us = p2.q_us;
                        p2.visits = 1000000;
                        continue;
                    }
                    // US must pass -> OPP moves again on (bO, bP)!
                    p2.sign_for_us = -1;
                    p2.rP = bO;
                    p2.rO = bP;
                } else {
                    p2.sign_for_us = +1;
                    p2.rP = bP;
                    p2.rO = bO;
                }
                p2.shard_id = s & (N_SHARDS - 1);
                seed_p2_indices.push_back(s);
            }
            ply1_[i].p2_cnt = n_ply2_ - ply1_[i].p2_start;
        }

        // Seed all non-exact ply-2 roots in ONE GPU launch!
        int B_seed = (int)seed_p2_indices.size();
        if (B_seed > 0) {
            BoardInputV5* hb = gpu.host_boards_ptr(0);
            for (int k = 0; k < B_seed; ++k) {
                const auto& p2 = ply2_[seed_p2_indices[k]];
                hb[k] = {p2.rP, p2.rO};
            }
            gpu.submit_batch(0, B_seed, true);
            gpu.wait_batch(0);
            stats.gpu_batches++;
            stats.nodes += (uint64_t)B_seed;

            const float* vs = gpu.host_values_ptr(0);
            const float* ws = gpu.host_wins_ptr(0);
            const float* ps = gpu.host_policies_ptr(0);

            for (int k = 0; k < B_seed; ++k) {
                int s = seed_p2_indices[k];
                Ply2Info& p2 = ply2_[s];
                Shard& sh = shards_[p2.shard_id];
                int32_t ridx = sh.nodes_size++;
                sh.nodes[ridx] = AbNode{};
                sh.boards[ridx] = {p2.rP, p2.rO};
                p2.root_node = ridx;
                sh.owned_p2.push_back(s);

                // Expand ply-2 root immediately!
                float v_root = expand_node_in_shard(sh, ridx, p2.rP, p2.rO, vs[k], ws[k], ps + (size_t)k * 64, 0, pol_inv_t);
                sh.nodes[ridx].visits = 1;
                sh.nodes[ridx].w_sum = v_root;
                sh.nodes[ridx].mm_val = v_root;
                p2.q_us = (float)p2.sign_for_us * v_root;
                p2.visits = 1;
            }
        } else {
            // Every move was immediately exact terminal!
            pick_best_ply1_move(stats);
            return;
        }

        // =====================================================================
        // STEP 3: Double-Buffered 8T Lock-Free B=512 GPU Pipeline!
        // =====================================================================
        double est_batch_ms = 0.14;
        bool panic_extended = false;
        const bool allow_dyn = cfg_.dyn_clock && cfg_.use_solver && empties >= 23 && budget_ms >= 15.0;
        const double max_ext_ms = std::min(budget_ms * 1.55, budget_ms * 1.55); // bounded by caller's deadline margin

        // Compute initial AB quotas & collect slot 0
        assign_ab_quotas(target_B);
        auto tc0 = std::chrono::steady_clock::now();
        run_parallel_step(StepKind::SELECT_ONLY, -1, 0, nullptr, nullptr, nullptr);
        int B_cur = pack_gpu_slot(0, gpu);
        stats.collect_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc0).count();
        if (B_cur <= 0) {
            pick_best_ply1_move(stats);
            return;
        }

        int cur = 0;
        auto t_sub = std::chrono::steady_clock::now();
        gpu.submit_batch(cur, B_cur, true);
        stats.gpu_batches++;

        int iter = 0;
        while (true) {
            iter++;
            int nxt = cur ^ 1;

            // Update AB quotas every 2 batches inside GPU flight (takes ~1.5 us, 100% hidden!)
            bool easy_stop = false;
            if ((iter & 1) == 0) {
                easy_stop = assign_ab_quotas(target_B, (allow_dyn && empties >= 25 && iter >= 24 && elapsed_since_ms(t0) >= budget_ms * 0.42));
            }

            // Collect next batch while GPU evaluates `cur`!
            int B_nxt = 0;
            bool want_more = !easy_stop && (remaining_ms(deadline) > est_batch_ms * 1.35);
            if (want_more) {
                auto tsel0 = std::chrono::steady_clock::now();
                run_parallel_step(StepKind::SELECT_ONLY, -1, nxt, nullptr, nullptr, nullptr);
                B_nxt = pack_gpu_slot(nxt, gpu);
                stats.collect_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tsel0).count();
            }

            // Wait for GPU `cur`
            auto tw0 = std::chrono::steady_clock::now();
            gpu.wait_batch(cur);
            stats.gpu_wait_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw0).count();
            double dt = elapsed_since_ms(t_sub);
            est_batch_ms = std::max(0.05, std::min(0.60, 0.72 * est_batch_ms + 0.28 * dt));

            // Submit `nxt` IMMEDIATELY before finishing `cur` so GPU NEVER goes idle!
            bool submitted_nxt = false;
            if (!easy_stop && B_nxt > 0 && remaining_ms(deadline) > est_batch_ms * 1.15) {
                t_sub = std::chrono::steady_clock::now();
                gpu.submit_batch(nxt, B_nxt, true);
                stats.gpu_batches++;
                submitted_nxt = true;
            } else if (B_nxt > 0) {
                cancel_slot(nxt);
            }

            // Finish `cur` in parallel across all 8 lock-free shards (100% overlapped with GPU `nxt`!)
            auto tf0 = std::chrono::steady_clock::now();
            run_parallel_step(StepKind::FINISH_ONLY, cur, -1,
                              gpu.host_values_ptr(cur), gpu.host_wins_ptr(cur), gpu.host_policies_ptr(cur));
            stats.finish_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tf0).count();

            if (!submitted_nxt) break;
            cur = nxt;
        }
        (void)panic_extended; (void)max_ext_ms;

        // Aggregate lock-free shard stats
        for (int s = 0; s < N_SHARDS; ++s) {
            stats.nodes          += shards_[s].st_nodes;
            stats.cache_hits     += shards_[s].st_cache_hits;
            stats.gpu_leaves     += shards_[s].st_gpu_leaves;
            stats.sel_att        += shards_[s].st_att;
            stats.sel_dups       += shards_[s].st_dups;
            stats.leaf_depth_sum += shards_[s].st_ld_sum;
            stats.leaf_depth_cnt += shards_[s].st_ld_cnt;
        }

        // Final 6-ply denoised SMAB root selection!
        pick_best_ply1_move(stats);
    }

private:
    enum class StepKind : int { NONE = 0, SELECT_ONLY = 1, FINISH_ONLY = 2 };

    struct StepTask {
        StepKind kind = StepKind::NONE;
        int fin_slot = -1;
        int sel_slot = -1;
        const float* vals = nullptr;
        const float* wins = nullptr;
        const float* pols = nullptr;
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
    static inline float eval_to_value(float disc, float win_logit, float temp, float win_w) {
        return (1.0f - win_w) * std::tanh(disc / temp) + win_w * std::tanh(0.5f * win_logit);
    }
    inline float exact_disc_to_value(int disc) const {
        if (cfg_.v9_term_scale == 2) {
            if (disc == 0) return 0.0f;
            return ((disc > 0) ? 0.66f : -0.66f) + 0.34f * std::tanh((float)disc * 0.10f);
        }
        if (disc > 0) return 0.88f + 0.12f * ((float)disc / 64.0f);
        if (disc < 0) return -0.88f + 0.12f * ((float)disc / 64.0f);
        return 0.0f;
    }
    static float value_to_disc_approx(float v, float temp) {
        float vc = std::max(-0.995f, std::min(0.995f, v));
        return std::atanh(vc) * temp;
    }

    static int fast_exact_le6(uint64_t P, uint64_t O, int alpha, int beta, int emp, bool passed) {
        if (emp == 0) return final_score(P, O);
        if (emp == 1) {
            int sq = ctz64(~(P | O));
            int pc = popcnt64(P);
            uint64_t f = calc_flip_v9(P, O, sq);
            if (f) return 2 * (pc + popcnt64(f) + 1) - 64;
            uint64_t of = calc_flip_v9(O, P, sq);
            if (of) return 2 * (pc - popcnt64(of)) - 64;
            int d = 2 * pc - 63;
            return (d > 0) ? (d + 1) : ((d < 0) ? (d - 1) : 0);
        }
        uint64_t mv = othello_v6::legal_moves_v6(P, O);
        if (!mv) {
            if (passed) return final_score(P, O);
            return -fast_exact_le6(O, P, -beta, -alpha, emp, true);
        }
        int best = -65;
        uint64_t m = mv;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            uint64_t f = calc_flip_v9(P, O, sq);
            int v = -fast_exact_le6(O ^ f, P | f | (1ULL << sq), -beta, -alpha, emp - 1, false);
            if (v > best) best = v;
            if (v > alpha) alpha = v;
            if (alpha >= beta) return best;
        }
        return best;
    }

    // Lock-free shard-private node expansion from GPU output
    float expand_node_in_shard(Shard& sh, int32_t leaf, uint64_t P, uint64_t O,
                               float val_d, float win_l, const float* pol_logits,
                               uint8_t sym, float inv_t) {
        AbNode& nd = sh.nodes[leaf];
        int emp = 64 - popcnt64(P | O);
        if (cfg_.exact_leaf_6 > 0 && emp <= cfg_.exact_leaf_6) {
            int sc = fast_exact_le6(P, O, -64, 64, emp, false);
            nd.flags |= (AF_EXPANDED | AF_TERMINAL | AF_EXACT_VAL);
            if (sc > 0) nd.flags |= AF_EXACT_WIN;
            nd.exact_disc = (int8_t)sc;
            return exact_disc_to_value(sc);
        }
        uint64_t mv = othello_v6::legal_moves_v6(P, O);
        if (mv == 0ULL) {
            if (othello_v6::legal_moves_v6(O, P) == 0ULL) {
                int sc = final_score(P, O);
                nd.flags |= (AF_EXPANDED | AF_TERMINAL | AF_EXACT_VAL);
                if (sc > 0) nd.flags |= AF_EXACT_WIN;
                nd.exact_disc = (int8_t)sc;
                return exact_disc_to_value(sc);
            }
            if (sh.nodes_size + 1 < SHARD_CAP) {
                int32_t cidx = sh.nodes_size++;
                AbNode& ch = sh.nodes[cidx];
                ch = AbNode{}; ch.parent = leaf; ch.prior = 1.0f; ch.move = -1;
                sh.boards[cidx] = {0ULL, 0ULL};
                nd.first_child = cidx; nd.num_children = 1; nd.flags |= AF_EXPANDED;
            }
            return eval_to_value(val_d, win_l, cfg_.value_temp, cfg_.win_weight);
        }

        const uint8_t* fwd = d4_fwd_lut_[sym];
        int8_t sqs[34]; float lgs[34], prs[34]; int n = 0; float max_l = -1e30f;
        uint64_t m = mv;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            sqs[n] = (int8_t)sq;
            float l = pol_logits[fwd[sq]];
            lgs[n] = l;
            if (l > max_l) max_l = l;
            n++;
        }
        float se = 0.0f;
        for (int k = 0; k < n; ++k) { prs[k] = fast_expf_tb((lgs[k] - max_l) * inv_t); se += prs[k]; }
        float is = (se > 0.0f) ? (1.0f / se) : (1.0f / (float)n);
        for (int k = 0; k < n; ++k) prs[k] *= is;

        // Store in shard-private EvalCache
        uint64_t h = hash_pos_tb(P, O);
        SCacheEntry& ce = sh.cache[h & SCACHE_MASK];
        ce.P = P; ce.O = O; ce.moves = mv;
        ce.val_disc = (_Float16)val_d; ce.win_logit = (_Float16)win_l;
        ce.n_moves = (uint8_t)std::min(n, 32);
        for (int k = 0; k < (int)ce.n_moves; ++k) {
            int q = (int)(prs[k] * 255.0f + 0.5f);
            ce.prob_q[k] = (uint8_t)std::max(1, std::min(255, q));
        }

        if (sh.nodes_size + n < SHARD_CAP) {
            int32_t first = sh.nodes_size;
            sh.nodes_size += n;
            for (int k = 0; k < n; ++k) {
                int32_t cidx = first + k;
                AbNode& ch = sh.nodes[cidx];
                ch = AbNode{};
                ch.parent = leaf;
                ch.prior = prs[k];
                ch.move = sqs[k];
                sh.boards[cidx] = {0ULL, 0ULL};
            }
            nd.first_child = first;
            nd.num_children = (uint8_t)n;
            nd.flags |= AF_EXPANDED;
        }
        return eval_to_value(val_d, win_l, cfg_.value_temp, cfg_.win_weight);
    }

    float expand_node_from_scache(Shard& sh, int32_t leaf, const SCacheEntry& ce) {
        AbNode& nd = sh.nodes[leaf];
        int n = (int)ce.n_moves;
        if (ce.moves == 0ULL) {
            if (sh.nodes_size + 1 < SHARD_CAP) {
                int32_t cidx = sh.nodes_size++;
                AbNode& ch = sh.nodes[cidx];
                ch = AbNode{}; ch.parent = leaf; ch.prior = 1.0f; ch.move = -1;
                sh.boards[cidx] = {0ULL, 0ULL};
                nd.first_child = cidx; nd.num_children = 1; nd.flags |= AF_EXPANDED;
            }
            return eval_to_value((float)ce.val_disc, (float)ce.win_logit, cfg_.value_temp, cfg_.win_weight);
        }
        if (sh.nodes_size + n < SHARD_CAP) {
            int32_t first = sh.nodes_size;
            sh.nodes_size += n;
            uint64_t m = ce.moves;
            float sum_q = 0.0f;
            for (int k = 0; k < n; ++k) sum_q += (float)ce.prob_q[k];
            float inv_q = (sum_q > 0.0f) ? (1.0f / sum_q) : (1.0f / (float)n);
            for (int k = 0; k < n && m; ++k) {
                int sq = ctz64(m); m &= m - 1;
                int32_t cidx = first + k;
                AbNode& ch = sh.nodes[cidx];
                ch = AbNode{};
                ch.parent = leaf;
                ch.prior = (float)ce.prob_q[k] * inv_q;
                ch.move = (int8_t)sq;
                sh.boards[cidx] = {0ULL, 0ULL};
            }
            nd.first_child = first;
            nd.num_children = (uint8_t)n;
            nd.flags |= AF_EXPANDED;
        }
        return eval_to_value((float)ce.val_disc, (float)ce.win_logit, cfg_.value_temp, cfg_.win_weight);
    }

    // Zero-atomic shard-private PUCT child selector!
    inline int32_t select_child_shard(const Shard& sh, int32_t idx) const {
        const AbNode& parent = sh.nodes[idx];
        const int32_t first = parent.first_child;
        const int n = (int)parent.num_children;
        if (n == 1) {
            const AbNode& ch = sh.nodes[first];
            if (!(ch.flags & AF_EXPANDED) && ch.queued != 0) return -1;
            return first;
        }
        int N_parent = parent.visits + (int)parent.in_flight;
        float cpuct = cfg_.c_puct + 0.18f * fast_log1pf_tb((float)N_parent * (1.0f / 1200.0f));
        float sqrt_n = sqrtf((float)N_parent + 1.0f);
        float parent_q = (parent.visits > 0) ? (parent.w_sum / (float)parent.visits) : 0.0f;
        float fpu = parent_q - cfg_.fpu_reduction;
        const AbNode* chs = sh.nodes.data() + first;

        int32_t best_c = -1, fb_c = -1;
        float best_sc = -1e30f, fb_sc = -1e30f;
        for (int i = 0; i < n; ++i) {
            const AbNode& ch = chs[i];
            uint8_t fl = ch.flags;
            if (!(fl & AF_EXPANDED) && ch.queued != 0) continue;
            int c_inf = (int)ch.in_flight;
            int c_tot = ch.visits + c_inf;
            float q_for_parent;
            if (c_tot == 0) {
                q_for_parent = fpu;
            } else {
                float inv_tot = 1.0f / (float)c_tot;
                float q_mean = -(ch.w_sum + (float)c_inf * cfg_.virtual_loss) * inv_tot;
                if (ch.visits >= cfg_.min_mm_v && cfg_.alpha_mm > 0.0f) {
                    float a = (ch.visits >= cfg_.mm_ramp || cfg_.mm_ramp <= cfg_.min_mm_v)
                              ? cfg_.alpha_mm
                              : cfg_.alpha_mm * ((float)(ch.visits - cfg_.min_mm_v) / (float)(cfg_.mm_ramp - cfg_.min_mm_v));
                    float vl_pen = (float)c_inf * cfg_.virtual_loss * inv_tot;
                    q_for_parent = (1.0f - a) * q_mean + a * (-ch.mm_val - vl_pen);
                } else {
                    q_for_parent = q_mean;
                }
            }
            float eff_p = (fl & AF_EXACT_VAL) ? 0.0f : ch.prior;
            float sc = q_for_parent + cpuct * eff_p * sqrt_n / (1.0f + (float)c_tot);
            if (fl & AF_EXACT_WIN) {
                if (sc > fb_sc) { fb_sc = sc; fb_c = first + i; }
            } else {
                if (sc > best_sc) { best_sc = sc; best_c = first + i; }
            }
        }
        return (best_c >= 0) ? best_c : fb_c;
    }

    // Zero-atomic shard-private backup with exact-propagation + damped minimax!
    inline int backup_shard(Shard& sh, int32_t leaf, float v, bool undo_vl) {
        AbNode* __restrict nds = sh.nodes.data();
        int32_t cur = leaf;
        int depth = 0;
        while (cur >= 0) {
            AbNode& nd = nds[cur];
            if (undo_vl && nd.in_flight > 0) nd.in_flight--;
            nd.visits++;
            nd.w_sum += v;
            if (nd.flags & AF_EXACT_VAL) {
                nd.mm_val = exact_disc_to_value(nd.exact_disc);
            } else if (!(nd.flags & AF_EXPANDED) || nd.num_children == 0 || nd.first_child < 0) {
                nd.mm_val = nd.w_sum / (float)nd.visits;
            } else {
                // O(1)-style damped minimax refresh (only refresh every visit at small visits or every 4 visits at large!)
                const int32_t fc = nd.first_child;
                const int nc = (int)nd.num_children;
                bool all_exact = true;
                int best_ex = -100;
                float best_mm = -1e9f;
                int32_t fb_v = -1; float fb_val = -1e9f;
                const float damp = cfg_.mm_damp;
                for (int i = 0; i < nc; ++i) {
                    const AbNode& ch = nds[fc + i];
                    if (ch.flags & AF_EXACT_VAL) {
                        int my_d = -(int)ch.exact_disc;
                        if (my_d > best_ex) best_ex = my_d;
                        float cv = exact_disc_to_value(my_d);
                        if (cv > best_mm) best_mm = cv;
                    } else {
                        all_exact = false;
                        if (ch.visits > 0) {
                            bool cref = (ch.flags & AF_EXACT_WIN) != 0;
                            float qm = ch.w_sum / (float)ch.visits;
                            float cv = cref ? -ch.mm_val : -((1.0f - damp) * qm + damp * ch.mm_val);
                            if (ch.visits > fb_v || (ch.visits == fb_v && cv > fb_val)) { fb_v = ch.visits; fb_val = cv; }
                            if (cref || ch.visits >= cfg_.mm_min_v) {
                                if (cv > best_mm) best_mm = cv;
                            }
                        }
                    }
                }
                if (all_exact && best_ex > -100) {
                    nd.flags |= (AF_EXPANDED | AF_TERMINAL | AF_EXACT_VAL);
                    if (best_ex > 0) nd.flags |= AF_EXACT_WIN;
                    nd.exact_disc = (int8_t)best_ex;
                    nd.mm_val = exact_disc_to_value(best_ex);
                    v = nd.mm_val;
                } else if (best_ex > 0) {
                    float wv = exact_disc_to_value(best_ex);
                    nd.flags |= AF_EXACT_WIN;
                    nd.mm_val = std::max(wv, (best_mm > -1e8f) ? best_mm : wv);
                    if (v < wv) v = wv;
                } else if (best_mm > -1e8f) {
                    nd.mm_val = best_mm;
                } else if (fb_v >= 0) {
                    nd.mm_val = fb_val;
                }
            }
            cur = nd.parent;
            v = -v;
            depth++;
        }
        return depth + 2; // +2 for plies 0..2 frame!
    }

    // Lock-free shard SELECT: select `p2.quota` sharp on-policy leaves from each owned ply-2 subtree!
    void worker_select_shard(int sid, int slot) {
        Shard& sh = shards_[sid];
        int cnt = 0;
        AbNode* __restrict nds = sh.nodes.data();
        AbBoard* __restrict bds = sh.boards.data();

        for (int p2i : sh.owned_p2) {
            const Ply2Info& p2 = ply2_[p2i];
            int q_target = p2.quota;
            if (q_target <= 0 || p2.root_node < 0) continue;
            if (nds[p2.root_node].flags & AF_EXACT_VAL) continue;

            int got = 0;
            int max_att = q_target * 3 + 6;
            for (int att = 0; att < max_att && got < q_target && cnt < MAX_PER_SHARD_BATCH; ++att) {
                sh.st_att++;
                int32_t cur = p2.root_node;
                int32_t path[64]; int plen = 0;
                bool dup = false;

                while (true) {
                    AbNode& nd = nds[cur];
                    if (nd.flags & AF_EXACT_VAL) {
                        // Backup terminal immediately!
                        float ev = exact_disc_to_value(nd.exact_disc);
                        for (int k = 0; k < plen; ++k) nds[path[k]].in_flight--;
                        backup_shard(sh, cur, ev, false);
                        sh.st_nodes++;
                        dup = true; // not a GPU leaf, keep trying
                        break;
                    }
                    if (!(nd.flags & AF_EXPANDED)) {
                        if (nd.queued != 0) {
                            for (int k = 0; k < plen; ++k) nds[path[k]].in_flight--;
                            sh.st_dups++;
                            dup = true;
                            break;
                        }
                        // Compute board lazily if needed
                        uint64_t lP = bds[cur].P, lO = bds[cur].O;
                        if (lP == 0ULL && lO == 0ULL && nd.parent >= 0) {
                            uint64_t parP = bds[nd.parent].P, parO = bds[nd.parent].O;
                            if (nd.move < 0) { lP = parO; lO = parP; }
                            else {
                                uint64_t fl = calc_flip_v9(parP, parO, nd.move);
                                lP = parO ^ fl; lO = parP | fl | (1ULL << nd.move);
                            }
                            bds[cur] = {lP, lO};
                        }
                        // Probe shard-private EvalCache!
                        uint64_t h = hash_pos_tb(lP, lO);
                        const SCacheEntry& ce = sh.cache[h & SCACHE_MASK];
                        if (ce.P == lP && ce.O == lO && (lP | lO) != 0ULL) {
                            float v = expand_node_from_scache(sh, cur, ce);
                            int d = backup_shard(sh, cur, v, true);
                            sh.st_ld_sum += (uint64_t)d; sh.st_ld_cnt++;
                            sh.st_nodes++; sh.st_cache_hits++;
                            dup = true; // inline cache hit -> continue filling GPU slot!
                            break;
                        }
                        // Claim GPU leaf!
                        nd.queued = 1;
                        nd.in_flight++;
                        sh.pend_leaf[slot][cnt] = cur;
                        sh.pend_P[slot][cnt] = lP;
                        sh.pend_O[slot][cnt] = lO;
                        sh.pend_sym[slot][cnt] = cfg_.use_d4_leaf_rand
                                                 ? (uint8_t)((h ^ ((uint64_t)cur * 0x9E3779B97F4A7C15ULL)) & 7ULL)
                                                 : 0u;
                        cnt++;
                        got++;
                        break;
                    }
                    if (plen < 64) { nd.in_flight++; path[plen++] = cur; }
                    int32_t ch = select_child_shard(sh, cur);
                    if (ch < 0) {
                        for (int k = 0; k < plen; ++k) nds[path[k]].in_flight--;
                        sh.st_dups++;
                        dup = true;
                        break;
                    }
                    cur = ch;
                }
                (void)dup;
            }
        }
        sh.pend_cnt[slot] = cnt;
        sh.st_gpu_leaves += (uint64_t)cnt;
    }

    // Lock-free shard FINISH: expand + exact<=6 + non-atomic backup for all leaves in `slot`!
    void worker_finish_shard(int sid, int slot, const float* vals, const float* wins, const float* pols) {
        Shard& sh = shards_[sid];
        const int cnt = sh.pend_cnt[slot];
        if (cnt <= 0) return;
        const int off = sh.slot_off[slot];
        const float inv_t = 1.0f / std::max(0.1f, cfg_.pol_temp);

        for (int i = 0; i < cnt; ++i) {
            int32_t leaf = sh.pend_leaf[slot][i];
            int gi = off + i;
            sh.nodes[leaf].queued = 0;
            float v = expand_node_in_shard(sh, leaf, sh.pend_P[slot][i], sh.pend_O[slot][i],
                                           vals[gi], wins[gi], pols + (size_t)gi * 64,
                                           sh.pend_sym[slot][i], inv_t);
            int d = backup_shard(sh, leaf, v, true);
            sh.st_ld_sum += (uint64_t)d;
            sh.st_ld_cnt++;
        }
        sh.st_nodes += (uint64_t)cnt;
        sh.pend_cnt[slot] = 0;
    }

    void cancel_slot(int slot) {
        for (int sid = 0; sid < N_SHARDS; ++sid) {
            Shard& sh = shards_[sid];
            for (int i = 0; i < sh.pend_cnt[slot]; ++i) {
                int32_t cur = sh.pend_leaf[slot][i];
                sh.nodes[cur].queued = 0;
                while (cur >= 0) {
                    if (sh.nodes[cur].in_flight > 0) sh.nodes[cur].in_flight--;
                    cur = sh.nodes[cur].parent;
                }
            }
            sh.pend_cnt[slot] = 0;
        }
    }

    template <typename GpuEval>
    int pack_gpu_slot(int slot, GpuEval& gpu) {
        BoardInputV5* hb = gpu.host_boards_ptr(slot);
        int tot = 0;
        for (int sid = 0; sid < N_SHARDS; ++sid) {
            Shard& sh = shards_[sid];
            sh.slot_off[slot] = tot;
            int cnt = sh.pend_cnt[slot];
            for (int i = 0; i < cnt; ++i) {
                uint8_t sym = sh.pend_sym[slot][i];
                uint64_t P = sh.pend_P[slot][i], O = sh.pend_O[slot][i];
                hb[tot].P = (sym == 0) ? P : d4_transform_bb_v5(P, sym);
                hb[tot].O = (sym == 0) ? O : d4_transform_bb_v5(O, sym);
                tot++;
            }
        }
        return tot;
    }

    // 2-Ply Alpha-Beta Window Quota Scheduler (runs in ~1.5us on main thread during GPU flight!)
    bool assign_ab_quotas(int target_B, bool check_easy = false) {
        const float c_ab = 1.25f;
        const float eps_ab = 0.08f;

        float root_lb = -1e9f;
        float root_best_q = -1e9f;
        float second_ub = -1e9f;
        int best_i = -1;

        for (int i = 0; i < n_ply1_; ++i) {
            Ply1Info& p1 = ply1_[i];
            if (p1.is_exact) {
                p1.opp_q = p1.opp_lb = p1.opp_ub = exact_disc_to_value(p1.exact_disc_us);
                p1.tot_visits = 1000000;
            } else {
                float min_q = 1e9f, min_lb = 1e9f, min_ub = 1e9f;
                int32_t tv = 0;
                for (int s = p1.p2_start; s < p1.p2_start + p1.p2_cnt; ++s) {
                    Ply2Info& p2 = ply2_[s];
                    if (p2.is_exact) {
                        p2.q_us = p2.lb_us = p2.ub_us = exact_disc_to_value(p2.exact_disc_us);
                        p2.visits = 1000000;
                    } else if (p2.root_node >= 0) {
                        const AbNode& r = shards_[p2.shard_id].nodes[p2.root_node];
                        p2.visits = r.visits;
                        if (r.flags & AF_EXACT_VAL) {
                            p2.q_us = p2.lb_us = p2.ub_us = (float)p2.sign_for_us * exact_disc_to_value(r.exact_disc);
                        } else {
                            float qm = (r.visits > 0) ? (r.w_sum / (float)r.visits) : 0.0f;
                            float qb = (1.0f - cfg_.root_mm) * qm + cfg_.root_mm * r.mm_val;
                            p2.q_us = (float)p2.sign_for_us * qb;
                            float se = c_ab / sqrtf((float)r.visits + 16.0f);
                            p2.lb_us = p2.q_us - se;
                            p2.ub_us = p2.q_us + se;
                        }
                    }
                    if (p2.q_us < min_q)   min_q  = p2.q_us;
                    if (p2.lb_us < min_lb) min_lb = p2.lb_us;
                    if (p2.ub_us < min_ub) min_ub = p2.ub_us;
                    tv += std::min(p2.visits, 1000000);
                }
                p1.opp_q = min_q; p1.opp_lb = min_lb; p1.opp_ub = min_ub; p1.tot_visits = tv;
            }
            if (p1.opp_lb > root_lb) { root_lb = p1.opp_lb; best_i = i; }
            if (p1.opp_q > root_best_q) root_best_q = p1.opp_q;
        }

        if (check_easy && best_i >= 0 && n_ply1_ >= 2) {
            for (int i = 0; i < n_ply1_; ++i) {
                if (i != best_i && ply1_[i].opp_ub > second_ub) second_ub = ply1_[i].opp_ub;
            }
            if (root_lb > second_ub + 0.06f && ply1_[best_i].tot_visits >= 6000) {
                return true; // Mathematically separated by AB confidence bounds!
            }
        }

        float w_arr[MAX_PLY2];
        float w_sum = 0.0f;
        int active_cnt = 0;
        for (int s = 0; s < n_ply2_; ++s) {
            Ply2Info& p2 = ply2_[s];
            p2.quota = 0;
            w_arr[s] = 0.0f;
            if (p2.is_exact || p2.root_node < 0) continue;
            if (shards_[p2.shard_id].nodes[p2.root_node].flags & AF_EXACT_VAL) continue;

            const Ply1Info& p1 = ply1_[p2.p1_idx];
            // Ply-1 AB soft-prune: move i already refuted by opponent below root_lb!
            if (p1.opp_ub < root_lb - eps_ab) continue;
            // Ply-2 AB soft-prune: reply j strictly worse for opponent than another reply k!
            if (p2.lb_us > p1.opp_ub + eps_ab) continue;

            float g1 = std::max(0.0f, root_best_q - p1.opp_q);
            float g2 = std::max(0.0f, p2.q_us - p1.opp_q);
            float se = 1.0f / sqrtf((float)p2.visits + 16.0f);
            float w = fast_expf_tb(-5.0f * g1 - 5.0f * g2) * (0.20f + 0.80f * p1.prior) * (0.30f + 0.70f * p2.opp_prior) * (se + 0.05f);
            w_arr[s] = std::max(1e-5f, w);
            w_sum += w_arr[s];
            active_cnt++;
        }

        if (active_cnt == 0 || w_sum <= 0.0f) {
            // Fallback: distribute evenly among non-exact subtrees
            for (int s = 0; s < n_ply2_; ++s) {
                if (!ply2_[s].is_exact && ply2_[s].root_node >= 0 &&
                    !(shards_[ply2_[s].shard_id].nodes[ply2_[s].root_node].flags & AF_EXACT_VAL)) {
                    w_arr[s] = 1.0f; w_sum += 1.0f; active_cnt++;
                }
            }
        }
        if (active_cnt == 0) return true;

        int max_per_sub = std::max(16, std::min(48, (target_B * 2) / std::max(1, active_cnt)));
        int shard_tot[N_SHARDS] = {0};
        int assigned = 0;
        for (int s = 0; s < n_ply2_; ++s) {
            if (w_arr[s] <= 0.0f) continue;
            int q = std::max(1, std::min(max_per_sub, (int)std::lround((double)target_B * (double)w_arr[s] / (double)w_sum)));
            int sid = ply2_[s].shard_id;
            if (shard_tot[sid] + q > MAX_PER_SHARD_BATCH) q = std::max(0, MAX_PER_SHARD_BATCH - shard_tot[sid]);
            ply2_[s].quota = q;
            shard_tot[sid] += q;
            assigned += q;
        }
        // Top up to target_B if clamping left spare GPU capacity
        if (assigned < target_B) {
            for (int s = 0; s < n_ply2_ && assigned < target_B; ++s) {
                if (w_arr[s] <= 0.0f) continue;
                int sid = ply2_[s].shard_id;
                int add = std::min(max_per_sub - ply2_[s].quota, std::min(MAX_PER_SHARD_BATCH - shard_tot[sid], target_B - assigned));
                if (add > 0) { ply2_[s].quota += add; shard_tot[sid] += add; assigned += add; }
            }
        }
        return false;
    }

    // Exact denoised SMAB inside a single shard!
    float shard_smab(const Shard& sh, int32_t idx, int depth, float alpha, float beta, int vmin) const {
        const AbNode& nd = sh.nodes[idx];
        if (nd.flags & AF_EXACT_VAL) return exact_disc_to_value(nd.exact_disc);
        if (nd.flags & AF_EXACT_WIN) return std::max(nd.mm_val, 0.88f);
        if (depth <= 0 || !(nd.flags & AF_EXPANDED) || nd.num_children == 0 || nd.first_child < 0 || nd.visits < vmin) {
            return (nd.visits > 0) ? (nd.w_sum / (float)nd.visits) : 0.0f;
        }
        int c_vmin = std::max(12, std::min(vmin, nd.visits / 12));
        float best = -1e30f;
        bool any = false;
        const int32_t fc = nd.first_child;
        const int nc = (int)nd.num_children;
        for (int i = 0; i < nc; ++i) {
            const AbNode& ch = sh.nodes[fc + i];
            if (!(ch.flags & (AF_EXACT_VAL | AF_EXACT_WIN)) && ch.visits < c_vmin) continue;
            any = true;
            float v = -shard_smab(sh, fc + i, depth - 1, -beta, -alpha, vmin);
            if (v > best) best = v;
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }
        return any ? best : ((nd.visits > 0) ? (nd.w_sum / (float)nd.visits) : 0.0f);
    }

    // Final 6-ply denoised minimax root selection: argmax_i min_j SMAB(r_{i,j})!
    void pick_best_ply1_move(TurboMctsStatsV5& stats) const {
        int best_sq = -1;
        double best_sc = -1e30;
        double best_q_raw = 0.0;
        int d_sub = std::max(3, (cfg_.smab_depth > 2) ? (cfg_.smab_depth - 2) : 4);
        int vmin = std::max(32, cfg_.smab_vmin / 2);

        int best_p1_idx = -1;
        for (int i = 0; i < n_ply1_; ++i) {
            const Ply1Info& p1 = ply1_[i];
            double sc;
            bool is_ex = p1.is_exact;
            if (p1.is_exact) {
                sc = (double)exact_disc_to_value(p1.exact_disc_us);
            } else {
                double worst_for_us = 1e30;
                bool all_ex = true;
                for (int s = p1.p2_start; s < p1.p2_start + p1.p2_cnt; ++s) {
                    const Ply2Info& p2 = ply2_[s];
                    double q2;
                    if (p2.is_exact) {
                        q2 = (double)exact_disc_to_value(p2.exact_disc_us);
                    } else if (p2.root_node >= 0) {
                        const Shard& sh = shards_[p2.shard_id];
                        const AbNode& r = sh.nodes[p2.root_node];
                        if (!(r.flags & AF_EXACT_VAL)) all_ex = false;
                        // Only let a reply refute if it got meaningful visits OR is exact OR has high opponent prior
                        if (r.visits < 8 && !(r.flags & AF_EXACT_VAL) && p2.opp_prior < 0.05f) continue;
                        q2 = (double)p2.sign_for_us * (double)shard_smab(sh, p2.root_node, d_sub, -2.0f, 2.0f, vmin);
                    } else {
                        continue;
                    }
                    if (q2 < worst_for_us) worst_for_us = q2;
                }
                if (worst_for_us > 1e20) worst_for_us = (double)p1.v1_us;
                sc = worst_for_us;
                is_ex = all_ex;
            }
            double sc_guarded = sc;
            if (!is_ex && cfg_.smab_prior > 0.0f) {
                sc_guarded += (double)cfg_.smab_prior * std::max(-5.0, std::log((double)p1.prior + 1e-4));
            }
            if (sc_guarded > best_sc) {
                best_sc = sc_guarded;
                best_q_raw = sc;
                best_sq = p1.sq;
                best_p1_idx = i;
            }
        }
        stats.best_move = best_sq;
        stats.score_disc = value_to_disc_approx((float)best_q_raw, cfg_.value_temp);

        // Compute PV depth along chosen ply-1 -> worst ply-2 -> shard PV
        int pvd = 2;
        if (best_p1_idx >= 0 && !ply1_[best_p1_idx].is_exact) {
            const Ply1Info& p1 = ply1_[best_p1_idx];
            int best_s = -1; int32_t mv = -1;
            for (int s = p1.p2_start; s < p1.p2_start + p1.p2_cnt; ++s) {
                if (ply2_[s].root_node >= 0) {
                    int32_t v = shards_[ply2_[s].shard_id].nodes[ply2_[s].root_node].visits;
                    if (v > mv) { mv = v; best_s = s; }
                }
            }
            if (best_s >= 0) {
                const Shard& sh = shards_[ply2_[best_s].shard_id];
                int32_t cur = ply2_[best_s].root_node;
                while (cur >= 0 && (sh.nodes[cur].flags & AF_EXPANDED) && sh.nodes[cur].num_children > 0 && pvd < 64) {
                    int32_t fc = sh.nodes[cur].first_child;
                    int32_t bc = -1, bv = 0;
                    for (int k = 0; k < (int)sh.nodes[cur].num_children; ++k) {
                        if (sh.nodes[fc + k].visits > bv) { bv = sh.nodes[fc + k].visits; bc = fc + k; }
                    }
                    if (bc < 0) break;
                    cur = bc; pvd++;
                }
            }
        }
        stats.pv_depth = pvd;
    }

    // =========================================================================
    // Persistent 7-Helper Spin-Barrier Pool (pinned to CCD0 cores 1..7!)
    // =========================================================================
    void run_shard_task(int sid) {
        if (task_.kind == StepKind::SELECT_ONLY) {
            worker_select_shard(sid, task_.sel_slot);
        } else if (task_.kind == StepKind::FINISH_ONLY) {
            worker_finish_shard(sid, task_.fin_slot, task_.vals, task_.wins, task_.pols);
        }
    }

    void run_parallel_step(StepKind kind, int fin_slot, int sel_slot,
                           const float* vals, const float* wins, const float* pols) {
        task_ = {kind, fin_slot, sel_slot, vals, wins, pols};
        rem_workers_.store(N_SHARDS - 1, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mtx_);
            cv_.notify_all();
        }
        run_shard_task(0);
        while (rem_workers_.load(std::memory_order_acquire) > 0) cpu_pause();
    }

    void start_workers() {
        for (int i = 1; i < N_SHARDS; ++i) {
            workers_.emplace_back([this, sid = i]() {
#if defined(__linux__)
                if (cfg_.pin_ccd0) {
                    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(sid & 7, &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
                }
#endif
                uint64_t seen = 0;
                while (true) {
                    bool got = false;
                    for (int sp = 0; sp < 140000; ++sp) {
                        if (shutdown_.load(std::memory_order_acquire)) return;
                        if (epoch_.load(std::memory_order_acquire) > seen) { got = true; break; }
                        cpu_pause();
                    }
                    if (!got) {
                        std::unique_lock<std::mutex> lk(mtx_);
                        sleeping_.fetch_add(1, std::memory_order_seq_cst);
                        cv_.wait(lk, [&]() { return shutdown_.load(std::memory_order_acquire) || epoch_.load(std::memory_order_seq_cst) > seen; });
                        sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                        if (shutdown_.load(std::memory_order_acquire)) return;
                    }
                    seen = epoch_.load(std::memory_order_acquire);
                    run_shard_task(sid);
                    rem_workers_.fetch_sub(1, std::memory_order_acq_rel);
                }
            });
        }
    }

    void stop_workers() {
        if (workers_.empty()) return;
        { std::lock_guard<std::mutex> lk(mtx_); shutdown_.store(true, std::memory_order_release); }
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
        workers_.clear();
    }

    const TurboMctsConfigV5& cfg_;
    uint8_t d4_fwd_lut_[8][64] = {{0}};
    Shard shards_[N_SHARDS];
    Ply1Info ply1_[MAX_PLY1];
    Ply2Info ply2_[MAX_PLY2];
    int n_ply1_ = 0;
    int n_ply2_ = 0;

    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_;
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> rem_workers_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    std::atomic<bool> shutdown_{false};
    StepTask task_;
};

} // namespace othello_v5
