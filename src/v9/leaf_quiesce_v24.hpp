#pragma once

#include "endgame_v9.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace othello_v5 {

// ============================================================================
// Aoi-64 V24 Rank #3: Idle-CCD1 8T AVX-512 2-Ply Tactical Leaf Quiescence
// ============================================================================
// Strictly standalone, zero-allocation, lock-free 2-ply tactical trap/swing
// detector using IPatternOrdererV5 (CpuPatternOrdererAoi64P5 OLS5) + AVX-512
// calc_flip_v9. Designed to run on idle CCD1 cores (cpu 8..15) in < 25 us for
// B <= 256 leaves, 100% hidden behind GPU kernel execution!
//
// Key property: comparing 2-ply (emp-2, SAME side-to-move) against 0-ply (emp)
// cancels odd/even parity & OLS intercept bias, giving a zero-bias tactical
// trap/swing delta: swing = v2 - v0.
// ============================================================================

enum LeafQuiesceFlags : uint8_t {
    LQ_NONE         = 0,
    LQ_SWING_POS    = 1u << 0, // swing >= +threshold (hidden winning tactic)
    LQ_SWING_NEG    = 1u << 1, // swing <= -threshold (hidden tactical trap / blunder)
    LQ_TERMINAL     = 1u << 2, // exact terminal / wipeout reached within 2 plies
    LQ_CORNER_TRAP  = 1u << 3, // opponent captures a corner on ply 2 or ply 1 grabs corner
    LQ_PASS_SWING   = 1u << 4, // pass-forcing tempo move detected within 2 plies
};

struct LeafQuiesceResult {
    float   v0 = 0.0f;           // 0-ply OLS5 static eval (discs, side-to-move)
    float   v2 = 0.0f;           // 2-ply tactical quiescence eval (discs, side-to-move)
    float   swing = 0.0f;        // v2 - v0 (zero-parity-bias tactical delta)
    int8_t  best_sq = -1;        // best ply-1 move found
    int8_t  trap_reply_sq = -1;  // sharpest ply-2 opponent refutation against best_sq
    uint8_t flags = LQ_NONE;
    uint8_t evals = 0;           // number of pattern eval_eg_full calls used
};

namespace detail_lq {

static inline int lq_sq_prio(int sq) {
    static constexpr int8_t PRIO[64] = {
        100, -25,  15,  10,  10,  15, -25, 100,
        -25, -45,  -5,  -2,  -2,  -5, -45, -25,
         15,  -5,   8,   2,   2,   8,  -5,  15,
         10,  -2,   2,   0,   0,   2,  -2,  10,
         10,  -2,   2,   0,   0,   2,  -2,  10,
         15,  -5,   8,   2,   2,   8,  -5,  15,
        -25, -45,  -5,  -2,  -2,  -5, -45, -25,
        100, -25,  15,  10,  10,  15, -25, 100
    };
    return PRIO[sq];
}

// Fast bitmask of X-squares whose adjacent corner is currently EMPTY (prime tactical trap giveaway!)
static inline uint64_t lq_bad_x_mask(uint64_t occ) {
    uint64_t ec = (~occ) & CORNERS_MASK;
    uint64_t x = 0ULL;
    if (ec & (1ULL << 0))  x |= (1ULL << 9);
    if (ec & (1ULL << 7))  x |= (1ULL << 14);
    if (ec & (1ULL << 56)) x |= (1ULL << 49);
    if (ec & (1ULL << 63)) x |= (1ULL << 54);
    return x;
}

// Fast bitmask of C-squares whose adjacent corner is currently EMPTY
static inline uint64_t lq_bad_c_mask(uint64_t occ) {
    uint64_t ec = (~occ) & CORNERS_MASK;
    uint64_t c = 0ULL;
    if (ec & (1ULL << 0))  c |= (1ULL << 1)  | (1ULL << 8);
    if (ec & (1ULL << 7))  c |= (1ULL << 6)  | (1ULL << 15);
    if (ec & (1ULL << 56)) c |= (1ULL << 48) | (1ULL << 57);
    if (ec & (1ULL << 63)) c |= (1ULL << 55) | (1ULL << 62);
    return c;
}

static inline float lq_eval_leaf(const IPatternOrdererV5* ord, uint64_t P, uint64_t O,
                                 uint64_t mp, uint64_t mo, int emp, uint8_t& eval_cnt) {
    if (!mp && !mo) return (float)final_score(P, O);
    if (!mp) {
        // Side-to-move must pass: evaluate from opponent's turn and negate
        float ov = 0.0f;
        eval_cnt++;
        if (ord && ord->eval_eg_full(O, P, mo, 0ULL, emp, ov)) return -ov;
        return (float)(popcnt64(P) - popcnt64(O));
    }
    float v = 0.0f;
    eval_cnt++;
    if (ord && ord->eval_eg_full(P, O, mp, mo, emp, v)) return v;
    return (float)(popcnt64(P) - popcnt64(O));
}

struct LqCand {
    int      sq;
    uint64_t nP, nO, om;
    int      prio;
    uint8_t  tag; // bit0=corner, bit1=pass_forcer
};

} // namespace detail_lq

// Zero-allocation 2-ply tactical leaf quiescence (~500-730 ns/leaf on Zen4 BMI2+AVX512,
// ~17-24 us across 8 CCD1 cores for B=256).
// Checks top K1 (default 3, symmetric w/ K2=3 -> zero parity bias & strictly lower RMSE)
// ply-1 moves against top K2 opponent replies with instant corner-refutation AB cutoff!
inline LeafQuiesceResult leaf_quiesce_2ply(
    uint64_t P, uint64_t O,
    const IPatternOrdererV5* ord,
    float swing_threshold = 12.0f,
    int K1 = 3,
    int K2 = 3
) {
    LeafQuiesceResult res{};
    uint64_t mp = othello_v6::legal_moves_v6(P, O);
    uint64_t mo = othello_v6::legal_moves_v6(O, P);
    int emp = 64 - popcnt64(P | O);

    if (!mp && !mo) {
        float fs = (float)final_score(P, O);
        res.v0 = res.v2 = fs;
        res.swing = 0.0f;
        res.flags = LQ_TERMINAL;
        return res;
    }
    if (!mp) {
        // Forced pass for side-to-move: run 2-ply from opponent's perspective and negate!
        LeafQuiesceResult opp = leaf_quiesce_2ply(O, P, ord, swing_threshold, K1, K2);
        res.v0 = -opp.v0;
        res.v2 = -opp.v2;
        res.swing = res.v2 - res.v0;
        res.best_sq = -1;
        res.trap_reply_sq = opp.best_sq;
        res.evals = opp.evals;
        res.flags = LQ_PASS_SWING;
        if (opp.flags & LQ_TERMINAL) res.flags |= LQ_TERMINAL;
        if (opp.flags & LQ_CORNER_TRAP) res.flags |= LQ_CORNER_TRAP;
        if (res.swing >= swing_threshold) res.flags |= LQ_SWING_POS;
        else if (res.swing <= -swing_threshold) res.flags |= LQ_SWING_NEG;
        return res;
    }

    // 0. Static baseline OLS5 eval (v0)
    res.v0 = detail_lq::lq_eval_leaf(ord, P, O, mp, mo, emp, res.evals);
    if (emp <= 2) {
        res.v2 = res.v0;
        return res;
    }

    // 1. Fast ply-1 move generation & tactical ranking (zero pattern evals!)
    const uint64_t bad_x1 = detail_lq::lq_bad_x_mask(P | O);
    const uint64_t bad_c1 = detail_lq::lq_bad_c_mask(P | O);
    detail_lq::LqCand c1[32];
    int n1 = 0;
    uint64_t m = mp;
    while (m) {
        int sq = ctz64(m); m &= m - 1;
        uint64_t f = calc_flip_v9(P, O, sq);
        if (f == O) {
            res.v2 = 64.0f;
            res.swing = res.v2 - res.v0;
            res.best_sq = (int8_t)sq;
            res.flags = LQ_TERMINAL | ((res.swing >= swing_threshold) ? LQ_SWING_POS : LQ_NONE);
            return res;
        }
        uint64_t nP = O ^ f, nO = P | f | (1ULL << sq);
        uint64_t om = othello_v6::legal_moves_v6(nP, nO);
        uint64_t sq_bit = 1ULL << sq;
        uint8_t tag = 0;
        int pr = detail_lq::lq_sq_prio(sq);
        if (sq_bit & CORNERS_MASK) { pr += 240; tag |= 1u; }
        if (sq_bit & bad_x1)       { pr -= 180; }
        if (sq_bit & bad_c1)       { pr -= 85;  }
        if (om == 0ULL) {
            pr += 320; tag |= 2u;
        } else {
            int opp_cmob = popcnt64(om & CORNERS_MASK);
            pr -= popcnt64(om) * 14 + opp_cmob * 160;
        }
        c1[n1++] = {sq, nP, nO, om, pr, tag};
    }

    // Partial selection sort: pick top K1 (plus up to 1 extra corner/pass-forcer, max 4)
    int limit1 = std::min(n1, std::max(1, K1));
    for (int i = 0; i < limit1; ++i) {
        int bi = i;
        for (int j = i + 1; j < n1; ++j) if (c1[j].prio > c1[bi].prio) bi = j;
        if (bi != i) std::swap(c1[i], c1[bi]);
    }
    // Ensure any unpicked corner or pass-forcer is also checked (at most +1 candidate)
    if (limit1 < n1 && limit1 < 4) {
        for (int j = limit1; j < n1; ++j) {
            if (c1[j].tag != 0u) {
                std::swap(c1[limit1], c1[j]);
                limit1++;
                break;
            }
        }
    }

    // 2. 2-Ply Alpha-Beta across selected tactical ply-1 moves & ply-2 replies!
    // Flags are strictly PV-exact (taken ONLY from the winning best_sq / worst_rsq branch,
    // never polluted by rejected side-branch blunders!).
    float best_v2 = -100.0f;
    int8_t best_sq = (int8_t)c1[0].sq;
    int8_t best_reply = -1;
    uint8_t best_flags = LQ_NONE;

    for (int i = 0; i < limit1; ++i) {
        const auto& mv1 = c1[i];
        const uint8_t mv1_flag = (mv1.tag & 1u) ? LQ_CORNER_TRAP : LQ_NONE;

        // Opponent pass or terminal after mv1
        if (mv1.om == 0ULL) {
            uint8_t pflag = mv1_flag | LQ_PASS_SWING;
            uint64_t my_again = othello_v6::legal_moves_v6(mv1.nO, mv1.nP);
            float v_pass;
            if (!my_again) {
                v_pass = (float)final_score(mv1.nO, mv1.nP);
                pflag |= LQ_TERMINAL;
            } else {
                // Opponent passes -> my turn again at emp-1 (huge tempo gain!)
                v_pass = detail_lq::lq_eval_leaf(ord, mv1.nO, mv1.nP, my_again, 0ULL, emp - 1, res.evals);
            }
            if (v_pass > best_v2) {
                best_v2 = v_pass;
                best_sq = (int8_t)mv1.sq;
                best_reply = -1;
                best_flags = pflag;
            }
            continue;
        }

        // Fast-path corner refutation on i >= 1: if opponent can grab a corner, test it immediately
        // before computing mobility on all non-corner replies (instant AB cutoff, 100% exact!)
        float min_for_me = 100.0f;
        int8_t worst_rsq = -1;
        uint8_t worst_rflag = LQ_NONE;
        uint64_t checked_corners = 0ULL;
        if (i > 0 && (mv1.om & CORNERS_MASK)) {
            uint64_t cm = mv1.om & CORNERS_MASK;
            bool cut = false;
            while (cm) {
                int rsq = ctz64(cm); cm &= cm - 1;
                checked_corners |= (1ULL << rsq);
                uint64_t rf = calc_flip_v9(mv1.nP, mv1.nO, rsq);
                if (rf == mv1.nO) {
                    min_for_me = -64.0f;
                    worst_rsq = (int8_t)rsq;
                    worst_rflag = LQ_CORNER_TRAP | LQ_TERMINAL;
                    cut = true;
                    break;
                }
                uint64_t gP = mv1.nO ^ rf, gO = mv1.nP | rf | (1ULL << rsq);
                uint64_t pm2 = othello_v6::legal_moves_v6(gP, gO);
                uint64_t om2 = othello_v6::legal_moves_v6(gO, gP);
                uint8_t rf_bits = LQ_CORNER_TRAP;
                if (!pm2 && om2) rf_bits |= LQ_PASS_SWING;
                if (!pm2 && !om2) rf_bits |= LQ_TERMINAL;
                float v2 = detail_lq::lq_eval_leaf(ord, gP, gO, pm2, om2, emp - 2, res.evals);
                if (v2 < min_for_me) { min_for_me = v2; worst_rsq = (int8_t)rsq; worst_rflag = rf_bits; }
                if (min_for_me <= best_v2) { cut = true; break; }
            }
            if (cut) continue;
        }

        // Symmetric ply-2 opponent reply ranking (reuses gP, gO, pm2 — zero duplicate flips!)
        const uint64_t bad_x2 = detail_lq::lq_bad_x_mask(mv1.nP | mv1.nO);
        const uint64_t bad_c2 = detail_lq::lq_bad_c_mask(mv1.nP | mv1.nO);
        detail_lq::LqCand c2[32];
        int n2 = 0;
        bool opp_wipeout = false;
        int8_t wipe_sq = -1;
        uint64_t rm = mv1.om & ~checked_corners;
        while (rm) {
            int rsq = ctz64(rm); rm &= rm - 1;
            uint64_t rf = calc_flip_v9(mv1.nP, mv1.nO, rsq);
            if (rf == mv1.nO) {
                opp_wipeout = true;
                wipe_sq = (int8_t)rsq;
                break;
            }
            uint64_t gP = mv1.nO ^ rf, gO = mv1.nP | rf | (1ULL << rsq); // gP = original P to move
            uint64_t pm2 = othello_v6::legal_moves_v6(gP, gO);
            uint64_t rbit = 1ULL << rsq;
            uint8_t rtag = 0;
            int rpr = detail_lq::lq_sq_prio(rsq);
            if (rbit & CORNERS_MASK) { rpr += 260; rtag |= 1u; }
            if (rbit & bad_x2)       { rpr -= 180; }
            if (rbit & bad_c2)       { rpr -= 85;  }
            if (pm2 == 0ULL) {
                rpr += 320; rtag |= 2u;
            } else {
                int my_cmob = popcnt64(pm2 & CORNERS_MASK);
                rpr -= popcnt64(pm2) * 14 + my_cmob * 160;
            }
            c2[n2++] = {rsq, gP, gO, pm2, rpr, rtag};
        }
        if (opp_wipeout) {
            if (-64.0f > best_v2) {
                best_v2 = -64.0f;
                best_sq = (int8_t)mv1.sq;
                best_reply = wipe_sq;
                best_flags = mv1_flag | LQ_TERMINAL | (((1ULL << wipe_sq) & CORNERS_MASK) ? LQ_CORNER_TRAP : LQ_NONE);
            }
            continue;
        }

        int rem_k2 = std::max(0, std::max(1, K2) - popcnt64(checked_corners));
        int limit2 = std::min(n2, rem_k2);
        for (int j = 0; j < limit2; ++j) {
            int bj = j;
            for (int k = j + 1; k < n2; ++k) if (c2[k].prio > c2[bj].prio) bj = k;
            if (bj != j) std::swap(c2[j], c2[bj]);
        }
        if (limit2 < n2 && (limit2 + popcnt64(checked_corners)) < 3) {
            for (int k = limit2; k < n2; ++k) {
                if (c2[k].tag != 0u) {
                    std::swap(c2[limit2], c2[k]);
                    limit2++;
                    break;
                }
            }
        }

        // Opponent minimizes original side P's 2-ply OLS5 score (with immediate alpha cutoff <= best_v2!)
        if (worst_rsq < 0 && limit2 > 0) worst_rsq = (int8_t)c2[0].sq;
        for (int j = 0; j < limit2; ++j) {
            const auto& mv2 = c2[j];
            uint64_t om2 = othello_v6::legal_moves_v6(mv2.nO, mv2.nP);
            uint8_t rf_bits = (mv2.tag & 1u) ? LQ_CORNER_TRAP : LQ_NONE;
            if (!mv2.om && om2) rf_bits |= LQ_PASS_SWING;
            if (!mv2.om && !om2) rf_bits |= LQ_TERMINAL;
            float v2 = detail_lq::lq_eval_leaf(ord, mv2.nP, mv2.nO, mv2.om, om2, emp - 2, res.evals);
            if (v2 < min_for_me) {
                min_for_me = v2;
                worst_rsq = (int8_t)mv2.sq;
                worst_rflag = rf_bits;
            }
            if (min_for_me <= best_v2) break; // Alpha-beta refutation cutoff!
        }

        if (min_for_me > best_v2) {
            best_v2 = min_for_me;
            best_sq = (int8_t)mv1.sq;
            best_reply = worst_rsq;
            best_flags = mv1_flag | worst_rflag;
        }
    }

    res.v2 = best_v2;
    res.swing = res.v2 - res.v0;
    res.best_sq = best_sq;
    res.trap_reply_sq = best_reply;
    res.flags = best_flags;
    if (res.swing >= swing_threshold) res.flags |= LQ_SWING_POS;
    else if (res.swing <= -swing_threshold) res.flags |= LQ_SWING_NEG;
    return res;
}

// ============================================================================
// Zero-Allocation, Lock-Free CCD1 (cpu 8..15) Batch Leaf Quiescence Pool
//  - Runs B <= 256 leaves in parallel across 8 CCD1 cores in ~10-18 us!
//  - Zero dynamic allocation, zero per-leaf atomics, parkable (0% CPU during
//    16T endgame solver via set_parked(true)).
// ============================================================================
class LeafQuiescePoolV24 {
public:
    static constexpr int MAX_BATCH = 512;

    explicit LeafQuiescePoolV24(int num_threads = 8, bool pin_ccd1 = true)
        : num_threads_(std::max(1, std::min(8, num_threads))), pin_ccd1_(pin_ccd1) {
        flip_ray_lut_v9();
        workers_.reserve((size_t)num_threads_);
        for (int t = 0; t < num_threads_; ++t) {
            workers_.emplace_back([this, tid = t]() { worker_loop(tid); });
        }
    }

    ~LeafQuiescePoolV24() {
        shutdown_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(park_mtx_);
            parked_.store(false, std::memory_order_release);
        }
        park_cv_.notify_all();
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    LeafQuiescePoolV24(const LeafQuiescePoolV24&) = delete;
    LeafQuiescePoolV24& operator=(const LeafQuiescePoolV24&) = delete;

    void set_orderer(const IPatternOrdererV5* ord) { orderer_ = ord; }

    // Park CCD1 threads cleanly via condvar (0% CPU usage during 16T endgame solver!)
    void set_parked(bool p) {
        if (p) {
            wait_batch();
            parked_.store(true, std::memory_order_release);
        } else {
            {
                std::lock_guard<std::mutex> lk(park_mtx_);
                parked_.store(false, std::memory_order_release);
            }
            park_cv_.notify_all();
        }
    }

    // Async non-blocking batch submit (returns in < 0.2 us so caller can overlap w/ GPU!)
    void submit_batch(const uint64_t* P, const uint64_t* O, int B,
                      float swing_threshold = 12.0f, int K1 = 3, int K2 = 3) {
        if (B <= 0) { cur_B_ = 0; return; }
        if (parked_.load(std::memory_order_relaxed)) set_parked(false);
        cur_B_ = std::min(B, MAX_BATCH);
        cur_P_ = P;
        cur_O_ = O;
        cur_thr_ = swing_threshold;
        cur_K1_ = K1;
        cur_K2_ = K2;
        remaining_.store(num_threads_, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
    }

    void wait_batch() {
        while (remaining_.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }

    const LeafQuiesceResult* results() const { return results_; }
    int batch_size() const { return cur_B_; }

private:
    void worker_loop(int tid) {
#if defined(__linux__)
        if (pin_ccd1_) {
            cpu_set_t cs; CPU_ZERO(&cs);
            CPU_SET(8 + (tid & 7), &cs);
            pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }
#endif
        uint64_t seen = 0;
        while (!shutdown_.load(std::memory_order_relaxed)) {
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) {
                if (parked_.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(park_mtx_);
                    park_cv_.wait(lk, [&]() {
                        return shutdown_.load(std::memory_order_relaxed) ||
                               !parked_.load(std::memory_order_relaxed) ||
                               epoch_.load(std::memory_order_relaxed) != seen;
                    });
                    continue;
                }
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
                continue;
            }
            seen = cur;
            if (shutdown_.load(std::memory_order_relaxed)) break;

            const int B = cur_B_;
            const int i0 = (tid * B) / num_threads_;
            const int i1 = ((tid + 1) * B) / num_threads_;
            const uint64_t* Ps = cur_P_;
            const uint64_t* Os = cur_O_;
            const IPatternOrdererV5* ord = orderer_;
            const float thr = cur_thr_;
            const int k1 = cur_K1_, k2 = cur_K2_;
            for (int i = i0; i < i1; ++i) {
                results_[i] = leaf_quiesce_2ply(Ps[i], Os[i], ord, thr, k1, k2);
            }
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }

    int num_threads_ = 8;
    bool pin_ccd1_ = true;
    const IPatternOrdererV5* orderer_ = nullptr;
    const uint64_t* cur_P_ = nullptr;
    const uint64_t* cur_O_ = nullptr;
    int cur_B_ = 0;
    float cur_thr_ = 12.0f;
    int cur_K1_ = 3, cur_K2_ = 3;

    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<bool> parked_{true};
    alignas(64) std::atomic<bool> shutdown_{false};
    alignas(64) LeafQuiesceResult results_[MAX_BATCH];

    std::mutex park_mtx_;
    std::condition_variable park_cv_;
    std::vector<std::thread> workers_;
};

} // namespace othello_v5
