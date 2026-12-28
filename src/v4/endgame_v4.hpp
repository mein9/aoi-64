#pragma once

#include "bitboard_v4.hpp"
#include "model_spec_v4.hpp"
#include <cstdint>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#include <atomic>
#include <thread>
#include <memory>
#include <mutex>
#include <condition_variable>

namespace othello_v4 {

// ============================================================================
// Othello v3: 34-Pattern-Ordered 16-Thread Lazy-SMP Exact Endgame Solver (<= 24 empties)
// 1. CPU BMI2 34-Pattern Move Ordering using exact 2-layer endgame MLP Jacobian
//    across all 8 multi-phase pattern families (~35-50 ns/pos).
// 2. 20-bit Lockless XOR-Verified 2-Way TT (2M entries = 48 MB, hot in 128 MB 3D V-Cache)
//    persisted across moves within the same game (cleared only on reset_tree()).
// 3. 100% Sound 2D Corner-Triangle Stability Propagation (BOTH LB & UB cutoffs).
// 4. Tight 512-node deadline polling across all 16 threads for strict equal-clock compliance.
// ============================================================================

constexpr int SCORE_INF = 65;

OTH4_HD uint64_t stable_discs_2d(uint64_t P) {
    uint64_t c = P & CORNERS_MASK;
    if (!c) return 0ULL;
    uint64_t S = edge_stable_discs(P);
    constexpr uint64_t H_BORDER = LEFT_EDGE_MASK | RIGHT_EDGE_MASK;
    constexpr uint64_t V_BORDER = TOP_EDGE_MASK | BOT_EDGE_MASK;
    constexpr uint64_t ALL_BORDER = H_BORDER | V_BORDER;

    for (int it = 0; it < 3; ++it) {
        uint64_t h_ok  = ((S & NOT_H_FILE) << 1) | ((S & NOT_A_FILE) >> 1) | H_BORDER;
        uint64_t v_ok  = (S << 8) | (S >> 8) | V_BORDER;
        uint64_t d1_ok = ((S & NOT_H_FILE) << 9) | ((S & NOT_A_FILE) >> 9) | ALL_BORDER;
        uint64_t d2_ok = ((S & NOT_A_FILE) << 7) | ((S & NOT_H_FILE) >> 7) | ALL_BORDER;
        uint64_t nS = S | (P & h_ok & v_ok & d1_ok & d2_ok);
        if (nS == S) break;
        S = nS;
    }
    return S;
}

class ExactEndgameSolverV4 {
public:
    struct TTEntry {
        std::atomic<uint64_t> p_xor;
        std::atomic<uint64_t> o_xor;
        std::atomic<uint64_t> meta;
    };

    struct TTBucket {
        TTEntry e[2];
    };

    struct SolveResult {
        int best_move;
        int exact_score;
        bool completed;
        bool exact_disc;
        uint64_t nodes;
        int mpc_level = 7; // 1..4 = MPC confidence, 7 = EXACT
    };

    explicit ExactEndgameSolverV4(size_t tt_bits = 20, int num_threads = 16)
        : num_threads_(std::max(1, num_threads)) {
        tt_size_ = 1ULL << tt_bits;
        tt_mask_ = tt_size_ - 1ULL;
        tt_ = std::make_unique<TTBucket[]>(tt_size_);
        clear_tt();
        start_workers();
    }

    ~ExactEndgameSolverV4() {
        stop_workers();
    }

    ExactEndgameSolverV4(const ExactEndgameSolverV4&) = delete;
    ExactEndgameSolverV4& operator=(const ExactEndgameSolverV4&) = delete;

    void set_pattern_orderer(const IPatternOrdererV4* ord) {
        orderer_ = ord;
    }

    void clear_tt() {
        for (size_t i = 0; i < tt_size_; ++i) {
            tt_[i].e[0].meta.store(0, std::memory_order_relaxed);
            tt_[i].e[1].meta.store(0, std::memory_order_relaxed);
        }
        gen_ = 1;
    }

    void new_search() {
        gen_++;
        if (gen_ == 0) clear_tt();
    }

    bool solve_shallow_exact(uint64_t P, uint64_t O, int& out_score, int& out_move, double max_ms = 0.5) {
        stop_flag_.store(false, std::memory_order_relaxed);
        deadline_ = std::chrono::steady_clock::now() +
                    std::chrono::microseconds((int64_t)(max_ms * 1000.0));
        uint64_t moves = legal_moves(P, O);
        if (!moves) {
            if (!legal_moves(O, P)) { out_move = -1; out_score = final_score(P, O); return true; }
            int om = -1, os = 0;
            bool ok = solve_shallow_exact(O, P, os, om, max_ms);
            out_move = -1; out_score = -os;
            return ok;
        }
        int empties = 64 - popcnt64(P | O);
        uint64_t local_nodes = 0;
        int bm = ctz64(moves);
        int sc = solve_root_window(P, O, -64, 64, empties, -1, 0, local_nodes, bm);
        if (stop_flag_.load(std::memory_order_relaxed)) return false;
        out_score = sc;
        out_move = bm;
        return true;
    }

    // Iterative MPC Widening Endgame Solver (emp = 14..26):
    // Runs z = 1.40 (~92%) -> 1.80 (~96.5%) -> 2.30 (~99%) -> EXACT (7) while time remains!
    // Uses 14.5ns/pos 22-pattern OLS + (dd, md, st, par) shallow probes on null-window nodes!
    SolveResult solve_mpc(uint64_t P, uint64_t O, double max_ms, int hint_score = 0, int hint_move = -1, int min_mpc_lvl = 1) {
        stop_flag_.store(false, std::memory_order_relaxed);
        deadline_ = std::chrono::steady_clock::now() +
                    std::chrono::microseconds((int64_t)(max_ms * 1000.0));

        uint64_t moves = legal_moves(P, O);
        if (moves == 0ULL) {
            uint64_t omoves = legal_moves(O, P);
            if (omoves == 0ULL) return {-1, final_score(P, O), true, true, 1, 7};
            SolveResult r = solve_mpc(O, P, max_ms, -hint_score, -1, min_mpc_lvl);
            return {-1, -r.exact_score, r.completed, r.exact_disc, r.nodes, r.mpc_level};
        }

        int empties = 64 - popcnt64(P | O);
        if (empties <= 16) {
            return solve(P, O, max_ms, hint_score, hint_move);
        }

        uint64_t total_nodes = 0;
        int best_m = (hint_move >= 0 && ((moves >> hint_move) & 1ULL)) ? hint_move : ctz64(moves);
        int best_sc = hint_score;
        int best_lvl = 0;
        bool any_completed = false;
        bool any_exact_disc = false;

        static constexpr int LEVELS[4] = {1, 2, 3, 7};
        int start_i = (min_mpc_lvl <= 1) ? 0 : ((min_mpc_lvl == 2) ? 1 : ((min_mpc_lvl == 3) ? 2 : 3));
        for (int li = start_i; li < 4; ++li) {
            int lvl = LEVELS[li];
            if (lvl == 7 && empties > 22) break;
            if (std::chrono::steady_clock::now() >= deadline_) break;

            cur_mpc_lvl_ = lvl;
            int low = -64, high = 64;
            int cur_m = best_m;
            bool wdl_ok = false;

            // Null-window WDL checks: (0, 1) for win, (-1, 0) for draw!
            if (best_sc >= 0) {
                int wm = cur_m;
                int v1 = run_parallel_window(P, O, 0, 1, empties, cur_m, total_nodes, wm);
                if (stop_flag_.load(std::memory_order_relaxed)) break;
                if (v1 >= 1) { low = v1; cur_m = wm; wdl_ok = true; }
                else {
                    high = v1;
                    if (v1 == 0) {
                        int v0 = run_parallel_window(P, O, -1, 0, empties, cur_m, total_nodes, wm);
                        if (stop_flag_.load(std::memory_order_relaxed)) break;
                        if (v0 >= 0) {
                            best_m = wm; best_sc = 0; best_lvl = lvl; any_completed = true; any_exact_disc = true;
                            if (lvl == 7) break;
                            continue;
                        }
                        high = v0; cur_m = wm;
                    }
                }
            } else {
                int wm = cur_m;
                int v0 = run_parallel_window(P, O, -1, 0, empties, cur_m, total_nodes, wm);
                if (stop_flag_.load(std::memory_order_relaxed)) break;
                if (v0 < 0) { high = v0; cur_m = wm; }
                else {
                    low = v0; cur_m = wm; wdl_ok = true;
                    if (v0 == 0) {
                        int v1 = run_parallel_window(P, O, 0, 1, empties, cur_m, total_nodes, wm);
                        if (stop_flag_.load(std::memory_order_relaxed)) break;
                        if (v1 < 1) {
                            best_m = cur_m; best_sc = 0; best_lvl = lvl; any_completed = true; any_exact_disc = true;
                            if (lvl == 7) break;
                            continue;
                        }
                        low = v1; cur_m = wm;
                    }
                }
            }

            // Narrow exact/MPC disc diff via MTD(f)
            int g = std::max(low, std::min(high, best_sc));
            if (g == low)  g = std::min(high, low + 2);
            if (g == high) g = std::max(low, high - 2);
            if (g & 1) g += (g >= 0 ? -1 : 1);

            bool finished_disc = true;
            while (low < high) {
                if (std::chrono::steady_clock::now() >= deadline_) { finished_disc = false; break; }
                int beta = (g <= low) ? (low + 1) : ((g > high) ? high : g);
                int cm = cur_m;
                int v = run_parallel_window(P, O, beta - 1, beta, empties, cm, total_nodes, cm);
                if (stop_flag_.load(std::memory_order_relaxed)) { finished_disc = false; break; }
                if (v < beta) { high = v; g = (high - low > 8) ? ((low + high) / 2) : v; }
                else          { low = v; if (cm >= 0) cur_m = cm; g = (high - low > 8) ? ((low + high + 1) / 2) : v; }
            }

            if (finished_disc) {
                best_m = cur_m; best_sc = low; best_lvl = lvl; any_completed = true; any_exact_disc = true;
                if (lvl == 7) break;
            } else if (wdl_ok && low > 0) {
                best_m = cur_m; best_sc = low; best_lvl = lvl; any_completed = true;
                break;
            } else {
                break;
            }
        }
        cur_mpc_lvl_ = 7;
        return {best_m, best_sc, any_completed, any_exact_disc, total_nodes, best_lvl};
    }

    SolveResult solve(uint64_t P, uint64_t O, double max_ms, int hint_score = 0, int hint_move = -1) {
        cur_mpc_lvl_ = 7;
        stop_flag_.store(false, std::memory_order_relaxed);
        deadline_ = std::chrono::steady_clock::now() +
                    std::chrono::microseconds((int64_t)(max_ms * 1000.0));

        uint64_t moves = legal_moves(P, O);
        if (moves == 0ULL) {
            uint64_t omoves = legal_moves(O, P);
            if (omoves == 0ULL) return {-1, final_score(P, O), true, true, 1};
            SolveResult r = solve(O, P, max_ms, -hint_score, -1);
            return {-1, -r.exact_score, r.completed, r.exact_disc, r.nodes};
        }

        int empties = 64 - popcnt64(P | O);
        uint64_t total_nodes = 0;
        int best_m = (hint_move >= 0 && ((moves >> hint_move) & 1ULL)) ? hint_move : ctz64(moves);

        if (empties <= 12) {
            int g = std::max(-62, std::min(62, hint_score));
            if (g & 1) g += (g >= 0 ? -1 : 1);
            int low = -64, high = 64;
            while (low < high) {
                int beta = (g == low) ? (g + 1) : g;
                int cm = best_m;
                int v = solve_root_window(P, O, beta - 1, beta, empties, cm, 0, total_nodes, cm);
                if (stop_flag_.load(std::memory_order_relaxed)) {
                    return {best_m, g, false, false, total_nodes};
                }
                if (v < beta) {
                    high = v;
                    g = (high - low > 8) ? ((low + high) / 2) : v;
                } else {
                    low = v;
                    if (cm >= 0) best_m = cm;
                    g = (high - low > 8) ? ((low + high + 1) / 2) : v;
                }
            }
            return {best_m, low, true, true, total_nodes};
        }

        int wdl_move = best_m;
        int wdl_v = run_parallel_window(P, O, -1, +1, empties, best_m, total_nodes, wdl_move);
        if (stop_flag_.load(std::memory_order_relaxed)) {
            return {best_m, hint_score, false, false, total_nodes};
        }

        int low = -64, high = 64;
        bool wdl_win_or_draw = false;
        if (wdl_v > 0) {
            low = wdl_v;
            best_m = wdl_move;
            wdl_win_or_draw = true;
        } else if (wdl_v == 0) {
            return {wdl_move, 0, true, true, total_nodes};
        } else {
            high = wdl_v;
            best_m = wdl_move;
        }

        int g = std::max(low, std::min(high, hint_score));
        if (g == low) g = std::min(high, low + 2);
        if (g == high) g = std::max(low, high - 2);
        if (g & 1) g += (g >= 0 ? -1 : 1);

        while (low < high) {
            if (std::chrono::steady_clock::now() >= deadline_) {
                return {best_m, wdl_win_or_draw ? low : g, wdl_win_or_draw, false, total_nodes};
            }
            int beta = (g <= low) ? (low + 1) : ((g > high) ? high : g);
            int cm = best_m;
            int v = run_parallel_window(P, O, beta - 1, beta, empties, cm, total_nodes, cm);
            if (stop_flag_.load(std::memory_order_relaxed)) {
                return {best_m, wdl_win_or_draw ? low : g, wdl_win_or_draw, false, total_nodes};
            }
            if (v < beta) {
                high = v;
                g = (high - low > 8) ? ((low + high) / 2) : v;
            } else {
                low = v;
                if (cm >= 0) best_m = cm;
                g = (high - low > 8) ? ((low + high + 1) / 2) : v;
            }
        }
        return {best_m, low, true, true, total_nodes};
    }

private:
    static inline uint64_t pack_meta(int lower, int upper, int best_m, uint8_t gen, int empties, int mpc_lvl = 7) {
        uint64_t m = 0;
        m |= (uint64_t)(uint8_t)(lower + 64);
        m |= (uint64_t)(uint8_t)(upper + 64) << 8;
        m |= (uint64_t)(uint8_t)(best_m + 2) << 16;
        m |= (uint64_t)gen << 24;
        m |= (uint64_t)(uint8_t)empties << 32;
        m |= (uint64_t)(mpc_lvl & 7u) << 40;
        return m;
    }

    static inline uint64_t hash_pos(uint64_t P, uint64_t O) {
        uint64_t h = P * 0x9E3779B97F4A7C15ULL ^ (O * 0xBF58476D1CE4E5B9ULL);
        h ^= h >> 30;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
        return h;
    }

    inline bool tt_probe_lockless(uint64_t P, uint64_t O, size_t& out_idx,
                                  int& out_lower, int& out_upper, int& out_move, int req_mpc = 7) const {
        out_idx = (size_t)(hash_pos(P, O) & tt_mask_);
        const TTBucket& b = tt_[out_idx];
        for (int s = 0; s < 2; ++s) {
            uint64_t meta = b.e[s].meta.load(std::memory_order_relaxed);
            if (((meta >> 24) & 0xFFu) != gen_) continue;
            uint64_t px = b.e[s].p_xor.load(std::memory_order_relaxed);
            uint64_t ox = b.e[s].o_xor.load(std::memory_order_relaxed);
            if ((px ^ meta) == P && (ox ^ meta) == O) {
                int tmpc = (int)((meta >> 40) & 7u);
                out_move = (int)(uint8_t)((meta >> 16) & 0xFFu) - 2;
                if (tmpc >= req_mpc) {
                    out_lower = (int)(uint8_t)(meta & 0xFFu) - 64;
                    out_upper = (int)(uint8_t)((meta >> 8) & 0xFFu) - 64;
                    return true;
                } else {
                    out_lower = -64;
                    out_upper = 64;
                    return true;
                }
            }
        }
        return false;
    }

    inline void tt_store_lockless(size_t idx, uint64_t P, uint64_t O,
                                  int orig_alpha, int beta, int best, int best_m, int empties, int mpc_lvl = 7) {
        TTBucket& b = tt_[idx];
        int target = -1;
        int cur_l = -64, cur_u = 64, cur_m = -1, cur_mp = -1;

        for (int s = 0; s < 2; ++s) {
            uint64_t meta = b.e[s].meta.load(std::memory_order_relaxed);
            if (((meta >> 24) & 0xFFu) == gen_) {
                uint64_t px = b.e[s].p_xor.load(std::memory_order_relaxed);
                uint64_t ox = b.e[s].o_xor.load(std::memory_order_relaxed);
                if ((px ^ meta) == P && (ox ^ meta) == O) {
                    target = s;
                    cur_l  = (int)(uint8_t)(meta & 0xFFu) - 64;
                    cur_u  = (int)(uint8_t)((meta >> 8) & 0xFFu) - 64;
                    cur_m  = (int)(uint8_t)((meta >> 16) & 0xFFu) - 2;
                    cur_mp = (int)((meta >> 40) & 7u);
                    break;
                }
            }
        }

        int nl = cur_l, nu = cur_u, nm = (best_m >= 0) ? best_m : cur_m;
        if (target >= 0) {
            if (mpc_lvl < cur_mp) return; // Never overwrite higher-confidence or exact TT entry!
            if (mpc_lvl == cur_mp) {
                if (best <= orig_alpha) { if (best < nu) nu = best; }
                else if (best >= beta)  { if (best > nl) nl = best; }
                else                    { nl = nu = best; }
            } else {
                nl = (best >= beta) ? best : ((best > orig_alpha) ? best : -64);
                nu = (best <= orig_alpha) ? best : ((best < beta) ? best : 64);
            }
        } else {
            uint64_t m0 = b.e[0].meta.load(std::memory_order_relaxed);
            int e0 = (((m0 >> 24) & 0xFFu) == gen_) ? (int)((m0 >> 32) & 0xFFu) : -1;
            target = (empties >= e0) ? 0 : 1;
            nl = (best >= beta) ? best : ((best > orig_alpha) ? best : -64);
            nu = (best <= orig_alpha) ? best : ((best < beta) ? best : 64);
            nm = best_m;
        }

        uint64_t new_meta = pack_meta(nl, nu, nm, gen_, empties, mpc_lvl);
        b.e[target].p_xor.store(P ^ new_meta, std::memory_order_relaxed);
        b.e[target].o_xor.store(O ^ new_meta, std::memory_order_relaxed);
        b.e[target].meta.store(new_meta, std::memory_order_relaxed);
    }

    // Ultra-fast calibrated endgame static eval (~22 ns/pos, exact OLS on val_d18 emp 10..27 -> RMSE=6.78!)
    // Returns scaled disc_diff * 4 (quarter-disc units)
    inline int eval_eg_mpc_q4(uint64_t P, uint64_t O, int emp) const {
        uint64_t mp = legal_moves(P, O);
        uint64_t mo = legal_moves(O, P);
        if (!mp) {
            if (!mo) return final_score(P, O) * 4;
            return -eval_eg_mpc_q4(O, P, emp);
        }
        float sf = orderer_ ? (float)orderer_->score_fast(P, O) : 0.0f;
        float dd = (float)(popcnt64(P) - popcnt64(O));
        float md = (float)(popcnt64(mp) - popcnt64(mo));
        float st = (float)(popcnt64(edge_stable_discs(P)) - popcnt64(edge_stable_discs(O)));
        float par = (emp & 1) ? 1.0f : -1.0f;
        float v = 0.4675f * sf - 0.3007f * dd + 0.9777f * md + 0.8497f * st + 1.5102f * par - 1.7237f;
        int q = (int)std::lround(v * 4.0f);
        return std::max(-256, std::min(256, q));
    }

    int shallow_mpc_ab(uint64_t P, uint64_t O, int alpha, int beta, int depth, int emp, bool passed, int tid, uint64_t& nodes) {
        if (depth <= 0) {
            nodes++;
            return eval_eg_mpc_q4(P, O, emp);
        }
        if (emp <= 4) return solve_4(P, O, -64, 64, passed, nodes) * 4;
        nodes++;
        if (check_abort(nodes, tid)) return 0;

        uint64_t moves = legal_moves(P, O);
        if (!moves) {
            if (passed) return final_score(P, O) * 4;
            return -shallow_mpc_ab(O, P, -beta, -alpha, depth, emp, true, tid, nodes);
        }
        int best = -300;
        uint64_t buckets[3] = {
            moves & CORNERS_MASK,
            moves & ~(CORNERS_MASK | X_SQUARES_MASK | C_SQUARES_MASK),
            moves & (X_SQUARES_MASK | C_SQUARES_MASK)
        };
        for (int b = 0; b < 3; ++b) {
            uint64_t m = buckets[b];
            while (m) {
                int sq = ctz64(m); m &= m - 1;
                uint64_t f = calc_flip(P, O, sq);
                int v = -shallow_mpc_ab(O ^ f, P | f | (1ULL << sq), -beta, -alpha, depth - 1, emp - 1, false, tid, nodes);
                if (stop_flag_.load(std::memory_order_relaxed)) return 0;
                if (v > best) best = v;
                if (v > alpha) alpha = v;
                if (alpha >= beta) return best;
            }
        }
        return best;
    }

    inline bool check_abort(uint64_t nodes, int tid) {
        if ((nodes & 511ULL) == 0ULL) {
            if (stop_flag_.load(std::memory_order_relaxed)) return true;
            if (tid == 0 && std::chrono::steady_clock::now() >= deadline_) {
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

    static inline int sq_quadrant(int sq) {
        return ((sq >> 5) << 1) | ((sq & 7) >> 2);
    }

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

    inline int solve_1(uint64_t P, uint64_t O, int sq, uint64_t& nodes) {
        nodes++;
        int p_cnt = popcnt64(P);
        uint64_t f = calc_flip(P, O, sq);
        if (f) return 2 * (p_cnt + popcnt64(f) + 1) - 64;
        uint64_t of = calc_flip(O, P, sq);
        if (of) return 2 * (p_cnt - popcnt64(of)) - 64;
        int diff = 2 * p_cnt - 63;
        return (diff > 0) ? (diff + 1) : ((diff < 0) ? (diff - 1) : 0);
    }

    inline int solve_2(uint64_t P, uint64_t O, int alpha, int beta, int sq1, int sq2, bool passed, uint64_t& nodes) {
        nodes++;
        int best = -SCORE_INF;
        bool moved = false;

        uint64_t f1 = calc_flip(P, O, sq1);
        if (f1) {
            moved = true;
            int v = -solve_1(O ^ f1, P | f1 | (1ULL << sq1), sq2, nodes);
            if (v >= beta) return v;
            if (v > best) best = v;
            if (v > alpha) alpha = v;
        }
        uint64_t f2 = calc_flip(P, O, sq2);
        if (f2) {
            moved = true;
            int v = -solve_1(O ^ f2, P | f2 | (1ULL << sq2), sq1, nodes);
            if (v > best) best = v;
        }
        if (moved) return best;
        if (passed) return final_score(P, O);
        return -solve_2(O, P, -beta, -alpha, sq1, sq2, true, nodes);
    }

    inline int solve_3(uint64_t P, uint64_t O, int alpha, int beta, int s0, int s1, int s2, bool passed, uint64_t& nodes) {
        nodes++;
        int best = -SCORE_INF;
        bool moved = false;

        uint64_t f0 = calc_flip(P, O, s0);
        if (f0) {
            moved = true;
            int v = -solve_2(O ^ f0, P | f0 | (1ULL << s0), -beta, -alpha, s1, s2, false, nodes);
            if (v >= beta) return v;
            if (v > best) best = v;
            if (v > alpha) alpha = v;
        }
        uint64_t f1 = calc_flip(P, O, s1);
        if (f1) {
            moved = true;
            int v = -solve_2(O ^ f1, P | f1 | (1ULL << s1), -beta, -alpha, s0, s2, false, nodes);
            if (v >= beta) return v;
            if (v > best) best = v;
            if (v > alpha) alpha = v;
        }
        uint64_t f2 = calc_flip(P, O, s2);
        if (f2) {
            moved = true;
            int v = -solve_2(O ^ f2, P | f2 | (1ULL << s2), -beta, -alpha, s0, s1, false, nodes);
            if (v > best) best = v;
        }
        if (moved) return best;
        if (passed) return final_score(P, O);
        return -solve_3(O, P, -beta, -alpha, s0, s1, s2, true, nodes);
    }

    inline int solve_4(uint64_t P, uint64_t O, int alpha, int beta, bool passed, uint64_t& nodes) {
        uint64_t empty = ~(P | O);
        int s[4];
        uint64_t e = empty;
        s[0] = ctz64(e); e &= e - 1;
        s[1] = ctz64(e); e &= e - 1;
        s[2] = ctz64(e); e &= e - 1;
        s[3] = ctz64(e);

        uint32_t qp = quadrant_parity(empty);
        if (qp) {
            int ord[4], n = 0;
            for (int i = 0; i < 4; ++i) if (qp & (1u << sq_quadrant(s[i]))) ord[n++] = s[i];
            for (int i = 0; i < 4; ++i) if (!(qp & (1u << sq_quadrant(s[i])))) ord[n++] = s[i];
            for (int i = 0; i < 4; ++i) s[i] = ord[i];
        }

        nodes++;
        int best = -SCORE_INF;
        bool moved = false;

        for (int i = 0; i < 4; ++i) {
            int sq = s[i];
            uint64_t f = calc_flip(P, O, sq);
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

    int solve_root_window(uint64_t P, uint64_t O, int alpha, int beta, int empties,
                          int hint_move, int tid, uint64_t& nodes, int& out_best_move) {
        uint64_t moves = legal_moves(P, O);
        if (!moves) return -negamax(O, P, -beta, -alpha, empties, true, tid, nodes);

        struct Cand { int sq; uint64_t nP, nO; int prio; };
        Cand cands[32];
        int n = 0;
        uint32_t qp = quadrant_parity(~(P | O));
        uint64_t m = moves;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            uint64_t f = calc_flip(P, O, sq);
            uint64_t nP = O ^ f;
            uint64_t nO = P | f | (1ULL << sq);
            uint64_t om = legal_moves(nP, nO);
            int opp_mob = popcnt64(om);
            int opp_cor = popcnt64(om & CORNERS_MASK);
            int pr = -opp_mob * 32 - opp_cor * 48 + sq_static_prio(sq)
                   + ((qp & (1u << sq_quadrant(sq))) ? 36 : 0);
            if (orderer_ && empties >= 10) {
                pr -= orderer_->score_fast(nP, nO) * 2;
            }
            if (sq == hint_move) pr += 200000;
            if (tid > 0 && sq != hint_move) {
                pr += (int)(((uint32_t)(tid * 73 + sq * 19) & 63u) - 32);
            }
            cands[n++] = {sq, nP, nO, pr};
        }
        std::sort(cands, cands + n, [](const Cand& a, const Cand& b) { return a.prio > b.prio; });

        if (tid > 0 && n > 1) {
            int rot = tid % n;
            std::rotate(cands, cands + rot, cands + n);
        }

        int best = -SCORE_INF;
        out_best_move = cands[0].sq;
        const bool is_nws = (alpha + 1 >= beta);
        for (int i = 0; i < n; ++i) {
            int v;
            if (i == 0 || is_nws) {
                v = -negamax(cands[i].nP, cands[i].nO, -beta, -alpha, empties - 1, false, tid, nodes);
            } else {
                v = -negamax(cands[i].nP, cands[i].nO, -alpha - 1, -alpha, empties - 1, false, tid, nodes);
                if (!stop_flag_.load(std::memory_order_relaxed) && v > alpha && v < beta) {
                    v = -negamax(cands[i].nP, cands[i].nO, -beta, -alpha, empties - 1, false, tid, nodes);
                }
            }
            if (stop_flag_.load(std::memory_order_relaxed)) return best;
            if (v > best) {
                best = v;
                out_best_move = cands[i].sq;
            }
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }
        return best;
    }

    int negamax(uint64_t P, uint64_t O, int alpha, int beta, int empties, bool passed, int tid, uint64_t& nodes) {
        if (empties == 4) return solve_4(P, O, alpha, beta, passed, nodes);
        if (empties <= 3) {
            uint64_t e = ~(P | O);
            if (empties == 0) return final_score(P, O);
            if (empties == 1) return solve_1(P, O, ctz64(e), nodes);
            int s0 = ctz64(e); e &= e - 1;
            int s1 = ctz64(e); e &= e - 1;
            if (empties == 2) return solve_2(P, O, alpha, beta, s0, s1, passed, nodes);
            int s2 = ctz64(e);
            return solve_3(P, O, alpha, beta, s0, s1, s2, passed, nodes);
        }

        nodes++;
        if (check_abort(nodes, tid)) return 0;

        if (empties >= 6) {
            if (alpha >= 0 && (O & CORNERS_MASK)) {
                int st_o = popcnt64(stable_discs_2d(O));
                int ub = 64 - 2 * st_o;
                if (ub <= alpha) return ub;
                if (ub < beta) beta = ub;
            }
            if (beta <= 0 && (P & CORNERS_MASK)) {
                int st_p = popcnt64(stable_discs_2d(P));
                int lb = 2 * st_p - 64;
                if (lb >= beta) return lb;
                if (lb > alpha) alpha = lb;
            }
        }

        int orig_alpha = alpha;
        int tt_move = -1;
        size_t idx = 0;

        const int req_mpc = cur_mpc_lvl_;
        const bool use_tt = (empties >= 7);
        if (use_tt) {
            int tl, tu, tm;
            if (tt_probe_lockless(P, O, idx, tl, tu, tm, req_mpc)) {
                if (tl >= beta) return tl;
                if (tu <= alpha) return tu;
                if (tl > alpha) alpha = tl;
                if (tu < beta)  beta  = tu;
                if (alpha >= beta) return alpha;
                tt_move = tm;
            }
        }

        uint64_t moves = legal_moves(P, O);
        if (moves == 0ULL) {
            if (passed) return final_score(P, O);
            return -negamax(O, P, -beta, -alpha, empties, true, tid, nodes);
        }

        // Calibrated Multi-ProbCut (MPC) when req_mpc < 7 on NULL-WINDOW nodes for emp >= 10!
        if (req_mpc < 7 && alpha + 1 >= beta && empties >= 10 && alpha >= -60 && beta <= 60) {
            float z = (req_mpc == 1) ? 1.40f : ((req_mpc == 2) ? 1.80f : 2.30f);
            int v0 = eval_eg_mpc_q4(P, O, empties);
            int b4 = beta * 4, a4 = alpha * 4;
            int d_s = (empties <= 13) ? 2 : 4;
            // Calibrated sigma for 6.78-RMSE static eval after d_s plies!
            float sig = (d_s == 2) ? (4.0f + 0.30f * (float)(empties - 2))
                                   : (3.0f + 0.28f * (float)(empties - 4));
            int mar = (int)std::ceil(z * sig * 4.0f);
            if (v0 >= b4 - 16) {
                int eb = b4 + mar;
                if (eb <= 256) {
                    int v = shallow_mpc_ab(P, O, eb - 1, eb, d_s, empties, false, tid, nodes);
                    if (stop_flag_.load(std::memory_order_relaxed)) return 0;
                    if (v >= eb) {
                        if (use_tt) tt_store_lockless(idx, P, O, orig_alpha, beta, beta, -1, empties, req_mpc);
                        return beta;
                    }
                }
            } else if (v0 <= a4 + 16) {
                int ea = a4 - mar;
                if (ea >= -256) {
                    int v = shallow_mpc_ab(P, O, ea, ea + 1, d_s, empties, false, tid, nodes);
                    if (stop_flag_.load(std::memory_order_relaxed)) return 0;
                    if (v <= ea) {
                        if (use_tt) tt_store_lockless(idx, P, O, orig_alpha, beta, alpha, -1, empties, req_mpc);
                        return alpha;
                    }
                }
            }
        }

        int best = -SCORE_INF;
        int best_m = -1;

        if (empties <= 6) {
            uint32_t qp = quadrant_parity(~(P | O));
            int sqs[16], prios[16], n = 0;
            uint64_t m = moves;
            while (m) {
                int sq = ctz64(m); m &= m - 1;
                sqs[n] = sq;
                prios[n] = ((qp & (1u << sq_quadrant(sq))) ? 64 : 0) + sq_static_prio(sq);
                n++;
            }
            for (int i = 0; i < n; ++i) {
                int bi = i;
                for (int j = i + 1; j < n; ++j) if (prios[j] > prios[bi]) bi = j;
                std::swap(sqs[i], sqs[bi]);
                std::swap(prios[i], prios[bi]);
                int sq = sqs[i];
                uint64_t f = calc_flip(P, O, sq);
                int v = -negamax(O ^ f, P | f | (1ULL << sq), -beta, -alpha, empties - 1, false, tid, nodes);
                if (stop_flag_.load(std::memory_order_relaxed)) return 0;
                if (v > best) { best = v; best_m = sq; }
                if (v > alpha) alpha = v;
                if (alpha >= beta) break;
            }
            return best;
        }

        struct Cand { int sq; uint64_t nP, nO; int prio; };
        Cand cands[32];
        int n = 0;
        uint32_t qp = quadrant_parity(~(P | O));
        const bool do_etc = (empties >= 10);
        const bool do_pat = (orderer_ != nullptr && empties >= 11);
        uint64_t m = moves;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            uint64_t f = calc_flip(P, O, sq);
            uint64_t nP = O ^ f;
            uint64_t nO = P | f | (1ULL << sq);

            if (do_etc) {
                size_t cidx;
                int cl, cu, cm;
                if (tt_probe_lockless(nP, nO, cidx, cl, cu, cm, req_mpc)) {
                    int child_lb_for_me = -cu;
                    if (child_lb_for_me >= beta) {
                        tt_store_lockless(idx, P, O, orig_alpha, beta, child_lb_for_me, sq, empties, req_mpc);
                        return child_lb_for_me;
                    }
                }
            }

            int pr;
            if (sq == tt_move) {
                pr = 200000;
            } else {
                uint64_t om = legal_moves(nP, nO);
                int opp_mob = popcnt64(om);
                int opp_cor = popcnt64(om & CORNERS_MASK);
                pr = -opp_mob * 32 - opp_cor * 48 + sq_static_prio(sq)
                   + ((qp & (1u << sq_quadrant(sq))) ? 36 : 0);
                if (do_pat) {
                    pr -= orderer_->score_fast(nP, nO) * 2;
                }
                if (tid > 0 && empties >= 11) {
                    pr += (int)(((uint32_t)(tid * 37 + sq * 13) & 15u) - 8);
                }
            }
            cands[n++] = {sq, nP, nO, pr};
        }

        const bool is_nws = (alpha + 1 >= beta);
        for (int i = 0; i < n; ++i) {
            int bi = i;
            for (int j = i + 1; j < n; ++j) if (cands[j].prio > cands[bi].prio) bi = j;
            if (bi != i) std::swap(cands[i], cands[bi]);

            int v;
            if (i == 0 || is_nws) {
                v = -negamax(cands[i].nP, cands[i].nO, -beta, -alpha, empties - 1, false, tid, nodes);
            } else {
                v = -negamax(cands[i].nP, cands[i].nO, -alpha - 1, -alpha, empties - 1, false, tid, nodes);
                if (!stop_flag_.load(std::memory_order_relaxed) && v > alpha && v < beta) {
                    v = -negamax(cands[i].nP, cands[i].nO, -beta, -alpha, empties - 1, false, tid, nodes);
                }
            }
            if (stop_flag_.load(std::memory_order_relaxed)) return 0;
            if (v > best) {
                best = v;
                best_m = cands[i].sq;
            }
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }

        if (use_tt && !stop_flag_.load(std::memory_order_relaxed)) {
            tt_store_lockless(idx, P, O, orig_alpha, beta, best, best_m, empties, req_mpc);
        }
        return best;
    }

    struct SharedJob {
        uint64_t P = 0, O = 0;
        int alpha = -64, beta = 64, empties = 0, hint_move = -1;
    };

    void start_workers() {
        int n_helpers = num_threads_ - 1;
        if (n_helpers <= 0) return;
        helper_nodes_.resize(n_helpers, 0);
        workers_.reserve(n_helpers);
        for (int i = 0; i < n_helpers; ++i) {
            workers_.emplace_back([this, tid = i + 1]() {
                uint64_t seen_epoch = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_start_.wait(lk, [&]() {
                            return shutdown_ || job_epoch_ > seen_epoch;
                        });
                        if (shutdown_) return;
                        seen_epoch = job_epoch_;
                    }
                    uint64_t ln = 0;
                    int bm = -1;
                    int v = solve_root_window(
                        job_.P, job_.O, job_.alpha, job_.beta, job_.empties,
                        job_.hint_move, tid, ln, bm
                    );
                    helper_nodes_[tid - 1] = ln;
                    if (!stop_flag_.load(std::memory_order_relaxed)) {
                        if (v >= job_.beta || v <= job_.alpha) {
                            bool expected = false;
                            if (window_done_.compare_exchange_strong(expected, true)) {
                                window_result_ = v;
                                window_move_ = bm;
                                stop_flag_.store(true, std::memory_order_relaxed);
                            }
                        }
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
        {
            std::lock_guard<std::mutex> lk(mtx_);
            shutdown_ = true;
            cv_start_.notify_all();
        }
        for (auto& w : workers_) if (w.joinable()) w.join();
        workers_.clear();
    }

    int run_parallel_window(uint64_t P, uint64_t O, int alpha, int beta, int empties,
                            int hint_move, uint64_t& total_nodes, int& out_best_move) {
        int n_helpers = (int)workers_.size();
        if (n_helpers <= 0) {
            return solve_root_window(P, O, alpha, beta, empties, hint_move, 0, total_nodes, out_best_move);
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            job_ = {P, O, alpha, beta, empties, hint_move};
            window_done_.store(false, std::memory_order_relaxed);
            window_result_ = 0;
            window_move_ = hint_move;
            stop_flag_.store(false, std::memory_order_relaxed);
            active_helpers_.store(n_helpers, std::memory_order_relaxed);
            job_epoch_++;
        }
        cv_start_.notify_all();

        uint64_t main_nodes = 0;
        int main_move = hint_move;
        int main_v = solve_root_window(P, O, alpha, beta, empties, hint_move, 0, main_nodes, main_move);

        bool main_finished_clean = !stop_flag_.load(std::memory_order_relaxed);
        bool expected = false;
        if (main_finished_clean && window_done_.compare_exchange_strong(expected, true)) {
            window_result_ = main_v;
            window_move_ = main_move;
        }
        stop_flag_.store(true, std::memory_order_relaxed);

        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return active_helpers_.load(std::memory_order_acquire) == 0; });
        }

        total_nodes += main_nodes;
        for (int i = 0; i < n_helpers; ++i) total_nodes += helper_nodes_[i];

        if (window_done_.load(std::memory_order_relaxed)) {
            stop_flag_.store(false, std::memory_order_relaxed);
            out_best_move = window_move_;
            return window_result_;
        }
        return main_v;
    }

    int num_threads_ = 16;
    int cur_mpc_lvl_ = 7;
    const IPatternOrdererV4* orderer_ = nullptr;
    std::unique_ptr<TTBucket[]> tt_;
    size_t tt_size_ = 0;
    uint64_t tt_mask_ = 0;
    uint8_t gen_ = 1;
    std::chrono::steady_clock::time_point deadline_;
    std::atomic<bool> stop_flag_{false};

    std::vector<std::thread> workers_;
    std::vector<uint64_t> helper_nodes_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    SharedJob job_;
    uint64_t job_epoch_ = 0;
    bool shutdown_ = false;
    std::atomic<int> active_helpers_{0};
    std::atomic<bool> window_done_{false};
    int window_result_ = 0;
    int window_move_ = -1;
};

} // namespace othello_v4
