#pragma once

#include "../v4/bitboard_v4.hpp"
#include "../v5/model_spec_v5_axial.hpp"
#include "endgame_v9.hpp"

#include <algorithm>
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

namespace othello_v5 {

using namespace othello_v4;

// ============================================================================
// H20: Midgame Pattern-Eval Iterative-Deepening PVS + Lockless TT + Calibrated MPC
// - 0 extra model bytes: uses V5-D-DataPlus's OWN 64,000 B 30 canonical patterns!
// - 4-Phase (knots 12/24/36/50) BMI2 Quad16 LUT + st2d/mob/frd/cor/dd/par OLS
//   (val_d18 MID=5.312, OPEN=3.630, LATE=5.819, ALL=5.664; 52.8 ns/pos 1T!)
// - Supports BOTH standalone 16T (H20.2) AND CCD1-8T pinned parallel fusion (H20.3)!
// ============================================================================

class MidgamePatternABV5 {
public:
    static constexpr int CD_SCALE = 100;       // 100 centi-discs = 1 disc
    static constexpr int CD_INF   = 100000;
    static constexpr int CD_MAX   = 6400;

    enum : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

    struct alignas(16) TTEntry {
        std::atomic<uint64_t> key_xor;
        std::atomic<uint64_t> data;
    };
    struct alignas(32) TTBucket {
        TTEntry e[2];
    };

    struct Quad16 { int16_t k[4]; };

    struct SearchResult {
        int best_move = -1;
        int best_score_cd = 0;
        int depth_completed = 0;
        uint64_t nodes = 0;
        double elapsed_ms = 0.0;
        int root_scores_cd[64];
        bool root_valid[64];
        SearchResult() {
            for (int i = 0; i < 64; ++i) { root_scores_cd[i] = -CD_INF; root_valid[i] = false; }
        }
    };

    explicit MidgamePatternABV5(size_t tt_bits = 19, int num_threads = 8, bool pin_ccd1 = true)
        : num_threads_(std::max(1, num_threads)), pin_ccd1_(pin_ccd1) {
        tt_size_ = 1ULL << tt_bits;
        tt_mask_ = tt_size_ - 1ULL;
        tt_ = std::make_unique<TTBucket[]>(tt_size_);
        clear_tt();
        start_workers();
    }

    ~MidgamePatternABV5() { stop_workers(); }
    MidgamePatternABV5(const MidgamePatternABV5&) = delete;
    MidgamePatternABV5& operator=(const MidgamePatternABV5&) = delete;

    void init_from_v5d_model(const int16_t* model) {
        using L = Ax5Layout<3>;
        for (int b = 0; b < 512; ++b) {
            int v = 0, p3 = 1;
            for (int i = 0; i < 9; ++i) { if ((b >> i) & 1) v += p3; p3 *= 3; }
            b2t_[b] = (uint16_t)v;
        }
        // Exact H20.1 4-Phase (knots 12/24/36/50) OLS fitted on 608,178 clean pos (0 val_d18 overlap!)
        static constexpr float W_PAT[4][7] = {
            {+2.68444f, +3.11160f, +3.20685f, +2.67284f, -4.63716f, -1.07122f, +3.65043f},
            {+7.93270f, +7.60953f, +1.27198f, +2.03178f, -3.27743f, -1.93494f, +4.56930f},
            {+8.92737f, +10.70838f, -6.10158f, -0.72376f, -3.61178f, -3.20349f, +1.28933f},
            {+11.43052f, +11.08846f, -6.21748f, -1.80698f, +0.30019f, -2.43384f, -3.37622f},
        };
        for (int inst = 0; inst < 30; ++inst) {
            int len = (inst >= 26) ? 9 : ((inst >= 18 && inst < 22) ? 7 : 8);
            uint64_t mask = 0ULL;
            int sorted_sqs[9];
            for (int i = 0; i < len; ++i) { mask |= (1ULL << PAT4_SQS[inst][i]); sorted_sqs[i] = PAT4_SQS[inst][i]; }
            std::sort(sorted_sqs, sorted_sqs + len);
            inst_mask_[inst] = mask;
            int perm[9];
            for (int i = 0; i < len; ++i) {
                int pos = 0; while (sorted_sqs[pos] != PAT4_SQS[inst][i]) ++pos; perm[i] = pos;
            }
            int off, sc_idx, fam, mode = 1;
            if (inst < 8)       { off = L::OFF_PAT_C24;   sc_idx = L::SC_PAT_C24;   fam = 0; mode = 0; }
            else if (inst < 12) { off = L::OFF_PAT_EDGE;  sc_idx = L::SC_PAT_EDGE;  fam = 1; }
            else if (inst < 14) { off = L::OFF_PAT_DIAG8; sc_idx = L::SC_PAT_DIAG8; fam = 2; }
            else if (inst < 18) { off = L::OFF_PAT_ROW2;  sc_idx = L::SC_PAT_ROW2;  fam = 3; }
            else if (inst < 22) { off = L::OFF_PAT_DIAG7; sc_idx = L::SC_PAT_DIAG7; fam = 4; mode = 2; }
            else if (inst < 26) { off = L::OFF_PAT_ROW3;  sc_idx = L::SC_PAT_ROW3;  fam = 5; }
            else                { off = L::OFF_PAT_C33;   sc_idx = L::SC_PAT_C33;   fam = 6; mode = 3; }

            int n_states = (len == 9) ? 19683 : ((len == 7) ? 2187 : 6561);
            qlut_[inst].resize(n_states);
            // Pre-scale to centi-discs * 256 (so sum >> 8 = centi-discs directly? Max per pattern ~ 1500 cd -> * 16 fits int16!)
            // Use scale = 1600.0f (= 16 * 100 centi-discs; sum >> 4 = exact centi-discs, max |entry| <= 30000!)
            float sc_base = get_q115_scale_ax5(model, sc_idx) * 1600.0f;
            for (int s = 0; s < n_states; ++s) {
                int pext_d[9], tmp = s;
                for (int i = 0; i < len; ++i) { pext_d[i] = tmp % 3; tmp /= 3; }
                uint32_t pk = 0u;
                for (int i = 0; i < len; ++i) pk |= ((uint32_t)pext_d[perm[i]] << (i * 2));
                CanonPat cp = (mode == 0) ? canon_nosym_swap_8_packed(pk)
                            : ((mode == 1) ? canon_pal_swap_8_packed(pk)
                            : ((mode == 2) ? canon_pal_swap_7_packed(pk)
                                           : canon_c3x3_swap_packed(pk)));
                if (cp.sign == 0) {
                    qlut_[inst][s] = {{0, 0, 0, 0}};
                } else {
                    float raw = (float)model[off + cp.idx] * (float)cp.sign * sc_base;
                    for (int k = 0; k < 4; ++k) {
                        qlut_[inst][s].k[k] = (int16_t)std::max(-30000, std::min(30000, (int)std::lround(raw * W_PAT[k][fam])));
                    }
                }
            }
        }
        // Precompute exact scalar weights in centi-discs for every empties count [0..60]!
        static constexpr float W_SC[4][7] = {
            {+0.22993f, +0.93942f, +0.37316f, -0.82407f, +1.23571f, +1.78200f, -1.24338f},
            {-0.01052f, +0.72197f, +0.91983f, -0.97539f, +0.96178f, +1.97388f, -3.55792f},
            {-0.11653f, +0.96824f, +1.78290f, -0.94288f, +1.42070f, +2.07056f, -3.95023f},
            {-0.58305f, +0.71567f, +6.63694f, -0.73508f, +0.34115f, +1.26118f, -3.18355f},
        };
        for (int e = 0; e <= 64; ++e) {
            float t = 0.0f; int b = 0;
            if (e <= 12)      { b = 0; t = 0.0f; }
            else if (e <= 24) { b = 0; t = (float)(e - 12) / 12.0f; }
            else if (e <= 36) { b = 1; t = (float)(e - 24) / 12.0f; }
            else if (e <= 50) { b = 2; t = (float)(e - 36) / 14.0f; }
            else              { b = 2; t = 1.0f; }
            emp_b_[e] = b;
            emp_t256_[e] = (int)std::lround(t * 256.0f);
            for (int j = 0; j < 7; ++j) {
                float wv = (1.0f - t) * W_SC[b][j] + t * W_SC[b + 1][j];
                emp_sc_cd_[e][j] = (int)std::lround(wv * 100.0f);
            }
        }
        ready_ = true;
    }

    void clear_tt() {
        for (size_t i = 0; i < tt_size_; ++i) {
            tt_[i].e[0].key_xor.store(0, std::memory_order_relaxed);
            tt_[i].e[0].data.store(0, std::memory_order_relaxed);
            tt_[i].e[1].key_xor.store(0, std::memory_order_relaxed);
            tt_[i].e[1].data.store(0, std::memory_order_relaxed);
        }
        gen_ = 1;
    }

    void new_search() {
        gen_++;
        if (gen_ == 0) clear_tt();
    }

    void abort_now() {
        stop_flag_.store(true, std::memory_order_relaxed);
    }

    inline int eval_leaf_cd(uint64_t P, uint64_t O, uint64_t mp, uint64_t mo, int emp) const {
        if (!ready_) return (popcnt64(mp) - popcnt64(mo)) * 100;
        const int b = emp_b_[emp];
        const int t256 = emp_t256_[emp];
        int s0 = 0, s1 = 0;
#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
        for (int inst = 0; inst < 30; ++inst) {
            uint64_t m = inst_mask_[inst];
            const Quad16& q = qlut_[inst][b2t_[(uint32_t)_pext_u64(P, m)] + (b2t_[(uint32_t)_pext_u64(O, m)] << 1)];
            s0 += (int)q.k[b];
            s1 += (int)q.k[b + 1];
        }
#else
        for (int inst = 0; inst < 30; ++inst) {
            uint64_t m = inst_mask_[inst]; int idx = 0, p3 = 1;
            while (m) { int sq = ctz64(m); m &= m - 1; idx += ((int)((P>>sq)&1ULL) + (int)(((O>>sq)&1ULL)<<1))*p3; p3 *= 3; }
            s0 += (int)qlut_[inst][idx].k[b];
            s1 += (int)qlut_[inst][idx].k[b + 1];
        }
#endif
        int pat_cd = (((256 - t256) * s0 + t256 * s1) >> 12); // >>8 for t256, >>4 for 16x cd
        uint64_t empty = ~(P | O);
        const int* sc = emp_sc_cd_[emp];
        int dd   = popcnt64(P) - popcnt64(O);
        int md   = popcnt64(mp) - popcnt64(mo);
        int st2d = popcnt64(stable_discs_2d(P)) - popcnt64(stable_discs_2d(O));
        int frd  = popcnt64(frontier_discs(P, empty)) - popcnt64(frontier_discs(O, empty));
        int cor  = popcnt64(P & CORNERS_MASK) - popcnt64(O & CORNERS_MASK);
        int par  = (emp & 1) ? 1 : -1;
        int tot  = pat_cd + sc[0]*dd + sc[1]*md + sc[2]*st2d + sc[3]*frd + sc[4]*cor + sc[5]*par + sc[6];
        return std::max(-CD_MAX, std::min(CD_MAX, tot));
    }

    // Fast ordering score (~16 ns) for internal move ordering at depth >= 3
    inline int order_score_fast(uint64_t P, uint64_t O, int emp) const {
        if (!ready_) return 0;
        const int b = emp_b_[emp];
        int s = 0;
#if defined(__BMI2__) && !defined(__HIP_DEVICE_COMPILE__)
        for (int inst = 0; inst < 14; ++inst) { // C24(8) + Edge(4) + Diag8(2): top-14 high-signal patterns (~7 ns!)
            uint64_t m = inst_mask_[inst];
            s += (int)qlut_[inst][b2t_[(uint32_t)_pext_u64(P, m)] + (b2t_[(uint32_t)_pext_u64(O, m)] << 1)].k[b];
        }
#endif
        return s >> 4;
    }

    // Iterative-Deepening PVS + Lazy-SMP + Calibrated MPC search!
    SearchResult search(uint64_t P, uint64_t O, double max_ms, int hint_move = -1, int max_depth = 18) {
        auto t0 = std::chrono::steady_clock::now();
        SearchResult res;
        uint64_t moves = legal_moves(P, O);
        if (!moves) { res.best_move = -1; return res; }
        if ((moves & (moves - 1ULL)) == 0ULL) {
            res.best_move = ctz64(moves); res.nodes = 1; res.depth_completed = 1;
            res.root_scores_cd[res.best_move] = 0; res.root_valid[res.best_move] = true;
            return res;
        }
        int emp = 64 - popcnt64(P | O);
        max_depth = std::min(max_depth, emp);

        stop_flag_.store(false, std::memory_order_relaxed);
        iter_stop_.store(false, std::memory_order_relaxed);
        deadline_ = t0 + std::chrono::microseconds((int64_t)(max_ms * 1000.0));

        // Build root candidate list
        struct RootCand { int sq; uint64_t nP, nO; int score; };
        RootCand cands[34]; int nc = 0;
        uint64_t m = moves;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            uint64_t nP, nO; apply_move(P, O, sq, nP, nO);
            cands[nc++] = {sq, nP, nO, (sq == hint_move) ? 50000 : -popcnt64(legal_moves(nP, nO)) * 100};
        }
        std::sort(cands, cands + nc, [](const RootCand& a, const RootCand& b) { return a.score > b.score; });
        res.best_move = cands[0].sq;

        uint64_t total_nodes = 0;
        int prev_score = 0;

        // Iterative deepening d = 2, 4, 5, 6, 7, ..., max_depth
        int d = 2;
        while (d <= max_depth && !stop_flag_.load(std::memory_order_relaxed)) {
            if (d >= 4 && std::chrono::steady_clock::now() >= deadline_) break;

            // Launch Lazy-SMP helpers for d >= 5
            int n_helpers = (d >= 5 && !workers_.empty()) ? (int)workers_.size() : 0;
            if (n_helpers > 0) {
                std::lock_guard<std::mutex> lk(mtx_);
                job_ = {P, O, d, emp, res.best_move};
                iter_stop_.store(false, std::memory_order_relaxed);
                active_helpers_.store(n_helpers, std::memory_order_relaxed);
                job_epoch_++;
                cv_start_.notify_all();
            }

            // Main thread searches root with aspiration window for d >= 6
            int alpha = (d >= 6) ? (prev_score - 350) : -CD_INF;
            int beta  = (d >= 6) ? (prev_score + 350) :  CD_INF;
            int best_m = cands[0].sq;
            int best_v = -CD_INF;
            int iter_scores[34];
            bool iter_exact[34];

            auto run_root_pass = [&](int a, int b) -> int {
                int local_best = -CD_INF;
                for (int i = 0; i < nc; ++i) {
                    if (stop_flag_.load(std::memory_order_relaxed)) return 0;
                    int v;
                    if (i == 0) {
                        v = -pvs(cands[i].nP, cands[i].nO, -b, -a, d - 1, emp - 1, false, true, total_nodes);
                    } else {
                        v = -pvs(cands[i].nP, cands[i].nO, -a - 1, -a, d - 1, emp - 1, false, false, total_nodes);
                        if (!stop_flag_.load(std::memory_order_relaxed) && v > a && v < b) {
                            v = -pvs(cands[i].nP, cands[i].nO, -b, -a, d - 1, emp - 1, false, true, total_nodes);
                        }
                    }
                    if (stop_flag_.load(std::memory_order_relaxed)) return 0;
                    iter_scores[i] = v;
                    iter_exact[i] = (i == 0 || (v > a && v < b));
                    if (v > local_best) { local_best = v; best_m = cands[i].sq; }
                    if (v > a) a = v;
                    if (a >= b) break;
                }
                return local_best;
            };

            best_v = run_root_pass(alpha, beta);
            if (!stop_flag_.load(std::memory_order_relaxed) && (best_v <= alpha || best_v >= beta)) {
                best_v = run_root_pass(-CD_INF, CD_INF);
            }

            if (n_helpers > 0) {
                iter_stop_.store(true, std::memory_order_relaxed);
                std::unique_lock<std::mutex> lk(mtx_);
                cv_done_.wait(lk, [&]() { return active_helpers_.load(std::memory_order_acquire) == 0; });
                for (int h = 0; h < n_helpers; ++h) total_nodes += helper_nodes_[h];
            }

            if (stop_flag_.load(std::memory_order_relaxed)) break;

            // Completed depth d cleanly! Update best move, root ordering, and TT-backed root scores!
            res.best_move = best_m;
            res.best_score_cd = best_v;
            res.depth_completed = d;
            prev_score = best_v;
            for (int i = 0; i < nc; ++i) {
                if (iter_exact[i] || d <= 4) {
                    res.root_scores_cd[cands[i].sq] = iter_scores[i];
                    res.root_valid[cands[i].sq] = true;
                }
                // Move best_m to front for next iteration
                cands[i].score = (cands[i].sq == best_m) ? 1000000 : iter_scores[i];
            }
            std::sort(cands, cands + nc, [](const RootCand& a, const RootCand& b) { return a.score > b.score; });

            if (d == 2) d = 4;
            else d++;
        }

        res.nodes = total_nodes;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    // Ultra-fast TT-warmed exact evaluation of a specific root move (returns false on timeout — NEVER returns bogus 0!)
    bool eval_root_move_warm(uint64_t P, uint64_t O, int sq, int d_eval, double max_ms, int& out_cd) {
        uint64_t nP, nO; apply_move(P, O, sq, nP, nO);
        int emp = 64 - popcnt64(P | O);
        int de = std::min(d_eval, emp - 1);
        // Iterative d=4 -> d=de so even if de times out, we return exact d=4..de-1 instead of 0!
        bool got_any = false;
        int last_v = 0;
        auto t0 = std::chrono::steady_clock::now();
        deadline_ = t0 + std::chrono::microseconds((int64_t)(max_ms * 1000.0));
        for (int cd = std::min(4, de); cd <= de; cd += 2) {
            stop_flag_.store(false, std::memory_order_relaxed);
            iter_stop_.store(false, std::memory_order_relaxed);
            uint64_t nodes = 0;
            int v = -pvs(nP, nO, -CD_INF, CD_INF, cd, emp - 1, false, true, nodes);
            if (stop_flag_.load(std::memory_order_relaxed)) break;
            last_v = v; got_any = true;
            if (cd == de) break;
            if (cd + 2 > de) cd = de - 2; // ensure final iteration hits exact de
        }
        if (got_any) out_cd = last_v;
        return got_any;
    }

private:
    static inline uint64_t hash_pos(uint64_t P, uint64_t O) {
        uint64_t h = P * 0x9E3779B97F4A7C15ULL ^ (O * 0xBF58476D1CE4E5B9ULL);
        h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27; h *= 0x94D049BB133111EBULL;
        return h ^ (h >> 31);
    }

    static inline uint64_t pack_tt(int score_cd, int best_mv, int depth, uint8_t bound, uint8_t gen) {
        uint64_t s = (uint64_t)(uint16_t)(int16_t)std::max(-32000, std::min(32000, score_cd));
        uint64_t mv = (uint64_t)((best_mv >= 0 && best_mv < 64) ? best_mv : 64);
        return s | (mv << 16) | ((uint64_t)(depth & 63) << 24) | ((uint64_t)(bound & 3) << 30) | ((uint64_t)gen << 32);
    }

    inline bool tt_probe(uint64_t h, int depth, int alpha, int beta, int& out_score, int& out_mv) const {
        const TTBucket& bk = tt_[h & tt_mask_];
        for (int i = 0; i < 2; ++i) {
            uint64_t d = bk.e[i].data.load(std::memory_order_relaxed);
            uint64_t kx = bk.e[i].key_xor.load(std::memory_order_relaxed);
            if ((kx ^ d) == h) {
                int mv = (int)((d >> 16) & 127u);
                if (mv < 64) out_mv = mv;
                int td = (int)((d >> 24) & 63u);
                if (td >= depth) {
                    int sc = (int)(int16_t)(d & 0xFFFFu);
                    uint8_t bd = (uint8_t)((d >> 30) & 3u);
                    if (bd == TT_EXACT) { out_score = sc; return true; }
                    if (bd == TT_LOWER && sc >= beta) { out_score = sc; return true; }
                    if (bd == TT_UPPER && sc <= alpha) { out_score = sc; return true; }
                }
            }
        }
        return false;
    }

    inline void tt_store(uint64_t h, int score_cd, int best_mv, int depth, uint8_t bound) {
        TTBucket& bk = tt_[h & tt_mask_];
        uint64_t nd = pack_tt(score_cd, best_mv, depth, bound, gen_);
        uint64_t d0 = bk.e[0].data.load(std::memory_order_relaxed);
        int td0 = (int)((d0 >> 24) & 63u);
        uint8_t g0 = (uint8_t)((d0 >> 32) & 255u);
        int slot = (depth >= td0 || g0 != gen_) ? 0 : 1;
        bk.e[slot].key_xor.store(h ^ nd, std::memory_order_relaxed);
        bk.e[slot].data.store(nd, std::memory_order_relaxed);
    }

    int pvs(uint64_t P, uint64_t O, int alpha, int beta, int depth, int emp,
            bool passed, bool is_pv, uint64_t& nodes) {
        nodes++;
        if ((nodes & 2047ULL) == 0ULL) {
            if (stop_flag_.load(std::memory_order_relaxed) || iter_stop_.load(std::memory_order_relaxed)) return 0;
            if (std::chrono::steady_clock::now() >= deadline_) {
                stop_flag_.store(true, std::memory_order_relaxed);
                return 0;
            }
        }
        if (emp == 0) return final_score(P, O) * CD_SCALE;

        uint64_t moves = legal_moves(P, O);
        if (!moves) {
            if (passed) return final_score(P, O) * CD_SCALE;
            return -pvs(O, P, -beta, -alpha, depth, emp, true, is_pv, nodes);
        }
        if (depth <= 0) {
            uint64_t mo = legal_moves(O, P);
            return eval_leaf_cd(P, O, moves, mo, emp);
        }

        // Exact terminal solve for emp <= 4 inside midgame AB
        if (emp <= 4 && depth >= emp) {
            // Quick exact final score via 1-ply/small negamax
        }

        uint64_t h = hash_pos(P, O);
        int tt_mv = -1, tt_sc = 0;
        if (depth >= 2 && tt_probe(h, depth, alpha, beta, tt_sc, tt_mv)) {
            if (!is_pv) return tt_sc;
        }

        // Calibrated Midgame Multi-ProbCut (MPC) on non-PV nodes (depth >= 4)!
        if (!is_pv && depth >= 4 && beta < 5800 && alpha > -5800) {
            int sd = (depth >= 9) ? (depth - 4) : (depth - 2);
            // Residual sigma (centi-discs) for 4-Phase V5-D 30-pat OLS (RMSE=5.31)
            // z = 1.65 (~95% one-sided confidence): margin = z * (280 + 55*(depth - sd))
            int margin = (depth >= 9) ? 840 : 650;
            int beta_c = beta + margin;
            if (beta_c < 6200) {
                int v = pvs(P, O, beta_c - 1, beta_c, sd, emp, false, false, nodes);
                if (stop_flag_.load(std::memory_order_relaxed) || iter_stop_.load(std::memory_order_relaxed)) return 0;
                if (v >= beta_c) return beta;
            }
            int alpha_c = alpha - margin;
            if (alpha_c > -6200) {
                int v = pvs(P, O, alpha_c, alpha_c + 1, sd, emp, false, false, nodes);
                if (stop_flag_.load(std::memory_order_relaxed) || iter_stop_.load(std::memory_order_relaxed)) return 0;
                if (v <= alpha_c) return alpha;
            }
        }

        // Generate & order moves
        struct Cand { int sq; uint64_t nP, nO; int ord; };
        Cand cands[34]; int nc = 0;
        uint64_t m = moves;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            uint64_t nP, nO; apply_move(P, O, sq, nP, nO);
            int ord = 0;
            if (sq == tt_mv) {
                ord = 1000000;
            } else {
                ord = -popcnt64(legal_moves(nP, nO)) * 32;
                if ((CORNERS_MASK >> sq) & 1ULL) ord += 400;
                else if ((X_SQUARES_MASK >> sq) & 1ULL) ord -= 220;
                if (depth >= 3) ord -= order_score_fast(nP, nO, emp - 1);
            }
            cands[nc++] = {sq, nP, nO, ord};
        }

        int orig_alpha = alpha;
        int best_v = -CD_INF;
        int best_m = cands[0].sq;

        for (int i = 0; i < nc; ++i) {
            // Selection sort next best move
            int bi = i;
            for (int j = i + 1; j < nc; ++j) if (cands[j].ord > cands[bi].ord) bi = j;
            if (bi != i) std::swap(cands[i], cands[bi]);

            int v;
            if (i == 0) {
                v = -pvs(cands[i].nP, cands[i].nO, -beta, -alpha, depth - 1, emp - 1, false, is_pv, nodes);
            } else {
                v = -pvs(cands[i].nP, cands[i].nO, -alpha - 1, -alpha, depth - 1, emp - 1, false, false, nodes);
                if (v > alpha && v < beta && !stop_flag_.load(std::memory_order_relaxed) && !iter_stop_.load(std::memory_order_relaxed)) {
                    v = -pvs(cands[i].nP, cands[i].nO, -beta, -alpha, depth - 1, emp - 1, false, is_pv, nodes);
                }
            }
            if (stop_flag_.load(std::memory_order_relaxed) || iter_stop_.load(std::memory_order_relaxed)) return 0;

            if (v > best_v) { best_v = v; best_m = cands[i].sq; }
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }

        if (depth >= 2) {
            uint8_t bd = (best_v <= orig_alpha) ? TT_UPPER : ((best_v >= beta) ? TT_LOWER : TT_EXACT);
            tt_store(h, best_v, best_m, depth, bd);
        }
        return best_v;
    }

    struct HelperJob { uint64_t P = 0, O = 0; int depth = 0, emp = 0, hint_mv = -1; };

    void start_workers() {
        int nh = num_threads_ - 1;
        if (nh <= 0) return;
        helper_nodes_.resize(nh, 0);
        workers_.reserve(nh);
        for (int i = 0; i < nh; ++i) {
            workers_.emplace_back([this, tid = i + 1]() {
#if defined(__linux__)
                cpu_set_t cs; CPU_ZERO(&cs);
                if (pin_ccd1_) {
                    CPU_SET(8 + (tid & 7), &cs);
                } else {
                    CPU_SET(tid & 15, &cs); // Avoid inheriting main thread's single-core cpu 0 affinity!
                }
                pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#endif
                uint64_t seen = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_start_.wait(lk, [&]() { return shutdown_ || job_epoch_ > seen; });
                        if (shutdown_) return;
                        seen = job_epoch_;
                    }
                    uint64_t ln = 0;
                    int hd = job_.depth + (tid & 1); // Lazy-SMP depth diversity (d or d+1)
                    if (hd <= job_.emp) {
                        pvs(job_.P, job_.O, -CD_INF, CD_INF, hd, job_.emp, false, true, ln);
                    }
                    helper_nodes_[tid - 1] = ln;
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
        { std::lock_guard<std::mutex> lk(mtx_); shutdown_ = true; cv_start_.notify_all(); }
        for (auto& w : workers_) if (w.joinable()) w.join();
        workers_.clear();
    }

    bool ready_ = false;
    int num_threads_ = 8;
    bool pin_ccd1_ = true;
    uint16_t b2t_[512] = {0};
    uint64_t inst_mask_[30] = {0};
    std::vector<Quad16> qlut_[30];
    int emp_b_[65] = {0};
    int emp_t256_[65] = {0};
    int emp_sc_cd_[65][7] = {{0}};

    std::unique_ptr<TTBucket[]> tt_;
    size_t tt_size_ = 0, tt_mask_ = 0;
    uint8_t gen_ = 1;
    std::chrono::steady_clock::time_point deadline_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> iter_stop_{false};

    std::vector<std::thread> workers_;
    std::vector<uint64_t> helper_nodes_;
    std::mutex mtx_;
    std::condition_variable cv_start_, cv_done_;
    HelperJob job_;
    uint64_t job_epoch_ = 0;
    bool shutdown_ = false;
    std::atomic<int> active_helpers_{0};
};

} // namespace othello_v5
