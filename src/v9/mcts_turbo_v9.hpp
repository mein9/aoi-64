#pragma once

#include "../v4/bitboard_v4.hpp"
#include "../v6/bitboard_v6.hpp"
#include "endgame_v9.hpp"
#include "midgame_ab_v9.hpp"
#include "leaf_quiesce_v24.hpp"
#include "../v5/eval_lds_v5.hip"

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
#include <algorithm>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

namespace othello_v5 {

using namespace othello_v4;

// ============================================================================
// Othello v5 H4.1: Turbo Shared-Tree Multi-Threaded GPU-WMMA MCTS
// Eliminates all 4 bare-metal bottlenecks found in H4.1 warm-game profiling:
//   1. Flat pre-allocated arena (2.2M nodes) -> ZERO per-move compact_subtree
//      (only compacts when nodes_size_ > compact_threshold = 1.7M).
//   2. Hot/Cold Node Split: 32-byte HotNode (2 siblings/64B cache line!) +
//      16-byte ColdBoard + 2-byte ColdMeta.
//   3. Zero-dup lock-free parallel select: skip already-queued unexpanded
//      children in select_child_atomic, zero atomic RMW on root.in_flight,
//      and keep dup-path VL until end of select pass.
//   4. 64-byte single-cache-line EvalCache storing moves + pre-softmaxed prob_q,
//      written in PARALLEL during PREP_FINISH (bucket-partitioned, zero races)
//      alongside parallel read-only DAG TT probe + lock-free atomic thread dispatch.
// ============================================================================

struct TurboMctsConfigV5 {
    int batch_size = 256;
    int mcts_threads = 4;
    bool use_solver = true;
    int solver_depth = 26;
    int solver_leaf_depth = 8;
    int solver_threads = 16;
    char scheme = 'B';
    float c_puct = 1.35f;
    float fpu_reduction = 0.22f;
    float dyn_fpu = 0.0f;       // H28.3 KataGo Dynamic FPU: 0=off (static fpu_reduction), >0 -> parent_q - dyn_fpu*sqrt(visited_prior_sum)
    int cache_bits = 18;        // H28.3 EvalCache size = 2^cache_bits (18=256K=16MB, 19=512K=32MB in 96MB 3D V-Cache)
    int dag_tt_bits = 16;       // H28.3 DagTT size = 2^dag_tt_bits (16=64K=1.5MB, 19=512K=12MB in 96MB 3D V-Cache)
    float virtual_loss = 1.00f;
    float value_temp = 9.5f;
    float win_weight = 0.38f;
    float alpha_mm = 0.50f;
    float alpha_mm_end = -1.0f; // V22 (Carbon): if >=0, ramp cur_alpha_mm_ from alpha_mm at emp=29 up to alpha_mm_end at emp<=23!
    float root_mm = 0.45f;
    int min_mm_v = 4;           // H8.2 Minimax-Ramp denoising: pure Q_mean for visits < min_mm_v
    int mm_ramp = 32;
    bool lcb_root = false;      // H8.2 LCB root selection (Q_blend - lcb_c / sqrt(visits))
    float lcb_c = 0.50f;
    float pol_temp = 1.00f;
    bool use_dag_tt = true;
    bool adaptive_mm = false;
    int leaf_solve_depth = 0;   // exact shallow solve for MCTS leaves with emp <= leaf_solve_depth
    int mpc_max_depth = 0;      // invoke 16T solve_mpc for emp <= mpc_max_depth (e.g. 24)
    int mpc_min_lvl = 2;        // 1=z1.4, 2=z1.8, 3=z2.3
    int mpc_lvl2_min_emp = 0;   // V20: if >0, enforce strict lvl>=3 for emp < mpc_lvl2_min_emp (e.g. 27 -> lvl3<=26, lvl2>=27!)
    bool mpc_anytime_24 = false; // V46: keep completed lvl=2 anytime floor at emp>=24 instead of discarding on lvl=3 timeout
    bool mpc_anytime_23 = false; // V62 (#668 P1): extend anytime lvl=2 floor + <=4d loss bracket to emp=23..24
    float mpc_cap_frac = 0.0f;   // V46: cap solve_mpc time slice at emp=25..28 (e.g. 0.55) so MCTS never gets starved on timeout
    float mpc_cap24_frac = 0.0f; // V62 (#668 P2): cap solve_mpc slice at emp=23..24 when rem_ms<38ms (e.g. 0.72 -> ~10.6ms fallback)
    bool tt_soft_seed = false;   // V62 (#668 P2): soft-seed MCTS ply-1 from partial TT brackets/UBs + <2ms emp<=24 TT fallback
    bool exact_boost = false;   // boosted emp 19..22 time weights + lower exact ms thresholds
    int k_sib = 1;              // H6.2 Unbiased Sibling-Bundle MCTS: 1=off, 2..4=bundle up to K_sib-1 siblings
    float sib_pmin = 0.04f;     // min prior for bundled unexpanded sibling
    int sib_max_v = 0;          // H7.2 Gated Sibling-Bundle: 0=ungated, >0=bundle only if parent.visits < sib_max_v
    bool h71_clock = false;     // H7.1 rebalanced clock (emp 19..25 boost + 0%-solver 0.94x reclaim)
    bool h82_clock = false;     // H8.2 clock recovery (0.84x -> 0.94-0.96x, +35ms into emp 18..28!)
    bool h91_clock = false;     // H9.1 clock recovery: preserves H71 weights, removes double-clock-tax -> 0.94-0.96x!
    bool h11_clock = false;     // H11.3 clock rebalance: funnels unspent 11-21% clock into emp 23..42 -> 0.93-0.96x!
    bool h19_clock = false;     // H19.1 clock: +70% open_52_40 weight & fixes 0%-solver d20 clock (72% -> 94%!)
    bool h25_clock = false;     // H25.2b Aoi-64 v6 phase-matched clock (+230ms into early_mid+transition -> 0.93-0.96x!)
    bool s3_clock = false;      // S3.1 Reclaims ~90ms from fast S2 emp<=20 solver into emp=23..38 -> 93-96% d20 clock!
    bool hetero_23_24 = false;  // S3.1 16T YBWC emp<=22 + parallel CCD0-8T+GPU || CCD1-8T YBWC on emp=23..24!
    bool mpc3_cap = false;      // S3.1 Stop immediately upon MPC3 (z=2.50) at emp>=22 instead of widening to EXACT
    bool pref_deep = false;     // S3.2 Broaden Zero-VL prefetch to depth-2 grandchildren so B_tot hits ~340-384!
    bool gpu_root_end = false;  // H25.2a 0.205ms GPU root policy ordering + v_root aspiration for emp 15..MPC_DEPTH
    bool fix_arena = false;     // H25.2 fix: 12M arena / 8M compact threshold + no 0.1ms abort on 100% cache-hit batches
    bool direct_exact_20 = false; // H9.1(c): run DIRECT EXACT solve() for emp <= 20 (budget >= 10ms)
    int prefetch_b = 0;         // H9.2 Zero-VL Speculative Cache-Prefetch target B_tot (0=off, 256/512)
    float prefetch_pmin = 0.03f; // min prior for zero-VL speculative prefetch sibling
    int pref_chain = 0;         // V65 (#709): Zero-VL Cache-Hit Lookahead Prefetch (0=off, 1=top-2 children of nexp hits + prio-sorted sib/uncle, 2=top-3)
    int sel_threads = 0;        // H11.2: 0=mcts_threads, 1=Zero-Atomic 1T SELECT, 2/4=CCD0-pinned SELECT
    bool pin_ccd0 = false;      // H11.2: pin MCTS workers to Ryzen 7945HX3D 96MB 3D V-Cache CCD0 cores 0..7!
    bool use_d4_tta_root = false; // H7.2 8x D4-TTA Root + Ply-1 seeding (~70us/mv)
    bool use_d4_leaf_rand = false; // H7.2 Random D4 orientation per MCTS leaf (0 extra evals!)
    bool audit_root = false;       // H17.1 Optional zero-overhead root child dump for blunder autopsy
    bool fix_end_clock = false;    // H17.2 Reserve 3.5ms endgame floor & never skip exact solve on emp<=14!
    bool hetero_overlap = false;   // H17.2(b) True CCD0-8T+GPU || CCD1-8T overlap on emp=19..24!
    bool pure_maxv = false;        // H17.1 Counterfactual test: pure max_visits root selection (keep alpha_mm=0.50!)
    int mm_mode = 0;               // H18.1: 0=old(v>=2), 1=PropGate, 2=Damped0.70, 3=Damped0.50, 4=SoftMM(tau=0.08)
    int mm_min_v = 2;              // H19.1: O(1) fast-path min child visits for mm_mode==0 (default 2, test 8!)
    bool midab_only = false;       // H20.2: Standalone midgame Pattern-AB+MPC (16T or 8T) + 16T exact/MPC at emp<=22
    int midab_threads = 8;         // H20.2/3: threads for MidgamePatternABV5 (16 standalone, 8 CCD1 fusion)
    bool h20_fuse = false;         // H20.3: Simultaneous CCD0-8T+GPU MCTS || CCD1-8T Midgame Pattern-AB!
    float h20_veto_d = 0.0f;       // H20.3(a): Tactical veto threshold in discs (e.g. 5.0 or 8.0, d>=8)
    float h20_fuse_w = 0.0f;       // H20.3(b): Root score fusion weight w on V_ab (e.g. 0.35, 0.50, 0.65)
    bool v9_clock = true;          // V9: discount emp 19..20 in w_rem ONLY when emp>=25 (reclaims 117ms without starving end!)
    bool dyn_clock = true;         // V9: Easy-Move early stop (runaways) + Knife-Edge panic extension (close roots)
    bool two_pass_collect = true;  // V9: 2-pass T_wait batch-fill (expand cache hits inline -> B_real 94->135+)
    bool gpu_root_tta = true;      // V9: 8x D4-TTA root + all K child values in 1 0.20ms launch for YBWC ordering
    int solver_pin_mode = 1;       // V9: 0=none, 1=ccd0_16t (0..7,16..23), 2=phys_16t (0..15)
    int v9_term_scale = 2;         // V9 (Carbon): 0=v7 legacy, 1=scale-matched, 2=win-dominant +-0.66+0.34*tanh(0.10*d)
    float root_min_v_frac = 0.80f; // V9 (Carbon): prevent noisy lower-visit Q override at root
    float mm_damp = 0.75f;         // V9 (Carbon): O(1) damped minimax inside mm_mode==0 (kills 0.000 fixed point at 0 us cost!)
    int smab_depth = 0;            // Pillar B: Subtree-Mean Alpha-Beta depth at root selection (0=off, 5..6=on)
    int smab_vmin = 96;            // Pillar B: min visits for denoised subtree leaf in Subtree-Mean AB
    float smab_w = 1.0f;           // Pillar B: blend weight on Subtree-Mean AB score vs Q_blend at root
    int smab_feed = 0;             // Pillar B+: T_wait-hidden periodic SMAB refresh into plies 1..3 mm_val (every N batches, 0=off)
    int rsh_k = 0;                 // Pillar B: 55% mid-budget Root Sequential Halving top-K contenders (0=off, 3..4=on)
    bool oneply = false;           // V10/V22: On-GPU 1-Ply All-Child Expansion (lights up 64/64 RX 9070 XT CUs!)
    float oneply_lam = 0.70f;      // V10/V22: blend weight between parent eval and 1-ply Soft-Minimax q_1ply
    float oneply_beta = 0.25f;     // V10/V22: 1-ply value-verified prior weight log(pi0) + beta * (d_k - d_max)
    bool oneply_seed = true;       // V10/V22: pre-seed all K expanded children with real GPU value (0 FPU blindfold!)
    float oneply_mm = 0.88f;       // V22 (Carbon Bug #1 fix): Soft-Minimax mix mm*max_k q_k + (1-mm)*softmax_q
    float oneply_tau = 0.10f;      // V22 (Carbon Bug #1 fix): Boltzmann Soft-Minimax temperature in value space
    int oneply_bpol = 0;           // V22 (Carbon Bug #4 fix): parent batch cap when oneply=1 (0=batch_size, e.g. 68 -> B_tot~512!)
    int ccd1_leaf_depth = 0;       // V10 Step 2B: Async CCD1-8T exact-leaf daemon max empties (0=off, 12..13=on)
    bool v11_clock = false;        // V11 Phase 1: Autopsy-driven transition clock (reclaims emp 56..35 -> emp 28..19!)
    int nh_seed_plies = 0;         // V11 Phase 2: GPU-seeded top-K-ply NeuralHintTT before 16T YBWC solve_mpc (0=off, 3..5=on)
    int exact_leaf_6 = 0;          // V11 (Carbon): Lock-free same-CCD exact solve for emp <= exact_leaf_6 (0=off, 6=on)
    float smab_prior = 0.0f;       // V11 (Carbon): Prior-logit off-policy guard in SMAB/RSH (e.g. 0.025)
    bool ab_mcts = false;          // V12: 64-CU B=512 2-Ply Alpha-Beta Frame + 8T Zero-Atomic Disjoint MCTS!
    int ab_batch = 512;            // V12: target batch size for 64-CU AB-MCTS (default 512)
    bool v15_clock = false;        // V15: Egaroucid-matched emp=27..20 endgame-dominant clock (reclaims emp=56..35 -> 26..20!)
    bool v15_endmcts = false;      // V15 (Carbon Rank #3): Phase-gated Solver-MCTS (leaf<=7 exact + MM ramp ONLY for root_emp<=29!)
    int hetero_lo = 24;            // V16: Heterogeneous CCD0+GPU MCTS || CCD1-8T V15 solve_mpc min empties (when hetero_hi >= hetero_lo)
    int hetero_hi = 0;             // V16: Heterogeneous max empties (0=off, 27=on for emp=24..27 -> ZERO 6ms panic MCTS!)
    bool hetero_tta = false;       // V17: 0.18ms 8x D4-TTA root+all-children seeding for ccd1_solver_ + zero-waste MCTS reuse
    int hetero_nh = 0;             // V17: Seed ccd1_solver_ NeuralHintTT (0=off, 1=free ply0+1 from TTA, 2=+1-launch ply2 beam)
    int solver_nh = 0;             // V17: Free ply0+1 NeuralHintTT seeding for 16T solver_ from its 8x D4-TTA launch (0=off, 1=on)
    float solver_frac = 0.0f;      // V17: Budget fraction for 16T sequential solve_mpc at emp>=25 (0=legacy 0.84, e.g. 0.65)
    bool hetero_tt_fb = false;     // V17: Live lockless CCD1->MCTS + 16T-timeout TT-bound root pruning & veto (requires-guarded)
    int v17_clock = 0;             // V17: 0=off, 1=Gate1(38.28%), 2=V17.4 hard-22ms-endgame-reserve clock (zero emp<=22 starvation!)
    double mid_boost = 1.0;        // V17.4: true mid_boost passed into V17_CLOCK>=2 so real_rem - 22ms reserve is strictly enforced!
    int fast_leaf_exact = 0;       // V17: Pre-GPU parallel inline exact solve in SELECT for emp<=fast_leaf_exact when root_emp<=30
    float smab_minv_frac = -1.0f;  // V17: SMAB root min_v_cut fraction (<0=legacy root_min_v_frac, e.g. 0.08 w/ mild LCB guard)
    int fast_mcts = 0;             // V19/V20: 1=coalesced mm_val, 2=+Ply-2 ParBackup, 3=+Ply-3 ParBackup+ZeroMissPrepass+L1LUT
    int pipe_slots = 2;            // V61/G64: K-slot GPU ring-buffer pipelining (2..4, default 2 = best VL freshness; 3..4 experimental)
    int pipe_min_v = 512;          // V61 Track C: auto-gate K=2 until root.visits >= pipe_min_v (0 extra VL staleness on fresh roots!)
    int tt_seed_mcts = 0;          // V20: soft-seed MCTS ply-1 children with K visits from timed-out solver exact TT entries (0=off, e.g. 8)
    int topk_verify = 0;           // V21: Top-K MCTS-filtered 16T solve_mpc verification at emp=topk_lo..topk_hi (0=off, e.g. 3)
    int topk_lo = 28;              // V21: min empties for Top-K solve_mpc verify
    int topk_hi = 30;              // V21: max empties for Top-K solve_mpc verify
    float topk_mcts_frac = 0.48f;  // V21: MCTS time fraction before Top-K 16T solve_mpc verify
    int topk_lvl = 2;              // V21: min MPC level for Top-K verify (default 2)
    bool gpu_pvs = false;          // V19 Path 2: GPU-Leaf Batched Alpha-Beta / PVS + Calibrated MPC (emp >= 26)
    int gpvs_workers = 7;          // V19: CCD0 CPU workers (+ 1 GPU thread = 8 CCD0 threads <= 16 cores)
    int gpvs_fibers = 64;          // V19: 48-96 stackless fibers (optimal ABDADA efficiency + 64-CU saturation!)
    int gpvs_batch = 384;          // V19: target val-only GPU batch size
    int gpvs_stage1_k = 2;         // V19: Top-2 children at expected-CUT depth==1 (0us extra GPU cost, 2x fewer Stage-2 trips!)
    bool gpvs_mpc = true;          // V19: Same-parity calibrated MPC (OFF on PV)
    float gpvs_mpc_z_lo = 1.65f;   // V19: d=4..8 MPC z-threshold
    float gpvs_mpc_z_hi = 1.45f;   // V19: d>=9 MPC z-threshold
    float gpvs_ood_clamp = 14.0f;  // V19 Carbon Rule 2: soft-clamp neural eval within +-14 d of eval_eg_full
    float gpvs_soft_tau = 0.0f;    // V19 Carbon Rule 3: optional Boltzmann soft-minimax root guard (0=pure PVS)
    bool gpvs_root_tta = true;     // V19: 0.06ms 8x D4-TTA Value-Only root child ordering
    bool dual_tree = false;        // V23: CCD0(0..7)+CCD1(8..15) Root-Parallel Dual-Tree MCTS sharing one B=256 GPU launch!
    float dual_puct_delta = 0.15f; // V23: c_puct exploration diversity offset for CCD1 peer tree
    bool dual_xcache = true;       // V23b: Zero-atomic cross-tree EvalCache mirroring inside PREP_FINISH (hidden in T_wait!)
    int dual_pref_b = 0;           // V23b: Optional per-tree Zero-VL prefetch batch cap in Dual-Tree (0=off, e.g. 160..192)
    float draw_contempt = 0.0f;    // V24: Root-perspective draw contempt on exact d==0 (-c for root STM, +c for opp STM)
    bool v24_clock = false;        // V24: Intrinsic-Salience Bimodal Fork Clock (0.42x runaway bank + 0.85x fork boost!)
    int v24_clock_min_emp = 44;    // V24: Max empties where V24_CLOCK may early-stop (default 44 -> NEVER starves open_47+!)
    int fork_solve_emp = 0;        // V24: Bimodal-Fork Top-K Terminal MPC max empties (0=off, e.g. 30 for emp=28..30)
    int fork_k = 3;                // V24: Number of top MCTS root contenders passed to solve_fork_mpc (2..4, default 3)
    float fork_z = 1.85f;          // V24: MPC z-threshold for Bimodal-Fork Top-K solve_fork_mpc (default 1.85)
    bool leaf_quiesce = false;     // V24 Rank #3: Idle-CCD1 8T AVX-512 2-Ply Tactical Leaf Quiescence (auto-disabled w/ DUAL_TREE)
    float lq_thresh = 12.0f;       // V24: Minimum |swing| (discs) to trigger tactical blending (in addition to LQ_CORNER_TRAP)
    float lq_w = 0.35f;            // V24: Blend weight toward v_nn + clamp(swing, -24, 24) on triggered tactical leaves
    bool wdl_backup = false;       // V43: Aurel-style 0.98-clamped WDL backup + strict {-1,0,+1} terminals + 5-tier proof pick
    float wdl_w = 0.75f;           // V43: WDL logit weight in wdl_backup leaf utility (default 0.75)
    bool dag_exact = false;        // V53 (#558 R1): Exact-proof + visit-weighted DagTT transposition sharing
    float root_mm_end = -1.0f;     // V53 (#558 R2): Optional emp=29..23 cur_root_mm_ ramp (<0 = legacy frozen root_mm)
    bool dyn_clock_v53 = false;    // V53 (#558 R2): Recalibrated MPC<=22 res_ext (18ms) & WIN_W>=0.50 easy_stop (0.48)
    bool dyn_cpuct = false;        // V53 (#563 HexODE Steal #2): KataGo utility-stdev scaled dynamic cPUCT
    float cpuct_stdev_scale = 0.40f; // V53 (#563): stdev_fac = 1 + scale * (stdev / 0.40 - 1)
    bool kfpu_raw = false;         // V53 (#563 HexODE Steal #2): raw_v-blended KataGo FPU (avg_w=vp^2)
    int ccd_offset = 0;            // Internal: 0=CCD0(cpu 0..7), 8=CCD1(cpu 8..15)
    int arena_cap = 6000000;
    int compact_threshold = 5500000;
};

struct TurboMctsStatsV5 {
    int best_move = -1;
    float score_disc = 0.0f;
    uint64_t nodes = 0;
    uint64_t cache_hits = 0;
    uint64_t tt_hits = 0;
    int gpu_batches = 0;
    int reused_visits = 0;
    double elapsed_ms = 0.0;
    bool exact_solved = false;
    double compact_us = 0.0;
    double collect_us = 0.0;
    double select_us = 0.0;
    double drain_us = 0.0;
    double gpu_wait_us = 0.0;
    double gpu_sub_us = 0.0;
    double finish_us = 0.0;
    double prep_us = 0.0;
    double ins_us = 0.0;
    uint64_t sel_att = 0;
    uint64_t sel_dups = 0;
    uint64_t gpu_leaves = 0;
    uint64_t pref_leaves = 0;
    int pv_depth = 0;
    uint64_t leaf_depth_sum = 0;
    uint64_t leaf_depth_cnt = 0;
    int solver_mpc_lvl = 0; // 0=MCTS, 2=z2.00, 3=z2.45, 7=EXACT
    int ab_depth = 0;
    uint64_t ab_nodes = 0;
    double ab_ms = 0.0;
    bool ab_vetoed = false;
    bool hetero_ran = false;
    bool hetero_solved = false;
    int hetero_tt_pruned = 0;
    bool hetero_tt_veto = false;
    uint64_t fast_ex_leaves = 0;
    struct RootChildStat {
        int sq; int32_t visits; float q_mean; float q_mm; float q_blend; float prior; uint8_t flags; int8_t exact_disc;
    };
    std::vector<RootChildStat> root_children;
};

static inline float fast_expf_tb(float x) {
    if (x < -18.0f) return 0.0f;
    if (x > 18.0f)  x = 18.0f;
    union { uint32_t i; float f; } u;
    u.i = (uint32_t)(12102203.0f * x + 1064866805.0f);
    return u.f;
}

static inline void softmax_tb_fast(const float* __restrict lgs, int n, float max_l, float inv_t, float* __restrict out) {
    float sum_e = 0.0f;
    int k = 0;
#if defined(__AVX2__) && defined(__FMA__)
    if (n >= 8) {
        const __m256 v_max  = _mm256_set1_ps(max_l);
        const __m256 v_invt = _mm256_set1_ps(inv_t);
        const __m256 v_m18  = _mm256_set1_ps(-18.0f);
        const __m256 v_p18  = _mm256_set1_ps(18.0f);
        const __m256 v_c1   = _mm256_set1_ps(12102203.0f);
        const __m256 v_c0   = _mm256_set1_ps(1064866805.0f);
        __m256 v_sum = _mm256_setzero_ps();
        for (; k + 8 <= n; k += 8) {
            __m256 x = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(lgs + k), v_max), v_invt);
            __m256 lt = _mm256_cmp_ps(x, v_m18, _CMP_LT_OQ);
            x = _mm256_min_ps(x, v_p18);
            __m256i ei = _mm256_cvttps_epi32(_mm256_fmadd_ps(x, v_c1, v_c0));
            __m256 e = _mm256_andnot_ps(lt, _mm256_castsi256_ps(ei));
            _mm256_storeu_ps(out + k, e);
            v_sum = _mm256_add_ps(v_sum, e);
        }
        __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(v_sum), _mm256_extractf128_ps(v_sum, 1));
        s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
        sum_e = _mm_cvtss_f32(s128);
    }
#endif
    for (; k < n; ++k) {
        float e = fast_expf_tb((lgs[k] - max_l) * inv_t);
        out[k] = e;
        sum_e += e;
    }
    const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / (float)n);
    int j = 0;
#if defined(__AVX2__) && defined(__FMA__)
    if (n >= 8) {
        const __m256 v_invs = _mm256_set1_ps(inv_s);
        for (; j + 8 <= n; j += 8) {
            _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_loadu_ps(out + j), v_invs));
        }
    }
#endif
    for (; j < n; ++j) out[j] *= inv_s;
}

// Fast Padé [7/6] tanhf: max abs error < 2e-6 across all finite x, ~7 cycles (no libm call!)
static inline float fast_tanhf_tb(float x) {
    if (x >= 4.97f) return 1.0f;
    if (x <= -4.97f) return -1.0f;
    float x2 = x * x;
    float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + 28.0f * x2));
    return num / den;
}

// Single-instruction IEEE-754 float32 sqrt (ZERO errno check, ZERO sqrtf@plt clobber!)
static inline float fast_sqrt_hw(float x) {
#if defined(__SSE__)
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
#else
    return sqrtf(x);
#endif
}

// H7.2 Exact 8-Symmetry D4 Bitboard & Square Transforms (~4 ns/board!)
static inline uint64_t hflip_bb_v5(uint64_t x) {
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    return x;
}

static inline uint64_t transpose_bb_v5(uint64_t x) {
    uint64_t t;
    t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;  x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL; x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL; x ^= t ^ (t << 28);
    return x;
}

static inline uint64_t d4_transform_bb_v5(uint64_t x, int sym) {
    if (sym & 1) x = __builtin_bswap64(x);
    if (sym & 2) x = hflip_bb_v5(x);
    if (sym & 4) x = transpose_bb_v5(x);
    return x;
}

static inline int d4_fwd_sq_v5(int sym, int sq) {
    int r = sq >> 3, c = sq & 7;
    if (sym & 1) r = 7 - r;
    if (sym & 2) c = 7 - c;
    if (sym & 4) { int t = r; r = c; c = t; }
    return (r << 3) | c;
}

static inline float fast_log1pf_tb(float x) {
    float y = 1.0f + x;
    union { float f; uint32_t i; } u = { y };
    float e = (float)((int)(u.i >> 23) - 127);
    u.i = (u.i & 0x007FFFFFu) | 0x3F800000u;
    float m = u.f - 1.0f;
    return 0.69314718f * e + m * (1.0f - m * (0.5f - m * 0.3333333f));
}

static inline uint64_t splitmix64_tb(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// V9 FIX: Independent SplitMix64 on P & O before combining (eliminates 1-in-16 Row-8 collision!)
static inline uint64_t hash_pos_tb(uint64_t P, uint64_t O) {
    uint64_t a = splitmix64_tb(P + 0x9E3779B97F4A7C15ULL);
    uint64_t b = splitmix64_tb(O + 0x517CC1B727220A95ULL);
    return a ^ ((b << 17) | (b >> 47));
}

static inline void advise_hugepages_v5(void* ptr, size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (ptr && bytes >= (1ULL << 20)) (void)madvise(ptr, bytes, MADV_HUGEPAGE);
#else
    (void)ptr; (void)bytes;
#endif
}

// 64-byte single-cache-line EvalCache (131,072..524,288 entries x 64 B in 3D V-Cache!)
// Stores `moves` mask + precomputed FP32 `eval_v` + `sum_q` + uint8 probs -> ZERO legal_moves, ZERO tanhf, ZERO sum_q loop on cache hit!
class TurboEvalCacheV5 {
public:
    struct alignas(64) Entry {
        uint64_t P = 0;
        uint64_t O = 0;
        uint64_t moves = 0;
        float    eval_v = 0.0f;
        uint16_t sum_q = 0;
        uint8_t  n_moves = 0;
        uint8_t  pad = 0;
        uint8_t  prob_q[32] = {0};
    };
    static_assert(sizeof(Entry) == 64, "TurboEvalCacheV5::Entry must be exactly 64 bytes!");

    explicit TurboEvalCacheV5(size_t bits = 17) {
        size_ = 1ULL << bits;
        mask_ = size_ - 1ULL;
        table_ = std::make_unique<Entry[]>(size_);
        advise_hugepages_v5(table_.get(), size_ * sizeof(Entry));
    }

    inline void set_eval_params(float val_temp, float win_w, bool wdl_backup = false, float wdl_w = 0.75f) {
        inv_vtemp_ = 1.0f / std::max(0.1f, val_temp);
        win_w_ = win_w;
        wdl_backup_ = wdl_backup;
        wdl_w_ = wdl_w;
    }

    inline uint64_t mask() const { return mask_; }

    inline void prefetch_hash(uint64_t h) const {
        __builtin_prefetch(&table_[h & mask_], 0, 3);
    }

    inline void prefetch_bucket_w(uint64_t bucket) const {
        __builtin_prefetch(&table_[bucket], 1, 3);
    }

    inline const Entry* probe_ptr_hash(uint64_t h, uint64_t P, uint64_t O) const {
        if ((P | O) == 0ULL) return nullptr;
        const Entry& e = table_[h & mask_];
        if (e.P != P || e.O != O) return nullptr;
        return &e;
    }

    inline const Entry* probe_ptr(uint64_t P, uint64_t O) const {
        if ((P | O) == 0ULL) return nullptr;
        const Entry& e = table_[hash_pos_tb(P, O) & mask_];
        if (e.P != P || e.O != O) return nullptr;
        return &e;
    }

    inline void store_bucket_ev(uint64_t bucket, uint64_t P, uint64_t O, uint64_t moves,
                                int n_moves, float eval_v, const float* priors) {
        if ((P | O) == 0ULL || n_moves > 32) return;
        Entry& e = table_[bucket];
        e.P = P;
        e.O = O;
        e.moves = moves;
        e.eval_v = eval_v;
        e.n_moves = (uint8_t)n_moves;
        uint32_t sq = 0;
        int k = 0;
#if defined(__AVX2__) && defined(__FMA__)
        if (n_moves >= 8) {
            const __m256 v_255  = _mm256_set1_ps(255.0f);
            const __m256 v_05   = _mm256_set1_ps(0.5f);
            const __m256i v_0i  = _mm256_setzero_si256();
            const __m256i v_255i = _mm256_set1_epi32(255);
            __m256i v_sq = _mm256_setzero_si256();
            for (; k + 8 <= n_moves; k += 8) {
                __m256 p = _mm256_fmadd_ps(_mm256_loadu_ps(priors + k), v_255, v_05);
                __m256i qi = _mm256_min_epi32(v_255i, _mm256_max_epi32(v_0i, _mm256_cvttps_epi32(p)));
                v_sq = _mm256_add_epi32(v_sq, qi);
                __m128i lo = _mm256_castsi256_si128(qi);
                __m128i hi = _mm256_extracti128_si256(qi, 1);
                __m128i p16 = _mm_packus_epi32(lo, hi);
                __m128i p8  = _mm_packus_epi16(p16, p16);
                uint64_t q8 = (uint64_t)_mm_cvtsi128_si64(p8);
                std::memcpy(e.prob_q + k, &q8, 8);
            }
            __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(v_sq), _mm256_extracti128_si256(v_sq, 1));
            s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
            s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
            sq = (uint32_t)_mm_cvtsi128_si32(s128);
        }
#endif
        for (; k < n_moves; ++k) {
            int q = (int)(priors[k] * 255.0f + 0.5f);
            uint8_t qb = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
            e.prob_q[k] = qb;
            sq += qb;
        }
        e.sum_q = (uint16_t)sq;
    }

    inline void store_bucket(uint64_t bucket, uint64_t P, uint64_t O, uint64_t moves,
                             int n_moves, float val_disc, float win_logit, const float* priors) {
        float ev;
        if (wdl_backup_) {
            float md = 0.75f * fast_tanhf_tb(val_disc * (1.0f / 8.5f)) + 0.25f * fast_tanhf_tb(val_disc * (1.0f / 3.5f));
            float wl = fast_tanhf_tb(0.5f * win_logit);
            float u = (1.0f - wdl_w_) * md + wdl_w_ * wl;
            ev = std::max(-1.0f, std::min(1.0f, u)) * 0.98f;
        } else {
            ev = (1.0f - win_w_) * fast_tanhf_tb(val_disc * inv_vtemp_) + win_w_ * fast_tanhf_tb(0.5f * win_logit);
        }
        store_bucket_ev(bucket, P, O, moves, n_moves, ev, priors);
    }

private:
    size_t size_ = 0;
    uint64_t mask_ = 0;
    float inv_vtemp_ = 1.0f / 9.5f;
    float win_w_ = 0.38f;
    bool wdl_backup_ = false;
    float wdl_w_ = 0.75f;
    std::unique_ptr<Entry[]> table_;
};

// Lock-free C++20 seqlock DAG Transposition Minimax Table (65,536 entries x 32 B = 2.0 MB)
// 100% race-free & zero-spin under concurrent 8T PAR_DRAIN / PAR_INS stores & probes!
class TurboDagTTV5 {
public:
    static constexpr int32_t EXACT_SENTINEL = 1000000000; // visits >= EXACT_SENTINEL encodes exact disc = visits - EXACT_SENTINEL - 64
    struct alignas(32) Entry {
        std::atomic<uint32_t> seq{0}; // odd = writer active, even = consistent
        std::atomic<int32_t>  visits{0};
        std::atomic<float>    mm_val{0.0f};
        std::atomic<uint32_t> gen{0}; // O(1) clear() generation stamp (reuses former pad slot, exact 32 B!)
        std::atomic<uint64_t> P{0};
        std::atomic<uint64_t> O{0};
    };
    static_assert(sizeof(Entry) == 32, "TurboDagTTV5::Entry must be 32 bytes!");
    explicit TurboDagTTV5(size_t bits = 16) {
        size_ = 1ULL << bits; mask_ = size_ - 1ULL;
        tab_ = std::make_unique<Entry[]>(size_);
        advise_hugepages_v5(tab_.get(), size_ * sizeof(Entry));
    }
    void clear() {
        // O(1) generation bump (0.000 ms on Move 1; full zero only on 2^32 wrap!)
        cur_gen_++;
        if (cur_gen_ == 0u) {
            for (size_t i = 0; i < size_; ++i) {
                tab_[i].seq.store(0u, std::memory_order_relaxed);
                tab_[i].gen.store(0u, std::memory_order_relaxed);
                tab_[i].visits.store(0, std::memory_order_relaxed);
            }
            cur_gen_ = 1u;
        }
    }
    inline bool probe(uint64_t P, uint64_t O, int min_v, float& out_mm) const {
        if ((P | O) == 0ULL) return false;
        const Entry& e = tab_[hash_pos_tb(P, O) & mask_];
        uint32_t s1 = e.seq.load(std::memory_order_acquire);
        if (s1 & 1u) return false;
        uint32_t g = e.gen.load(std::memory_order_relaxed);
        if (g != cur_gen_) return false;
        int32_t v = e.visits.load(std::memory_order_relaxed);
        if (v < min_v || v >= EXACT_SENTINEL) return false;
        uint64_t eP = e.P.load(std::memory_order_relaxed);
        uint64_t eO = e.O.load(std::memory_order_relaxed);
        float mm = e.mm_val.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (e.seq.load(std::memory_order_relaxed) != s1) return false;
        if (eP == P && eO == O) { out_mm = mm; return true; }
        return false;
    }
    inline bool probe_exact(uint64_t P, uint64_t O, int8_t& out_disc) const {
        if ((P | O) == 0ULL) return false;
        const Entry& e = tab_[hash_pos_tb(P, O) & mask_];
        uint32_t s1 = e.seq.load(std::memory_order_acquire);
        if (s1 & 1u) return false;
        uint32_t g = e.gen.load(std::memory_order_relaxed);
        if (g != cur_gen_) return false;
        int32_t v = e.visits.load(std::memory_order_relaxed);
        if (v < EXACT_SENTINEL) return false;
        uint64_t eP = e.P.load(std::memory_order_relaxed);
        uint64_t eO = e.O.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (e.seq.load(std::memory_order_relaxed) != s1) return false;
        if (eP == P && eO == O) { out_disc = (int8_t)(v - EXACT_SENTINEL - 64); return true; }
        return false;
    }
    inline bool probe_ex(uint64_t P, uint64_t O, int min_v, float& out_mm, int& out_visits, bool& out_exact, int8_t& out_disc) const {
        if ((P | O) == 0ULL) return false;
        const Entry& e = tab_[hash_pos_tb(P, O) & mask_];
        uint32_t s1 = e.seq.load(std::memory_order_acquire);
        if (s1 & 1u) return false;
        uint32_t g = e.gen.load(std::memory_order_relaxed);
        if (g != cur_gen_) return false;
        int32_t v = e.visits.load(std::memory_order_relaxed);
        if (v < min_v) return false;
        uint64_t eP = e.P.load(std::memory_order_relaxed);
        uint64_t eO = e.O.load(std::memory_order_relaxed);
        float mm = e.mm_val.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (e.seq.load(std::memory_order_relaxed) != s1) return false;
        if (eP == P && eO == O) {
            if (v >= EXACT_SENTINEL) {
                out_exact = true;
                out_disc = (int8_t)(v - EXACT_SENTINEL - 64);
                out_visits = v;
                out_mm = mm;
            } else {
                out_exact = false;
                out_disc = 0;
                out_visits = v;
                out_mm = mm;
            }
            return true;
        }
        return false;
    }
    inline void store_exact(uint64_t P, uint64_t O, int8_t disc) {
        if ((P | O) == 0ULL) return;
        Entry& e = tab_[hash_pos_tb(P, O) & mask_];
        // Fast lockless skip if exact proof for (P, O) is already stored in this generation (0 CAS contention!)
        uint32_t s = e.seq.load(std::memory_order_acquire);
        if (s & 1u) return;
        if (e.gen.load(std::memory_order_relaxed) == cur_gen_ &&
            e.visits.load(std::memory_order_relaxed) >= EXACT_SENTINEL &&
            e.P.load(std::memory_order_relaxed) == P &&
            e.O.load(std::memory_order_relaxed) == O) {
            std::atomic_thread_fence(std::memory_order_acquire);
            if (e.seq.load(std::memory_order_relaxed) == s) return;
        }
        if (!e.seq.compare_exchange_strong(s, s + 1u, std::memory_order_acquire, std::memory_order_relaxed)) {
            return;
        }
        e.P.store(P, std::memory_order_relaxed);
        e.O.store(O, std::memory_order_relaxed);
        e.mm_val.store((float)disc, std::memory_order_relaxed);
        e.visits.store(EXACT_SENTINEL + (int32_t)disc + 64, std::memory_order_relaxed);
        e.gen.store(cur_gen_, std::memory_order_relaxed);
        e.seq.store(s + 2u, std::memory_order_release);
    }
    inline void store(uint64_t P, uint64_t O, float mm_val, int visits) {
        if ((P | O) == 0ULL) return;
        if (visits >= EXACT_SENTINEL) visits = EXACT_SENTINEL - 1;
        Entry& e = tab_[hash_pos_tb(P, O) & mask_];
        uint32_t s = e.seq.load(std::memory_order_acquire);
        if (s & 1u) return; // writer active on this bucket -> skip without spinning!
        // Read-only pre-check BEFORE LOCK CMPXCHG -> zero cache-line dirtying on rejected stores!
        uint32_t eg0 = e.gen.load(std::memory_order_relaxed);
        if (eg0 == cur_gen_) {
            int32_t ev0 = e.visits.load(std::memory_order_relaxed);
            if (ev0 >= EXACT_SENTINEL) return;
            uint64_t eP0 = e.P.load(std::memory_order_relaxed);
            uint64_t eO0 = e.O.load(std::memory_order_relaxed);
            if (eP0 == P && eO0 == O) {
                if (visits < ev0) return;
            } else if (visits < ev0 && !(visits >= 16 && ev0 < 48)) {
                return;
            }
        }
        if (!e.seq.compare_exchange_strong(s, s + 1u, std::memory_order_acquire, std::memory_order_relaxed)) {
            return;
        }
        uint32_t eg = e.gen.load(std::memory_order_relaxed);
        uint64_t eP = e.P.load(std::memory_order_relaxed);
        uint64_t eO = e.O.load(std::memory_order_relaxed);
        int32_t  ev = (eg == cur_gen_) ? e.visits.load(std::memory_order_relaxed) : 0;
        if (eg == cur_gen_ && ev >= EXACT_SENTINEL) {
            // NEVER overwrite an exact proof with a non-exact store!
        } else if (eg == cur_gen_ && eP == P && eO == O) {
            if (visits >= ev) {
                e.mm_val.store(mm_val, std::memory_order_relaxed);
                e.visits.store(visits, std::memory_order_relaxed);
            }
        } else if (eg != cur_gen_ || visits >= ev || (visits >= 16 && ev < 48)) {
            e.P.store(P, std::memory_order_relaxed);
            e.O.store(O, std::memory_order_relaxed);
            e.mm_val.store(mm_val, std::memory_order_relaxed);
            e.visits.store(visits, std::memory_order_relaxed);
            e.gen.store(cur_gen_, std::memory_order_relaxed);
        }
        e.seq.store(s + 2u, std::memory_order_release);
    }
private:
    size_t size_ = 0; uint64_t mask_ = 0;
    uint32_t cur_gen_ = 1u;
    std::unique_ptr<Entry[]> tab_;
};

} // namespace othello_v5
#include "ab_mcts_v12.hpp"
#include "gpu_pvs_v19.hpp"
namespace othello_v5 {

class TurboMctsEngineV5 {
public:
    static constexpr int MAX_THREADS = 16;

    // 32-byte HotNode: 100% READ-ONLY during parallel SELECT (in_flight_ & queued_ split into separate arrays
    // -> ZERO MESI cache-line invalidations on hot_[] across 8 cores!). Lower 16B is [visits, w_sum, mm_val, prior]
    // for 2-cycle AVX2 transpose in vectorized select_child_atomic!
    struct alignas(32) HotNode {
        int32_t visits = 0;
        float   w_sum = 0.0f;
        float   mm_val = 0.0f;
        float   prior = 0.0f;
        int32_t first_child = -1;
        int32_t parent = -1;
        uint8_t num_children = 0;
        uint8_t flags = 0;       // bit0: expanded, bit1: terminal, bit2: exact_val, bit3: exact_win, bit4: oneply_seeded
        int8_t  best_mm_ci = -1;
        int8_t  raw_v_q = 0;     // V53 (#563): quantized raw_v in [-127..+127] (reuses former 1B pad_, exact 32B!)
        float   w2_sum = 0.0f;   // V53 (#563): sum(v^2) for KataGo stdev dyncpuct (reuses former 4B pad2_, exact 32B!)
    };
    static_assert(sizeof(HotNode) == 32, "HotNode must be exactly 32 bytes!");
    static_assert(offsetof(HotNode, first_child) == 16, "HotNode upper 16B must start at first_child!");

    static inline int8_t encode_raw_v_q7(float x) {
        float c = (x < -1.0f) ? -1.0f : ((x > 1.0f) ? 1.0f : x);
        int iv = (int)(c * 127.0f + ((c >= 0.0f) ? 0.5f : -0.5f));
        if (iv < -127) iv = -127;
        if (iv > 127) iv = 127;
        return (int8_t)iv;
    }

    struct alignas(16) ColdBoard {
        uint64_t P = 0;
        uint64_t O = 0;
    };

    struct ColdMeta {
        int8_t move = -1;
        int8_t exact_disc = 0;
    };

    static constexpr uint8_t F_EXPANDED      = 1u << 0;
    static constexpr uint8_t F_TERMINAL      = 1u << 1;
    static constexpr uint8_t F_EXACT_VAL     = 1u << 2;
    static constexpr uint8_t F_EXACT_WIN     = 1u << 3;
    static constexpr uint8_t F_ONEPLY_SEEDED = 1u << 4; // V22 (Carbon Bug #3): children pre-seeded w/ visits=1 (add num_children to N_parent!)
    static constexpr uint8_t F_EXACT_DRAW    = 1u << 5; // V43: child is completely solved exact draw (exact_disc == 0)

    struct CompactPair { int32_t old_idx; int32_t new_idx; };

    struct CacheHitRec {
        int32_t leaf;
        const TurboEvalCacheV5::Entry* entry;
        int32_t ply2_anc = -1;
        uint8_t need_expand = 0;
        uint8_t is_exact = 0;
    };

    struct TermLeafRec {
        int32_t leaf;
        int32_t ply2_anc = -1;
    };

    struct ExactLeafRec {
        int32_t leaf;
        int8_t  exact_disc;
    };

    struct ParBackupItem {
        int32_t leaf = -1;
        int32_t ply2_anc = -1;
        int32_t first_child = -1;
        int32_t src_idx = -1;
        const TurboEvalCacheV5::Entry* ce = nullptr;
        float   leaf_v = 0.0f;
        float   out_v_ply1 = 0.0f;
        int16_t out_depth = 0;
        int16_t add_v = 1;
        uint8_t out_tt_hit = 0;
        uint8_t out_exact = 0;
    };

    // 64B cache-line aligned PreparedLeaf with hot/cold split (ZERO cross-core false sharing in 8T PREP_FINISH!)
    struct alignas(64) PreparedLeaf {
        // Hot header + priors/sqs (bytes 0..191 = 3 cache lines, all read in PAR_INS without touching cold oneply tail!)
        int32_t leaf;
        float   leaf_v;
        int8_t  n_ch;
        bool    is_terminal;
        int8_t  exact_disc;
        bool    tt_hit;
        bool    has_oneply;
        uint8_t already_exp;
        uint8_t already_ex;
        int8_t  oneply_best_ci;
        int8_t  sqs[34];
        float   priors[34];
        // Cold oneply-only tail (untouched when oneply == false!)
        float   oneply_mm_val;
        float   child_q[34];
        int8_t  child_exact[34];
        uint8_t child_is_exact[34];
    };

    struct AncAgg {
        int32_t anc;
        int32_t add_v;
        int32_t leaf_cnt;
        float   sum_wv;
        float   sum_w2v;
        uint8_t mm_dirty;
    };

    struct PrepSum {
        uint16_t idx;
        uint8_t  alloc_nch;
        uint8_t  flags; // bit0: is_terminal|already_ex, bit1: tt_hit
    };

    struct alignas(64) ParBucketSlot {
        std::vector<ParBackupItem> items;
        int32_t alloc_lo = 0;
        int32_t alloc_hi = 0;
        uint64_t sum_depth = 0;
        uint64_t sum_depth_cnt = 0;
        uint64_t sum_nodes = 0;
        uint64_t sum_ch = 0;
        uint64_t sum_tt = 0;
        int n_aggs = 0;
        uint16_t ag_gen = 0;
        uint16_t ag_tab[128] = {0};
        int32_t  ag_key[128] = {0};
        uint8_t  ag_idx[128] = {0};
        AncAgg   aggs[256];

        inline void reset_agg() {
            sum_depth = sum_depth_cnt = sum_nodes = sum_ch = sum_tt = 0;
            n_aggs = 0;
            ag_gen++;
            if (ag_gen == 0u) { std::memset(ag_tab, 0, sizeof(ag_tab)); ag_gen = 1u; }
        }
        inline void push_agg(int32_t anc, int32_t add_v, int32_t lcnt, float wv, float w2v, uint8_t mmd) {
            uint32_t h = ((uint32_t)anc * 2654435761u) >> 25;
            for (int p = 0; p < 16; ++p) {
                int pos = (int)((h + (uint32_t)p) & 127u);
                if (ag_tab[pos] != ag_gen) {
                    if (n_aggs < 256) {
                        ag_tab[pos] = ag_gen;
                        ag_key[pos] = anc;
                        ag_idx[pos] = (uint8_t)n_aggs;
                        aggs[n_aggs++] = {anc, add_v, lcnt, wv, w2v, mmd};
                        return;
                    }
                    break;
                }
                if (ag_key[pos] == anc) {
                    AncAgg& a = aggs[ag_idx[pos]];
                    a.add_v += add_v;
                    a.leaf_cnt += lcnt;
                    a.sum_wv += wv;
                    a.sum_w2v += w2v;
                    a.mm_dirty |= mmd;
                    return;
                }
            }
            if (n_aggs < 256) aggs[n_aggs++] = {anc, add_v, lcnt, wv, w2v, mmd};
        }
    };

    struct OnePlyChildRef {
        int16_t bi;         // index in slot_P_/vals/wins, or -2 if exact terminal
        int8_t  sq;
        int8_t  sign;       // -1 normal turn swap, +1 opponent pass
        int8_t  exact_disc; // parent POV exact disc score when bi == -2
    };

    struct XCacheSlice {
        const uint64_t* P = nullptr;
        const uint64_t* O = nullptr;
        const uint8_t*  sym = nullptr;
        const float*    vals = nullptr;
        const float*    wins = nullptr;
        const float*    pols = nullptr;
        int B = 0;
    };

    struct DupPathRec {
        int32_t leaf;
        int32_t stop_at;
    };

    struct alignas(64) WorkerBuf {
        static constexpr int MAX_PIPE_SLOTS = 4;
        static constexpr uint32_t TVL_SZ = 256;
        static constexpr uint32_t TVL_MASK = TVL_SZ - 1;
        std::vector<int32_t> pending[MAX_PIPE_SLOTS];
        std::vector<int32_t> pending_p2[MAX_PIPE_SLOTS];
        std::vector<uint64_t> slice_P[MAX_PIPE_SLOTS], slice_O[MAX_PIPE_SLOTS], slice_H[MAX_PIPE_SLOTS];
        std::vector<TermLeafRec> term_leaves;
        std::vector<ExactLeafRec> exact_leaves;
        std::vector<CacheHitRec> cache_hits;
        std::vector<uint64_t> pref_P, pref_O, pref_H;
        std::vector<DupPathRec> dup_paths;
        uint16_t pref_gen = 0;
        uint16_t pref_dgen[512] = {0};
        uint64_t pref_dP[512] = {0};
        uint64_t pref_dO[512] = {0};
        uint16_t tvl_gen = 0;
        uint16_t tvl_dgen[TVL_SZ] = {0};
        int32_t  tvl_key[TVL_SZ] = {0};
        int16_t  tvl_all[TVL_SZ] = {0};
        int16_t  tvl_gpu[TVL_SZ] = {0};
        uint16_t tvl_slots[TVL_SZ] = {0};
        int      tvl_n = 0;
        uint64_t att = 0;
        uint64_t dups = 0;
        int      prep_sum_n = 0;
        PrepSum  prep_sum[512];

        void init(int n_slots = 2) {
            int ns = std::max(2, std::min(MAX_PIPE_SLOTS, n_slots));
            for (int s = 0; s < ns; ++s) {
                pending[s].reserve(512);
                pending_p2[s].reserve(512);
                slice_P[s].resize(512);
                slice_O[s].resize(512);
                slice_H[s].resize(512);
            }
            term_leaves.reserve(256);
            exact_leaves.reserve(256);
            cache_hits.reserve(512);
            pref_P.reserve(512);
            pref_O.reserve(512);
            pref_H.reserve(512);
            dup_paths.reserve(512);
        }
    };

    explicit TurboMctsEngineV5(TurboMctsConfigV5 cfg = {})
        : cfg_(cfg), cache_(cfg.gpu_pvs ? 10 : cfg.cache_bits), dag_tt_(cfg.gpu_pvs ? 10 : cfg.dag_tt_bits),
          solver_(cfg.use_solver ? 21 : 10, cfg.use_solver ? cfg.solver_threads : 1, false, cfg.solver_pin_mode) {
        n_threads_ = cfg_.gpu_pvs ? 1 : std::max(1, std::min(MAX_THREADS, cfg.mcts_threads));
        if (cfg_.pin_ccd0 && !cfg_.gpu_pvs && cfg_.ccd_offset == 0) pin_this_thread_cpu(0, 0);
        if (cfg_.gpu_pvs) {
            arena_cap_ = 4096;
            cfg_.compact_threshold = 3000;
        } else if ((cfg.h25_clock || cfg.fix_arena) && cfg_.ccd_offset == 0) {
            arena_cap_ = std::max(12000000, cfg.arena_cap);
            cfg_.compact_threshold = std::min(cfg.compact_threshold, arena_cap_ - 4000000);
            if (cfg_.compact_threshold < 8000000 && arena_cap_ >= 12000000) cfg_.compact_threshold = 8000000;
            if (const char* ect = std::getenv("OTHELLO_TB_COMPACT_TH")) {
                int v = std::atoi(ect);
                if (v >= 200000 && v <= arena_cap_ - 1000000) cfg_.compact_threshold = v;
            }
        } else {
            arena_cap_ = std::max(262144, cfg.arena_cap);
        }
        cache_.set_eval_params(cfg_.value_temp, cfg_.win_weight, cfg_.wdl_backup, cfg_.wdl_w);
        if (const char* evl = std::getenv("OTHELLO_TB_VL_THRESH")) {
            int v = std::atoi(evl);
            vl_batch_thresh_ = (v <= 0) ? 1000000000 : v;
        }
        if (const char* esh = std::getenv("OTHELLO_TB_SHARD_CAP")) {
            shard_cap_ = std::max(16, std::atoi(esh));
        }
        if (const char* esh = std::getenv("OTHELLO_TB_SHARD_SHIFT")) {
            shard_shift_ = std::max(3, std::min(9, std::atoi(esh)));
        }
        if (const char* eds = std::getenv("OTHELLO_TB_DYN_SEL")) {
            dyn_sel_ = (std::atoi(eds) != 0);
        }
        hot_.resize(arena_cap_ + 64);
        in_flight_.assign(arena_cap_ + 64, 0);
        queued_.assign(arena_cap_ + 64, 0u);
        boards_.resize(arena_cap_);
        meta_.resize(arena_cap_);
        if (!std::getenv("OTHELLO_TB_NO_THP")) {
            advise_hugepages_v5(hot_.data(), hot_.size() * sizeof(HotNode));
            advise_hugepages_v5(in_flight_.data(), in_flight_.size() * sizeof(int32_t));
            advise_hugepages_v5(queued_.data(), queued_.size());
            advise_hugepages_v5(boards_.data(), boards_.size() * sizeof(ColdBoard));
            advise_hugepages_v5(meta_.data(), meta_.size() * sizeof(ColdMeta));
        }
        hot_tmp_.reserve(262144);
        boards_tmp_.reserve(262144);
        meta_tmp_.reserve(262144);
        compact_q_.reserve(262144);
        prep_buf_.resize(1024);
        const int alloc_slots = std::max(2, std::min(MAX_PIPE_SLOTS, cfg_.pipe_slots));
        for (int t = 0; t < MAX_THREADS; ++t) par_buckets_[t].items.reserve(256);
        for (int t = 0; t < MAX_THREADS; ++t) wbuf_[t].init(alloc_slots);
        for (int s = 0; s < alloc_slots; ++s) {
            slot_P_[s].resize(4096);
            slot_O_[s].resize(4096);
            slot_bucket_[s].resize(4096, 0u);
            slot_sym_[s].resize(4096, 0);
            slot_leaves_[s].reserve(1024);
            slot_leaves_p2_[s].reserve(1024);
            op_off_[s].resize(1024, 0);
            op_cnt_[s].resize(1024, 0);
            op_ch_[s].resize(4096);
        }
        for (int sym = 0; sym < 8; ++sym) {
            for (int sq = 0; sq < 64; ++sq) {
                d4_fwd_lut_[sym][sq] = (uint8_t)d4_fwd_sq_v5(sym, sq);
            }
        }
        inv_f_[0] = 0.0f;
        for (int k = 1; k <= LUT_N; ++k) inv_f_[k] = 1.0f / (float)k;
        for (int k = 0; k < LUT_N; ++k) {
            sqrt_np1_[k] = std::sqrt((float)k + 1.0f);
            cpuct_add_[k] = 0.18f * fast_log1pf_tb((float)k * (1.0f / 1200.0f));
        }
        if (cfg_.hetero_overlap || cfg_.hetero_23_24 || cfg_.hetero_hi >= cfg_.hetero_lo) {
            ccd1_solver_ = std::make_unique<ExactEndgameSolverV5>(20, 8, true);
        }
        if (cfg_.midab_only || cfg_.h20_fuse) {
            bool pin_c1 = cfg_.h20_fuse || (cfg_.midab_threads <= 8);
            midab_ = std::make_unique<MidgamePatternABV5>(19, cfg_.midab_threads, pin_c1);
        }
        start_helpers();
        if (cfg_.ccd1_leaf_depth > 0) start_ccd1_daemon();
        if (cfg_.ab_mcts) ab_mcts_ = std::make_unique<AbMctsEngineV12>(cfg_);
        if (cfg_.gpu_pvs) {
            GpuPvsEngineV19::Config gc;
            gc.n_workers   = cfg_.gpvs_workers;
            gc.n_fibers    = cfg_.gpvs_fibers;
            gc.batch_size  = cfg_.gpvs_batch;
            gc.stage1_k    = cfg_.gpvs_stage1_k;
            gc.use_mpc     = cfg_.gpvs_mpc;
            gc.mpc_z_lo    = cfg_.gpvs_mpc_z_lo;
            gc.mpc_z_hi    = cfg_.gpvs_mpc_z_hi;
            gc.ood_clamp_d = cfg_.gpvs_ood_clamp;
            gc.soft_tau_d  = cfg_.gpvs_soft_tau;
            gc.root_tta    = cfg_.gpvs_root_tta;
            gc.dyn_clock   = cfg_.dyn_clock;
            gc.pin_ccd0    = cfg_.pin_ccd0;
            gpu_pvs_ = std::make_unique<GpuPvsEngineV19>(gc);
        }
        if (cfg_.dual_tree && !cfg_.gpu_pvs && cfg_.ccd_offset == 0) {
            TurboMctsConfigV5 pcfg = cfg_;
            pcfg.dual_tree = false;
            pcfg.use_solver = false;
            pcfg.ccd_offset = 8;
            pcfg.c_puct = cfg_.c_puct + cfg_.dual_puct_delta;
            pcfg.prefetch_b = cfg_.dual_pref_b;
            pcfg.dual_pref_b = cfg_.dual_pref_b;
            pcfg.dual_xcache = cfg_.dual_xcache;
            pcfg.cache_bits = std::min(cfg_.cache_bits, 17); // 8 MB -> fits inside CCD1 32 MB L3!
            pcfg.dag_tt_bits = std::min(cfg_.dag_tt_bits, 16);
            pcfg.arena_cap = 6000000;
            pcfg.compact_threshold = 5000000;
            pcfg.hetero_overlap = false; pcfg.hetero_23_24 = false; pcfg.hetero_hi = 0;
            pcfg.midab_only = false; pcfg.h20_fuse = false; pcfg.ccd1_leaf_depth = 0;
            pcfg.ab_mcts = false; pcfg.gpu_pvs = false;
            pcfg.leaf_quiesce = false;
            peer_tree_ = std::make_unique<TurboMctsEngineV5>(pcfg);
            start_dual_coord();
        }
        if (cfg_.leaf_quiesce && !cfg_.dual_tree && !cfg_.gpu_pvs && cfg_.ccd_offset == 0 &&
            !cfg_.hetero_overlap && !cfg_.hetero_23_24 && cfg_.hetero_hi < cfg_.hetero_lo &&
            !cfg_.h20_fuse && cfg_.ccd1_leaf_depth == 0) {
            int lq_t = std::max(1, std::min(8, cfg_.mcts_threads));
            lq_pool_ = std::make_unique<LeafQuiescePoolV24>(lq_t, cfg_.pin_ccd0);
        }
    }

    const GpuPvsStatsV19* gpu_pvs_stats() const {
        return gpu_pvs_ ? &gpu_pvs_->cum_stats() : nullptr;
    }

    struct OnePlyAudit {
        int exp_nodes_p1_3 = 0;
        int seeded_p1_3 = 0;
        int unseeded_child_bugs = 0;
        int bad_best_mm_ci = 0;
        int total_seeded = 0;
        int stray_in_flight = 0;
    };
    OnePlyAudit audit_oneply_tree() const {
        OnePlyAudit a{};
        if (root_idx_ < 0 || root_idx_ >= nodes_size_) return a;
        std::vector<std::pair<int32_t, int>> q;
        q.push_back({root_idx_, 0});
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int32_t idx = q[qi].first;
            int ply = q[qi].second;
            const HotNode& nd = hot_[idx];
            if (idx != root_idx_ && in_flight_[idx] != 0) a.stray_in_flight++;
            if (!(nd.flags & F_EXPANDED) || nd.num_children == 0 || nd.first_child < 0) continue;
            bool is_pass = (nd.num_children == 1 && meta_[nd.first_child].move < 0);
            if (ply >= 1 && ply <= 3 && !is_pass && !(nd.flags & F_EXACT_VAL)) {
                a.exp_nodes_p1_3++;
                if (nd.flags & F_ONEPLY_SEEDED) a.seeded_p1_3++;
            }
            if (nd.flags & F_ONEPLY_SEEDED) {
                a.total_seeded++;
                if (nd.best_mm_ci < 0 || nd.best_mm_ci >= (int)nd.num_children) a.bad_best_mm_ci++;
                for (int k = 0; k < (int)nd.num_children; ++k) {
                    if (hot_[nd.first_child + k].visits < 1) a.unseeded_child_bugs++;
                }
            }
            if (ply < 12) {
                for (int k = 0; k < (int)nd.num_children; ++k) {
                    q.push_back({nd.first_child + k, ply + 1});
                }
            }
        }
        return a;
    }

    int32_t root_visits() const {
        return (root_idx_ >= 0 && root_idx_ < nodes_size_) ? hot_[root_idx_].visits : 0;
    }
    int32_t peer_root_visits() const {
        return peer_tree_ ? peer_tree_->root_visits() : 0;
    }
    void audit_tree_invariants(int& stray_in_flight, int& stray_queued) const {
        stray_in_flight = 0; stray_queued = 0;
        for (int32_t i = 0; i < nodes_size_; ++i) {
            if (i != root_idx_ && in_flight_[i] != 0) stray_in_flight++;
            if (queued_[i] != 0) stray_queued++;
        }
        if (peer_tree_) {
            int pinf = 0, pq = 0;
            peer_tree_->audit_tree_invariants(pinf, pq);
            stray_in_flight += pinf;
            stray_queued += pq;
        }
    }
    // V24 Audit: verify EXACT mm_val == max_{confident ch}(-ch.mm_val) across ALL expanded nodes (MM_DAMP=1.0)!
    void audit_mm_exactness(int& mismatches, int& checked, int& ply3_dag_hits) const {
        mismatches = 0; checked = 0; ply3_dag_hits = 0;
        if (root_idx_ < 0 || root_idx_ >= nodes_size_) return;
        std::vector<std::pair<int32_t, int>> q;
        q.push_back({root_idx_, 0});
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int32_t idx = q[qi].first;
            int ply = q[qi].second;
            const HotNode& nd = hot_[idx];
            if (!(nd.flags & F_EXPANDED) || nd.num_children == 0 || nd.first_child < 0) continue;
            if (ply >= 3 && nd.visits >= 16) {
                float dv = 0.0f;
                if (dag_tt_.probe(boards_[idx].P, boards_[idx].O, 16, dv)) ply3_dag_hits++;
            }
            if (!(nd.flags & F_EXACT_VAL) && nd.visits > 1) {
                int32_t fc = nd.first_child;
                float best_conf = -1e9f; int best_ci = -1;
                int32_t fb_v = -1; float fb_val = -1e9f;
                for (int i = 0; i < (int)nd.num_children; ++i) {
                    const HotNode& ch = hot_[fc + i];
                    if (ch.flags & F_EXACT_VAL) {
                        float cv = exact_disc_to_value_at(-meta_[fc + i].exact_disc, idx);
                        if (cv > best_conf) { best_conf = cv; best_ci = i; }
                    } else if (ch.visits > 0) {
                        float cv = -ch.mm_val;
                        if (ch.visits > fb_v) { fb_v = ch.visits; fb_val = cv; }
                        if ((ch.flags & F_EXACT_WIN) || ch.visits >= cfg_.mm_min_v) {
                            if (cv > best_conf) { best_conf = cv; best_ci = i; }
                        }
                    }
                }
                if (best_ci >= 0) {
                    checked++;
                    if (std::fabs(nd.mm_val - best_conf) > 1e-5f) mismatches++;
                } else if (fb_v > 0) {
                    checked++;
                    // When all children have < mm_mv, any child with visits == fb_v is a valid tie-break fallback!
                    bool any_match = false;
                    for (int i = 0; i < (int)nd.num_children; ++i) {
                        const HotNode& ch = hot_[fc + i];
                        if (ch.visits == fb_v && std::fabs(nd.mm_val - (-ch.mm_val)) <= 1e-5f) { any_match = true; break; }
                    }
                    if (!any_match) mismatches++;
                }
            }
            for (int i = 0; i < (int)nd.num_children; ++i) q.push_back({nd.first_child + i, ply + 1});
        }
    }

    void init_midgame_ab_model(const int16_t* model_i16) {
        if (midab_) midab_->init_from_v5d_model(model_i16);
    }

    ~TurboMctsEngineV5() { stop_dual_coord(); peer_tree_.reset(); lq_pool_.reset(); stop_ccd1_daemon(); stop_helpers(); }
    TurboMctsEngineV5(const TurboMctsEngineV5&) = delete;
    TurboMctsEngineV5& operator=(const TurboMctsEngineV5&) = delete;

    void set_pattern_orderer(const IPatternOrdererV4* ord) {
        orderer_ = ord;
        solver_.set_pattern_orderer(ord);
        if (ccd1_solver_) ccd1_solver_->set_pattern_orderer(ord);
        if (gpu_pvs_) gpu_pvs_->set_pattern_orderer(ord);
        if (lq_pool_) lq_pool_->set_orderer(dynamic_cast<const IPatternOrdererV5*>(ord));
    }

    void reset_tree() {
        nodes_size_ = 0;
        root_idx_ = -1;
        fork_bank_ms_ = 0.0;
        dag_tt_.clear();
        if (peer_tree_) peer_tree_->reset_tree();
        solver_.new_search();
        if (ccd1_solver_) ccd1_solver_->new_search();
        if (midab_) midab_->new_search();
        if (gpu_pvs_) gpu_pvs_->reset_game();
    }

    static inline float eval_to_value(float disc, float win_logit, float temp, float win_w = 0.38f) {
        return (1.0f - win_w) * fast_tanhf_tb(disc / temp) + win_w * fast_tanhf_tb(0.5f * win_logit);
    }
    inline float eval_leaf_value(float disc, float win_logit) const {
        if (cfg_.wdl_backup) {
            float md = 0.75f * fast_tanhf_tb(disc * (1.0f / 8.5f)) + 0.25f * fast_tanhf_tb(disc * (1.0f / 3.5f));
            float wl = fast_tanhf_tb(0.5f * win_logit);
            float u = (1.0f - cfg_.wdl_w) * md + cfg_.wdl_w * wl;
            return std::max(-1.0f, std::min(1.0f, u)) * 0.98f;
        }
        return eval_to_value(disc, win_logit, cfg_.value_temp, cfg_.win_weight);
    }
    inline bool is_node_root_stm(int32_t idx) const {
        if (cfg_.draw_contempt == 0.0f) return true;
        int d = 0;
        int32_t p = idx;
        while (p != -1 && p != root_idx_ && d < 128) {
            p = hot_[p].parent;
            d++;
        }
        return (d & 1) == 0;
    }
    inline float exact_disc_to_value(int disc) const {
        if (disc == 0) return 0.0f;
        if (cfg_.wdl_backup) return (disc > 0) ? 1.0f : -1.0f;
        if (cfg_.v9_term_scale == 3) {
            // V24 Win-Strict Terminal Scaling: proved +2 win >= +0.899 strictly beats all unproved neural leaves (<0.88)!
            float mag = 0.88f + 0.12f * std::tanh(0.08f * (float)std::abs(disc));
            return (disc > 0) ? mag : -mag;
        }
        if (cfg_.v9_term_scale == 2) {
            return ((disc > 0) ? 0.66f : -0.66f) + 0.34f * std::tanh((float)disc * 0.10f);
        }
        if (cfg_.v9_term_scale == 1) {
            float w = cfg_.win_weight;
            return (1.0f - w) * std::tanh((float)disc / cfg_.value_temp) + w * ((disc > 0) ? 0.92f : -0.92f);
        }
        if (disc > 0) return 0.88f + 0.12f * ((float)disc / 64.0f);
        return -0.88f + 0.12f * ((float)disc / 64.0f);
    }
    inline float exact_disc_to_value_at(int disc, int32_t idx) const {
        if (disc == 0) {
            if (cfg_.draw_contempt == 0.0f) return 0.0f;
            return is_node_root_stm(idx) ? -cfg_.draw_contempt : cfg_.draw_contempt;
        }
        return exact_disc_to_value(disc);
    }
    static float value_to_disc_approx(float v, float temp) {
        float vc = std::max(-0.995f, std::min(0.995f, v));
        return std::atanh(vc) * temp;
    }

    static double move_weight_scheme_b(int empties, bool use_solver, bool exact_boost = false, bool h71_clock = false, bool h82_clock = false, bool h91_clock = false, bool h11_clock = false, bool h19_clock = false, bool h25_clock = false, bool s3_clock = false) {
        if (empties <= 2) return 0.005;
        if (use_solver) {
            if (s3_clock) {
                if (empties <= 12) return 0.002;
                if (empties <= 14) return 0.008;
                if (empties <= 16) return 0.025;
                if (empties <= 18) return 0.12;
                if (empties <= 20) return 0.55;
                if (empties <= 22) return 2.20;
                if (empties <= 28) return 3.80;
                if (empties <= 38) return 3.10;
                if (empties <= 44) return 2.10;
                return 0.90;
            }
            if (h25_clock) {
                if (empties <= 12) return 0.005;
                if (empties <= 14) return 0.015;
                if (empties <= 16) return 0.06;
                if (empties <= 18) return 0.24;
                if (empties == 19) return 1.10;
                if (empties == 20) return 1.85;
                if (empties == 21) return 2.25;
                if (empties == 22) return 2.40;
                if (empties <= 27) return 3.80;
                if (empties <= 39) return 3.65;
                if (empties <= 42) return 2.10;
                return 1.00;
            }
            if (h19_clock) {
                if (empties <= 12) return 0.005;
                if (empties <= 14) return 0.015;
                if (empties <= 16) return 0.06;
                if (empties <= 18) return 0.28;
                if (empties <= 22) return 2.85;
                if (empties <= 27) return 3.00;
                if (empties <= 42) return 2.35;
                return 1.10;
            }
            if (h11_clock) {
                if (empties <= 12) return 0.005;
                if (empties <= 14) return 0.015;
                if (empties <= 16) return 0.06;
                if (empties <= 18) return 0.28;
                if (empties <= 22) return 2.80;
                if (empties <= 27) return 3.00;
                if (empties <= 42) return 2.40;
                return 0.65;
            }
            if (h91_clock) {
                if (empties <= 12) return 0.01;
                if (empties <= 14) return 0.03;
                if (empties <= 16) return 0.10;
                if (empties <= 18) return 0.45;
                if (empties <= 22) return 4.40;
                if (empties <= 27) return 2.30;
                if (empties <= 42) return 1.85;
                return 0.50;
            }
            if (h82_clock) {
                if (empties <= 12) return 0.005;
                if (empties <= 14) return 0.01;
                if (empties <= 16) return 0.04;
                if (empties <= 18) return 0.20;
                if (empties <= 22) return 3.60;
                if (empties <= 28) return 2.80;
                if (empties <= 42) return 1.85;
                return 0.50;
            }
            if (empties <= 12) return 0.01;
            if (empties <= 14) return 0.03;
            if (empties <= 16) return h71_clock ? 0.12 : 0.10;
            if (empties <= 18) return h71_clock ? 0.55 : 0.50;
            if (h71_clock && empties <= 22) return 4.40;
            if (h71_clock && empties <= 24) return 3.10;
            if (exact_boost && empties <= 22) return 3.20;
            if (empties <= 27) return (exact_boost || h71_clock) ? 2.30 : 2.40;
            if (empties <= 42) return h71_clock ? 1.75 : (exact_boost ? 1.85 : 2.00);
            return h71_clock ? 0.45 : 0.55;
        } else {
            if (h25_clock) {
                if (empties <= 4)  return 0.02;
                if (empties <= 8)  return 0.12;
                if (empties <= 14) return 0.60;
                if (empties <= 27) return 2.80;
                if (empties <= 42) return 2.60;
                return 0.85;
            }
            if (h19_clock) {
                if (empties <= 4)  return 0.02;
                if (empties <= 8)  return 0.15;
                if (empties <= 14) return 0.65;
                if (empties <= 27) return 2.20;
                if (empties <= 42) return 2.10;
                return 1.10;
            }
            if (empties <= 10) return 0.45;
            if (empties <= 27) return 1.85;
            if (empties <= 44) return 1.55;
            return 0.65;
        }
    }

    double allocate_time_ms(int empties, double input_ms) const {
        if (cfg_.scheme == 'A' || cfg_.scheme == 'a') return std::max(0.05, input_ms * 0.90);
        auto eff_w = [&](int e) -> double {
            // V57 (v17_clock == 10): #620/#622 Golden-Peak MPC_DEPTH=24 Clock!
            // Reclaims unused ~5-7% rem@22 surplus (52->24/28ms since MPC_DEPTH=24 pre-warms end_1_22 to ~18ms)
            // directly into MCTS emp=25..46 (+23-35ms = +40-61K sims/g) AND lifts a24 solver budget (+2.4-10.6ms),
            // landing squarely at ~95-96% <= 100.0% on BOTH 16T and 4T with rem@22 >= 2.3x end_1_22!
            if (cfg_.v17_clock == 10 && cfg_.use_solver) {
                double w;
                if (e <= 12)      w = 0.005;
                else if (e <= 14) w = 0.015;
                else if (e <= 16) w = 0.04;
                else if (e <= 18) w = 0.25;
                else if (e <= 20) w = 2.40;
                else if (e <= 22) w = 4.00;
                else if (e == 23) w = 6.00;
                else if (e == 24) w = 6.40;
                else if (e == 25) w = 6.60;
                else if (e == 26) w = 6.80;
                else if (e == 27) w = 11.60;
                else if (e == 28) w = 11.20;
                else if (e <= 30) w = 15.60;
                else if (e <= 32) w = 14.00;
                else if (e <= 36) w = 5.80;
                else if (e <= 38) w = 4.20;
                else if (e <= 46) w = 3.25;
                else              w = 2.00;
                if (empties >= 25) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.04;
                    else if (e == 21 || e == 22) w = 0.08;
                    else if (e == 23)            w = 3.80;
                    else if (e == 24)            w = 4.10;
                } else if (empties >= 23) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.04;
                    else if (e == 21 || e == 22) w = 0.08;
                } else if (empties >= 21) {
                    if (e <= 18)                 w = 0.04;
                    else if (e == 19 || e == 20) w = 0.85;
                }
                return w;
            }
            // V55 (v17_clock == 9) / V62 (v17_clock == 11, #668 P3): Autopsy #583/#584 Rebalanced Clock;
            // clk=11 lifts emp=23..24 weights (5.10/5.50 -> 6.00/7.50) + gentle res@23..24=44ms (keeps emp<=22 & emp>=25 reserves intact!).
            if ((cfg_.v17_clock == 9 || cfg_.v17_clock == 11) && cfg_.use_solver) {
                const bool clk11 = (cfg_.v17_clock == 11);
                double w;
                if (e <= 12)      w = 0.005;
                else if (e <= 14) w = 0.015;
                else if (e <= 16) w = 0.04;
                else if (e <= 18) w = 0.25;
                else if (e <= 20) w = 2.60;
                else if (e <= 22) w = 4.40;
                else if (e == 23) w = clk11 ? 6.00 : 5.10;
                else if (e == 24) w = clk11 ? 7.50 : 5.50;
                else if (e == 25) w = 5.90;
                else if (e == 26) w = 6.10;
                else if (e == 27) w = 11.40;
                else if (e == 28) w = 11.00;
                else if (e <= 30) w = 15.20;
                else if (e <= 32) w = 13.60;
                else if (e <= 36) w = 5.50;
                else if (e <= 38) w = 4.00;
                else if (e <= 46) w = 3.10;
                else              w = 2.10;
                if (empties >= 23) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.05;
                    else if (e == 21 || e == 22) w = 0.10;
                } else if (empties >= 21) {
                    if (e <= 18)                 w = 0.04;
                    else if (e == 19 || e == 20) w = 0.85;
                }
                return w;
            }
            // V46 (v17_clock == 8): Autopsy #473 8.0.0 Clock Reinvestment — deploys unused ~9.7% clock (~95-96%, <=98%)
            // into emp=29..36 (10/21 flips!) + emp=23..26 + safe emp=19..22 reserve (zero panic timeouts)!
            if (cfg_.v17_clock == 8 && cfg_.use_solver) {
                double w;
                if (e <= 12)      w = 0.005;
                else if (e <= 14) w = 0.015;
                else if (e <= 16) w = 0.04;
                else if (e <= 18) w = 0.25;
                else if (e <= 20) w = 1.50;
                else if (e <= 22) w = 2.80;
                else if (e == 23) w = 5.40;
                else if (e == 24) w = 6.20;
                else if (e == 25) w = 7.20;
                else if (e == 26) w = 7.80;
                else if (e == 27) w = 9.80;
                else if (e == 28) w = 9.40;
                else if (e <= 30) w = 9.60;
                else if (e <= 36) w = 3.85;
                else if (e <= 38) w = 3.40;
                else if (e <= 46) w = 1.85;
                else              w = 1.35;
                if (empties >= 27) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.06;
                    else if (e == 21 || e == 22) w = 0.28;
                    else if (e == 23 || e == 24) w = 1.65;
                    else if (e == 25 || e == 26) w = 3.10;
                } else if (empties >= 25) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.09;
                    else if (e == 21 || e == 22) w = 0.40;
                    else if (e == 23 || e == 24) w = 2.30;
                } else if (empties >= 23) {
                    if (e <= 18)                 w = 0.02;
                    else if (e == 19 || e == 20) w = 0.16;
                    else if (e == 21 || e == 22) w = 0.55;
                } else if (empties >= 21) {
                    if (e <= 18)                 w = 0.06;
                    else if (e == 19 || e == 20) w = 0.55;
                }
                return w;
            }
            // V28 (v17_clock == 6): EG-d20 Phase-Matched Clock (#240/#243) — Gate 28A (38.28%) & Gate 29D (36.72% / 31L) winner!
            // V29 (v17_clock >= 7): Option B variant (0.75x e=23..26 lookahead discount + res=14ms + safety=0.995)
            if (cfg_.v17_clock >= 6 && cfg_.use_solver) {
                const bool clk7 = (cfg_.v17_clock >= 7);
                double w;
                if (e <= 12)      w = 0.005;
                else if (e <= 14) w = 0.015;
                else if (e <= 16) w = 0.04;
                else if (e <= 18) w = 0.20;
                else if (e <= 20) w = 1.30;
                else if (e <= 22) w = 2.40;
                else if (e == 23) w = 4.20;
                else if (e == 24) w = 5.00;
                else if (e == 25) w = 6.20;
                else if (e == 26) w = 7.20;
                else if (e == 27) w = 12.00;
                else if (e == 28) w = 11.50;
                else if (e <= 30) w = 7.80;
                else if (e <= 38) w = 2.65;
                else if (e <= 46) w = 1.95;
                else              w = 1.75;
                if (empties >= 27) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.05;
                    else if (e == 21 || e == 22) w = 0.25;
                    else if (e == 23 || e == 24) w = clk7 ? 1.80 : 2.40;
                    else if (e == 25 || e == 26) w = clk7 ? 3.45 : 4.60;
                } else if (empties >= 25) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.08;
                    else if (e == 21 || e == 22) w = 0.35;
                    else if (e == 23 || e == 24) w = clk7 ? 2.40 : 3.20;
                } else if (empties >= 23) {
                    if (e <= 18)                 w = 0.02;
                    else if (e == 19 || e == 20) w = 0.14;
                    else if (e == 21 || e == 22) w = 0.45;
                } else if (empties >= 21) {
                    if (e <= 18)                 w = 0.05;
                    else if (e == 19 || e == 20) w = 0.45;
                }
                return w;
            }
            // V22 (v17_clock == 5): Solver-First emp=24..28 Power Clock — lean open_47+ (<=15.5ms) + heavy emp=24..28
            // solver allocation (MPC_DEPTH=28, solver_frac=0.88 -> 12M-15M solver nodes/mv at ~93-95.5% clock)!
            if (cfg_.v17_clock == 5 && cfg_.use_solver) {
                double w;
                if (e <= 12)      w = 0.005;
                else if (e <= 14) w = 0.015;
                else if (e <= 16) w = 0.04;
                else if (e <= 18) w = 0.10;
                else if (e <= 20) w = 0.90;
                else if (e <= 22) w = 2.00;
                else if (e == 23) w = 4.60;
                else if (e == 24) w = 6.00;
                else if (e == 25) w = 6.60;
                else if (e == 26) w = 7.60;
                else if (e == 27) w = 7.20;
                else if (e == 28) w = 5.60;
                else if (e <= 30) w = 3.60;
                else if (e <= 36) w = 2.95;
                else if (e <= 42) w = 1.90;
                else              w = 0.62;
                if (empties >= 28) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.04;
                    else if (e == 21 || e == 22) w = 0.20;
                    else if (e == 23 || e == 24) w = 2.40;
                } else if (empties >= 23) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.04;
                    else if (e == 21 || e == 22) w = 0.22;
                } else if (empties >= 21) {
                    if (e <= 18)                 w = 0.02;
                    else if (e == 19 || e == 20) w = 0.15;
                }
                return w;
            }
            // V21 (v17_clock == 4): Autopsy-13B + Gate-14A Optimal Clock — breaks 88.5% ceiling -> 94-95.5% clock
            // (open ~20ms, mid 28..46 ~53-55ms, emp=26..27 ~95-115ms, emp=24 >= 58ms floor, 14ms reserve for emp<=22)!
            if (cfg_.v17_clock == 4 && cfg_.use_solver) {
                double w;
                if (e <= 12)      w = 0.005;
                else if (e <= 14) w = 0.015;
                else if (e <= 16) w = 0.04;
                else if (e <= 18) w = 0.10;
                else if (e <= 20) w = 0.90;
                else if (e <= 22) w = 2.00;
                else if (e == 23) w = 4.20;
                else if (e == 24) w = 5.40;
                else if (e == 25) w = 5.60;
                else if (e == 26) w = 6.60;
                else if (e == 27) w = 6.20;
                else if (e == 28) w = 4.20;
                else if (e <= 30) w = 4.00;
                else if (e <= 36) w = 3.40;
                else if (e <= 42) w = 2.40;
                else              w = 0.88;
                if (empties >= 28) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.04;
                    else if (e == 21 || e == 22) w = 0.18;
                    else if (e == 23 || e == 24) w = 2.40;
                } else if (empties >= 23) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.05;
                    else if (e == 21 || e == 22) w = 0.22;
                } else if (empties >= 21) {
                    if (e <= 18)                 w = 0.02;
                    else if (e == 19 || e == 20) w = 0.15;
                }
                return w;
            }
            // V20 (v17_clock == 3): Solver-Discounted Midgame Clock — discounts actual fast V19a/V20 solver cost (e<=24)
            // inside w_rem when emp>=26 so ~65ms unused endgame slack flows straight into emp=26..46 (~95-97% clock)!
            if (cfg_.v17_clock == 3 && cfg_.use_solver) {
                double w;
                if (e <= 12)      w = 0.005;
                else if (e <= 14) w = 0.015;
                else if (e <= 16) w = 0.04;
                else if (e <= 18) w = 0.12;
                else if (e <= 20) w = 1.00;
                else if (e <= 22) w = 2.00;
                else if (e <= 24) w = 5.40;
                else if (e <= 26) w = 5.80;
                else if (e <= 28) w = 5.20;
                else if (e <= 36) w = 3.00;
                else if (e <= 42) w = 2.00;
                else              w = 0.65;
                if (empties >= 27) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.04;
                    else if (e == 21 || e == 22) w = 0.22;
                    else if (e == 23 || e == 24) w = 1.80;
                } else if (empties >= 25) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.06;
                    else if (e == 21 || e == 22) w = 0.30;
                    else if (e == 23 || e == 24) w = 2.60;
                } else if (empties >= 23) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.10;
                    else if (e == 21 || e == 22) w = 0.35;
                } else if (empties >= 21) {
                    if (e <= 18)                 w = 0.03;
                    else if (e == 19 || e == 20) w = 0.25;
                }
                return w;
            }
            // V17.2 (v17_clock == 2): Reclaims V17e's 1.30ms end_1_22 surplus -> 96.5-98% clock & lifts emp=29..42 Leaf_d + emp=23..28!
            if (cfg_.v17_clock >= 2 && cfg_.use_solver) {
                double w;
                if (e <= 12)      w = 0.005;
                else if (e <= 14) w = 0.015;
                else if (e <= 16) w = 0.04;
                else if (e <= 18) w = 0.12;
                else if (e <= 20) w = 1.00;
                else if (e <= 22) w = 2.00;
                else if (e <= 24) w = 5.60;
                else if (e <= 26) w = 5.80;
                else if (e <= 28) w = 4.80;
                else if (e <= 36) w = 2.65;
                else if (e <= 42) w = 1.80;
                else              w = 0.62;
                if (empties >= 23) {
                    if (e <= 18)                 w = 0.01;
                    else if (e == 19 || e == 20) w = 0.10;
                    else if (e == 21 || e == 22) w = 0.35;
                } else if (empties >= 21) {
                    if (e <= 18)                 w = 0.03;
                    else if (e == 19 || e == 20) w = 0.25;
                }
                return w;
            }
            // V17.1 (v17_clock == 1): Gate 1 champion (38.28%) curve preserved bit-for-bit!
            if (cfg_.v17_clock == 1 && cfg_.use_solver) {
                double w;
                if (e <= 12)      w = 0.005;
                else if (e <= 14) w = 0.015;
                else if (e <= 16) w = 0.04;
                else if (e <= 18) w = 0.14;
                else if (e <= 20) w = 1.20;
                else if (e <= 22) w = 2.40;
                else if (e <= 24) w = 5.40;
                else if (e <= 26) w = 5.60;
                else if (e <= 28) w = 4.60;
                else if (e <= 34) w = 2.45;
                else if (e <= 42) w = 1.65;
                else              w = 0.55;
                if (empties >= 23) {
                    if (e <= 18)                 w = 0.02;
                    else if (e == 19 || e == 20) w = 0.18;
                    else if (e == 21 || e == 22) w = 0.65;
                } else if (empties >= 21) {
                    if (e <= 18)                 w = 0.05;
                    else if (e == 19 || e == 20) w = 0.40;
                }
                return w;
            }
            // V15: Egaroucid-matched emp=27..20 solver+transition clock (emp=56..35 has only 0.24d regret; emp=28..19 has 82.1%!)
            if (cfg_.v15_clock && cfg_.use_solver) {
                if (e <= 12) return 0.005;
                if (e <= 14) return 0.015;
                if (e <= 16) return 0.04;
                if (e <= 18) return 0.14;
                if (e <= 20) return 1.25;
                if (e <= 22) return 2.80;
                if (e <= 24) return 5.20;
                if (e <= 26) return 5.60;
                if (e <= 28) return 4.20;
                if (e <= 34) return 2.15;
                if (e <= 42) return 1.25;
                return 0.45;
            }
            // V11 Phase 1: Autopsy-Driven Transition-Dominant Clock (82.1% of d20 regret is in emp=28..19; emp=56..35 is only 0.24d!)
            if (cfg_.v11_clock && cfg_.use_solver) {
                if (e <= 12) return 0.005;
                if (e <= 14) return 0.015;
                if (e <= 16) return 0.04;
                if (e <= 18) return 0.12;
                if (e <= 20) return 1.65;
                if (e <= 22) return 3.30;
                if (e <= 24) return 4.80;
                if (e <= 26) return 5.00;
                if (e <= 28) return 4.20;
                if (e <= 34) return 2.00;
                if (e <= 42) return 1.15;
                return 0.45;
            }
            double we = move_weight_scheme_b(e, cfg_.use_solver, cfg_.exact_boost, cfg_.h71_clock, cfg_.h82_clock, cfg_.h91_clock, cfg_.h11_clock, cfg_.h19_clock, cfg_.h25_clock, cfg_.s3_clock);
            // V9 (Carbon) clock reclaim: extend to emp>=21 + boost emp=23..24 so 16-core SOLVER_PIN=2+TTA finishes emp=20..24 cleanly!
            if (cfg_.v9_clock && cfg_.use_solver && empties >= 21) {
                if (empties >= 23 && e <= 18) we = 0.04;
                else if (e == 19 || e == 20)  we = (empties >= 23) ? 0.25 : 0.55;
                else if (e == 21 || e == 22)  we = (empties >= 23) ? 1.15 : 1.95;
                else if (e == 23 || e == 24)  we = 3.90;
            }
            return we;
        };
        double w_cur = eff_w(empties);
        double w_rem = 0.0;
        for (int e = empties; e >= 1; e -= 2) {
            w_rem += eff_w(e);
        }
        if (w_rem <= 0.0) w_rem = w_cur;
        double safety;
        if (!cfg_.use_solver) {
            if (cfg_.h25_clock || cfg_.s3_clock)  safety = (input_ms < 8.0) ? 0.94 : ((input_ms < 35.0) ? 1.00 : 1.04);
            else if (cfg_.h19_clock)              safety = (input_ms < 8.0) ? 0.94 : ((input_ms < 35.0) ? 0.985 : 0.998);
            else if (cfg_.h11_clock)              safety = (input_ms < 8.0) ? 0.92 : ((input_ms < 35.0) ? 0.97 : 0.995);
            else if (cfg_.h91_clock || cfg_.h82_clock) safety = (input_ms < 8.0) ? 0.90 : ((input_ms < 35.0) ? 0.96 : 0.99);
            else if (cfg_.h71_clock)              safety = (input_ms < 8.0) ? 0.86 : ((input_ms < 40.0) ? 0.92 : 0.96);
            else                                  safety = (input_ms < 8.0) ? 0.74 : ((input_ms < 40.0) ? 0.82 : 0.85);
        } else {
            if (cfg_.v17_clock >= 7)              safety = (input_ms < 8.0) ? 0.90 : ((input_ms < 30.0) ? 0.97 : 0.995);
            else if (cfg_.s3_clock)               safety = (input_ms < 8.0) ? 0.91 : ((input_ms < 30.0) ? 0.965 : 0.985);
            else if (cfg_.h25_clock)              safety = (input_ms < 8.0) ? 0.92 : ((input_ms < 30.0) ? 0.98 : ((empties >= 22) ? 1.04 : 0.98));
            else if (cfg_.h19_clock || cfg_.h11_clock || cfg_.h91_clock) safety = (input_ms < 8.0) ? 0.90 : ((input_ms < 30.0) ? 0.97 : 0.995);
            else if (cfg_.h82_clock) safety = (input_ms < 6.0) ? 0.88 : ((input_ms < 25.0) ? 0.96 : 0.99);
            else if (cfg_.h71_clock) safety = (input_ms < 8.0) ? 0.84 : ((input_ms < 40.0) ? 0.93 : ((input_ms < 180.0) ? 0.96 : 0.985));
            else                     safety = (input_ms < 8.0) ? 0.78 : ((input_ms < 40.0) ? 0.88 : ((input_ms < 180.0) ? 0.92 : 0.96));
        }
        double eff_input = ((cfg_.fix_end_clock || cfg_.hetero_overlap) && cfg_.use_solver && empties >= 19)
                           ? std::max(0.10, input_ms - 3.5) : input_ms;
        if (cfg_.v17_clock >= 2 && cfg_.use_solver && empties >= 19) {
            // V17.4..V46 (clk=2..8) / V55 (clk=9: 52/16/3.5ms) / V62 (clk=11: 52@>=25, 44@23-24, 16@21-22, 3.5@19-20)
            double res = (cfg_.v17_clock == 11)
                         ? ((empties >= 25) ? std::min(input_ms * 0.54, 52.0) : ((empties >= 23) ? std::min(input_ms * 0.48, 44.0) : ((empties >= 21) ? std::min(input_ms * 0.35, 16.0) : std::min(input_ms * 0.20, 3.5))))
                         : ((cfg_.v17_clock == 10)
                         ? ((empties >= 25) ? std::min(input_ms * 0.40, 28.0) : ((empties >= 23) ? std::min(input_ms * 0.34, 24.0) : ((empties >= 21) ? std::min(input_ms * 0.32, 13.0) : std::min(input_ms * 0.20, 3.0))))
                         : ((cfg_.v17_clock == 9)
                         ? ((empties >= 23) ? std::min(input_ms * 0.54, 52.0) : ((empties >= 21) ? std::min(input_ms * 0.35, 16.0) : std::min(input_ms * 0.20, 3.5)))
                         : ((cfg_.v17_clock == 8)
                            ? ((empties >= 23) ? 18.0 : ((empties >= 21) ? 10.0 : 5.0))
                            : ((cfg_.v17_clock >= 7)
                               ? ((empties >= 23) ? 14.0 : ((empties >= 21) ? 7.0 : 3.0))
                               : ((cfg_.v17_clock == 6)
                                  ? ((empties >= 23) ? 18.0 : ((empties >= 21) ? 8.0 : 3.5))
                                  : ((cfg_.v17_clock == 5)
                                     ? ((empties >= 23) ? 12.0 : ((empties >= 21) ? 4.5 : 2.0))
                                     : ((cfg_.v17_clock == 4)
                                        ? ((empties >= 23) ? 14.0 : ((empties >= 21) ? 4.5 : 2.0))
                                        : ((cfg_.v17_clock == 3)
                                           ? ((empties >= 23) ? 12.0 : ((empties >= 21) ? 5.0 : 2.5))
                                           : ((empties >= 23) ? 22.0 : ((empties >= 21) ? 8.0 : 3.5))))))))));
            double spendable = std::max(0.5, input_ms - res);
            double eff_in = (empties >= 23 && cfg_.mid_boost != 1.0) ? (spendable * cfg_.mid_boost) : spendable;
            double alloc = eff_in * (w_cur / w_rem) * safety;
            double cmax = (cfg_.v17_clock == 10)
                          ? ((empties <= 20) ? 0.92 : ((empties <= 22) ? 0.86 : ((empties <= 24) ? 0.96 : ((empties <= 26) ? 0.64 : ((empties <= 28) ? 0.58 : ((empties <= 30) ? 0.54 : 0.44))))))
                          : ((cfg_.v17_clock == 9 || cfg_.v17_clock == 11)
                          ? ((empties <= 20) ? 0.92 : ((empties <= 22) ? 0.86 : ((empties <= 24) ? 0.95 : ((empties <= 26) ? 0.60 : ((empties <= 28) ? 0.56 : ((empties <= 30) ? 0.52 : 0.42))))))
                          : ((cfg_.v17_clock == 8)
                             ? ((empties <= 20) ? 0.85 : ((empties <= 22) ? 0.82 : ((empties <= 24) ? 0.90 : ((empties <= 26) ? 0.78 : ((empties <= 28) ? 0.68 : ((empties <= 30) ? 0.58 : 0.44))))))
                             : ((cfg_.v17_clock >= 6)
                                ? ((empties <= 20) ? 0.80 : ((empties <= 22) ? 0.78 : ((empties <= 24) ? 0.90 : ((empties <= 26) ? 0.76 : ((empties <= 28) ? 0.70 : ((empties <= 30) ? 0.50 : 0.38))))))
                             : ((cfg_.v17_clock == 5)
                                ? ((empties <= 20) ? 0.80 : ((empties <= 22) ? 0.78 : ((empties <= 24) ? 0.95 : ((empties <= 26) ? 0.74 : ((empties == 27) ? 0.66 : ((empties == 28) ? 0.52 : 0.42))))))
                                : ((cfg_.v17_clock == 4)
                                   ? ((empties <= 20) ? 0.80 : ((empties <= 22) ? 0.78 : ((empties <= 24) ? 0.95 : ((empties <= 26) ? 0.65 : ((empties == 27) ? 0.60 : 0.38)))))
                                   : ((empties <= 20) ? 0.75 : ((empties <= 22) ? 0.72 : ((empties <= 24) ? 0.90 : ((empties <= 26) ? 0.70 : 0.58)))))))));
            alloc = std::min(alloc, spendable * cmax);
            alloc = std::min(alloc, input_ms * 0.96);
            return std::max(0.03, alloc);
        }
        double alloc = eff_input * (w_cur / w_rem) * safety;
        if (cfg_.use_solver && empties >= 17 && empties <= 18) {
            double cap = std::min(input_ms * 0.72, std::max(input_ms * 0.50, input_ms - 3.0));
            alloc = std::min(alloc, cap);
        } else if (cfg_.use_solver && empties >= 13 && empties <= 16) {
            alloc = std::min(input_ms * 0.82, std::max(alloc, input_ms - 1.2));
        } else if (cfg_.use_solver && empties <= 12 && empties > 4) {
            alloc = std::min(input_ms * 0.65, std::max(alloc, std::min(1.5, input_ms * 0.45)));
        } else if (empties > 4) {
            double cmax = (cfg_.v17_clock >= 2) ? ((empties <= 20) ? 0.72 : ((empties <= 22) ? 0.62 : ((empties <= 24) ? 0.78 : ((empties <= 26) ? 0.68 : 0.60))))
                        : ((cfg_.v17_clock == 1) ? ((empties <= 20) ? 0.72 : ((empties <= 22) ? 0.62 : 0.60))
                        : ((cfg_.v11_clock || cfg_.v15_clock) ? ((empties <= 20) ? 0.72 : ((empties <= 22) ? 0.62 : 0.55))
                        : (cfg_.h25_clock ? (cfg_.use_solver ? ((empties == 19) ? 0.65 : ((empties <= 21) ? 0.60 : 0.46)) : 0.54)
                        : (cfg_.h19_clock ? (cfg_.use_solver ? 0.46 : 0.56)
                        : (cfg_.h11_clock ? (cfg_.use_solver ? 0.46 : 0.42)
                        : ((cfg_.h71_clock || cfg_.h82_clock || cfg_.h91_clock) ? (cfg_.use_solver ? 0.42 : 0.38) : (cfg_.use_solver ? 0.34 : 0.28)))))));
            alloc = std::min(alloc, input_ms * cmax);
        }
        alloc = std::min(alloc, input_ms * (cfg_.use_solver ? 0.96 : ((cfg_.h25_clock || cfg_.h19_clock || cfg_.h71_clock || cfg_.h82_clock || cfg_.h91_clock || cfg_.h11_clock) ? 0.97 : 0.85)));
        return std::max(0.03, alloc);
    }

    template <typename GpuEval>
    TurboMctsStatsV5 search(uint64_t P, uint64_t O, double input_ms, GpuEval& gpu) {
        auto t0 = std::chrono::steady_clock::now();
        TurboMctsStatsV5 stats;
        root_active_mask_ = ~0ULL;
        const bool run_ccd1_daemon = (cfg_.ccd1_leaf_depth > 0 && cfg_.use_solver);

        uint64_t moves = legal_moves(P, O);
        if (moves == 0ULL) { stats.best_move = -1; stats.elapsed_ms = elapsed_since_ms(t0); return stats; }
        if ((moves & (moves - 1ULL)) == 0ULL) {
            stats.best_move = ctz64(moves); stats.nodes = 1; stats.elapsed_ms = elapsed_since_ms(t0); return stats;
        }

        int empties = 64 - popcnt64(P | O);
        if (empties >= 54) fork_bank_ms_ = 0.0;
        cur_root_empties_ = empties;
        if (cfg_.adaptive_mm) {
            float t_mm = std::max(0.0f, std::min(1.0f, (32.0f - (float)empties) * (1.0f / 10.0f)));
            cur_alpha_mm_ = 0.45f + t_mm * (0.78f - 0.45f);
            cur_root_mm_  = 0.45f + t_mm * (0.75f - 0.45f);
        } else if (cfg_.alpha_mm_end >= 0.0f && empties <= 29) {
            // V22/V53: explicit tactical minimax ramp from alpha_mm at emp=29 up to alpha_mm_end at emp<=23 (+ optional root_mm_end!)
            float t_e = std::max(0.0f, std::min(1.0f, (29.0f - (float)empties) * (1.0f / 6.0f)));
            cur_alpha_mm_ = cfg_.alpha_mm + t_e * (cfg_.alpha_mm_end - cfg_.alpha_mm);
            cur_root_mm_  = (cfg_.root_mm_end >= 0.0f) ? (cfg_.root_mm + t_e * (cfg_.root_mm_end - cfg_.root_mm)) : cfg_.root_mm;
        } else if (cfg_.v15_endmcts && empties <= 28) {
            // Carbon Rank #3: ramp minimax blend ONLY in emp<=28 so proved endgame refutations aren't diluted 86% by Q_mean!
            float t_e = std::max(0.0f, std::min(1.0f, (29.0f - (float)empties) * (1.0f / 6.0f)));
            cur_alpha_mm_ = cfg_.alpha_mm + t_e * (0.42f - cfg_.alpha_mm);
            cur_root_mm_  = cfg_.root_mm  + t_e * (0.32f - cfg_.root_mm);
        } else {
            cur_alpha_mm_ = cfg_.alpha_mm;
            cur_root_mm_  = cfg_.root_mm;
        }
        double budget_ms = allocate_time_ms(empties, input_ms);
        auto deadline = t0 + std::chrono::microseconds((int64_t)(budget_ms * 1000.0));

        // 1. 16T Exact + Optional Calibrated MPC Endgame Solver (or H17.2(b) Heterogeneous CCD0+GPU || CCD1 Overlap!)
        int eff_solver_depth = 14;
        if (cfg_.fix_end_clock || cfg_.hetero_overlap) {
            if (budget_ms >= 0.15) eff_solver_depth = 16;
            if (budget_ms >= 0.60) eff_solver_depth = 18;
            if (budget_ms >= 4.0)  eff_solver_depth = 20;
            if (budget_ms >= 14.0) eff_solver_depth = 22;
            if (budget_ms >= 40.0) eff_solver_depth = 24;
            if (budget_ms >= 50.0) eff_solver_depth = 26;
            if (budget_ms >= 75.0) eff_solver_depth = 27;
        } else if (cfg_.exact_boost) {
            if (budget_ms >= 0.5)  eff_solver_depth = 16;
            if (budget_ms >= 2.0)  eff_solver_depth = 18;
            if (budget_ms >= 7.5)  eff_solver_depth = 20;
            if (budget_ms >= 20.0) eff_solver_depth = 22;
        } else {
            if (budget_ms >= 1.5)  eff_solver_depth = 16;
            if (budget_ms >= 5.0)  eff_solver_depth = 18;
            if (budget_ms >= 22.0) eff_solver_depth = 20;
            if (budget_ms >= 65.0) eff_solver_depth = 22;
        }
        eff_solver_depth = std::min(eff_solver_depth, std::max(cfg_.solver_depth, cfg_.mpc_max_depth));
        int eff_mpc_depth = (cfg_.mpc_max_depth > 0 && budget_ms >= 4.0) ? cfg_.mpc_max_depth : 0;
        if (cfg_.h25_clock && cfg_.mpc_max_depth > 0) {
            eff_solver_depth = std::min(eff_solver_depth, cfg_.mpc_max_depth);
        }

        bool run_hetero_here = ccd1_solver_ && cfg_.use_solver &&
                               ((cfg_.hetero_hi >= cfg_.hetero_lo && empties >= cfg_.hetero_lo && empties <= cfg_.hetero_hi && budget_ms >= 8.0) ||
                                (cfg_.hetero_23_24 && (empties == 23 || empties == 24) && budget_ms >= 8.0) ||
                                (cfg_.hetero_overlap && empties >= 19 && empties <= 24 && budget_ms >= 2.0));

        int hint_score_saved = 0, hint_move_saved = -1;
        int reused_visits_saved = 0;
        {
            int32_t reused_h = find_reusable_root(P, O);
            if (reused_h >= 0 && (hot_[reused_h].flags & F_EXPANDED) && hot_[reused_h].num_children > 0) {
                const HotNode& r = hot_[reused_h];
                reused_visits_saved = r.visits;
                int32_t best_c = r.first_child, best_v = -1; float best_p = -1.0f;
                for (int i = 0; i < r.num_children; ++i) {
                    const HotNode& ch = hot_[r.first_child + i];
                    if (ch.visits > best_v || (ch.visits == best_v && ch.prior > best_p)) {
                        best_v = ch.visits; best_p = ch.prior; best_c = r.first_child + i;
                    }
                }
                hint_move_saved = meta_[best_c].move;
                if (r.visits > 0) hint_score_saved = (int)std::lround(value_to_disc_approx(r.w_sum / (float)r.visits, cfg_.value_temp));
            }
        }

        // Shared V17 root+ply-1 8x D4-TTA cache (zero-waste reuse across 16T solver timeout OR hetero!)
        bool did_root_tta_cache = false;
        int h_K = 0, h_max_k = 0;
        int h_child_sq[34];
        uint64_t h_child_P[34], h_child_O[34];
        float h_gv = 0.0f, h_gw = 0.0f;
        float h_gp_avg[64] = {0};
        float h_cv_opp[34] = {0}, h_cw_opp[34] = {0};
        std::vector<float> h_cp_avg;
        bool seq_solver_timed_out = false;
        uint64_t seq_tt_loss_sq_mask = 0ULL;
        uint64_t seq_tt_exact_mask = 0ULL;
        int8_t   seq_tt_exact_disc[64] = {0};
        uint64_t seq_tt_soft_mask = 0ULL;
        int8_t   seq_tt_soft_disc[64] = {0};
        uint8_t  seq_tt_soft_k[64] = {0};
        uint8_t  seq_tt_soft_wdl[64] = {0}; // 1=proved WDL sign (c_lo>=2 or c_hi<=-2), 0=straddles draw

        if (!run_hetero_here && cfg_.use_solver && (empties <= eff_solver_depth || empties <= eff_mpc_depth)) {
            int hint_score = hint_score_saved, hint_move = hint_move_saved;
            bool did_gpu_root = false;
            bool did_seq_nh_tta = false;
            int gpu_top1_mv = -1, gpu_top2_mv = -1;
            if (cfg_.gpu_root_end && empties >= 18 && empties <= std::max(eff_solver_depth, eff_mpc_depth) && remaining_ms(deadline) >= 4.0) {
                auto* hb = gpu.host_boards_ptr(0);
                if (cfg_.gpu_root_tta) {
                    // V9/V17 upgrade: evaluate 8x D4-TTA of root + all K legal children in ONE ~0.20ms launch!
                    uint64_t mm = moves;
                    while (mm && h_K < 34) {
                        int sq = ctz64(mm); mm &= mm - 1;
                        uint64_t fl = calc_flip_v9(P, O, sq);
                        h_child_sq[h_K] = sq; h_child_P[h_K] = O ^ fl; h_child_O[h_K] = P | fl | (1ULL << sq); h_K++;
                    }
                    h_max_k = std::min(h_K, (std::min(512, gpu.max_batch()) / 8) - 1);
                    int B_tta = (1 + h_max_k) * 8;
                    for (int sym = 0; sym < 8; ++sym) {
                        hb[sym] = {d4_transform_bb_v5(P, sym), d4_transform_bb_v5(O, sym)};
                    }
                    for (int i = 0; i < h_max_k; ++i) {
                        for (int sym = 0; sym < 8; ++sym) {
                            hb[(1 + i) * 8 + sym] = {d4_transform_bb_v5(h_child_P[i], sym), d4_transform_bb_v5(h_child_O[i], sym)};
                        }
                    }
                    gpu.submit_batch(0, B_tta, true);
                    gpu.wait_batch(0);
                    const float* vals = gpu.host_values_ptr(0);
                    const float* wins = gpu.host_wins_ptr(0);
                    const float* pols = gpu.host_policies_ptr(0);
                    float cv_map[64] = {0};
                    for (int sym = 0; sym < 8; ++sym) {
                        h_gv += vals[sym];
                        h_gw += wins[sym];
                        const float* lp = pols + (size_t)sym * 64;
                        const uint8_t* fwd = d4_fwd_lut_[sym];
                        for (int sq = 0; sq < 64; ++sq) h_gp_avg[sq] += lp[fwd[sq]];
                    }
                    h_gv *= 0.125f; h_gw *= 0.125f;
                    for (int sq = 0; sq < 64; ++sq) h_gp_avg[sq] *= 0.125f;
                    h_cp_avg.assign((size_t)h_max_k * 64, 0.0f);
                    float best_cv = -1e9f; int best_cv_sq = -1;
                    for (int i = 0; i < h_max_k; ++i) {
                        float sv = 0.0f, sw = 0.0f;
                        int base = (1 + i) * 8;
                        float* cp = h_cp_avg.data() + (size_t)i * 64;
                        for (int sym = 0; sym < 8; ++sym) {
                            sv += vals[base + sym];
                            sw += wins[base + sym];
                            const float* lp = pols + (size_t)(base + sym) * 64;
                            const uint8_t* fwd = d4_fwd_lut_[sym];
                            for (int sq = 0; sq < 64; ++sq) cp[sq] += lp[fwd[sq]];
                        }
                        h_cv_opp[i] = sv * 0.125f;
                        h_cw_opp[i] = sw * 0.125f;
                        for (int sq = 0; sq < 64; ++sq) cp[sq] *= 0.125f;
                        float my_v = -h_cv_opp[i];
                        cv_map[h_child_sq[i]] = my_v;
                        if (my_v > best_cv) { best_cv = my_v; best_cv_sq = h_child_sq[i]; }
                    }
                    float best_l1 = -1e30f, best_l2 = -1e30f;
                    for (int sq = 0; sq < 64; ++sq) {
                        if ((moves >> sq) & 1ULL) {
                            if (h_gp_avg[sq] > best_l1) { best_l2 = best_l1; gpu_top2_mv = gpu_top1_mv; best_l1 = h_gp_avg[sq]; gpu_top1_mv = sq; }
                            else if (h_gp_avg[sq] > best_l2) { best_l2 = h_gp_avg[sq]; gpu_top2_mv = sq; }
                        }
                    }
                    solver_.set_gpu_root_priors(true, h_gp_avg, (h_max_k == h_K) ? cv_map : nullptr);
                    did_gpu_root = true;
                    did_root_tta_cache = (h_max_k > 0);
                    float gv_comb = (h_max_k == h_K && best_cv_sq >= 0) ? (0.40f * h_gv + 0.60f * best_cv) : h_gv;
                    int gv_i = std::max(-64, std::min(64, (int)std::lround(gv_comb)));
                    if (reused_visits_saved < 256) {
                        hint_score = gv_i;
                        if (h_max_k == h_K && best_cv_sq >= 0) hint_move = best_cv_sq;
                        else if (gpu_top1_mv >= 0) hint_move = gpu_top1_mv;
                    } else {
                        hint_score = (int)std::lround(0.45f * (float)hint_score_saved + 0.55f * (float)gv_i);
                    }
                    // V17/V23 Free Ply-0+1 NeuralHintTT seeding for 16T solver_ (0.00ms extra GPU; preserved even when NH_SEED>0!)
                    if (cfg_.solver_nh >= 1 && empties >= 19) {
                        solver_.clear_neural_hints();
                        solver_.insert_neural_hint(P, O, gv_comb, gpu_top1_mv, gpu_top2_mv);
                        for (int i = 0; i < h_max_k; ++i) {
                            uint64_t om = othello_v6::legal_moves_v6(h_child_P[i], h_child_O[i]);
                            if (!om) continue;
                            const float* cp = h_cp_avg.data() + (size_t)i * 64;
                            int b1 = -1, b2 = -1; float l1 = -1e30f, l2 = -1e30f;
                            while (om) {
                                int sq = ctz64(om); om &= om - 1;
                                if (cp[sq] > l1) { l2 = l1; b2 = b1; l1 = cp[sq]; b1 = sq; }
                                else if (cp[sq] > l2) { l2 = cp[sq]; b2 = sq; }
                            }
                            solver_.insert_neural_hint(h_child_P[i], h_child_O[i], h_cv_opp[i], b1, b2);
                        }
                        solver_.set_neural_hints_active(true);
                        did_seq_nh_tta = true;
                    }
                } else {
                    hb[0] = {P, O};
                    gpu.submit_batch(0, 1, true);
                    gpu.wait_batch(0);
                    float gv = gpu.host_values_ptr(0)[0];
                    const float* gp = gpu.host_policies_ptr(0);
                    float best_l = -1e30f;
                    for (int sq = 0; sq < 64; ++sq) {
                        if (((moves >> sq) & 1ULL) && gp[sq] > best_l) { best_l = gp[sq]; gpu_top1_mv = sq; }
                    }
                    solver_.set_gpu_root_priors(true, gp);
                    did_gpu_root = true;
                    int gv_i = std::max(-64, std::min(64, (int)std::lround(gv)));
                    if (reused_visits_saved < 256) {
                        hint_score = gv_i;
                        if (gpu_top1_mv >= 0) hint_move = gpu_top1_mv;
                    } else {
                        hint_score = (int)std::lround(0.5f * (float)hint_score_saved + 0.5f * (float)gv_i);
                    }
                }
            }
            double rem_ms = remaining_ms(deadline);
            bool direct_exact = (cfg_.direct_exact_20 && empties <= 20 && budget_ms >= 10.0);
            // V28 (#244): route emp=18 through solve_mpc() progressive lvl=3 -> lvl=7 exact ladder!
            bool use_mpc_here = (!direct_exact && empties > 17 && empties <= eff_mpc_depth);
            auto calc_mpc_frac = [&]() -> double {
                double base_f = cfg_.v11_clock ? 0.90
                     : ((empties <= 22) ? ((cfg_.v17_clock >= 9) ? 0.94 : ((cfg_.v17_clock >= 6) ? 0.90 : 0.88))
                     : ((empties >= 26 && cfg_.solver_frac > 0.0f) ? (double)cfg_.solver_frac
                     : ((cfg_.v17_clock >= 6) ? ((empties >= 27) ? 0.86 : 0.88)
                     : ((cfg_.v17_clock == 5) ? 0.88
                     : ((cfg_.v17_clock == 4 && empties >= 26) ? 0.78
                     : ((cfg_.v17_clock == 4 && empties <= 25) ? 0.88 : 0.84))))));
                if (cfg_.mpc_cap_frac > 0.0f && empties >= 25) {
                    // V46: Cap solve_mpc slice at emp=25..28 so MCTS always gets a real budget (35-58%) on timeout!
                    double cap = (double)cfg_.mpc_cap_frac;
                    double e_cap = (empties == 25) ? std::min(0.68, cap + 0.08)
                                 : ((empties <= 27) ? cap : std::max(0.32, cap - 0.13));
                    base_f = std::min(base_f, e_cap);
                }
                if (cfg_.mpc_cap24_frac > 0.0f && (empties == 23 || empties == 24) && rem_ms < 38.0) {
                    // V62 (#668 P2): On tight 16T budgets (<38ms), leave ~10.6ms (~16k GPU sims) for fallback MCTS on timeout!
                    base_f = std::min(base_f, (double)cfg_.mpc_cap24_frac);
                }
                return base_f;
            };
            double solver_ms;
            if (use_mpc_here) {
                solver_ms = rem_ms * calc_mpc_frac();
                if (cfg_.v17_clock >= 8 && empties <= 20 && input_ms >= 9.0) {
                    solver_ms = std::min(input_ms * 0.90, std::max(solver_ms, 4.5));
                }
            } else if (cfg_.v17_clock >= 8 && empties <= 18) {
                solver_ms = std::min(input_ms * 0.92, std::max(rem_ms * 0.92, (empties <= 16) ? 2.0 : 3.0));
            } else if (cfg_.v17_clock >= 6 && empties <= 16) {
                // V28 (#244): strict >=2.0ms floor at emp<=16 so exact MTD(f) NEVER aborts at 0.7ms!
                solver_ms = std::min(input_ms * 0.92, std::max(rem_ms * 0.92, 2.0));
            } else if ((cfg_.fix_end_clock || cfg_.hetero_overlap) && empties <= 14) {
                // NEVER skip emp<=14 exact solve (takes <0.2ms, prevents 12d fast_cpu_2ply blunders!)
                solver_ms = std::min(input_ms * 0.92, std::max(rem_ms * 0.92, 0.80));
            } else {
                solver_ms = (empties <= 18) ? (rem_ms * 0.92) : (rem_ms * 0.88);
            }
            if (solver_ms > 0.08 || (cfg_.v17_clock >= 6 && empties <= 16) || ((cfg_.fix_end_clock || cfg_.hetero_overlap) && empties <= 14)) {
                bool did_nh_seed = false;
                if (cfg_.nh_seed_plies > 0 && empties >= 19 && empties <= eff_mpc_depth && solver_ms >= 8.0) {
                    did_nh_seed = gpu_seed_neural_hints(P, O, empties, gpu, cfg_.nh_seed_plies, std::min(2.2, solver_ms * 0.07), did_seq_nh_tta);
                    rem_ms = remaining_ms(deadline);
                    solver_ms = use_mpc_here ? (rem_ms * calc_mpc_frac()) : (rem_ms * 0.88);
                }
                set_helpers_parked(true);
                int max_lvl = (cfg_.mpc3_cap && empties >= 22) ? 3 : 7;
                int eff_min_lvl = (cfg_.mpc_lvl2_min_emp > 0 && empties < cfg_.mpc_lvl2_min_emp)
                                  ? std::max(3, cfg_.mpc_min_lvl) : cfg_.mpc_min_lvl;
                if ((cfg_.mpc_anytime_23 && empties >= 23) || (cfg_.mpc_anytime_24 && empties >= 24)) {
                    eff_min_lvl = std::min(eff_min_lvl, 2);
                }
                if (cfg_.mpc_anytime_23) solver_.set_mpc_anytime_23(true);
                auto sr = use_mpc_here
                          ? solver_.solve_mpc(P, O, solver_ms, hint_score, hint_move, eff_min_lvl, max_lvl)
                          : solver_.solve(P, O, solver_ms, hint_score, hint_move);
                if (did_nh_seed || did_seq_nh_tta) solver_.set_neural_hints_active(false);
                if (did_gpu_root) solver_.set_gpu_root_priors(false, nullptr);
                stats.nodes += sr.nodes;
                if (sr.completed && sr.best_move >= 0 && ((moves >> sr.best_move) & 1ULL) &&
                    (!use_mpc_here || sr.mpc_level >= eff_min_lvl)) {
                    stats.best_move = sr.best_move;
                    stats.score_disc = (float)sr.exact_score;
                    stats.exact_solved = true;
                    stats.solver_mpc_lvl = use_mpc_here ? sr.mpc_level : 7;
                    stats.elapsed_ms = elapsed_since_ms(t0);
                    return stats;
                }
                // V17.3: 16T solver timed out! Sound TT-bound dominance ONLY: prune move A iff ANOTHER move B has
                // a PROVED LOWER BOUND best_my_lo > -64 strictly beating A's upper bound (c_hi[A] < best_my_lo)!
                // NEVER prune against upper bounds (c_hi) or unsearched moves (best-first search tightens opt_mv FIRST!).
                int c_lo[64], c_hi[64];
                bool c_has[64] = {false};
                int any_b = 0;
                const bool need_end_fb = (empties <= 20 && remaining_ms(deadline) < 2.0) ||
                                         ((cfg_.v17_clock >= 8 || cfg_.mpc_anytime_24) && empties <= 22 && remaining_ms(deadline) < 3.0) ||
                                         (cfg_.tt_soft_seed && empties <= 24 && remaining_ms(deadline) < 2.0 && sr.nodes >= 50000);
                if (cfg_.hetero_tt_fb || cfg_.tt_soft_seed || need_end_fb) {
                    if (cfg_.hetero_tt_fb) seq_solver_timed_out = true;
                    const int tt_min_lvl = std::max(2, std::min(3, cfg_.mpc_min_lvl));
                    int proved_win_sq = -1, proved_win_lo = 0;
                    int best_my_lo = -64;
                    uint64_t mm = moves;
                    while (mm) {
                        int sq = ctz64(mm); mm &= mm - 1;
                        c_lo[sq] = -64; c_hi[sq] = 64;
                        uint64_t fl = calc_flip_v9(P, O, sq);
                        uint64_t cP = O ^ fl, cO = P | fl | (1ULL << sq);
                        int olo = -64, ohi = 64, obm = -1;
                        if (try_probe_tt_bounds(solver_, cP, cO, tt_min_lvl, olo, ohi, obm)) {
                            c_lo[sq] = -ohi; c_hi[sq] = -olo; c_has[sq] = true; any_b++;
                            if (cfg_.hetero_tt_fb && c_lo[sq] == c_hi[sq]) {
                                seq_tt_exact_mask |= (1ULL << sq);
                                seq_tt_exact_disc[sq] = (int8_t)c_lo[sq];
                            }
                            if (c_lo[sq] >= 1 && c_lo[sq] > proved_win_lo) { proved_win_lo = c_lo[sq]; proved_win_sq = sq; }
                            if (c_lo[sq] > best_my_lo) best_my_lo = c_lo[sq];
                        }
                    }
                    if (cfg_.hetero_tt_fb && proved_win_sq >= 0 && ((moves >> proved_win_sq) & 1ULL)) {
                        stats.best_move = proved_win_sq;
                        stats.score_disc = (float)proved_win_lo;
                        stats.exact_solved = true;
                        stats.hetero_tt_veto = true;
                        stats.solver_mpc_lvl = tt_min_lvl;
                        stats.elapsed_ms = elapsed_since_ms(t0);
                        return stats;
                    }
                    if (cfg_.hetero_tt_fb && any_b > 0 && best_my_lo > -64) {
                        uint64_t m2 = moves;
                        while (m2) {
                            int sq = ctz64(m2); m2 &= m2 - 1;
                            if (c_has[sq] && c_hi[sq] < best_my_lo) {
                                seq_tt_loss_sq_mask |= (1ULL << sq);
                            }
                        }
                    }
                    if (cfg_.tt_soft_seed && any_b > 0) {
                        // V62 (#668 P2): Soft-seed MCTS ply-1 from partial TT brackets (<=6d) & upper-bound refutations (c_hi<=-2)
                        bool has_non_refuted = false;
                        uint64_t m_chk = moves;
                        while (m_chk) {
                            int sq = ctz64(m_chk); m_chk &= m_chk - 1;
                            if (!c_has[sq] || c_hi[sq] >= 0) { has_non_refuted = true; break; }
                        }
                        uint64_t m3 = moves;
                        while (m3) {
                            int sq = ctz64(m3); m3 &= m3 - 1;
                            if (((seq_tt_exact_mask | seq_tt_loss_sq_mask) >> sq) & 1ULL) continue;
                            if (!c_has[sq]) continue;
                            if (c_lo[sq] > -64 && c_hi[sq] < 64 && (c_hi[sq] - c_lo[sq]) <= 6) {
                                seq_tt_soft_mask |= (1ULL << sq);
                                seq_tt_soft_disc[sq] = (int8_t)((c_lo[sq] + c_hi[sq]) / 2);
                                seq_tt_soft_k[sq] = 4;
                                seq_tt_soft_wdl[sq] = (c_lo[sq] >= 2 || c_hi[sq] <= -2) ? 1 : 0;
                            } else if (best_my_lo == -64 && has_non_refuted && c_hi[sq] <= -2) {
                                seq_tt_soft_mask |= (1ULL << sq);
                                seq_tt_soft_disc[sq] = (int8_t)c_hi[sq];
                                seq_tt_soft_k[sq] = 3;
                                seq_tt_soft_wdl[sq] = 1;
                            }
                        }
                    }
                }
                // V28 (#244): Zero 0..68-visit MCTS fallback at emp<=20 when <2ms remains — pick best solver TT / partial move!
                if (need_end_fb) {
                    int fb_sq = -1;
                    int fb_lo = -100, fb_hi = -100;
                    if (any_b > 0) {
                        uint64_t m2 = moves;
                        while (m2) {
                            int sq = ctz64(m2); m2 &= m2 - 1;
                            if (!c_has[sq]) continue;
                            if (c_lo[sq] > fb_lo || (c_lo[sq] == fb_lo && c_hi[sq] > fb_hi)) {
                                fb_lo = c_lo[sq]; fb_hi = c_hi[sq]; fb_sq = sq;
                            }
                        }
                    }
                    if (fb_sq < 0 && sr.nodes > 50000 && sr.best_move >= 0 && ((moves >> sr.best_move) & 1ULL)) {
                        fb_sq = sr.best_move;
                    } else if (fb_sq >= 0 && fb_lo == -64 && sr.nodes > 50000 &&
                               sr.best_move >= 0 && ((moves >> sr.best_move) & 1ULL) &&
                               (!c_has[sr.best_move] || c_hi[sr.best_move] >= fb_hi)) {
                        fb_sq = sr.best_move;
                    }
                    if (fb_sq >= 0 && ((moves >> fb_sq) & 1ULL)) {
                        stats.best_move = fb_sq;
                        stats.score_disc = (c_has[fb_sq] && c_lo[fb_sq] > -64 && c_hi[fb_sq] < 64)
                                           ? 0.5f * (float)(c_lo[fb_sq] + c_hi[fb_sq])
                                           : (float)sr.exact_score;
                        stats.exact_solved = false;
                        stats.solver_mpc_lvl = sr.mpc_level;
                        stats.elapsed_ms = elapsed_since_ms(t0);
                        return stats;
                    }
                }
            } else {
                if (did_seq_nh_tta) solver_.set_neural_hints_active(false);
                if (did_gpu_root) solver_.set_gpu_root_priors(false, nullptr);
            }
        }

        // V19 Path 2: GPU-Leaf Batched Alpha-Beta / PVS + Calibrated MPC (emp >= 26 or solver timeout!)
        if (cfg_.gpu_pvs && gpu_pvs_) {
            double gpvs_max_ext;
            if (cfg_.v17_clock >= 2 && cfg_.use_solver) {
                double res_ext = (empties >= 23) ? 22.0 : 8.0;
                double spendable_ext = std::max(0.5, input_ms - res_ext);
                double ext_cap = (empties <= 26) ? 0.70 : 0.52;
                gpvs_max_ext = std::min(budget_ms * 1.50, spendable_ext * ext_cap);
            } else {
                gpvs_max_ext = std::min(budget_ms * 1.60, input_ms * 0.40);
            }
            gpu_pvs_->search(P, O, budget_ms, gpvs_max_ext, t0, deadline, gpu, stats, seq_tt_loss_sq_mask);
            if (seq_solver_timed_out && cfg_.hetero_tt_fb) {
                apply_tt_bound_veto(solver_, P, O, moves, stats);
            }
            stats.elapsed_ms = elapsed_since_ms(t0);
            return stats;
        }

        // V12: 64-CU B=512 2-Ply Alpha-Beta Frame + 8T Zero-Atomic Disjoint MCTS (emp >= 19 when solver didn't finish!)
        if (cfg_.ab_mcts && ab_mcts_ && budget_ms >= 2.5) {
            ab_mcts_->search_midgame(P, O, budget_ms, t0, deadline, gpu, stats);
            stats.elapsed_ms = elapsed_since_ms(t0);
            return stats;
        }

        // H20.2: Standalone Midgame Pattern-AB+MPC (emp >= 23, uses 16T or 8T CCD1!)
        if (cfg_.midab_only && midab_ && cfg_.use_solver && empties >= 23) {
            double ab_ms = std::max(0.5, remaining_ms(deadline) * 0.96);
            auto mr = midab_->search(P, O, ab_ms, hint_move_saved, 18);
            stats.best_move = (mr.best_move >= 0 && ((moves >> mr.best_move) & 1ULL)) ? mr.best_move : ctz64(moves);
            stats.score_disc = (float)mr.best_score_cd * 0.01f;
            stats.nodes += mr.nodes;
            stats.ab_depth = mr.depth_completed;
            stats.ab_nodes = mr.nodes;
            stats.ab_ms = mr.elapsed_ms;
            stats.elapsed_ms = elapsed_since_ms(t0);
            return stats;
        }

        // H20.3: Simultaneous CCD0-8T+GPU MCTS || CCD1-8T Midgame Pattern-AB!
        bool run_midab_fuse = (cfg_.h20_fuse && midab_ && cfg_.use_solver && empties >= 23 && budget_ms >= 2.0);
        MidgamePatternABV5::SearchResult midab_res;
        std::thread midab_th;
        if (run_midab_fuse) {
            double h_ms = std::max(1.0, remaining_ms(deadline) * 0.90);
            int hm = hint_move_saved;
            midab_th = std::thread([this, P, O, h_ms, hm, &midab_res]() {
#if defined(__linux__)
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(8, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#endif
                midab_res = midab_->search(P, O, h_ms, hm, 18);
            });
        }
        auto finish_midab_fuse = [&]() {
            if (!run_midab_fuse) return;
            midab_->abort_now();
            if (midab_th.joinable()) midab_th.join();
            stats.ab_depth = midab_res.depth_completed;
            stats.ab_nodes = midab_res.nodes;
            stats.ab_ms = midab_res.elapsed_ms;
            int best_ab = midab_res.best_move;
            int d_ab = midab_res.depth_completed;
            if (best_ab < 0 || !((moves >> best_ab) & 1ULL) || d_ab < 6) return;
            float v_ab_best = (float)midab_res.best_score_cd * 0.01f;
            int d_warm = std::max(4, d_ab - 2);

            if (cfg_.h20_veto_d > 0.0f && d_ab >= 8 && stats.best_move != best_ab && stats.best_move >= 0) {
                int sc_cd = 0;
                if (midab_->eval_root_move_warm(P, O, stats.best_move, d_warm, 0.80, sc_cd)) {
                    float v_ab_mcts = (float)sc_cd * 0.01f;
                    if ((v_ab_best - v_ab_mcts) >= cfg_.h20_veto_d) {
                        stats.best_move = best_ab;
                        stats.score_disc = v_ab_best;
                        stats.ab_vetoed = true;
                    }
                }
            } else if (cfg_.h20_fuse_w > 0.0f && root_idx_ >= 0) {
                const HotNode& r = hot_[root_idx_];
                if ((r.flags & F_EXPANDED) && r.num_children > 0) {
                    struct CandF { int sq; int32_t v; float disc_m; };
                    CandF cf[34]; int nf = 0; int32_t max_v = 1;
                    for (int i = 0; i < (int)r.num_children; ++i) {
                        int32_t cidx = r.first_child + i;
                        const HotNode& ch = hot_[cidx];
                        int sq = meta_[cidx].move;
                        if (sq < 0 || sq >= 64) continue;
                        if (ch.visits > max_v) max_v = ch.visits;
                        float qm = (ch.visits > 0) ? (float)(-ch.w_sum / (double)ch.visits) : -0.5f;
                        float qmm = (ch.visits > 0) ? (float)(-ch.mm_val) : qm;
                        float qbl = (ch.visits >= 16) ? ((1.0f - cur_root_mm_) * qm + cur_root_mm_ * qmm) : qm;
                        cf[nf++] = {sq, ch.visits, value_to_disc_approx(qbl, cfg_.value_temp)};
                    }
                    std::sort(cf, cf + nf, [](const CandF& a, const CandF& b) { return a.v > b.v; });
                    int eval_sqs[6]; float eval_dm[6]; int ne = 0;
                    bool has_ab = false;
                    for (int i = 0; i < std::min(4, nf); ++i) {
                        eval_sqs[ne] = cf[i].sq; eval_dm[ne] = cf[i].disc_m; ne++;
                        if (cf[i].sq == best_ab) has_ab = true;
                    }
                    if (!has_ab) {
                        float dm_ab = -10.0f;
                        for (int i = 0; i < nf; ++i) if (cf[i].sq == best_ab) { dm_ab = cf[i].disc_m; break; }
                        eval_sqs[ne] = best_ab; eval_dm[ne] = dm_ab; ne++;
                    }
                    float w = cfg_.h20_fuse_w;
                    float best_f = -1e9f; int pick_sq = stats.best_move;
                    bool all_ok = true;
                    float eval_vab[6];
                    for (int i = 0; i < ne; ++i) {
                        int sq = eval_sqs[i];
                        if (sq == best_ab) { eval_vab[i] = v_ab_best; }
                        else {
                            int sc_cd = 0;
                            if (midab_->eval_root_move_warm(P, O, sq, d_warm, 0.55, sc_cd)) {
                                eval_vab[i] = (float)sc_cd * 0.01f;
                            } else if (midab_res.root_valid[sq]) {
                                eval_vab[i] = (float)midab_res.root_scores_cd[sq] * 0.01f;
                            } else {
                                all_ok = false; break;
                            }
                        }
                    }
                    if (all_ok) {
                        for (int i = 0; i < ne; ++i) {
                            float f = (1.0f - w) * eval_dm[i] + w * eval_vab[i];
                            if (f > best_f) { best_f = f; pick_sq = eval_sqs[i]; }
                        }
                        if (pick_sq != stats.best_move) stats.ab_vetoed = true;
                        stats.best_move = pick_sq;
                    }
                }
            }
        };

        // V21 Top-K MCTS-Filtered 16T solve_mpc Verification at emp=topk_lo..topk_hi (above eff_mpc_depth!)
        const bool run_topk_verify = (!run_hetero_here && cfg_.topk_verify >= 2 && cfg_.use_solver &&
                                      empties >= cfg_.topk_lo && empties <= cfg_.topk_hi &&
                                      empties > eff_mpc_depth && empties > eff_solver_depth &&
                                      budget_ms >= 22.0 && popcnt64(moves) > cfg_.topk_verify);
        // V24/V52 Bimodal-Fork Top-2/3 Terminal MPC Solver at emp=23..fork_solve_emp (MCTS first -> solve_fork_mpc ONLY on forks!)
        const bool run_fork_solve = (!run_hetero_here && !run_topk_verify && cfg_.fork_solve_emp > 0 && cfg_.use_solver &&
                                     empties > eff_mpc_depth && empties > eff_solver_depth &&
                                     empties >= 23 && empties <= cfg_.fork_solve_emp &&
                                     popcnt64(moves) >= 2 && budget_ms >= 15.0);
        const auto total_deadline_topk = deadline;
        double mcts_phase_budget_ms = budget_ms;
        if (run_topk_verify) {
            mcts_phase_budget_ms = std::max(8.0, budget_ms * (double)std::max(0.25f, std::min(0.75f, cfg_.topk_mcts_frac)));
            deadline = t0 + std::chrono::microseconds((int64_t)(mcts_phase_budget_ms * 1000.0));
        } else if (run_fork_solve) {
            mcts_phase_budget_ms = (empties <= 26) ? std::max(10.0, std::min(budget_ms * 0.65, 28.0))
                                                   : std::min(budget_ms, 38.0);
            deadline = t0 + std::chrono::microseconds((int64_t)(mcts_phase_budget_ms * 1000.0));
        }

        // V9/V17.4 Dynamic Clock bounds (V17_CLOCK>=2 enforces hard endgame reserve on panic extension too!)
        const bool allow_dyn = !run_topk_verify && cfg_.dyn_clock && cfg_.use_solver && empties >= 23 && budget_ms >= 15.0;
        double max_ext_ms;
        if (cfg_.v17_clock == 10 && cfg_.use_solver) {
            // V57 (clk=10): Golden-Peak MPC_DEPTH=24 dynamic clock panic-extension guard!
            double res_ext = (empties >= 27) ? std::min(input_ms * 0.46, 108.0)
                           : ((empties >= 25) ? std::min(input_ms * 0.46, 70.0)
                           : ((empties >= 23) ? std::min(input_ms * 0.34, 24.0) : 13.0));
            double spendable_ext = std::max(0.5, input_ms - res_ext);
            double ext_cap = (empties <= 24) ? 0.96 : ((empties <= 26) ? 0.68 : ((empties <= 28) ? 0.62 : ((empties <= 30) ? 0.54 : 0.44)));
            max_ext_ms = std::min(budget_ms * 1.30, spendable_ext * ext_cap);
        } else if ((cfg_.v17_clock == 9 || cfg_.v17_clock == 11) && cfg_.use_solver) {
            // V55 (clk=9) / V62 (clk=11): Hard-protect downstream MCTS (25-26, 23-24) AND emp=19..22 exact-solve reserve during panic extensions!
            double res_ext = (empties >= 27) ? std::min(input_ms * 0.55, 136.0)
                           : ((empties >= 25) ? std::min(input_ms * 0.58, 92.0)
                           : ((empties >= 23) ? std::min(input_ms * 0.54, 52.0) : 16.0));
            double spendable_ext = std::max(0.5, input_ms - res_ext);
            double ext_cap = (empties <= 24) ? 0.95 : ((empties <= 26) ? 0.68 : ((empties <= 28) ? 0.62 : ((empties <= 30) ? 0.54 : 0.44)));
            max_ext_ms = std::min(budget_ms * 1.30, spendable_ext * ext_cap);
        } else if (cfg_.v17_clock >= 6 && cfg_.use_solver) {
            // V28/V29/V53: When dyn_clock_v53=1 and eff_mpc_depth<=22, drop stale MPC-d28 reserves (75/70/45 -> 18ms) so emp=26..28 forks spend banked clock!
            double res_ext = (cfg_.dyn_clock_v53 && eff_mpc_depth <= 22 && empties >= 23 && empties <= 28)
                             ? ((cfg_.v17_clock >= 7) ? 16.0 : 18.0)
                             : ((empties == 26) ? 45.0 : ((empties == 27) ? 70.0 : ((empties == 28) ? 75.0 : ((empties >= 23) ? ((cfg_.v17_clock >= 7) ? 16.0 : 20.0) : ((cfg_.v17_clock >= 7) ? 7.0 : 8.0)))));
            double spendable_ext = std::max(0.5, input_ms - res_ext);
            double ext_cap = (empties <= 24) ? 0.92 : ((empties <= 26) ? 0.78 : ((empties <= 28) ? 0.72 : ((empties <= 30) ? 0.52 : 0.42)));
            max_ext_ms = std::min(budget_ms * 1.35, spendable_ext * ext_cap);
        } else if (cfg_.v17_clock == 5 && cfg_.use_solver) {
            // V22: Solver-First Power Clock — protect >=50ms for emp=24/25 while giving emp=26..28 full solver+MCTS power!
            double res_ext = (empties == 26) ? 52.0 : ((empties == 27) ? 50.0 : ((empties >= 23) ? 12.0 : 4.5));
            double spendable_ext = std::max(0.5, input_ms - res_ext);
            double ext_cap = (empties <= 24) ? 0.95 : ((empties <= 26) ? 0.76 : ((empties == 27) ? 0.68 : ((empties == 28) ? 0.54 : 0.48)));
            max_ext_ms = std::min(budget_ms * 1.45, spendable_ext * ext_cap);
        } else if (cfg_.v17_clock == 4 && cfg_.use_solver) {
            // V21: Hard-protect >=64ms for emp=24/25 & cap emp=28 panic extension at 0.38!
            double res_ext = (empties == 26) ? 64.0 : ((empties == 27) ? 58.0 : ((empties >= 23) ? 14.0 : 4.5));
            double spendable_ext = std::max(0.5, input_ms - res_ext);
            double ext_cap = (empties <= 24) ? 0.95 : ((empties <= 26) ? 0.70 : ((empties == 27) ? 0.64 : ((empties == 28) ? 0.38 : 0.50)));
            max_ext_ms = std::min(budget_ms * 1.45, spendable_ext * ext_cap);
        } else if (cfg_.v17_clock >= 2 && cfg_.use_solver) {
            double res_ext = (empties >= 23) ? 22.0 : 8.0;
            double spendable_ext = std::max(0.5, input_ms - res_ext);
            double ext_cap = (empties <= 26) ? 0.70 : 0.52;
            max_ext_ms = std::min(budget_ms * 1.50, spendable_ext * ext_cap);
        } else {
            max_ext_ms = std::min(budget_ms * 1.65, input_ms * 0.40);
        }

        // H17.2(b) / V17: Launch CCD1-8T solver thread in parallel with CCD0-8T + RX 9070 XT GPU-MCTS!
        // V17 Upgrade: optional 0.18ms 8x D4-TTA root+all-children GPU seeding for ccd1_solver_ (+ free NeuralHintTT + zero-waste MCTS reuse!)
        std::atomic<bool> hetero_exact_done{false};
        ExactEndgameSolverV5::SolveResult hetero_res{-1, 0, false, false, 0, 0};
        std::thread hetero_th;
        bool did_hetero_tta = false;
        bool did_hetero_nh = false;

        if (run_hetero_here) {
            stats.hetero_ran = true;
            int hs = hint_score_saved, hm = hint_move_saved;
            if (cfg_.hetero_tta && cfg_.gpu_root_end && remaining_ms(deadline) >= 1.5) {
                uint64_t mm = moves;
                while (mm && h_K < 34) {
                    int sq = ctz64(mm); mm &= mm - 1;
                    uint64_t fl = calc_flip_v9(P, O, sq);
                    h_child_sq[h_K] = sq;
                    h_child_P[h_K] = O ^ fl;
                    h_child_O[h_K] = P | fl | (1ULL << sq);
                    h_K++;
                }
                h_max_k = std::min(h_K, (std::min(512, gpu.max_batch()) / 8) - 1);
                if (h_max_k > 0) {
                    auto tb_tta = std::chrono::steady_clock::now();
                    auto* hb = gpu.host_boards_ptr(0);
                    int B_tta = (1 + h_max_k) * 8;
                    for (int sym = 0; sym < 8; ++sym) {
                        hb[sym] = {d4_transform_bb_v5(P, sym), d4_transform_bb_v5(O, sym)};
                    }
                    for (int i = 0; i < h_max_k; ++i) {
                        for (int sym = 0; sym < 8; ++sym) {
                            hb[(1 + i) * 8 + sym] = {d4_transform_bb_v5(h_child_P[i], sym), d4_transform_bb_v5(h_child_O[i], sym)};
                        }
                    }
                    gpu.submit_batch(0, B_tta, true);
                    gpu.wait_batch(0);
                    double dt_tta = elapsed_since_ms(tb_tta);
                    est_batch_ms_ = std::max(0.04, std::min(0.45, 0.70 * est_batch_ms_ + 0.30 * dt_tta));
                    stats.gpu_batches++;

                    const float* vals = gpu.host_values_ptr(0);
                    const float* wins = gpu.host_wins_ptr(0);
                    const float* pols = gpu.host_policies_ptr(0);
                    for (int sym = 0; sym < 8; ++sym) {
                        h_gv += vals[sym];
                        h_gw += wins[sym];
                        const float* lp = pols + (size_t)sym * 64;
                        const uint8_t* fwd = d4_fwd_lut_[sym];
                        for (int sq = 0; sq < 64; ++sq) h_gp_avg[sq] += lp[fwd[sq]];
                    }
                    h_gv *= 0.125f; h_gw *= 0.125f;
                    for (int sq = 0; sq < 64; ++sq) h_gp_avg[sq] *= 0.125f;

                    h_cp_avg.assign((size_t)h_max_k * 64, 0.0f);
                    float cv_map[64] = {0};
                    float best_cv = -1e9f; int best_cv_sq = -1;
                    for (int i = 0; i < h_max_k; ++i) {
                        float sv = 0.0f, sw = 0.0f;
                        int base = (1 + i) * 8;
                        float* cp = h_cp_avg.data() + (size_t)i * 64;
                        for (int sym = 0; sym < 8; ++sym) {
                            sv += vals[base + sym];
                            sw += wins[base + sym];
                            const float* lp = pols + (size_t)(base + sym) * 64;
                            const uint8_t* fwd = d4_fwd_lut_[sym];
                            for (int sq = 0; sq < 64; ++sq) cp[sq] += lp[fwd[sq]];
                        }
                        h_cv_opp[i] = sv * 0.125f;
                        h_cw_opp[i] = sw * 0.125f;
                        for (int sq = 0; sq < 64; ++sq) cp[sq] *= 0.125f;
                        float my_v = -h_cv_opp[i];
                        cv_map[h_child_sq[i]] = my_v;
                        if (my_v > best_cv) { best_cv = my_v; best_cv_sq = h_child_sq[i]; }
                    }

                    int gpu_top1_mv = -1, gpu_top2_mv = -1;
                    float best_l1 = -1e30f, best_l2 = -1e30f;
                    for (int i = 0; i < h_K; ++i) {
                        int sq = h_child_sq[i];
                        float l = h_gp_avg[sq];
                        if (l > best_l1) { best_l2 = best_l1; gpu_top2_mv = gpu_top1_mv; best_l1 = l; gpu_top1_mv = sq; }
                        else if (l > best_l2) { best_l2 = l; gpu_top2_mv = sq; }
                    }

                    ccd1_solver_->set_gpu_root_priors(true, h_gp_avg, (h_max_k == h_K) ? cv_map : nullptr);
                    did_hetero_tta = true;
                    did_root_tta_cache = true;

                    float gv_comb = (h_max_k == h_K && best_cv_sq >= 0) ? (0.40f * h_gv + 0.60f * best_cv) : h_gv;
                    int gv_i = std::max(-64, std::min(64, (int)std::lround(gv_comb)));
                    if (reused_visits_saved < 256) {
                        hs = gv_i;
                        if (h_max_k == h_K && best_cv_sq >= 0) hm = best_cv_sq;
                        else if (gpu_top1_mv >= 0) hm = gpu_top1_mv;
                    } else {
                        hs = (int)std::lround(0.45f * (float)hint_score_saved + 0.55f * (float)gv_i);
                    }

                    // V17 Free Ply-0+1 NeuralHintTT seeding (0 extra GPU calls!) + optional Ply-2 beam (1 small ~60us launch!)
                    if (cfg_.hetero_nh >= 1) {
                        ccd1_solver_->clear_neural_hints();
                        ccd1_solver_->insert_neural_hint(P, O, gv_comb, gpu_top1_mv, gpu_top2_mv);
                        struct P2Node { uint64_t P, O; };
                        P2Node p2_buf[96]; int n_p2 = 0;
                        int child_ord[34];
                        for (int i = 0; i < h_max_k; ++i) child_ord[i] = i;
                        std::sort(child_ord, child_ord + h_max_k, [&](int a, int b) {
                            return (-h_cv_opp[a]) > (-h_cv_opp[b]);
                        });
                        for (int oi = 0; oi < h_max_k; ++oi) {
                            int i = child_ord[oi];
                            uint64_t om = othello_v6::legal_moves_v6(h_child_P[i], h_child_O[i]);
                            if (!om) continue;
                            const float* cp = h_cp_avg.data() + (size_t)i * 64;
                            int sqs[32]; float lgs[32]; int nc = 0;
                            uint64_t m2 = om;
                            while (m2 && nc < 32) { int sq = ctz64(m2); m2 &= m2 - 1; sqs[nc] = sq; lgs[nc] = cp[sq]; nc++; }
                            int top_n = std::min(nc, (cfg_.hetero_nh >= 2 && oi < 8) ? 4 : 2);
                            for (int k = 0; k < top_n; ++k) {
                                int bi = k;
                                for (int j = k + 1; j < nc; ++j) if (lgs[j] > lgs[bi]) bi = j;
                                if (bi != k) { std::swap(sqs[k], sqs[bi]); std::swap(lgs[k], lgs[bi]); }
                            }
                            ccd1_solver_->insert_neural_hint(h_child_P[i], h_child_O[i], h_cv_opp[i],
                                                             (nc >= 1) ? sqs[0] : -1, (nc >= 2) ? sqs[1] : -1);
                            if (cfg_.hetero_nh >= 2 && oi < 8 && empties >= 24) {
                                for (int k = 0; k < top_n && n_p2 < 64; ++k) {
                                    uint64_t fl2 = calc_flip_v9(h_child_P[i], h_child_O[i], sqs[k]);
                                    uint64_t gP = h_child_O[i] ^ fl2, gO = h_child_P[i] | fl2 | (1ULL << sqs[k]);
                                    if (!ccd1_solver_->has_neural_hint(gP, gO)) {
                                        p2_buf[n_p2++] = {gP, gO};
                                    }
                                }
                            }
                        }
                        if (cfg_.hetero_nh >= 2 && n_p2 > 0 && remaining_ms(deadline) >= 5.0) {
                            auto* hb2 = gpu.host_boards_ptr(0);
                            for (int j = 0; j < n_p2; ++j) hb2[j] = {p2_buf[j].P, p2_buf[j].O};
                            gpu.submit_batch(0, n_p2, true);
                            gpu.wait_batch(0);
                            stats.gpu_batches++;
                            const float* v2 = gpu.host_values_ptr(0);
                            const float* p2 = gpu.host_policies_ptr(0);
                            for (int j = 0; j < n_p2; ++j) {
                                uint64_t gm = othello_v6::legal_moves_v6(p2_buf[j].P, p2_buf[j].O);
                                if (!gm) continue;
                                const float* lp2 = p2 + (size_t)j * 64;
                                int b1 = -1, b2 = -1; float l1 = -1e30f, l2 = -1e30f;
                                while (gm) {
                                    int sq = ctz64(gm); gm &= gm - 1;
                                    float lv = lp2[sq];
                                    if (lv > l1) { l2 = l1; b2 = b1; l1 = lv; b1 = sq; }
                                    else if (lv > l2) { l2 = lv; b2 = sq; }
                                }
                                ccd1_solver_->insert_neural_hint(p2_buf[j].P, p2_buf[j].O, v2[j], b1, b2);
                            }
                        }
                        ccd1_solver_->set_neural_hints_active(true);
                        did_hetero_nh = true;
                    }
                }
            }

            double h_rem = remaining_ms(deadline);
            if (allow_dyn) h_rem = std::max(h_rem, max_ext_ms - elapsed_since_ms(t0));
            double h_ms = std::max(1.0, h_rem * 0.98);
            int min_l = (cfg_.hetero_hi >= cfg_.hetero_lo || cfg_.hetero_23_24) ? std::max(3, cfg_.mpc_min_lvl) : 2;
            int max_l = (cfg_.mpc3_cap || empties >= 24) ? 3 : 7;
            int done_l = (cfg_.mpc3_cap || empties >= 24) ? 3 : 7;
            hetero_th = std::thread([this, P, O, h_ms, hs, hm, min_l, max_l, done_l, &hetero_res, &hetero_exact_done]() {
#if defined(__linux__)
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(8, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#endif
                hetero_res = ccd1_solver_->solve_mpc(P, O, h_ms, hs, hm, min_l, max_l);
                if (hetero_res.completed && hetero_res.mpc_level >= done_l) {
                    hetero_exact_done.store(true, std::memory_order_release);
                }
            });
        }
        auto finish_hetero_override = [&]() {
            if (!run_hetero_here) {
                if (seq_solver_timed_out && cfg_.hetero_tt_fb) {
                    apply_tt_bound_veto(solver_, P, O, moves, stats);
                }
                return;
            }
            if (!hetero_exact_done.load(std::memory_order_acquire)) {
                ccd1_solver_->abort_now();
            }
            if (hetero_th.joinable()) hetero_th.join();
            if (did_hetero_nh) ccd1_solver_->set_neural_hints_active(false);
            if (did_hetero_tta) ccd1_solver_->set_gpu_root_priors(false, nullptr);
            stats.nodes += hetero_res.nodes;
            if (hetero_res.completed && hetero_res.best_move >= 0 && ((moves >> hetero_res.best_move) & 1ULL) &&
                (hetero_res.mpc_level >= 3 || (empties <= 22 && hetero_res.mpc_level >= 2))) {
                stats.best_move = hetero_res.best_move;
                stats.score_disc = (float)hetero_res.exact_score;
                stats.exact_solved = true;
                stats.hetero_solved = true;
                stats.solver_mpc_lvl = hetero_res.mpc_level;
                return;
            }
            if (cfg_.hetero_tt_fb) {
                apply_tt_bound_veto(*ccd1_solver_, P, O, moves, stats);
            }
        };

        // 2. Prepare / reuse SINGLE deep tree with ZERO per-move compact_subtree!
        int32_t reused = find_reusable_root(P, O);
        if (reused >= 0 && hot_[reused].visits >= 1) {
            stats.reused_visits = hot_[reused].visits;
            if (nodes_size_ > cfg_.compact_threshold) {
                auto tc0 = std::chrono::steady_clock::now();
                compact_subtree(reused);
                stats.compact_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc0).count();
            } else {
                root_idx_ = reused;
                hot_[root_idx_].parent = -1;
                in_flight_[root_idx_] = 0;
                queued_[root_idx_] = 0;
            }
        } else {
            nodes_size_ = 1;
            root_idx_ = 0;
            hot_[0] = HotNode{};
            in_flight_[0] = 0;
            queued_[0] = 0;
            boards_[0] = ColdBoard{P, O};
            meta_[0] = ColdMeta{-1, 0};
        }

        if ((hot_[root_idx_].flags & F_EXPANDED) && hot_[root_idx_].num_children > 0 && remaining_ms(deadline) < est_batch_ms_ * 1.10) {
            pick_root_move(stats); finish_hetero_override(); finish_midab_fuse(); stats.elapsed_ms = elapsed_since_ms(t0); return stats;
        }

        if (did_root_tta_cache) {
            // V17 Zero-Waste MCTS Reuse: populate EvalCache + expand/refresh root & ply-1 directly from 8x D4-TTA!
            const float inv_t = 1.0f / std::max(0.1f, cfg_.pol_temp);
            auto cache_tta_board = [&](uint64_t bP, uint64_t bO, float v_d, float w_l, const float* p64) {
                uint64_t lm = othello_v6::legal_moves_v6(bP, bO);
                if (!lm) {
                    cache_.store_bucket(hash_pos_tb(bP, bO) & cache_.mask(), bP, bO, 0ULL, 0, v_d, w_l, nullptr);
                    return;
                }
                float lgs[34], prs[34], max_l = -1e30f; int nc = 0;
                uint64_t m = lm;
                while (m) { int sq = ctz64(m); m &= m - 1; float l = p64[sq]; lgs[nc++] = l; if (l > max_l) max_l = l; }
                float se = 0.0f;
                for (int k = 0; k < nc; ++k) { prs[k] = fast_expf_tb((lgs[k] - max_l) * inv_t); se += prs[k]; }
                float inv_s = (se > 0.0f) ? (1.0f / se) : (1.0f / (float)nc);
                for (int k = 0; k < nc; ++k) prs[k] *= inv_s;
                cache_.store_bucket(hash_pos_tb(bP, bO) & cache_.mask(), bP, bO, lm, nc, v_d, w_l, prs);
            };
            if (!(hot_[root_idx_].flags & F_EXPANDED)) {
                float tmp_p[34]; int tmp_n = 0;
                uint64_t lm0 = expand_node_eager(root_idx_, h_gp_avg, tmp_p, tmp_n);
                cache_.store_bucket(hash_pos_tb(P, O) & cache_.mask(), P, O, lm0, tmp_n, h_gv, h_gw, tmp_p);
                float v0 = (hot_[root_idx_].flags & F_EXACT_VAL)
                           ? exact_disc_to_value_at(meta_[root_idx_].exact_disc, root_idx_)
                           : eval_leaf_value(h_gv, h_gw);
                backup_path(root_idx_, v0, false);
                stats.nodes++;
                int32_t fc = hot_[root_idx_].first_child;
                if (fc >= 0 && (int)hot_[root_idx_].num_children == h_K) {
                    for (int i = 0; i < h_max_k; ++i) {
                        int32_t cidx = fc + i;
                        if (meta_[cidx].move != h_child_sq[i]) continue;
                        const float* cp = h_cp_avg.data() + (size_t)i * 64;
                        uint64_t lmc = expand_node_eager(cidx, cp, tmp_p, tmp_n);
                        cache_.store_bucket(hash_pos_tb(h_child_P[i], h_child_O[i]) & cache_.mask(),
                                            h_child_P[i], h_child_O[i], lmc, tmp_n, h_cv_opp[i], h_cw_opp[i], tmp_p);
                        float vc = (hot_[cidx].flags & F_EXACT_VAL)
                                   ? exact_disc_to_value_at(meta_[cidx].exact_disc, cidx)
                                   : eval_leaf_value(h_cv_opp[i], h_cw_opp[i]);
                        backup_path(cidx, vc, false);
                        stats.nodes++;
                    }
                }
            } else {
                auto refresh_node_priors = [&](int32_t nidx, float v_d, float w_l, const float* p64) {
                    HotNode& nd = hot_[nidx];
                    if (!(nd.flags & F_EXPANDED) || nd.num_children <= 0 || nd.first_child < 0) return;
                    int nc = (int)nd.num_children;
                    if (nc == 1 && meta_[nd.first_child].move < 0) return;
                    float lgs[34], prs[34], max_l = -1e30f;
                    for (int k = 0; k < nc; ++k) {
                        int sq = meta_[nd.first_child + k].move;
                        float l = (sq >= 0 && sq < 64) ? p64[sq] : -10.0f;
                        lgs[k] = l; if (l > max_l) max_l = l;
                    }
                    float se = 0.0f;
                    for (int k = 0; k < nc; ++k) { prs[k] = fast_expf_tb((lgs[k] - max_l) * inv_t); se += prs[k]; }
                    float inv_s = (se > 0.0f) ? (1.0f / se) : (1.0f / (float)nc);
                    for (int k = 0; k < nc; ++k) { prs[k] *= inv_s; hot_[nd.first_child + k].prior = prs[k]; }
                    uint64_t nP = boards_[nidx].P, nO = boards_[nidx].O;
                    cache_.store_bucket(hash_pos_tb(nP, nO) & cache_.mask(), nP, nO, othello_v6::legal_moves_v6(nP, nO), nc, v_d, w_l, prs);
                };
                refresh_node_priors(root_idx_, h_gv, h_gw, h_gp_avg);
                int32_t fc = hot_[root_idx_].first_child;
                int rnc = (int)hot_[root_idx_].num_children;
                for (int i = 0; i < h_max_k; ++i) {
                    const float* cp = h_cp_avg.data() + (size_t)i * 64;
                    if (fc >= 0 && i < rnc && meta_[fc + i].move == h_child_sq[i] && (hot_[fc + i].flags & F_EXPANDED)) {
                        refresh_node_priors(fc + i, h_cv_opp[i], h_cw_opp[i], cp);
                    } else {
                        cache_tta_board(h_child_P[i], h_child_O[i], h_cv_opp[i], h_cw_opp[i], cp);
                    }
                }
            }
        } else if (!(hot_[root_idx_].flags & F_EXPANDED)) {
            if (input_ms < std::max(0.55, est_batch_ms_ * 2.2)) {
                stats.best_move = fast_cpu_2ply(P, O, stats);
                finish_hetero_override();
                finish_midab_fuse();
                stats.elapsed_ms = elapsed_since_ms(t0); return stats;
            }
            if (cfg_.use_d4_tta_root) seed_root_d4_tta8(P, O, gpu, stats);
            else                      seed_root_2ply_bfs(P, O, gpu, stats);
        } else if (cfg_.use_d4_tta_root && remaining_ms(deadline) > est_batch_ms_ * 4.0) {
            refresh_root_d4_tta8(P, O, gpu, stats);
        }

        // V17: If 16T sequential solver timed out & proved some root moves losing, prune them BEFORE fallback MCTS starts!
        if (seq_tt_loss_sq_mask != 0ULL && root_idx_ >= 0 && (hot_[root_idx_].flags & F_EXPANDED) &&
            hot_[root_idx_].first_child >= 0 && hot_[root_idx_].num_children > 1 && hot_[root_idx_].num_children <= 64) {
            const HotNode& rr = hot_[root_idx_];
            uint64_t all_m = (rr.num_children == 64) ? ~0ULL : ((1ULL << rr.num_children) - 1ULL);
            uint64_t loss_m = 0ULL;
            for (int i = 0; i < (int)rr.num_children; ++i) {
                int sq = meta_[rr.first_child + i].move;
                if (sq >= 0 && sq < 64 && ((seq_tt_loss_sq_mask >> sq) & 1ULL)) loss_m |= (1ULL << i);
            }
            uint64_t surv = all_m & ~loss_m;
            if (loss_m != 0ULL && surv != 0ULL) {
                stats.hetero_tt_pruned += popcnt64(loss_m);
                root_active_mask_ = surv;
            }
        }
        // V20: Soft-seed MCTS ply-1 children with resolved exact TT scores after 16T solver timeout!
        if (cfg_.tt_seed_mcts > 0 && seq_tt_exact_mask != 0ULL && root_idx_ >= 0 &&
            (hot_[root_idx_].flags & F_EXPANDED) && hot_[root_idx_].first_child >= 0) {
            const HotNode& rr = hot_[root_idx_];
            int k_seed = std::min(32, cfg_.tt_seed_mcts);
            for (int i = 0; i < (int)rr.num_children; ++i) {
                int32_t cidx = rr.first_child + i;
                int sq = meta_[cidx].move;
                if (sq < 0 || sq >= 64 || !((seq_tt_exact_mask >> sq) & 1ULL)) continue;
                if ((hot_[cidx].flags & F_EXACT_VAL) || hot_[cidx].visits >= k_seed * 2) continue;
                float vc = exact_disc_to_value_at(-seq_tt_exact_disc[sq], cidx);
                for (int s = 0; s < k_seed; ++s) backup_path(cidx, vc, false);
            }
        }
        // V62 (#668 P2): Soft-seed MCTS ply-1 children from partial TT brackets (<=6d) & upper-bound refutations (c_hi<=-2)
        if (cfg_.tt_soft_seed && seq_tt_soft_mask != 0ULL && root_idx_ >= 0 &&
            (hot_[root_idx_].flags & F_EXPANDED) && hot_[root_idx_].first_child >= 0) {
            const HotNode& rr = hot_[root_idx_];
            for (int i = 0; i < (int)rr.num_children; ++i) {
                int32_t cidx = rr.first_child + i;
                int sq = meta_[cidx].move;
                if (sq < 0 || sq >= 64 || !((seq_tt_soft_mask >> sq) & 1ULL)) continue;
                int k_s = (int)seq_tt_soft_k[sq];
                if (k_s <= 0 || (hot_[cidx].flags & F_EXACT_VAL) || hot_[cidx].visits >= k_s * 2) continue;
                int d_ch = -(int)seq_tt_soft_disc[sq];
                float v_smooth = std::tanh((float)d_ch / cfg_.value_temp);
                float vc = seq_tt_soft_wdl[sq] ? (0.5f * exact_disc_to_value_at(d_ch, cidx) + 0.5f * v_smooth) : v_smooth;
                for (int s = 0; s < k_s; ++s) backup_path(cidx, vc, false);
            }
        }

        if (remaining_ms(deadline) < est_batch_ms_ * 1.12 || hetero_exact_done.load(std::memory_order_acquire)) {
            pick_root_move(stats); finish_hetero_override(); finish_midab_fuse(); stats.elapsed_ms = elapsed_since_ms(t0); return stats;
        }

        int active_t = (n_threads_ > 1 && budget_ms >= 1.2) ? n_threads_ : 1;
        const bool activate_ccd1 = (run_ccd1_daemon && empties >= 23 && empties <= 38);
        const bool use_dual = (peer_tree_ != nullptr && !run_hetero_here && !run_midab_fuse && !activate_ccd1 &&
                               !cfg_.oneply && active_t > 1 && budget_ms >= 2.0 &&
                               root_idx_ >= 0 && (hot_[root_idx_].flags & F_EXPANDED) && hot_[root_idx_].num_children > 0);
        const bool use_lq = (lq_pool_ != nullptr && !use_dual && !run_hetero_here && !run_midab_fuse &&
                             !activate_ccd1 && !cfg_.oneply && budget_ms >= 2.0 &&
                             dynamic_cast<const IPatternOrdererV5*>(orderer_) != nullptr);
        int target_B = use_dual ? std::min(cfg_.batch_size, std::max(1, gpu.max_batch() / 2))
                                : std::min(cfg_.batch_size, std::min(512, gpu.max_batch()));
        if (cfg_.oneply && cfg_.oneply_bpol > 0) target_B = std::min(target_B, cfg_.oneply_bpol);

        struct ParkGuard {
            TurboMctsEngineV5* self;
            ~ParkGuard() { self->set_helpers_parked(true); }
        };
        if (active_t > 1) set_helpers_parked(false, use_dual);
        if (use_lq) lq_pool_->set_parked(false);
        ParkGuard park_guard{this};

        if (use_dual) {
            dual_stats_ = TurboMctsStatsV5{};
            dual_sync_P_ = P; dual_sync_O_ = O;
            dual_kick(DualCmd::SYNC_ROOT, 0, target_B, active_t);
            dual_wait();
        }

        // V61 Track C: K-Slot Ring-Buffer Pipeline (default K=2; experimental K=3..4 via OTHELLO_TB_PIPE_SLOTS)
        int gpu_max_k = 2;
        if constexpr (requires { gpu.max_pipe_slots(); }) {
            gpu_max_k = std::max(2, std::min(MAX_PIPE_SLOTS, gpu.max_pipe_slots()));
        }
        int max_k = std::max(2, std::min(std::min(cfg_.pipe_slots, MAX_PIPE_SLOTS), gpu_max_k));
        if (use_lq) max_k = 2; // lq_pool_ is single-buffered

        int slot_B0[MAX_PIPE_SLOTS] = {0};
        int slot_B1[MAX_PIPE_SLOTS] = {0};
        int q_head = 0, q_tail = 0, q_in_flight = 0;

        while (true) {
            uint64_t n_before = stats.nodes + (use_dual ? dual_stats_.nodes : 0);
            int b0 = 0, b1 = 0;
            if (use_dual) {
                if (peer_tree_->nodes_size_ < peer_tree_->arena_cap_ - 16384) {
                    dual_kick(DualCmd::COLLECT, 0, target_B, active_t);
                } else {
                    dual_res_B_ = 0;
                }
            }
            b0 = parallel_collect_batch(0, target_B, active_t, stats);
            if (use_dual) {
                dual_wait();
                b1 = dual_res_B_;
            }
            if (b0 + b1 > 0) {
                slot_B0[0] = b0;
                slot_B1[0] = b1;
                break;
            }
            if (!(cfg_.h25_clock || cfg_.fix_arena) || (stats.nodes + (use_dual ? dual_stats_.nodes : 0)) <= n_before ||
                hetero_exact_done.load(std::memory_order_acquire) ||
                remaining_ms(deadline) <= est_batch_ms_ * 1.12 ||
                nodes_size_ >= arena_cap_ - 16384) {
                break;
            }
        }
        if (slot_B0[0] + slot_B1[0] <= 0) {
            if (use_dual) pick_root_move_dual(stats, *peer_tree_);
            else          pick_root_move(stats);
            finish_hetero_override(); finish_midab_fuse(); stats.elapsed_ms = elapsed_since_ms(t0); return stats;
        }

        auto t_sub = std::chrono::steady_clock::now();
        auto t_last_wait = t_sub;
        if (use_dual) submit_gpu_dual(gpu, 0, slot_B0[0], slot_B1[0]);
        else          submit_gpu(gpu, 0, slot_B0[0]);
        if (use_lq && slot_B0[0] > 0) {
            lq_pool_->submit_batch(slot_P_[0].data(), slot_O_[0].data(), slot_B0[0], cfg_.lq_thresh);
        }
        stats.gpu_batches++;
        q_head = 0; q_tail = 1 % max_k; q_in_flight = 1;
        int cur_k2 = 0, B0_cur_k2 = slot_B0[0], B1_cur_k2 = slot_B1[0];

        // V9/V24 Dynamic Clock State (Runaway Early-Stop + Bimodal Fork Boost) + Pillar B Root Seq Halving
        bool panic_extended = false;
        bool rsh_applied = false;
        bool v24_banked_this_move = false;
        if (activate_ccd1) {
            ccd1_gen_.fetch_add(1, std::memory_order_release);
            ccd1_req_head_.store(0, std::memory_order_relaxed);
            ccd1_req_tail_.store(0, std::memory_order_relaxed);
            ccd1_res_head_.store(0, std::memory_order_relaxed);
            ccd1_res_tail_.store(0, std::memory_order_relaxed);
            { std::lock_guard<std::mutex> lk(ccd1_mtx_); ccd1_active_.store(true, std::memory_order_release); }
            ccd1_cv_.notify_all();
        }
        auto stop_ccd1_for_move = [&]() {
            if (activate_ccd1) ccd1_active_.store(false, std::memory_order_release);
        };
        auto eval_root_top2 = [&](int32_t& out_rvis, int32_t& out_tot_v, int32_t& out_v1, int32_t& out_v2,
                                  int& out_i1, int& out_i2, int& out_best_qi,
                                  double& out_q1, double& out_q2, double& out_qb1, double& out_qb2) -> bool {
            const HotNode& r = hot_[root_idx_];
            out_rvis = r.visits + (use_dual ? peer_tree_->root_visits() : 0);
            if (out_rvis < 1000 || r.num_children < 2 || r.first_child < 0) return false;
            int32_t p_cidx[64];
            if (use_dual) {
                for (int s = 0; s < 64; ++s) p_cidx[s] = -1;
                const HotNode& pr = peer_tree_->hot_[peer_tree_->root_idx_];
                if ((pr.flags & F_EXPANDED) && pr.first_child >= 0) {
                    for (int j = 0; j < (int)pr.num_children; ++j) {
                        int psq = peer_tree_->meta_[pr.first_child + j].move;
                        if (psq >= 0 && psq < 64) p_cidx[psq] = pr.first_child + j;
                    }
                }
            }
            out_tot_v = 0; out_v1 = -1; out_v2 = -1; out_i1 = -1; out_i2 = -1; out_best_qi = -1;
            out_q1 = -1e30; out_q2 = -1e30; out_qb1 = -1e30; out_qb2 = -1e30;
            double best_q64 = -1e30; int best_qi64 = -1;
            for (int i = 0; i < (int)r.num_children; ++i) {
                int32_t cidx = r.first_child + i;
                const HotNode& ch = hot_[cidx];
                int sq = meta_[cidx].move;
                bool ex_win = (ch.flags & F_EXACT_WIN) != 0;
                int32_t cv = ch.visits;
                double cw = (double)ch.w_sum;
                double mm_num = (cv > 0) ? ((double)cv * (double)(-ch.mm_val)) : 0.0;
                if (use_dual && sq >= 0 && sq < 64 && p_cidx[sq] >= 0) {
                    const HotNode& pch = peer_tree_->hot_[p_cidx[sq]];
                    if (pch.flags & F_EXACT_WIN) ex_win = true;
                    if (pch.visits > 0) {
                        cv += pch.visits;
                        cw += (double)pch.w_sum;
                        mm_num += (double)pch.visits * (double)(-pch.mm_val);
                    }
                }
                if (ex_win) continue;
                out_tot_v += cv;
                double qbl = -1e9;
                if (cv > 0) {
                    double qm = -cw / (double)cv;
                    double qmm = mm_num / (double)cv;
                    qbl = (1.0 - (double)cur_root_mm_) * qm + (double)cur_root_mm_ * qmm;
                    if (cv >= 64 && qbl > best_q64) { best_q64 = qbl; best_qi64 = i; }
                    if (cv >= 16) {
                        if (qbl > out_qb1) { out_qb2 = out_qb1; out_qb1 = qbl; out_best_qi = i; }
                        else if (qbl > out_qb2) { out_qb2 = qbl; }
                    }
                }
                if (cv > out_v1) { out_v2 = out_v1; out_i2 = out_i1; out_q2 = out_q1; out_v1 = cv; out_i1 = i; out_q1 = qbl; }
                else if (cv > out_v2) { out_v2 = cv; out_i2 = i; out_q2 = qbl; }
            }
            if (best_qi64 >= 0) out_best_qi = best_qi64;
            return (out_i1 >= 0 && out_i2 >= 0);
        };
        auto check_easy_stop = [&]() -> bool {
            if (cfg_.v24_clock) {
                if (run_topk_verify || empties < 28 || empties > cfg_.v24_clock_min_emp || budget_ms < 15.0 || stats.gpu_batches < 12) return false;
                double el = elapsed_since_ms(t0);
                if (el < 0.42 * mcts_phase_budget_ms) return false;
                int32_t rvis = 0, tot_v = 0, v1 = -1, v2 = -1; int i1 = -1, i2 = -1, best_q_i = -1;
                double q1 = -1e30, q2 = -1e30, qb1 = -1e30, qb2 = -1e30;
                if (!eval_root_top2(rvis, tot_v, v1, v2, i1, i2, best_q_i, q1, q2, qb1, qb2)) return false;
                if (rvis < 4000) return false;
                double q_gap = (qb2 > -1e8) ? (qb1 - qb2) : (q1 - q2);
                if (i1 == best_q_i && (double)v1 >= 0.82 * (double)rvis && q_gap >= 0.08) {
                    double saved = std::max(0.0, budget_ms - el);
                    fork_bank_ms_ = std::min(220.0, fork_bank_ms_ + saved);
                    v24_banked_this_move = true;
                    return true;
                }
                return false;
            }
            const int easy_min_emp = (cfg_.v17_clock >= 4) ? 31 : ((cfg_.v17_clock >= 2) ? 29 : 25);
            const double min_frac  = (cfg_.v17_clock >= 4) ? 0.72 : 0.48;
            if (!allow_dyn || empties < easy_min_emp || budget_ms < 18.0 || stats.gpu_batches < 12) return false;
            if (elapsed_since_ms(t0) < budget_ms * min_frac) return false;
            int32_t rvis = 0, tot_v = 0, v1 = -1, v2 = -1; int i1 = -1, i2 = -1, best_q_i = -1;
            double q1 = -1e30, q2 = -1e30, qb1 = -1e30, qb2 = -1e30;
            if (!eval_root_top2(rvis, tot_v, v1, v2, i1, i2, best_q_i, q1, q2, qb1, qb2)) return false;
            if (rvis < 2000 || tot_v < (use_dual ? 6000 : 3000)) return false;
            if (cfg_.v17_clock >= 4) {
                const double easy_q = (cfg_.dyn_clock_v53 && cfg_.win_weight >= 0.50f) ? 0.48 : 0.35;
                return (i1 == best_q_i) && ((double)v1 >= 0.88 * (double)tot_v) && ((double)v2 <= 0.08 * (double)tot_v) && ((q1 - q2) >= easy_q);
            }
            return (i1 == best_q_i) && ((double)v1 >= 0.78 * (double)tot_v) && ((double)v2 <= 0.14 * (double)tot_v) && ((q1 - q2) >= 0.22);
        };
        auto maybe_panic_extend = [&]() {
            if (cfg_.v24_clock) {
                if (run_topk_verify || run_fork_solve || panic_extended || empties < 28 || budget_ms < 15.0) return;
                if (elapsed_since_ms(t0) < 0.85 * budget_ms) return;
                panic_extended = true;
                if (fork_bank_ms_ < 1.0) return;
                int32_t rvis = 0, tot_v = 0, v1 = -1, v2 = -1; int i1 = -1, i2 = -1, best_q_i = -1;
                double q1 = -1e30, q2 = -1e30, qb1 = -1e30, qb2 = -1e30;
                if (!eval_root_top2(rvis, tot_v, v1, v2, i1, i2, best_q_i, q1, q2, qb1, qb2)) return;
                if (rvis < 2000) return;
                bool is_fork = (i1 != best_q_i) || (qb2 > -1e8 && std::abs(qb1 - qb2) < 0.06);
                if (!is_fork) return;
                double boost = std::min(0.40 * budget_ms, fork_bank_ms_);
                double hard_cap = std::min(max_ext_ms, std::max(budget_ms, input_ms * 0.96 - 12.0));
                double target_ms = std::min(budget_ms + boost, hard_cap);
                double granted = std::max(0.0, target_ms - budget_ms);
                if (granted >= 1.0) {
                    fork_bank_ms_ = std::max(0.0, fork_bank_ms_ - granted);
                    deadline = t0 + std::chrono::microseconds((int64_t)(target_ms * 1000.0));
                }
                return;
            }
            if (!allow_dyn || panic_extended || max_ext_ms <= budget_ms * 1.05) return;
            panic_extended = true;
            int32_t rvis = 0, tot_v = 0, v1 = -1, v2 = -1; int i1 = -1, i2 = -1, best_q_i = -1;
            double q1 = -1e30, q2 = -1e30, qb1 = -1e30, qb2 = -1e30;
            if (!eval_root_top2(rvis, tot_v, v1, v2, i1, i2, best_q_i, q1, q2, qb1, qb2)) return;
            if (rvis >= 2000 && i1 >= 0 && v1 > 0 && (v2 >= (int32_t)(0.35 * (double)v1) || i1 != best_q_i || (q1 - q2) < 0.08)) {
                deadline = t0 + std::chrono::microseconds((int64_t)(max_ext_ms * 1000.0));
            }
        };

        while (true) {
            // Pillar B: 55% Mid-Budget Root Sequential Halving — focus remaining 45% budget on top-K tactical contenders!
            // V23b FIX: When use_dual is true, fuse BOTH Tree 0 & Tree 1 visits/SMAB (and preserve both trees' maxv moves!)
            if (cfg_.rsh_k > 0 && !rsh_applied && empties >= 24 && budget_ms >= 14.0 &&
                elapsed_since_ms(t0) >= budget_ms * 0.55) {
                rsh_applied = true;
                const HotNode& rr = hot_[root_idx_];
                int rn = (int)rr.num_children;
                int32_t rvis = rr.visits + (use_dual ? peer_tree_->root_visits() : 0);
                if (rr.first_child >= 0 && rn > cfg_.rsh_k && rvis >= 2000) {
                    int32_t p_cidx[64];
                    if (use_dual) {
                        for (int s = 0; s < 64; ++s) p_cidx[s] = -1;
                        const HotNode& pr = peer_tree_->hot_[peer_tree_->root_idx_];
                        if ((pr.flags & F_EXPANDED) && pr.first_child >= 0) {
                            for (int j = 0; j < (int)pr.num_children; ++j) {
                                int psq = peer_tree_->meta_[pr.first_child + j].move;
                                if (psq >= 0 && psq < 64) p_cidx[psq] = pr.first_child + j;
                            }
                        }
                    }
                    struct RC { int idx; int32_t v; float sc; };
                    RC rc[64]; int nrc = 0;
                    int maxv0_i = -1, maxv1_i = -1, maxvt_i = -1;
                    int32_t maxv0 = -1, maxv1 = -1, maxvt = -1;
                    int d_rsh = std::max(4, (cfg_.smab_depth > 0 ? cfg_.smab_depth - 1 : 5));
                    int vm_rsh = std::max(32, cfg_.smab_vmin / 2);
                    for (int i = 0; i < rn && i < 64; ++i) {
                        int32_t cidx = rr.first_child + i;
                        const HotNode& ch0 = hot_[cidx];
                        int sq = meta_[cidx].move;
                        int32_t c1 = (use_dual && sq >= 0 && sq < 64) ? p_cidx[sq] : -1;
                        const HotNode* ch1 = (c1 >= 0) ? &peer_tree_->hot_[c1] : nullptr;
                        if ((ch0.flags & F_EXACT_WIN) || (ch1 && (ch1->flags & F_EXACT_WIN))) continue;
                        int32_t v0 = ch0.visits;
                        int32_t v1 = ch1 ? ch1->visits : 0;
                        int32_t vt = v0 + v1;
                        if (v0 > maxv0) { maxv0 = v0; maxv0_i = i; }
                        if (use_dual && v1 > maxv1) { maxv1 = v1; maxv1_i = i; }
                        if (vt > maxvt) { maxvt = vt; maxvt_i = i; }
                        if (vt < 24) continue;
                        float qs;
                        if (!use_dual || v1 <= 0) {
                            qs = -subtree_mean_ab(cidx, d_rsh, -2.0f, 2.0f, vm_rsh);
                        } else if (v0 <= 0) {
                            qs = -peer_tree_->subtree_mean_ab(c1, d_rsh, -2.0f, 2.0f, vm_rsh);
                        } else {
                            float q0 = -subtree_mean_ab(cidx, d_rsh, -2.0f, 2.0f, vm_rsh);
                            float q1 = -peer_tree_->subtree_mean_ab(c1, d_rsh, -2.0f, 2.0f, vm_rsh);
                            qs = (float)(((double)v0 * (double)q0 + (double)v1 * (double)q1) / (double)vt);
                        }
                        bool is_ex = ((ch0.flags & F_EXACT_VAL) != 0) || (ch1 && ((ch1->flags & F_EXACT_VAL) != 0));
                        if (cfg_.smab_prior > 0.0f && !is_ex) {
                            qs += cfg_.smab_prior * (float)std::max(-5.0, std::log((double)ch0.prior + 1e-4));
                        }
                        rc[nrc++] = {i, vt, qs};
                    }
                    if (nrc > cfg_.rsh_k) {
                        std::sort(rc, rc + nrc, [](const RC& a, const RC& b) { return a.sc > b.sc; });
                        uint64_t mask = 0ULL;
                        int keep = std::min(cfg_.rsh_k, nrc);
                        for (int k = 0; k < keep; ++k) mask |= (1ULL << rc[k].idx);
                        if (maxv0_i >= 0) mask |= (1ULL << maxv0_i);
                        if (maxv1_i >= 0) mask |= (1ULL << maxv1_i);
                        if (maxvt_i >= 0) mask |= (1ULL << maxvt_i);
                        if (popcnt64(mask) >= 2 && popcnt64(mask) < rn) {
                            root_active_mask_ = mask;
                            if (use_dual) peer_tree_->sync_active_mask_from_master(*this);
                        }
                    }
                }
            }
            bool h_done = hetero_exact_done.load(std::memory_order_acquire);
            if (!h_done && (remaining_ms(deadline) <= est_batch_ms_ * 1.40 || (cfg_.v24_clock && !panic_extended && elapsed_since_ms(t0) >= 0.85 * budget_ms))) {
                maybe_panic_extend();
            }
            bool easy_done = (!h_done && (stats.gpu_batches & 7) == 0) ? check_easy_stop() : false;

            // V63 Fast Path: When max_k == 2, execute the exact zero-overhead v60 double-buffer path
            // (cur ^= 1, exact v60 submit-before-wait cadence, zero % max_k / ring-buffer overhead!).
            if (max_k == 2) {
                int nxt = cur_k2 ^ 1;
                int B0_nxt = 0, B1_nxt = 0;
                if (!h_done && !easy_done && remaining_ms(deadline) > est_batch_ms_ * 1.25) {
                    bool dual_kicked = false;
                    if (use_dual && peer_tree_->nodes_size_ < peer_tree_->arena_cap_ - 16384) {
                        dual_kick(DualCmd::COLLECT, nxt, target_B, active_t);
                        dual_kicked = true;
                    }
                    if (nodes_size_ < arena_cap_ - 16384) {
                        B0_nxt = parallel_collect_batch(nxt, target_B, active_t, stats);
                    }
                    if (dual_kicked) {
                        dual_wait();
                        B1_nxt = dual_res_B_;
                    }
                }

                // Pillar B+: T_wait-hidden periodic SMAB feedback into plies 1..3 mm_val (0 us wall-clock, 0 races!)
                if (cfg_.smab_feed > 0 && cfg_.smab_depth > 0 &&
                    (stats.gpu_batches % cfg_.smab_feed) == 0 && hot_[root_idx_].visits >= cfg_.smab_vmin * 2) {
                    refresh_smab_top3(root_idx_, 0, 3, cfg_.smab_depth, cfg_.smab_vmin);
                }
                if (activate_ccd1) drain_ccd1_exact_results(stats);
                if (run_hetero_here && cfg_.hetero_tt_fb && !h_done && (stats.gpu_batches & 15) == 0) {
                    const HotNode& rr = hot_[root_idx_];
                    if ((rr.flags & F_EXPANDED) && rr.first_child >= 0 && rr.num_children > 1 && rr.num_children <= 64) {
                        uint64_t all_m = (rr.num_children == 64) ? ~0ULL : ((1ULL << rr.num_children) - 1ULL);
                        int ch_hi[64];
                        bool ch_has[64] = {false};
                        int best_my_lo = -64;
                        uint64_t rP = boards_[root_idx_].P, rO = boards_[root_idx_].O;
                        for (int i = 0; i < (int)rr.num_children; ++i) {
                            int32_t cidx = rr.first_child + i;
                            int sq = meta_[cidx].move;
                            ch_hi[i] = 64;
                            if (sq < 0 || sq >= 64) continue;
                            uint64_t cP, cO;
                            compute_child_board_ro(cidx, rP, rO, cP, cO);
                            int olo = -64, ohi = 64, obm = -1;
                            if (try_probe_tt_bounds(*ccd1_solver_, cP, cO, 3, olo, ohi, obm)) {
                                int my_lo = -ohi, my_hi = -olo;
                                ch_hi[i] = my_hi; ch_has[i] = true;
                                if (my_lo > best_my_lo) best_my_lo = my_lo;
                            }
                        }
                        if (best_my_lo > -64) {
                            uint64_t loss_m = 0ULL;
                            for (int i = 0; i < (int)rr.num_children; ++i) {
                                if (ch_has[i] && ch_hi[i] < best_my_lo) loss_m |= (1ULL << i);
                            }
                            if (loss_m != 0ULL) {
                                uint64_t surv = all_m & ~loss_m;
                                if (surv != 0ULL) {
                                    uint64_t cur_m = root_active_mask_ & all_m;
                                    uint64_t next_m = cur_m & surv;
                                    if (next_m == 0ULL) {
                                        root_active_mask_ = surv;
                                    } else if (next_m != cur_m) {
                                        stats.hetero_tt_pruned += popcnt64(cur_m & ~next_m);
                                        root_active_mask_ = next_m;
                                    }
                                }
                            }
                        }
                    }
                }

                // Exact v60 overlap: submit_gpu(nxt) on streams_[nxt] right BEFORE gpu.wait_batch(cur_k2)!
                h_done = hetero_exact_done.load(std::memory_order_acquire);
                if (!h_done && !easy_done && remaining_ms(deadline) <= est_batch_ms_ * 1.25) maybe_panic_extend();
                bool submitted_next = false;
                auto t_sub_next = t_sub;
                if (!h_done && !easy_done && (B0_nxt + B1_nxt) > 0 && remaining_ms(deadline) > est_batch_ms_ * 1.12) {
                    auto ts0 = std::chrono::steady_clock::now();
                    t_sub_next = ts0;
                    if (use_dual) submit_gpu_dual(gpu, nxt, B0_nxt, B1_nxt);
                    else          submit_gpu(gpu, nxt, B0_nxt);
                    stats.gpu_sub_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
                    stats.gpu_batches++;
                    submitted_next = true;
                } else if ((B0_nxt + B1_nxt) > 0) {
                    bool dual_cancel = (use_dual && B1_nxt > 0);
                    if (dual_cancel) dual_kick(DualCmd::CANCEL, nxt, 0, active_t);
                    if (B0_nxt > 0) cancel_batch(nxt);
                    if (dual_cancel) dual_wait();
                }

                auto tw0 = std::chrono::steady_clock::now();
                gpu.wait_batch(cur_k2);
                stats.gpu_wait_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw0).count();
                double dt = elapsed_since_ms(t_sub);
                est_batch_ms_ = std::max(0.04, std::min(0.45, 0.72 * est_batch_ms_ + 0.28 * dt));
                if (submitted_next) t_sub = t_sub_next;

                int lq_cur_B = 0;
                if (use_lq && B0_cur_k2 > 0) {
                    lq_pool_->wait_batch();
                    lq_cur_B = lq_pool_->batch_size();
                    if (lq_cur_B > 0) {
                        std::memcpy(lq_cur_buf_, lq_pool_->results(), (size_t)lq_cur_B * sizeof(LeafQuiesceResult));
                    }
                }
                if (use_lq && submitted_next && B0_nxt > 0) {
                    lq_pool_->submit_batch(slot_P_[nxt].data(), slot_O_[nxt].data(), B0_nxt, cfg_.lq_thresh);
                }

                const float* v0 = gpu.host_values_ptr(cur_k2);
                const float* w0 = gpu.host_wins_ptr(cur_k2);
                const float* p0 = gpu.host_policies_ptr(cur_k2);
                XCacheSlice xc_for_t0{};
                dual_xc_ = XCacheSlice{};
                if (use_dual && cfg_.dual_xcache) {
                    if (B1_cur_k2 > 0) {
                        xc_for_t0 = {peer_tree_->slot_P_[cur_k2].data(), peer_tree_->slot_O_[cur_k2].data(),
                                     peer_tree_->slot_sym_[cur_k2].data(), v0 + B0_cur_k2, w0 + B0_cur_k2,
                                     p0 + (size_t)B0_cur_k2 * 64, B1_cur_k2};
                    }
                    if (B0_cur_k2 > 0) {
                        dual_xc_ = {slot_P_[cur_k2].data(), slot_O_[cur_k2].data(),
                                    slot_sym_[cur_k2].data(), v0, w0, p0, B0_cur_k2};
                    }
                }
                bool dual_fin = (use_dual && B1_cur_k2 > 0);
                if (dual_fin) {
                    dual_vals_ = v0 + B0_cur_k2;
                    dual_wins_ = w0 + B0_cur_k2;
                    dual_pols_ = p0 + (size_t)B0_cur_k2 * 64;
                    dual_kick(DualCmd::FINISH, cur_k2, 0, active_t);
                }
                if (B0_cur_k2 > 0) {
                    parallel_finish_batch(cur_k2, active_t, v0, w0, p0, stats, &xc_for_t0,
                                          (lq_cur_B > 0) ? lq_cur_buf_ : nullptr, lq_cur_B);
                }
                if (dual_fin) dual_wait();

                if (submitted_next) {
                    cur_k2 = nxt; B0_cur_k2 = B0_nxt; B1_cur_k2 = B1_nxt;
                    continue;
                }
                if (easy_done || h_done) break;
                bool got_next = false;
                while (!hetero_exact_done.load(std::memory_order_acquire) &&
                       remaining_ms(deadline) > est_batch_ms_ * 1.20 &&
                       (nodes_size_ < arena_cap_ - 16384 || (use_dual && peer_tree_->nodes_size_ < peer_tree_->arena_cap_ - 16384))) {
                    uint64_t n_before = stats.nodes + (use_dual ? dual_stats_.nodes : 0);
                    B0_nxt = 0; B1_nxt = 0;
                    bool dual_kicked = false;
                    if (use_dual && peer_tree_->nodes_size_ < peer_tree_->arena_cap_ - 16384) {
                        dual_kick(DualCmd::COLLECT, nxt, target_B, active_t);
                        dual_kicked = true;
                    }
                    if (nodes_size_ < arena_cap_ - 16384) {
                        B0_nxt = parallel_collect_batch(nxt, target_B, active_t, stats);
                    }
                    if (dual_kicked) {
                        dual_wait();
                        B1_nxt = dual_res_B_;
                    }
                    if (B0_nxt + B1_nxt > 0) {
                        auto ts0 = std::chrono::steady_clock::now();
                        t_sub = ts0;
                        if (use_dual) submit_gpu_dual(gpu, nxt, B0_nxt, B1_nxt);
                        else          submit_gpu(gpu, nxt, B0_nxt);
                        stats.gpu_sub_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
                        if (use_lq && B0_nxt > 0) {
                            lq_pool_->submit_batch(slot_P_[nxt].data(), slot_O_[nxt].data(), B0_nxt, cfg_.lq_thresh);
                        }
                        stats.gpu_batches++;
                        cur_k2 = nxt; B0_cur_k2 = B0_nxt; B1_cur_k2 = B1_nxt;
                        got_next = true;
                        break;
                    }
                    if (!(cfg_.h25_clock || cfg_.fix_arena) || (stats.nodes + (use_dual ? dual_stats_.nodes : 0)) <= n_before) break;
                }
                if (got_next) continue;
                break;
            }

            // V61 Track C (K=3..4): Fill K-slot GPU ring buffer up to want_k (auto-gates K=2 until root.visits >= pipe_min_v!)
            const int32_t rvis_pipe = (root_idx_ >= 0) ? hot_[root_idx_].visits : 0;
            const int want_k = (rvis_pipe >= cfg_.pipe_min_v) ? max_k : 2;
            while (q_in_flight < want_k && !h_done && !easy_done &&
                   remaining_ms(deadline) > est_batch_ms_ * (1.00 + 0.25 * (double)q_in_flight) &&
                   (nodes_size_ < arena_cap_ - 16384 || (use_dual && peer_tree_->nodes_size_ < peer_tree_->arena_cap_ - 16384))) {
                int s = q_tail;
                int b0 = 0, b1 = 0;
                bool dual_kicked = false;
                if (use_dual && peer_tree_->nodes_size_ < peer_tree_->arena_cap_ - 16384) {
                    dual_kick(DualCmd::COLLECT, s, target_B, active_t);
                    dual_kicked = true;
                }
                if (nodes_size_ < arena_cap_ - 16384) {
                    b0 = parallel_collect_batch(s, target_B, active_t, stats);
                }
                if (dual_kicked) {
                    dual_wait();
                    b1 = dual_res_B_;
                }
                if (b0 + b1 <= 0) break;
                h_done = hetero_exact_done.load(std::memory_order_acquire);
                if (!h_done && !easy_done && remaining_ms(deadline) <= est_batch_ms_ * (1.00 + 0.25 * (double)q_in_flight)) {
                    maybe_panic_extend();
                }
                if (!h_done && !easy_done && remaining_ms(deadline) > est_batch_ms_ * (0.88 + 0.24 * (double)q_in_flight)) {
                    auto ts0 = std::chrono::steady_clock::now();
                    if (use_dual) submit_gpu_dual(gpu, s, b0, b1);
                    else          submit_gpu(gpu, s, b0);
                    stats.gpu_sub_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
                    stats.gpu_batches++;
                    slot_B0[s] = b0;
                    slot_B1[s] = b1;
                    q_tail = (q_tail + 1) % max_k;
                    q_in_flight++;
                } else {
                    bool dual_cancel = (use_dual && b1 > 0);
                    if (dual_cancel) dual_kick(DualCmd::CANCEL, s, 0, active_t);
                    if (b0 > 0) cancel_batch(s);
                    if (dual_cancel) dual_wait();
                    break;
                }
            }

            // Pillar B+: T_wait-hidden periodic SMAB feedback into plies 1..3 mm_val (0 us wall-clock, 0 races!)
            if (cfg_.smab_feed > 0 && cfg_.smab_depth > 0 &&
                (stats.gpu_batches % cfg_.smab_feed) == 0 && hot_[root_idx_].visits >= cfg_.smab_vmin * 2) {
                refresh_smab_top3(root_idx_, 0, 3, cfg_.smab_depth, cfg_.smab_vmin);
            }
            // V10 Step 2B: Drain exact-solved emp<=13 leaves from idle CCD1 daemon inside idle T_wait (0 us GPU stall!)
            if (activate_ccd1) drain_ccd1_exact_results(stats);
            // V17.3: Live lockless CCD1->MCTS root-move pruning (strict lower-bound dominance ONLY: my_hi < best_my_lo!)
            if (run_hetero_here && cfg_.hetero_tt_fb && !h_done && (stats.gpu_batches & 15) == 0) {
                const HotNode& rr = hot_[root_idx_];
                if ((rr.flags & F_EXPANDED) && rr.first_child >= 0 && rr.num_children > 1 && rr.num_children <= 64) {
                    uint64_t all_m = (rr.num_children == 64) ? ~0ULL : ((1ULL << rr.num_children) - 1ULL);
                    int ch_hi[64];
                    bool ch_has[64] = {false};
                    int best_my_lo = -64;
                    uint64_t rP = boards_[root_idx_].P, rO = boards_[root_idx_].O;
                    for (int i = 0; i < (int)rr.num_children; ++i) {
                        int32_t cidx = rr.first_child + i;
                        int sq = meta_[cidx].move;
                        ch_hi[i] = 64;
                        if (sq < 0 || sq >= 64) continue;
                        uint64_t cP, cO;
                        compute_child_board_ro(cidx, rP, rO, cP, cO);
                        int olo = -64, ohi = 64, obm = -1;
                        if (try_probe_tt_bounds(*ccd1_solver_, cP, cO, 3, olo, ohi, obm)) {
                            int my_lo = -ohi, my_hi = -olo;
                            ch_hi[i] = my_hi; ch_has[i] = true;
                            if (my_lo > best_my_lo) best_my_lo = my_lo;
                        }
                    }
                    if (best_my_lo > -64) {
                        uint64_t loss_m = 0ULL;
                        for (int i = 0; i < (int)rr.num_children; ++i) {
                            if (ch_has[i] && ch_hi[i] < best_my_lo) loss_m |= (1ULL << i);
                        }
                        if (loss_m != 0ULL) {
                            uint64_t surv = all_m & ~loss_m;
                            if (surv != 0ULL) {
                                uint64_t cur_m = root_active_mask_ & all_m;
                                uint64_t next_m = cur_m & surv;
                                if (next_m == 0ULL) {
                                    root_active_mask_ = surv;
                                } else if (next_m != cur_m) {
                                    stats.hetero_tt_pruned += popcnt64(cur_m & ~next_m);
                                    root_active_mask_ = next_m;
                                }
                            }
                        }
                    }
                }
            }

            // Wait for oldest in-flight GPU slot cur = q_head (while up to K-1 other slots stay saturated on GPU!)
            int cur = q_head;
            int B0_cur = slot_B0[cur], B1_cur = slot_B1[cur];
            auto tw0 = std::chrono::steady_clock::now();
            gpu.wait_batch(cur);
            auto tw1 = std::chrono::steady_clock::now();
            stats.gpu_wait_us += std::chrono::duration<double, std::micro>(tw1 - tw0).count();
            double dt = std::chrono::duration<double, std::milli>(tw1 - t_last_wait).count();
            t_last_wait = tw1;
            est_batch_ms_ = std::max(0.04, std::min(0.45, 0.72 * est_batch_ms_ + 0.28 * dt));
            q_head = (q_head + 1) % max_k;
            q_in_flight--;

            // V24 Rank #3: Snapshot cur LQ results (4KB memcpy ~0.15us) BEFORE submitting next slot to lq_pool_!
            int lq_cur_B = 0;
            if (use_lq && B0_cur > 0) {
                lq_pool_->wait_batch();
                lq_cur_B = lq_pool_->batch_size();
                if (lq_cur_B > 0) {
                    std::memcpy(lq_cur_buf_, lq_pool_->results(), (size_t)lq_cur_B * sizeof(LeafQuiesceResult));
                }
            }
            if (use_lq && q_in_flight > 0 && slot_B0[q_head] > 0) {
                lq_pool_->submit_batch(slot_P_[q_head].data(), slot_O_[q_head].data(), slot_B0[q_head], cfg_.lq_thresh);
            }

            const float* v0 = gpu.host_values_ptr(cur);
            const float* w0 = gpu.host_wins_ptr(cur);
            const float* p0 = gpu.host_policies_ptr(cur);
            XCacheSlice xc_for_t0{};
            dual_xc_ = XCacheSlice{};
            if (use_dual && cfg_.dual_xcache) {
                if (B1_cur > 0) {
                    xc_for_t0 = {peer_tree_->slot_P_[cur].data(), peer_tree_->slot_O_[cur].data(),
                                 peer_tree_->slot_sym_[cur].data(), v0 + B0_cur, w0 + B0_cur,
                                 p0 + (size_t)B0_cur * 64, B1_cur};
                }
                if (B0_cur > 0) {
                    dual_xc_ = {slot_P_[cur].data(), slot_O_[cur].data(),
                                slot_sym_[cur].data(), v0, w0, p0, B0_cur};
                }
            }
            bool dual_fin = (use_dual && B1_cur > 0);
            if (dual_fin) {
                dual_vals_ = v0 + B0_cur;
                dual_wins_ = w0 + B0_cur;
                dual_pols_ = p0 + (size_t)B0_cur * 64;
                dual_kick(DualCmd::FINISH, cur, 0, active_t);
            }
            if (B0_cur > 0) {
                parallel_finish_batch(cur, active_t, v0, w0, p0, stats, &xc_for_t0,
                                      (lq_cur_B > 0) ? lq_cur_buf_ : nullptr, lq_cur_B);
            }
            if (dual_fin) dual_wait();

            if (q_in_flight > 0) continue; // Always drain ALL in-flight GPU slots cleanly (0 stray VL/queued!)
            if (easy_done || h_done) break;
            bool got_next = false;
            while (!hetero_exact_done.load(std::memory_order_acquire) &&
                   remaining_ms(deadline) > est_batch_ms_ * 1.20 &&
                   (nodes_size_ < arena_cap_ - 16384 || (use_dual && peer_tree_->nodes_size_ < peer_tree_->arena_cap_ - 16384))) {
                uint64_t n_before = stats.nodes + (use_dual ? dual_stats_.nodes : 0);
                int s = q_tail;
                int b0 = 0, b1 = 0;
                bool dual_kicked = false;
                if (use_dual && peer_tree_->nodes_size_ < peer_tree_->arena_cap_ - 16384) {
                    dual_kick(DualCmd::COLLECT, s, target_B, active_t);
                    dual_kicked = true;
                }
                if (nodes_size_ < arena_cap_ - 16384) {
                    b0 = parallel_collect_batch(s, target_B, active_t, stats);
                }
                if (dual_kicked) {
                    dual_wait();
                    b1 = dual_res_B_;
                }
                if (b0 + b1 > 0) {
                    auto ts0 = std::chrono::steady_clock::now();
                    t_last_wait = ts0;
                    if (use_dual) submit_gpu_dual(gpu, s, b0, b1);
                    else          submit_gpu(gpu, s, b0);
                    stats.gpu_sub_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
                    if (use_lq && b0 > 0) {
                        lq_pool_->submit_batch(slot_P_[s].data(), slot_O_[s].data(), b0, cfg_.lq_thresh);
                    }
                    stats.gpu_batches++;
                    slot_B0[s] = b0; slot_B1[s] = b1;
                    q_head = s; q_tail = (s + 1) % max_k; q_in_flight = 1;
                    got_next = true;
                    break;
                }
                if (!(cfg_.h25_clock || cfg_.fix_arena) || (stats.nodes + (use_dual ? dual_stats_.nodes : 0)) <= n_before) break;
            }
            if (got_next) continue;
            break;
        }

        stop_ccd1_for_move();
        set_helpers_parked(true);
        if (activate_ccd1) drain_ccd1_exact_results(stats);
        if (use_dual) pick_root_move_dual(stats, *peer_tree_);
        else          pick_root_move(stats);
        // V24 Bimodal-Fork Top-2/3 emp=28..fork_solve_emp Terminal MPC Solver (ONLY on Bimodal Forks, never on Runaways!)
        if (run_fork_solve && !stats.exact_solved &&
            root_idx_ >= 0 && (hot_[root_idx_].flags & F_EXPANDED) && hot_[root_idx_].first_child >= 0) {
            int32_t rvis = 0, tot_v = 0, v1 = -1, v2 = -1; int i1 = -1, i2 = -1, best_q_i = -1;
            double q1 = -1e30, q2 = -1e30, qb1 = -1e30, qb2 = -1e30;
            bool have_top2 = eval_root_top2(rvis, tot_v, v1, v2, i1, i2, best_q_i, q1, q2, qb1, qb2);
            bool any_exact_win = false;
            const HotNode& rr = hot_[root_idx_];
            for (int i = 0; i < (int)rr.num_children; ++i) {
                int32_t cidx = rr.first_child + i;
                if ((hot_[cidx].flags & F_EXACT_VAL) && meta_[cidx].exact_disc < 0) { any_exact_win = true; break; }
            }
            bool is_fork = (!any_exact_win && have_top2 && rvis >= 1000 &&
                            (i1 != best_q_i || (qb2 > -1e8 && std::abs(qb1 - qb2) <= 0.12)));
            double elapsed_now = elapsed_since_ms(t0);
            double rem_game_ms = input_ms - elapsed_now;
            double end_res_ms = (empties <= 24) ? 18.0 : ((empties <= 26) ? 35.0 : ((empties <= 28) ? 95.0 : 120.0));
            double min_avail  = (empties <= 26) ? 10.0 : 45.0;
            double avail_ms = rem_game_ms - end_res_ms;
            if (is_fork && avail_ms >= min_avail) {
                int32_t p_cidx[64];
                if (use_dual) {
                    for (int s = 0; s < 64; ++s) p_cidx[s] = -1;
                    const HotNode& pr = peer_tree_->hot_[peer_tree_->root_idx_];
                    if ((pr.flags & F_EXPANDED) && pr.first_child >= 0) {
                        for (int j = 0; j < (int)pr.num_children; ++j) {
                            int psq = peer_tree_->meta_[pr.first_child + j].move;
                            if (psq >= 0 && psq < 64) p_cidx[psq] = pr.first_child + j;
                        }
                    }
                }
                struct ForkCand { int sq; int32_t visits; double qbl; };
                ForkCand cands[64]; int nc = 0;
                float mcts_pol[64], mcts_cv[64];
                for (int i = 0; i < 64; ++i) { mcts_pol[i] = -10.0f; mcts_cv[i] = -64.0f; }
                for (int i = 0; i < (int)rr.num_children && nc < 64; ++i) {
                    int32_t cidx = rr.first_child + i;
                    const HotNode& ch = hot_[cidx];
                    int sq = meta_[cidx].move;
                    if (sq < 0 || sq >= 64 || !((moves >> sq) & 1ULL)) continue;
                    bool ex_loss = (ch.flags & F_EXACT_WIN) != 0;
                    int32_t cv = ch.visits;
                    double cw = (double)ch.w_sum;
                    double mm_num = (cv > 0) ? ((double)cv * (double)(-ch.mm_val)) : 0.0;
                    if (use_dual && p_cidx[sq] >= 0) {
                        const HotNode& pch = peer_tree_->hot_[p_cidx[sq]];
                        if (pch.flags & F_EXACT_WIN) ex_loss = true;
                        if (pch.visits > 0) {
                            cv += pch.visits;
                            cw += (double)pch.w_sum;
                            mm_num += (double)pch.visits * (double)(-pch.mm_val);
                        }
                    }
                    if (ex_loss) continue;
                    double qbl = (cv > 0)
                                 ? ((1.0 - (double)cur_root_mm_) * (-cw / (double)cv) + (double)cur_root_mm_ * (mm_num / (double)cv))
                                 : -1.5;
                    cands[nc++] = {sq, cv, qbl};
                    mcts_pol[sq] = std::log((float)cv + 1.0f);
                    mcts_cv[sq] = value_to_disc_approx((float)qbl, cfg_.value_temp);
                }
                if (nc >= 2) {
                    std::sort(cands, cands + nc, [](const ForkCand& a, const ForkCand& b) {
                        if (a.visits != b.visits) return a.visits > b.visits;
                        return a.qbl > b.qbl;
                    });
                    int K = std::min(nc, std::max(2, std::min(4, cfg_.fork_k)));
                    uint64_t fork_mask = 0ULL;
                    if (stats.best_move >= 0 && stats.best_move < 64 && ((moves >> stats.best_move) & 1ULL)) {
                        fork_mask |= (1ULL << stats.best_move);
                    }
                    int bqi = -1; double bqv = -1e30;
                    for (int i = 0; i < nc; ++i) {
                        if (cands[i].visits >= 32 && cands[i].qbl > bqv) { bqv = cands[i].qbl; bqi = i; }
                    }
                    if (bqi >= 0) fork_mask |= (1ULL << cands[bqi].sq);
                    for (int i = 0; i < nc && popcnt64(fork_mask) < K; ++i) {
                        fork_mask |= (1ULL << cands[i].sq);
                    }
                    if (popcnt64(fork_mask) >= 2) {
                        double fork_cap = (empties <= 24) ? 22.0 : ((empties <= 26) ? 32.0 : 110.0);
                        double fork_base = (empties <= 26) ? 22.0 : 45.0;
                        double fork_ms = std::min({fork_cap, fork_base + fork_bank_ms_, avail_ms * 0.85, rem_game_ms * 0.55});
                        double used_bank = std::max(0.0, fork_ms - fork_base);
                        fork_bank_ms_ = std::max(0.0, fork_bank_ms_ - used_bank);
                        int hs = std::max(-64, std::min(64, (int)std::lround(stats.score_disc)));
                        int hm = (stats.best_move >= 0 && ((fork_mask >> stats.best_move) & 1ULL)) ? stats.best_move : cands[0].sq;
                        solver_.set_gpu_root_priors(true, mcts_pol, mcts_cv);
                        auto sr = try_solve_fork_mpc(solver_, P, O, fork_mask, cfg_.fork_z, fork_ms, hs, hm);
                        solver_.set_gpu_root_priors(false, nullptr);
                        stats.nodes += sr.nodes;
                        if (sr.completed && sr.best_move >= 0 && ((fork_mask >> sr.best_move) & 1ULL)) {
                            stats.best_move = sr.best_move;
                            stats.score_disc = (float)sr.exact_score;
                            stats.exact_solved = true;
                            stats.solver_mpc_lvl = sr.mpc_level;
                        } else if (cfg_.hetero_tt_fb) {
                            apply_tt_bound_veto(solver_, P, O, fork_mask, stats);
                        }
                    }
                }
            } else if (!is_fork && cfg_.v24_clock && !v24_banked_this_move && budget_ms > elapsed_now) {
                fork_bank_ms_ = std::min(220.0, fork_bank_ms_ + (budget_ms - elapsed_now));
            }
        }
        if (run_topk_verify && remaining_ms(total_deadline_topk) >= 8.0 &&
            root_idx_ >= 0 && (hot_[root_idx_].flags & F_EXPANDED) && hot_[root_idx_].first_child >= 0) {
            const HotNode& rr = hot_[root_idx_];
            struct Cand { int sq; int32_t visits; double qbl; int32_t cidx; };
            Cand cands[64]; int nc = 0;
            float mcts_pol[64], mcts_cv[64];
            for (int i = 0; i < 64; ++i) { mcts_pol[i] = -10.0f; mcts_cv[i] = -64.0f; }
            for (int i = 0; i < (int)rr.num_children && nc < 64; ++i) {
                int32_t cidx = rr.first_child + i;
                const HotNode& ch = hot_[cidx];
                int sq = meta_[cidx].move;
                if (sq < 0 || sq >= 64 || !((moves >> sq) & 1ULL)) continue;
                if (ch.flags & F_EXACT_WIN) continue;
                double qbl = (ch.visits > 0)
                             ? ((1.0 - (double)cur_root_mm_) * (-ch.w_sum / (double)ch.visits) + (double)cur_root_mm_ * (-ch.mm_val))
                             : -1.5;
                cands[nc++] = {sq, ch.visits, qbl, cidx};
                mcts_pol[sq] = std::log((float)ch.visits + 1.0f);
                mcts_cv[sq] = value_to_disc_approx((float)qbl, cfg_.value_temp);
            }
            if (nc >= 2) {
                std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
                    if (a.visits != b.visits) return a.visits > b.visits;
                    return a.qbl > b.qbl;
                });
                int K = std::min(nc, cfg_.topk_verify);
                uint64_t topk_mask = 0ULL;
                if (stats.best_move >= 0 && stats.best_move < 64 && ((moves >> stats.best_move) & 1ULL)) {
                    topk_mask |= (1ULL << stats.best_move);
                }
                // Always include highest-Q move with >=32 visits if K>=3
                if (K >= 3) {
                    int best_qi = -1; double best_q = -1e30;
                    for (int i = 0; i < nc; ++i) {
                        if (cands[i].visits >= 32 && cands[i].qbl > best_q) { best_q = cands[i].qbl; best_qi = i; }
                    }
                    if (best_qi >= 0) topk_mask |= (1ULL << cands[best_qi].sq);
                }
                for (int i = 0; i < nc && popcnt64(topk_mask) < K; ++i) {
                    topk_mask |= (1ULL << cands[i].sq);
                }
                if (popcnt64(topk_mask) >= 2) {
                    int hs = std::max(-64, std::min(64, (int)std::lround(stats.score_disc)));
                    int hm = (stats.best_move >= 0 && ((topk_mask >> stats.best_move) & 1ULL)) ? stats.best_move : cands[0].sq;
                    solver_.set_gpu_root_priors(true, mcts_pol, mcts_cv);
                    solver_.clear_neural_hints();
                    int t1 = cands[0].sq, t2 = (nc >= 2) ? cands[1].sq : -1;
                    solver_.insert_neural_hint(P, O, stats.score_disc, t1, t2);
                    for (int i = 0; i < nc; ++i) {
                        if (!((topk_mask >> cands[i].sq) & 1ULL)) continue;
                        int32_t cidx = cands[i].cidx;
                        const HotNode& ch = hot_[cidx];
                        if ((ch.flags & F_EXPANDED) && ch.first_child >= 0 && ch.num_children > 0) {
                            uint64_t cP, cO;
                            compute_child_board_ro(cidx, P, O, cP, cO);
                            int b1 = -1, b2 = -1; int32_t v1 = -1, v2 = -1;
                            for (int j = 0; j < (int)ch.num_children; ++j) {
                                int32_t gc = ch.first_child + j;
                                int gsq = meta_[gc].move;
                                if (gsq < 0 || gsq >= 64) continue;
                                int32_t gv = hot_[gc].visits;
                                if (gv > v1) { v2 = v1; b2 = b1; v1 = gv; b1 = gsq; }
                                else if (gv > v2) { v2 = gv; b2 = gsq; }
                            }
                            solver_.insert_neural_hint(cP, cO, -mcts_cv[cands[i].sq], b1, b2);
                        }
                    }
                    solver_.set_neural_hints_active(true);
                    double v_ms = std::max(2.0, remaining_ms(total_deadline_topk) * 0.94);
                    int v_lvl = std::max(2, std::min(3, cfg_.topk_lvl));
                    auto sr = try_solve_mpc_candidates(solver_, P, O, v_ms, hs, hm, v_lvl, 3, topk_mask);
                    solver_.set_neural_hints_active(false);
                    solver_.set_gpu_root_priors(false, nullptr);
                    stats.nodes += sr.nodes;
                    if (sr.completed && sr.best_move >= 0 && ((topk_mask >> sr.best_move) & 1ULL) && sr.mpc_level >= v_lvl) {
                        stats.best_move = sr.best_move;
                        stats.score_disc = (float)sr.exact_score;
                        stats.exact_solved = true;
                        stats.solver_mpc_lvl = sr.mpc_level;
                    } else if (cfg_.hetero_tt_fb) {
                        apply_tt_bound_veto(solver_, P, O, topk_mask, stats);
                    }
                }
            }
        }
        finish_hetero_override();
        finish_midab_fuse();
        stats.elapsed_ms = elapsed_since_ms(t0);
        return stats;
    }

private:
    static inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    template <typename SolverT>
    static inline auto try_solve_mpc_candidates(
        SolverT& s, uint64_t P, uint64_t O, double ms, int hs, int hm,
        int min_lvl, int max_lvl, uint64_t allowed_moves
    ) {
        if constexpr (requires { s.solve_mpc(P, O, ms, hs, hm, min_lvl, max_lvl, allowed_moves); }) {
            return s.solve_mpc(P, O, ms, hs, hm, min_lvl, max_lvl, allowed_moves);
        } else {
            (void)allowed_moves;
            return s.solve_mpc(P, O, ms, hs, hm, min_lvl, max_lvl);
        }
    }
    template <typename SolverT>
    static inline auto try_solve_fork_mpc(
        SolverT& s, uint64_t P, uint64_t O, uint64_t allowed_mask,
        float z_target, double max_ms, int hs, int hm
    ) {
        if constexpr (requires { s.solve_fork_mpc(P, O, allowed_mask, z_target, max_ms, hs, hm); }) {
            return s.solve_fork_mpc(P, O, allowed_mask, z_target, max_ms, hs, hm);
        } else {
            (void)z_target;
            return try_solve_mpc_candidates(s, P, O, max_ms, hs, hm, 2, 3, allowed_mask);
        }
    }
    template <typename SolverT>
    static inline bool try_probe_tt_bounds(const SolverT& s, uint64_t P, uint64_t O, int min_mpc_lvl,
                                           int& out_lo, int& out_hi, int& out_best_m) {
        if constexpr (requires(const SolverT& st, int& a, int& b, int& c) {
            st.probe_tt_bounds(0ULL, 0ULL, 3, a, b, c);
        }) {
            return s.probe_tt_bounds(P, O, min_mpc_lvl, out_lo, out_hi, out_best_m);
        } else {
            (void)s; (void)P; (void)O; (void)min_mpc_lvl; (void)out_lo; (void)out_hi; (void)out_best_m;
            return false;
        }
    }

    // V17.3 Sound Post-Timeout Solver TT-Bound Root Veto (STRICT lower-bound dominance ONLY: c_hi[A] < best_known_lo!)
    // NEVER vetoes against upper bounds (c_hi) or unsearched moves!
    void apply_tt_bound_veto(const ExactEndgameSolverV5& s, uint64_t P, uint64_t O, uint64_t moves,
                             TurboMctsStatsV5& stats) const {
        int c_lo[64], c_hi[64];
        bool c_has[64] = {false};
        int32_t c_vis[64] = {0};
        double c_qbl[64];
        for (int sq = 0; sq < 64; ++sq) { c_lo[sq] = -64; c_hi[sq] = 64; c_qbl[sq] = -1e9; }
        if (root_idx_ >= 0 && (hot_[root_idx_].flags & F_EXPANDED) && hot_[root_idx_].first_child >= 0) {
            const HotNode& rr = hot_[root_idx_];
            for (int i = 0; i < (int)rr.num_children; ++i) {
                int32_t cidx = rr.first_child + i;
                int sq = meta_[cidx].move;
                if (sq < 0 || sq >= 64) continue;
                const HotNode& ch = hot_[cidx];
                c_vis[sq] = ch.visits;
                if (ch.visits > 0) {
                    double qm = -ch.w_sum / (double)ch.visits;
                    double qmm = -ch.mm_val;
                    c_qbl[sq] = (1.0 - (double)cur_root_mm_) * qm + (double)cur_root_mm_ * qmm;
                }
            }
        }
        int any_bounds = 0;
        int proved_win_sq = -1, proved_win_lo = 0;
        int proved_draw_sq = -1; double proved_draw_q = -1e9;
        int best_known_lo = -64, best_known_lo_sq = -1; double best_lo_q = -1e9;

        const int tt_min_lvl = std::max(2, std::min(3, cfg_.mpc_min_lvl));
        uint64_t mm = moves;
        while (mm) {
            int sq = ctz64(mm); mm &= mm - 1;
            uint64_t fl = calc_flip_v9(P, O, sq);
            uint64_t cP = O ^ fl, cO = P | fl | (1ULL << sq);
            int olo = -64, ohi = 64, obm = -1;
            if (try_probe_tt_bounds(s, cP, cO, tt_min_lvl, olo, ohi, obm)) {
                c_lo[sq] = -ohi;
                c_hi[sq] = -olo;
                c_has[sq] = true;
                any_bounds++;
                if (c_lo[sq] >= 1) {
                    if (c_lo[sq] > proved_win_lo || (c_lo[sq] == proved_win_lo && c_qbl[sq] > ((proved_win_sq >= 0) ? c_qbl[proved_win_sq] : -1e9))) {
                        proved_win_lo = c_lo[sq]; proved_win_sq = sq;
                    }
                }
                if (c_lo[sq] >= 0 && c_qbl[sq] > proved_draw_q) {
                    proved_draw_q = c_qbl[sq]; proved_draw_sq = sq;
                }
                if (c_lo[sq] > best_known_lo || (c_lo[sq] == best_known_lo && c_qbl[sq] > best_lo_q)) {
                    best_known_lo = c_lo[sq]; best_lo_q = c_qbl[sq]; best_known_lo_sq = sq;
                }
            }
        }
        if (any_bounds <= 0) return;
        int orig_mv = stats.best_move;
        int new_mv = orig_mv;
        if (proved_win_sq >= 0) {
            new_mv = proved_win_sq;
            stats.score_disc = (float)proved_win_lo;
        } else if (orig_mv >= 0 && orig_mv < 64 && c_has[orig_mv] && best_known_lo > -64 && c_hi[orig_mv] < best_known_lo) {
            // Strict lower-bound dominance: score(orig_mv) <= c_hi[orig_mv] < best_known_lo <= score(best_known_lo_sq)!
            new_mv = best_known_lo_sq;
        } else if (orig_mv >= 0 && orig_mv < 64 && c_lo[orig_mv] < 0 && stats.score_disc < -1.5f && proved_draw_sq >= 0) {
            new_mv = proved_draw_sq;
        }
        if (new_mv >= 0 && new_mv != orig_mv && ((moves >> new_mv) & 1ULL)) {
            stats.best_move = new_mv;
            stats.hetero_tt_veto = true;
        }
    }

    // V17 Unrolled lock-free same-CCD exact solver for emp <= 6 (~0.04-0.8 us, 0 TT, 0 cross-CCD snoops!)
    static inline int fast_exact_1(uint64_t P, uint64_t O, int sq) {
        int pc = popcnt64(P);
        uint64_t f = calc_flip_v9(P, O, sq);
        if (f) return 2 * (pc + popcnt64(f) + 1) - 64;
        uint64_t of = calc_flip_v9(O, P, sq);
        if (of) return 2 * (pc - popcnt64(of)) - 64;
        int d = 2 * pc - 63;
        return (d > 0) ? (d + 1) : ((d < 0) ? (d - 1) : 0);
    }

    static int fast_exact_2(uint64_t P, uint64_t O, int alpha, int beta, int s0, int s1, bool passed) {
        int best = -65;
        uint64_t f0 = calc_flip_v9(P, O, s0);
        if (f0) {
            int v = -fast_exact_1(O ^ f0, P | f0 | (1ULL << s0), s1);
            if (v >= beta) return v;
            best = v;
            if (v > alpha) alpha = v;
        }
        uint64_t f1 = calc_flip_v9(P, O, s1);
        if (f1) {
            int v = -fast_exact_1(O ^ f1, P | f1 | (1ULL << s1), s0);
            if (v > best) best = v;
            return best;
        }
        if (best > -65) return best;
        if (passed) return final_score(P, O);
        return -fast_exact_2(O, P, -beta, -alpha, s0, s1, true);
    }

    static int fast_exact_3(uint64_t P, uint64_t O, int alpha, int beta, int s0, int s1, int s2, bool passed) {
        int best = -65;
        uint64_t f0 = calc_flip_v9(P, O, s0);
        if (f0) {
            int v = -fast_exact_2(O ^ f0, P | f0 | (1ULL << s0), -beta, -alpha, s1, s2, false);
            if (v >= beta) return v;
            best = v;
            if (v > alpha) alpha = v;
        }
        uint64_t f1 = calc_flip_v9(P, O, s1);
        if (f1) {
            int v = -fast_exact_2(O ^ f1, P | f1 | (1ULL << s1), -beta, -alpha, s0, s2, false);
            if (v >= beta) return v;
            if (v > best) best = v;
            if (v > alpha) alpha = v;
        }
        uint64_t f2 = calc_flip_v9(P, O, s2);
        if (f2) {
            int v = -fast_exact_2(O ^ f2, P | f2 | (1ULL << s2), -beta, -alpha, s0, s1, false);
            if (v > best) best = v;
            return best;
        }
        if (best > -65) return best;
        if (passed) return final_score(P, O);
        return -fast_exact_3(O, P, -beta, -alpha, s0, s1, s2, true);
    }

    static int fast_exact_4(uint64_t P, uint64_t O, int alpha, int beta, int s0, int s1, int s2, int s3, bool passed) {
        int best = -65;
        uint64_t f0 = calc_flip_v9(P, O, s0);
        if (f0) {
            int v = -fast_exact_3(O ^ f0, P | f0 | (1ULL << s0), -beta, -alpha, s1, s2, s3, false);
            if (v >= beta) return v;
            best = v;
            if (v > alpha) alpha = v;
        }
        uint64_t f1 = calc_flip_v9(P, O, s1);
        if (f1) {
            int v = -fast_exact_3(O ^ f1, P | f1 | (1ULL << s1), -beta, -alpha, s0, s2, s3, false);
            if (v >= beta) return v;
            if (v > best) best = v;
            if (v > alpha) alpha = v;
        }
        uint64_t f2 = calc_flip_v9(P, O, s2);
        if (f2) {
            int v = -fast_exact_3(O ^ f2, P | f2 | (1ULL << s2), -beta, -alpha, s0, s1, s3, false);
            if (v >= beta) return v;
            if (v > best) best = v;
            if (v > alpha) alpha = v;
        }
        uint64_t f3 = calc_flip_v9(P, O, s3);
        if (f3) {
            int v = -fast_exact_3(O ^ f3, P | f3 | (1ULL << s3), -beta, -alpha, s0, s1, s2, false);
            if (v > best) best = v;
            return best;
        }
        if (best > -65) return best;
        if (passed) return final_score(P, O);
        return -fast_exact_4(O, P, -beta, -alpha, s0, s1, s2, s3, true);
    }

    static inline uint64_t odd_quadrant_mask(uint64_t empty) {
        static constexpr uint64_t Q[4] = {
            0x000000000F0F0F0FULL, 0x00000000F0F0F0F0ULL,
            0x0F0F0F0F00000000ULL, 0xF0F0F0F000000000ULL
        };
        uint64_t om = 0ULL;
        for (int q = 0; q < 4; ++q) if (popcnt64(empty & Q[q]) & 1) om |= Q[q];
        return om;
    }

    static int fast_exact_le6(uint64_t P, uint64_t O, int alpha, int beta, int emp, bool passed) {
        if (emp <= 4) {
            if (emp == 0) return final_score(P, O);
            uint64_t e = ~(P | O);
            int s0 = ctz64(e);
            if (emp == 1) return fast_exact_1(P, O, s0);
            e &= e - 1; int s1 = ctz64(e);
            if (emp == 2) return fast_exact_2(P, O, alpha, beta, s0, s1, passed);
            e &= e - 1; int s2 = ctz64(e);
            if (emp == 3) return fast_exact_3(P, O, alpha, beta, s0, s1, s2, passed);
            e &= e - 1; int s3 = ctz64(e);
            uint64_t om = odd_quadrant_mask(~(P | O));
            int sqs[4] = {s0, s1, s2, s3};
            int ord[4], n_o = 0;
            for (int i = 0; i < 4; ++i) if ((om >> sqs[i]) & 1ULL) ord[n_o++] = sqs[i];
            for (int i = 0; i < 4; ++i) if (!((om >> sqs[i]) & 1ULL)) ord[n_o++] = sqs[i];
            return fast_exact_4(P, O, alpha, beta, ord[0], ord[1], ord[2], ord[3], passed);
        }
        uint64_t mv = othello_v6::legal_moves_v6(P, O);
        if (!mv) {
            if (passed) return final_score(P, O);
            return -fast_exact_le6(O, P, -beta, -alpha, emp, true);
        }
        uint64_t om = odd_quadrant_mask(~(P | O));
        uint64_t m_odd = mv & om, m_even = mv & ~om;
        int best = -65;
        for (int pass = 0; pass < 2; ++pass) {
            uint64_t m = (pass == 0) ? m_odd : m_even;
            while (m) {
                int sq = ctz64(m); m &= m - 1;
                uint64_t f = calc_flip_v9(P, O, sq);
                int v = -fast_exact_le6(O ^ f, P | f | (1ULL << sq), -beta, -alpha, emp - 1, false);
                if (v > best) best = v;
                if (v > alpha) alpha = v;
                if (alpha >= beta) return best;
            }
        }
        return best;
    }
    static double elapsed_since_ms(const std::chrono::steady_clock::time_point& t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    static double remaining_ms(const std::chrono::steady_clock::time_point& deadline) {
        return std::chrono::duration<double, std::milli>(deadline - std::chrono::steady_clock::now()).count();
    }

    int fast_cpu_2ply(uint64_t P, uint64_t O, TurboMctsStatsV5& stats) {
        auto cpu_eval_leaf = [&](uint64_t lp, uint64_t lo) -> int {
            int s = orderer_ ? orderer_->score_fast(lp, lo) * 8 : 0;
            uint64_t mp = legal_moves(lp, lo), mo = legal_moves(lo, lp);
            s += (popcnt64(mp) - popcnt64(mo)) * 18;
            s += (popcnt64(lp & CORNERS_MASK) - popcnt64(lo & CORNERS_MASK)) * 140;
            s += (popcnt64(mp & CORNERS_MASK) - popcnt64(mo & CORNERS_MASK)) * 70;
            s -= (popcnt64(lp & X_SQUARES_MASK) - popcnt64(lo & X_SQUARES_MASK)) * 45;
            s += (popcnt64(edge_stable_discs(lp)) - popcnt64(edge_stable_discs(lo))) * 14;
            return s;
        };
        uint64_t mv = legal_moves(P, O);
        int best_sq = ctz64(mv), best_sc = -10000000;
        uint64_t m = mv;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            uint64_t nP, nO; apply_move(P, O, sq, nP, nO);
            uint64_t om = legal_moves(nP, nO);
            int worst = 10000000;
            if (!om) worst = legal_moves(nO, nP) ? cpu_eval_leaf(nO, nP) : (final_score(nO, nP) * 1000);
            else {
                while (om) {
                    int osq = ctz64(om); om &= om - 1;
                    uint64_t gP, gO; apply_move(nP, nO, osq, gP, gO);
                    int sc = cpu_eval_leaf(gP, gO);
                    if (sc < worst) worst = sc;
                    if (worst <= best_sc) break;
                }
            }
            if (worst > best_sc) { best_sc = worst; best_sq = sq; }
            stats.nodes++;
        }
        return best_sq;
    }

    int32_t find_reusable_root(uint64_t P, uint64_t O) const {
        if (root_idx_ < 0 || root_idx_ >= nodes_size_) return -1;
        auto matches = [&](int32_t idx) {
            return idx >= 0 && idx < nodes_size_ &&
                   (hot_[idx].visits > 0 || (hot_[idx].flags & F_EXPANDED)) &&
                   (!(hot_[idx].flags & (F_TERMINAL | F_EXACT_VAL)) || hot_[idx].num_children > 0) &&
                   boards_[idx].P == P && boards_[idx].O == O;
        };
        if (matches(root_idx_)) return root_idx_;
        const HotNode& r = hot_[root_idx_];
        if (r.first_child < 0) return -1;
        for (int i = 0; i < r.num_children; ++i) {
            int32_t c = r.first_child + i;
            if (matches(c)) return c;
            const HotNode& cn = hot_[c];
            if (cn.first_child < 0) continue;
            for (int j = 0; j < cn.num_children; ++j) {
                int32_t gc = cn.first_child + j;
                if (matches(gc)) return gc;
                const HotNode& gcn = hot_[gc];
                if (gcn.first_child < 0) continue;
                for (int k = 0; k < gcn.num_children; ++k) {
                    int32_t ggc = gcn.first_child + k;
                    if (matches(ggc)) return ggc;
                }
            }
        }
        return -1;
    }

    void compact_subtree(int32_t new_root) {
        hot_tmp_.clear(); boards_tmp_.clear(); meta_tmp_.clear(); compact_q_.clear();
        HotNode nr = hot_[new_root];
        nr.parent = -1; nr.first_child = -1;
        uint8_t orig_nc = nr.num_children; nr.num_children = 0;
        hot_tmp_.push_back(nr);
        boards_tmp_.push_back(boards_[new_root]);
        meta_tmp_.push_back(meta_[new_root]);
        if (orig_nc > 0 && hot_[new_root].first_child >= 0) compact_q_.push_back({new_root, 0});
        size_t head = 0;
        while (head < compact_q_.size()) {
            int32_t old_p = compact_q_[head].old_idx, new_p = compact_q_[head].new_idx;
            head++;
            const HotNode& op = hot_[old_p];
            uint8_t nc = op.num_children;
            if (nc == 0 || op.first_child < 0) continue;
            int32_t new_fc = (int32_t)hot_tmp_.size();
            hot_tmp_[new_p].first_child = new_fc; hot_tmp_[new_p].num_children = nc;
            for (int i = 0; i < (int)nc; ++i) {
                int32_t old_c = op.first_child + i;
                HotNode c = hot_[old_c];
                c.parent = new_p;
                uint8_t cnc = c.num_children; int32_t ofc = c.first_child;
                c.first_child = -1; c.num_children = 0;
                int32_t new_c = (int32_t)hot_tmp_.size();
                hot_tmp_.push_back(c);
                boards_tmp_.push_back(boards_[old_c]);
                meta_tmp_.push_back(meta_[old_c]);
                if (cnc > 0 && ofc >= 0) compact_q_.push_back({old_c, new_c});
            }
        }
        nodes_size_ = (int32_t)hot_tmp_.size();
        if (nodes_size_ > arena_cap_) {
            arena_cap_ = std::max(arena_cap_ * 2, nodes_size_ + 65536);
            hot_.resize(arena_cap_ + 64); in_flight_.resize(arena_cap_ + 64, 0); queued_.resize(arena_cap_ + 64, 0u);
            boards_.resize(arena_cap_); meta_.resize(arena_cap_);
        }
        std::memcpy(hot_.data(), hot_tmp_.data(), (size_t)nodes_size_ * sizeof(HotNode));
        std::memset(in_flight_.data(), 0, (size_t)nodes_size_ * sizeof(int32_t));
        std::memset(queued_.data(), 0, (size_t)nodes_size_);
        std::memcpy(boards_.data(), boards_tmp_.data(), (size_t)nodes_size_ * sizeof(ColdBoard));
        std::memcpy(meta_.data(), meta_tmp_.data(), (size_t)nodes_size_ * sizeof(ColdMeta));
        root_idx_ = 0;
    }

    inline void mark_exact(int32_t idx, int8_t disc, bool is_term) {
        hot_[idx].flags |= (F_EXPANDED | F_EXACT_VAL | (is_term ? F_TERMINAL : 0) | (disc > 0 ? F_EXACT_WIN : 0) | (disc == 0 ? F_EXACT_DRAW : 0));
        meta_[idx].exact_disc = disc;
    }

    // H10.1 Lazy-Materialized expansion from cached Entry (ZERO legal_moves, ZERO expf, ZERO apply_move!)
    void expand_node_from_cache(int32_t idx, const TurboEvalCacheV5::Entry& e) {
        if (hot_[idx].flags & F_EXPANDED) return;
        uint64_t P = boards_[idx].P, O = boards_[idx].O;
        uint64_t moves = e.moves;
        if (moves == 0ULL) {
            if (legal_moves(O, P) == 0ULL) {
                mark_exact(idx, (int8_t)final_score(P, O), true);
                return;
            }
            int32_t first = nodes_size_++;
            HotNode& ch = hot_[first];
            ch = HotNode{}; ch.parent = idx; ch.prior = 1.0f;
            in_flight_[first] = 0; queued_[first] = 0;
            boards_[first] = ColdBoard{O, P};
            meta_[first] = ColdMeta{-1, 0};
            hot_[idx].first_child = first; hot_[idx].num_children = 1; hot_[idx].flags |= F_EXPANDED;
            return;
        }
        int n = e.n_moves;
        int sum_q = (int)e.sum_q;
        float inv_s = (sum_q > 0) ? (1.0f / (float)sum_q) : (1.0f / (float)n);

        int32_t first = nodes_size_;
        nodes_size_ += n;
        HotNode* __restrict hdata = hot_.data();
        ColdMeta* __restrict mdata = meta_.data();
        std::memset(in_flight_.data() + first, 0, (size_t)n * sizeof(int32_t));
        std::memset(queued_.data() + first, 0, (size_t)n);
        uint64_t m = moves;
#if defined(__SSE2__)
        HotNode hi_tmpl{};
        hi_tmpl.first_child = -1;
        hi_tmpl.parent = idx;
        hi_tmpl.best_mm_ci = -1;
        const __m128i v_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&hi_tmpl.first_child));
        for (int k = 0; k < n; ++k) {
            int sq = ctz64(m); m &= m - 1;
            int32_t cidx = first + k;
            float pr = (sum_q > 0) ? ((float)e.prob_q[k] * inv_s) : inv_s;
            float* dst = reinterpret_cast<float*>(&hdata[cidx]);
            _mm_store_ps(dst, _mm_set_ps(pr, 0.0f, 0.0f, 0.0f));
            _mm_store_si128(reinterpret_cast<__m128i*>(dst + 4), v_hi);
            mdata[cidx] = ColdMeta{(int8_t)sq, 0};
        }
#else
        for (int k = 0; k < n; ++k) {
            int sq = ctz64(m); m &= m - 1;
            int32_t cidx = first + k;
            HotNode& ch = hdata[cidx];
            ch.visits = 0; ch.w_sum = 0.0f; ch.mm_val = 0.0f;
            ch.prior = (sum_q > 0) ? ((float)e.prob_q[k] * inv_s) : inv_s;
            ch.first_child = -1; ch.parent = idx;
            ch.num_children = 0; ch.flags = 0; ch.best_mm_ci = -1;
            ch.raw_v_q = 0; ch.w2_sum = 0.0f;
            mdata[cidx].move = (int8_t)sq; mdata[cidx].exact_disc = 0;
        }
#endif
        hdata[idx].first_child = first;
        hdata[idx].num_children = (uint8_t)n;
        hdata[idx].flags |= F_EXPANDED;
    }

    uint64_t expand_node_eager(int32_t idx, const float* policy_logits, float* out_priors, int& out_n) {
        uint64_t P = boards_[idx].P, O = boards_[idx].O;
        uint64_t moves = legal_moves(P, O);
        out_n = 0;
        if (hot_[idx].flags & F_EXPANDED) return moves;
        if (moves == 0ULL) {
            if (legal_moves(O, P) == 0ULL) {
                mark_exact(idx, (int8_t)final_score(P, O), true);
                return 0ULL;
            }
            int32_t first = nodes_size_++;
            hot_[first] = HotNode{}; hot_[first].parent = idx; hot_[first].prior = 1.0f;
            in_flight_[first] = 0; queued_[first] = 0;
            boards_[first] = ColdBoard{O, P};
            meta_[first] = ColdMeta{-1, 0};
            hot_[idx].first_child = first; hot_[idx].num_children = 1; hot_[idx].flags |= F_EXPANDED;
            return 0ULL;
        }
        int sqs[34]; float logits[34]; int n = 0; float max_l = -1e30f;
        uint64_t m = moves;
        while (m) {
            int sq = ctz64(m); m &= m - 1;
            sqs[n] = sq; float l = policy_logits[sq]; logits[n] = l;
            if (l > max_l) max_l = l; n++;
        }
        float sum_e = 0.0f;
        const float inv_t = 1.0f / std::max(0.1f, cfg_.pol_temp);
        for (int i = 0; i < n; ++i) { out_priors[i] = fast_expf_tb((logits[i] - max_l) * inv_t); sum_e += out_priors[i]; }
        float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / (float)n);
        for (int i = 0; i < n; ++i) out_priors[i] *= inv_s;
        out_n = n;

        int32_t first = nodes_size_;
        nodes_size_ += n;
        std::memset(in_flight_.data() + first, 0, (size_t)n * sizeof(int32_t));
        std::memset(queued_.data() + first, 0, (size_t)n);
        for (int i = 0; i < n; ++i) {
            int32_t cidx = first + i;
            hot_[cidx] = HotNode{};
            hot_[cidx].parent = idx;
            hot_[cidx].prior = out_priors[i];
            apply_move(P, O, sqs[i], boards_[cidx].P, boards_[cidx].O);
            meta_[cidx] = ColdMeta{(int8_t)sqs[i], 0};
        }
        hot_[idx].first_child = first;
        hot_[idx].num_children = (uint8_t)n;
        hot_[idx].flags |= F_EXPANDED;
        return moves;
    }

    static inline int tvl_get(const WorkerBuf& W, int32_t node) {
        uint32_t h = ((uint32_t)node * 2654435761u) >> 24;
        for (int p = 0; p < 8; ++p) {
            uint32_t pos = (h + (uint32_t)p) & WorkerBuf::TVL_MASK;
            if (W.tvl_dgen[pos] != W.tvl_gen) return 0;
            if (W.tvl_key[pos] == node) return (int)W.tvl_all[pos];
        }
        return 0;
    }

    static inline void tvl_add_top(WorkerBuf& W, int32_t node, int32_t* inf_data) {
        uint32_t h = ((uint32_t)node * 2654435761u) >> 24;
        for (int p = 0; p < 8; ++p) {
            uint32_t pos = (h + (uint32_t)p) & WorkerBuf::TVL_MASK;
            if (W.tvl_dgen[pos] != W.tvl_gen) {
                W.tvl_dgen[pos] = W.tvl_gen;
                W.tvl_key[pos] = node;
                W.tvl_all[pos] = 1;
                W.tvl_slots[W.tvl_n++] = (uint16_t)pos;
                return;
            }
            if (W.tvl_key[pos] == node) {
                W.tvl_all[pos]++;
                return;
            }
        }
        __atomic_fetch_add(&inf_data[node], 1, __ATOMIC_RELAXED);
    }

    [[gnu::noinline, gnu::cold]] void compute_cpuct_fpu_cold(
        const HotNode& parent, const HotNode* __restrict children, int n, float parent_q,
        float& cpuct, float& fpu
    ) const {
        if (cfg_.dyn_cpuct && parent.visits > 1) {
            constexpr float prior_sd = 0.40f;
            constexpr float var_prior = prior_sd * prior_sd;
            constexpr float pwt = 2.0f;
            float nv = (float)parent.visits;
            float q2 = parent_q * parent_q;
            float inv_nv = (parent.visits <= LUT_N) ? inv_f_[parent.visits] : (1.0f / nv);
            float u2_avg = std::max(parent.w2_sum * inv_nv, q2);
            float var = (var_prior * pwt + (u2_avg - q2) * nv) / (pwt + nv - 1.0f);
            float stdev = fast_sqrt_hw(std::max(0.0f, var));
            float stdev_fac = 1.0f + cfg_.cpuct_stdev_scale * (stdev * (1.0f / prior_sd) - 1.0f);
            cpuct *= std::max(0.5f, std::min(2.0f, stdev_fac));
        }
        if (cfg_.dyn_fpu > 0.0f) {
            float vp = 0.0f;
            for (int i = 0; i < n; ++i) {
                if (children[i].visits > 0) vp += children[i].prior;
            }
            if (cfg_.kfpu_raw) {
                float vpc = std::min(1.0f, vp);
                float avg_w = vpc * vpc;
                float raw_v = (float)parent.raw_v_q * (1.0f / 127.0f);
                float base_u = avg_w * parent_q + (1.0f - avg_w) * raw_v;
                fpu = base_u - cfg_.dyn_fpu * fast_sqrt_hw(vpc);
            } else {
                fpu = parent_q - cfg_.dyn_fpu * fast_sqrt_hw(vp);
            }
        } else if (cfg_.kfpu_raw) {
            float vp = 0.0f;
            for (int i = 0; i < n; ++i) {
                if (children[i].visits > 0) vp += children[i].prior;
            }
            float vpc = std::min(1.0f, vp);
            float avg_w = vpc * vpc;
            float raw_v = (float)parent.raw_v_q * (1.0f / 127.0f);
            float base_u = avg_w * parent_q + (1.0f - avg_w) * raw_v;
            fpu = base_u - cfg_.fpu_reduction * fast_sqrt_hw(vpc);
        }
    }

    // Pure READ-ONLY HotNode (32B) + separate in_flight_/queued_ + Upper-Tree Batched VL AVX2/SSE-vectorized PUCT selection!
    // ZERO MESI invalidations on hot_[], ZERO sqrtf@plt clobbers, ZERO stack spills!
    template <bool USE_TVL = false>
    int32_t select_child_core(int32_t idx, float cpuct_base, int known_p_inf, const WorkerBuf* tvl_w) const {
        const HotNode& parent = hot_[idx];
        int32_t first = parent.first_child;
        int n = parent.num_children;
        const uint8_t* __restrict q_ptr = queued_.data() + first;
        const int32_t* __restrict inf_ptr = in_flight_.data() + first;
        if (n == 1) {
            const HotNode& ch = hot_[first];
            if (!(ch.flags & F_EXPANDED) && __atomic_load_n(&q_ptr[0], __ATOMIC_RELAXED) != 0) return -1;
            return first;
        }
        const int32_t vlt = USE_TVL ? vl_batch_thresh_ : 1000000000;
        const bool tvl_active = USE_TVL && (tvl_w != nullptr && tvl_w->tvl_n > 0 && parent.visits >= vlt);
        int p_inf;
        if (known_p_inf >= 0) {
            p_inf = known_p_inf;
        } else if (idx == root_idx_) {
            p_inf = 0;
        } else {
            p_inf = __atomic_load_n(&in_flight_[idx], __ATOMIC_RELAXED) + (tvl_active ? tvl_get(*tvl_w, idx) : 0);
        }
        int N_parent = parent.visits + p_inf + ((parent.flags & F_ONEPLY_SEEDED) ? (int)parent.num_children : 0);
        float cpuct = (N_parent < LUT_N) ? (cpuct_base + cpuct_add_[N_parent])
                                         : (cpuct_base + 0.18f * fast_log1pf_tb((float)N_parent * (1.0f / 1200.0f)));
        float sqrt_n = (N_parent < LUT_N) ? sqrt_np1_[N_parent] : fast_sqrt_hw((float)N_parent + 1.0f);
        float parent_q = (parent.visits > 0)
                         ? (parent.w_sum * ((parent.visits <= LUT_N) ? inv_f_[parent.visits] : (1.0f / (float)parent.visits)))
                         : 0.0f;
        const HotNode* __restrict children = hot_.data() + first;
        const bool filter_root = (idx == root_idx_ && root_active_mask_ != ~0ULL);
#if defined(__AVX512F__) && defined(__AVX512VL__)
        const bool fast_dyn_fpu = (cfg_.dyn_fpu > 0.0f && !cfg_.kfpu_raw && !filter_root);
#else
        constexpr bool fast_dyn_fpu = false;
#endif
        float fpu = parent_q - cfg_.fpu_reduction;
        if (__builtin_expect(cfg_.dyn_cpuct || cfg_.kfpu_raw || (cfg_.dyn_fpu > 0.0f && !fast_dyn_fpu), 0)) {
            compute_cpuct_fpu_cold(parent, children, n, parent_q, cpuct, fpu);
        }
        int32_t best_c = -1, draw_c = -1, fb_c = -1;
        float best_score = -1e30f, draw_score = -1e30f, fb_score = -1e30f;
        const bool skip_exact_draw = cfg_.wdl_backup;
        const float u_num = cpuct * sqrt_n;
        const float inv_mm_ramp = (cfg_.mm_ramp > cfg_.min_mm_v) ? (1.0f / (float)(cfg_.mm_ramp - cfg_.min_mm_v)) : 0.0f;
        int i = 0;

#if defined(__AVX512F__) && defined(__AVX512VL__)
        {
            const bool use_mm   = (cur_alpha_mm_ > 0.0f && parent.visits >= cfg_.min_mm_v);
            const bool use_ramp = (inv_mm_ramp > 0.0f);
            const __m256  v_zero      = _mm256_setzero_ps();
            const __m256i v_zero_i    = _mm256_setzero_si256();
            const __m256  v_one       = _mm256_set1_ps(1.0f);
            const __m256  v_two       = _mm256_set1_ps(2.0f);
            const __m256  v_vl        = _mm256_set1_ps(cfg_.virtual_loss);
            const __m256  v_fpu       = _mm256_set1_ps(fpu);
            const __m256  v_unum      = _mm256_set1_ps(u_num);
            const __m256  v_min_mm_f  = _mm256_set1_ps((float)cfg_.min_mm_v);
            const __m256i v_min_mm_m1 = _mm256_set1_epi32(cfg_.min_mm_v - 1);
            const __m256  v_inv_ramp  = _mm256_set1_ps(inv_mm_ramp);
            const __m256  v_cur_alpha = _mm256_set1_ps(cur_alpha_mm_);
            const __m256  v_neg1e30   = _mm256_set1_ps(-1e30f);
            const __m256i v_vlt_m1    = _mm256_set1_epi32(vlt - 1);
            __m256 v_vp_sum           = v_zero;
            float best_unvis_p        = -1e30f;
            int32_t best_unvis_c      = -1;
            float draw_unvis_p        = -1e30f;
            int32_t draw_unvis_c      = -1;
            auto rcp14_nr = [&](__m256 x) -> __m256 {
                __m256 r = _mm256_rcp14_ps(x);
                return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, v_two));
            };
            auto update_max8 = [&](__m256 v_sc, __mmask8 m, int base_i, float& cur_best, int32_t& cur_c) {
                __m256 vs = _mm256_mask_blend_ps(m, v_neg1e30, v_sc);
                __m256 mx = _mm256_max_ps(vs, _mm256_permute2f128_ps(vs, vs, 1));
                mx = _mm256_max_ps(mx, _mm256_permute_ps(mx, _MM_SHUFFLE(1, 0, 3, 2)));
                mx = _mm256_max_ps(mx, _mm256_permute_ps(mx, _MM_SHUFFLE(2, 3, 0, 1)));
                float blk_max = _mm_cvtss_f32(_mm256_castps256_ps128(mx));
                if (blk_max > cur_best) {
                    __mmask8 eq_m = _mm256_cmp_ps_mask(vs, mx, _CMP_EQ_OQ) & m;
                    if (eq_m) {
                        cur_best = blk_max;
                        cur_c = first + base_i + __builtin_ctz((unsigned)eq_m);
                    }
                }
            };

            for (; i < n; i += 8) {
                const int rem = n - i;
                const __mmask8 rem_m = (rem >= 8) ? (__mmask8)0xFFu : (__mmask8)((1u << rem) - 1u);
                __mmask8 valid_m = rem_m;
                if (filter_root) valid_m &= (__mmask8)(root_active_mask_ >> i);
                if (!valid_m) continue;

                uint64_t q8;
                std::memcpy(&q8, q_ptr + i, 8);
                uint8_t any_fl;
                if (rem >= 8) {
                    any_fl = children[i + 0].flags | children[i + 1].flags | children[i + 2].flags | children[i + 3].flags |
                             children[i + 4].flags | children[i + 5].flags | children[i + 6].flags | children[i + 7].flags;
                } else {
                    q8 &= (1ULL << (rem * 8)) - 1ULL;
                    any_fl = 0;
                    for (int k = 0; k < rem; ++k) any_fl |= children[i + k].flags;
                }
                __mmask8 skip_m = 0, exval_m = 0, exwin_m = 0, exdraw_m = 0;
                if (__builtin_expect((q8 != 0ULL) || ((any_fl & (F_EXACT_VAL | F_EXACT_WIN | F_EXACT_DRAW)) != 0), 0)) {
                    int lim = (rem >= 8) ? 8 : rem;
                    for (int k = 0; k < lim; ++k) {
                        uint8_t fl = children[i + k].flags;
                        if (!(fl & F_EXPANDED) && ((q8 >> (k * 8)) & 0xFFULL) != 0ULL) skip_m |= (__mmask8)(1u << k);
                        if (fl & F_EXACT_VAL) exval_m |= (__mmask8)(1u << k);
                        if (fl & F_EXACT_WIN) exwin_m |= (__mmask8)(1u << k);
                        if (skip_exact_draw && (fl & F_EXACT_DRAW)) exdraw_m |= (__mmask8)(1u << k);
                    }
                    valid_m &= (__mmask8)(~skip_m);
                    if (!valid_m) continue;
                }

                const float* p0 = reinterpret_cast<const float*>(&children[i + 0]);
                const float* p1 = reinterpret_cast<const float*>(&children[i + 1]);
                const float* p2 = reinterpret_cast<const float*>(&children[i + 2]);
                const float* p3 = reinterpret_cast<const float*>(&children[i + 3]);
                const float* p4 = reinterpret_cast<const float*>(&children[i + 4]);
                const float* p5 = reinterpret_cast<const float*>(&children[i + 5]);
                const float* p6 = reinterpret_cast<const float*>(&children[i + 6]);
                const float* p7 = reinterpret_cast<const float*>(&children[i + 7]);

                __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p0)), _mm_load_ps(p4), 1);
                __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p1)), _mm_load_ps(p5), 1);
                __m256 r2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p2)), _mm_load_ps(p6), 1);
                __m256 r3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p3)), _mm_load_ps(p7), 1);

                __m256 t0 = _mm256_unpacklo_ps(r0, r1);
                __m256 t1 = _mm256_unpackhi_ps(r0, r1);
                __m256 t2 = _mm256_unpacklo_ps(r2, r3);
                __m256 t3 = _mm256_unpackhi_ps(r2, r3);

                __m256i v_vis_i    = _mm256_castps_si256(_mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)));
                __m256  v_wsum     = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
                __m256  v_mm       = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
                __m256  v_prior_r  = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
                if (fast_dyn_fpu) {
                    __mmask8 vis_pos_m = _mm256_cmpgt_epi32_mask(v_vis_i, v_zero_i) & rem_m;
                    if (vis_pos_m) v_vp_sum = _mm256_mask_add_ps(v_vp_sum, vis_pos_m, v_vp_sum, v_prior_r);
                }
                __m256 v_prior = exval_m ? _mm256_maskz_mov_ps((__mmask8)(~exval_m), v_prior_r) : v_prior_r;

                __m256i v_inf_i = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inf_ptr + i));
                if constexpr (USE_TVL) {
                    if (tvl_active) {
                        __mmask8 hi_m = _mm256_cmpgt_epi32_mask(v_vis_i, v_vlt_m1) & valid_m;
                        if (hi_m) {
                            alignas(32) int32_t add8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                            uint32_t hm = (uint32_t)hi_m;
                            while (hm) { int k = __builtin_ctz(hm); hm &= hm - 1; add8[k] = tvl_get(*tvl_w, first + i + k); }
                            v_inf_i = _mm256_add_epi32(v_inf_i, _mm256_load_si256(reinterpret_cast<const __m256i*>(add8)));
                        }
                    }
                }

                __m256i v_ctot_i = _mm256_add_epi32(v_vis_i, v_inf_i);
                __mmask8 nz_m = _mm256_test_epi32_mask(v_ctot_i, v_ctot_i) & valid_m;
                __mmask8 norm_m = valid_m & (__mmask8)(~(exwin_m | exdraw_m));

                if (fast_dyn_fpu) {
                    // Single-pass algebraic FPU factoring: max_{c_tot==0}(fpu + u_num*prior) = fpu + u_num*max(prior)!
                    __mmask8 unvis_norm_m = norm_m & (__mmask8)(~nz_m);
                    if (unvis_norm_m) update_max8(v_prior, unvis_norm_m, i, best_unvis_p, best_unvis_c);
                    if (nz_m) {
                        __m256 v_ctot     = _mm256_cvtepi32_ps(v_ctot_i);
                        __m256 v_inv_tot  = rcp14_nr(_mm256_max_ps(v_ctot, v_one));
                        __m256 v_inv_tot1 = rcp14_nr(_mm256_add_ps(v_ctot, v_one));
                        __m256 v_vl_term  = _mm256_mul_ps(_mm256_cvtepi32_ps(v_inf_i), v_vl);
                        __m256 v_qmean    = _mm256_mul_ps(_mm256_sub_ps(v_zero, _mm256_add_ps(v_wsum, v_vl_term)), v_inv_tot);
                        __m256 v_q        = v_qmean;
                        if (use_mm) {
                            __mmask8 ge_m = _mm256_cmpgt_epi32_mask(v_vis_i, v_min_mm_m1) & nz_m;
                            if (ge_m) {
                                __m256 v_alpha;
                                if (use_ramp) {
                                    __m256 v_vis_f = _mm256_cvtepi32_ps(v_vis_i);
                                    __m256 v_r = _mm256_min_ps(v_one, _mm256_mul_ps(_mm256_sub_ps(v_vis_f, v_min_mm_f), v_inv_ramp));
                                    v_alpha = _mm256_mul_ps(v_cur_alpha, v_r);
                                } else {
                                    v_alpha = v_cur_alpha;
                                }
                                __m256 v_qmm_vl = _mm256_fnmadd_ps(v_vl_term, v_inv_tot, _mm256_sub_ps(v_zero, v_mm));
                                v_q = _mm256_mask3_fmadd_ps(v_alpha, _mm256_sub_ps(v_qmm_vl, v_qmean), v_qmean, ge_m);
                            }
                        }
                        __m256 v_sc = _mm256_fmadd_ps(_mm256_mul_ps(v_unum, v_prior), v_inv_tot1, v_q);
                        __mmask8 vis_norm_m = norm_m & nz_m;
                        if (vis_norm_m) update_max8(v_sc, vis_norm_m, i, best_score, best_c);
                        if (__builtin_expect((exwin_m | exdraw_m) != 0, 0)) {
                            __mmask8 dm = valid_m & exdraw_m & (__mmask8)(~exwin_m);
                            __mmask8 wm = valid_m & exwin_m;
                            if (dm & nz_m) update_max8(v_sc, dm & nz_m, i, draw_score, draw_c);
                            if (dm & (__mmask8)(~nz_m)) update_max8(v_prior, dm & (__mmask8)(~nz_m), i, draw_unvis_p, draw_unvis_c);
                            if (wm) update_max8(v_sc, wm, i, fb_score, fb_c);
                        }
                    } else if (__builtin_expect(exdraw_m != 0, 0)) {
                        __mmask8 dm = valid_m & exdraw_m & (__mmask8)(~exwin_m);
                        if (dm) update_max8(v_prior, dm, i, draw_unvis_p, draw_unvis_c);
                    }
                } else {
                    __m256 v_sc;
                    if (!nz_m) {
                        v_sc = _mm256_fmadd_ps(v_unum, v_prior, v_fpu);
                    } else {
                        __m256 v_ctot     = _mm256_cvtepi32_ps(v_ctot_i);
                        __m256 v_inv_tot  = rcp14_nr(_mm256_max_ps(v_ctot, v_one));
                        __m256 v_inv_tot1 = rcp14_nr(_mm256_add_ps(v_ctot, v_one));
                        __m256 v_vl_term  = _mm256_mul_ps(_mm256_cvtepi32_ps(v_inf_i), v_vl);
                        __m256 v_qmean    = _mm256_mul_ps(_mm256_sub_ps(v_zero, _mm256_add_ps(v_wsum, v_vl_term)), v_inv_tot);
                        __m256 v_q        = v_qmean;
                        if (use_mm) {
                            __mmask8 ge_m = _mm256_cmpgt_epi32_mask(v_vis_i, v_min_mm_m1) & nz_m;
                            if (ge_m) {
                                __m256 v_alpha;
                                if (use_ramp) {
                                    __m256 v_vis_f = _mm256_cvtepi32_ps(v_vis_i);
                                    __m256 v_r = _mm256_min_ps(v_one, _mm256_mul_ps(_mm256_sub_ps(v_vis_f, v_min_mm_f), v_inv_ramp));
                                    v_alpha = _mm256_mul_ps(v_cur_alpha, v_r);
                                } else {
                                    v_alpha = v_cur_alpha;
                                }
                                __m256 v_qmm_vl = _mm256_fnmadd_ps(v_vl_term, v_inv_tot, _mm256_sub_ps(v_zero, v_mm));
                                v_q = _mm256_mask3_fmadd_ps(v_alpha, _mm256_sub_ps(v_qmm_vl, v_qmean), v_qmean, ge_m);
                            }
                        }
                        v_q = _mm256_mask_blend_ps(nz_m, v_fpu, v_q);
                        v_sc = _mm256_fmadd_ps(_mm256_mul_ps(v_unum, v_prior), v_inv_tot1, v_q);
                    }
                    if (norm_m) update_max8(v_sc, norm_m, i, best_score, best_c);
                    if (__builtin_expect((exwin_m | exdraw_m) != 0, 0)) {
                        __mmask8 dm = valid_m & exdraw_m & (__mmask8)(~exwin_m);
                        __mmask8 wm = valid_m & exwin_m;
                        if (dm) update_max8(v_sc, dm, i, draw_score, draw_c);
                        if (wm) update_max8(v_sc, wm, i, fb_score, fb_c);
                    }
                }
            }
            if (fast_dyn_fpu && (best_unvis_c >= 0 || draw_unvis_c >= 0)) {
                __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(v_vp_sum), _mm256_extractf128_ps(v_vp_sum, 1));
                s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
                s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
                float vp = _mm_cvtss_f32(s128);
                float dyn_fpu_val = parent_q - cfg_.dyn_fpu * fast_sqrt_hw(vp);
                if (best_unvis_c >= 0) {
                    float usc = dyn_fpu_val + u_num * best_unvis_p;
                    if (usc > best_score || (usc == best_score && best_unvis_c < best_c)) {
                        best_score = usc;
                        best_c = best_unvis_c;
                    }
                }
                if (draw_unvis_c >= 0) {
                    float dsc = dyn_fpu_val + u_num * draw_unvis_p;
                    if (dsc > draw_score || (dsc == draw_score && draw_unvis_c < draw_c)) {
                        draw_score = dsc;
                        draw_c = draw_unvis_c;
                    }
                }
            }
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (!filter_root && n >= 4) {
            const bool use_mm   = (cur_alpha_mm_ > 0.0f);
            const bool use_ramp = (inv_mm_ramp > 0.0f);

            if (n >= 8) {
                const __m256 v_zero      = _mm256_setzero_ps();
                const __m256 v_one       = _mm256_set1_ps(1.0f);
                const __m256 v_two       = _mm256_set1_ps(2.0f);
                const __m256 v_vl        = _mm256_set1_ps(cfg_.virtual_loss);
                const __m256 v_fpu       = _mm256_set1_ps(fpu);
                const __m256 v_unum      = _mm256_set1_ps(u_num);
                const __m256 v_min_mm_f  = _mm256_set1_ps((float)cfg_.min_mm_v);
                const __m256 v_inv_ramp  = _mm256_set1_ps(inv_mm_ramp);
                const __m256 v_cur_alpha = _mm256_set1_ps(cur_alpha_mm_);
                auto rcp_nr = [&](__m256 x) -> __m256 {
                    __m256 r = _mm256_rcp_ps(x);
                    return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, v_two));
                };

                for (; i + 8 <= n; i += 8) {
                    const float* p0 = reinterpret_cast<const float*>(&children[i + 0]);
                    const float* p1 = reinterpret_cast<const float*>(&children[i + 1]);
                    const float* p2 = reinterpret_cast<const float*>(&children[i + 2]);
                    const float* p3 = reinterpret_cast<const float*>(&children[i + 3]);
                    const float* p4 = reinterpret_cast<const float*>(&children[i + 4]);
                    const float* p5 = reinterpret_cast<const float*>(&children[i + 5]);
                    const float* p6 = reinterpret_cast<const float*>(&children[i + 6]);
                    const float* p7 = reinterpret_cast<const float*>(&children[i + 7]);

                    __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p0)), _mm_load_ps(p4), 1);
                    __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p1)), _mm_load_ps(p5), 1);
                    __m256 r2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p2)), _mm_load_ps(p6), 1);
                    __m256 r3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p3)), _mm_load_ps(p7), 1);

                    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
                    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
                    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
                    __m256 t3 = _mm256_unpackhi_ps(r2, r3);

                    __m256i v_vis_i = _mm256_castps_si256(_mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)));
                    __m256  v_wsum  = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
                    __m256  v_mm    = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
                    __m256  v_prior = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
                    __m256i v_inf_i = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inf_ptr + i));
                    if (tvl_active) {
                        int hi_m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v_vis_i, _mm256_set1_epi32(vlt - 1))));
                        if (hi_m) {
                            alignas(32) int32_t add8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                            uint32_t hm = (uint32_t)hi_m;
                            while (hm) { int k = __builtin_ctz(hm); hm &= hm - 1; add8[k] = tvl_get(*tvl_w, first + i + k); }
                            v_inf_i = _mm256_add_epi32(v_inf_i, _mm256_load_si256(reinterpret_cast<const __m256i*>(add8)));
                        }
                    }

                    uint64_t q8;
                    std::memcpy(&q8, q_ptr + i, 8);
                    uint8_t any_fl = children[i + 0].flags | children[i + 1].flags | children[i + 2].flags | children[i + 3].flags |
                                     children[i + 4].flags | children[i + 5].flags | children[i + 6].flags | children[i + 7].flags;
                    uint32_t skip_m = 0, exval_m = 0, exwin_m = 0, exdraw_m = 0;
                    if (__builtin_expect((q8 != 0ULL) || ((any_fl & (F_EXACT_VAL | F_EXACT_WIN | F_EXACT_DRAW)) != 0), 0)) {
                        for (int k = 0; k < 8; ++k) {
                            uint8_t fl = children[i + k].flags;
                            if (!(fl & F_EXPANDED) && ((q8 >> (k * 8)) & 0xFFULL) != 0ULL) skip_m |= (1u << k);
                            if (fl & F_EXACT_VAL) exval_m |= (1u << k);
                            if (fl & F_EXACT_WIN) exwin_m |= (1u << k);
                            if (skip_exact_draw && (fl & F_EXACT_DRAW)) exdraw_m |= (1u << k);
                        }
                        if (skip_m == 0xFFu) continue;
                    }

                    __m256i v_ctot_i = _mm256_add_epi32(v_vis_i, v_inf_i);
                    __m256  v_ctot   = _mm256_cvtepi32_ps(v_ctot_i);
                    __m256  v_vis_f  = _mm256_cvtepi32_ps(v_vis_i);
                    __m256  v_inf_f  = _mm256_cvtepi32_ps(v_inf_i);

                    __m256 v_inv_tot  = rcp_nr(_mm256_max_ps(v_ctot, v_one));
                    __m256 v_inv_tot1 = rcp_nr(_mm256_add_ps(v_ctot, v_one));
                    __m256 v_vl_term  = _mm256_mul_ps(v_inf_f, v_vl);
                    __m256 v_qmean    = _mm256_mul_ps(_mm256_sub_ps(v_zero, _mm256_add_ps(v_wsum, v_vl_term)), v_inv_tot);
                    __m256 v_q        = v_qmean;
                    if (use_mm) {
                        __m256 v_ge = _mm256_cmp_ps(v_vis_f, v_min_mm_f, _CMP_GE_OQ);
                        __m256 v_alpha;
                        if (use_ramp) {
                            __m256 v_r = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(_mm256_sub_ps(v_vis_f, v_min_mm_f), v_inv_ramp)));
                            v_alpha = _mm256_and_ps(v_ge, _mm256_mul_ps(v_cur_alpha, v_r));
                        } else {
                            v_alpha = _mm256_and_ps(v_ge, v_cur_alpha);
                        }
                        __m256 v_qmm_vl = _mm256_fnmadd_ps(v_vl_term, v_inv_tot, _mm256_sub_ps(v_zero, v_mm));
                        v_q = _mm256_fmadd_ps(v_alpha, _mm256_sub_ps(v_qmm_vl, v_qmean), v_qmean);
                    }
                    __m256 v_is0 = _mm256_cmp_ps(v_ctot, v_zero, _CMP_EQ_OQ);
                    v_q = _mm256_blendv_ps(v_q, v_fpu, v_is0);

                    if (exval_m) {
                        alignas(32) float pr8[8];
                        _mm256_store_ps(pr8, v_prior);
                        uint32_t em = exval_m;
                        while (em) { int k = __builtin_ctz(em); em &= em - 1; pr8[k] = 0.0f; }
                        v_prior = _mm256_load_ps(pr8);
                    }
                    __m256 v_sc = _mm256_fmadd_ps(_mm256_mul_ps(v_unum, v_prior), v_inv_tot1, v_q);

                    if ((skip_m | exwin_m | exdraw_m) == 0u) {
                        __m256 mx = _mm256_max_ps(v_sc, _mm256_permute2f128_ps(v_sc, v_sc, 1));
                        mx = _mm256_max_ps(mx, _mm256_permute_ps(mx, _MM_SHUFFLE(1, 0, 3, 2)));
                        mx = _mm256_max_ps(mx, _mm256_permute_ps(mx, _MM_SHUFFLE(2, 3, 0, 1)));
                        float blk_max = _mm_cvtss_f32(_mm256_castps256_ps128(mx));
                        if (blk_max > best_score) {
                            int m_idx = _mm256_movemask_ps(_mm256_cmp_ps(v_sc, mx, _CMP_EQ_OQ));
                            if (m_idx) {
                                best_score = blk_max;
                                best_c = first + i + __builtin_ctz((unsigned)m_idx);
                            }
                        }
                    } else {
                        alignas(32) float sc8[8];
                        _mm256_store_ps(sc8, v_sc);
                        for (int k = 0; k < 8; ++k) {
                            if ((skip_m >> k) & 1u) continue;
                            float sc = sc8[k];
                            if ((exwin_m >> k) & 1u) {
                                if (sc > fb_score) { fb_score = sc; fb_c = first + i + k; }
                            } else if ((exdraw_m >> k) & 1u) {
                                if (sc > draw_score) { draw_score = sc; draw_c = first + i + k; }
                            } else {
                                if (sc > best_score) { best_score = sc; best_c = first + i + k; }
                            }
                        }
                    }
                }
            }

            // 4-wide SSE/FMA tail for n=4..7 and 12..15 (covers >90% of midgame/endgame nodes!)
            if (i + 4 <= n) {
                const __m128 s_zero      = _mm_setzero_ps();
                const __m128 s_one       = _mm_set1_ps(1.0f);
                const __m128 s_two       = _mm_set1_ps(2.0f);
                const __m128 s_vl        = _mm_set1_ps(cfg_.virtual_loss);
                const __m128 s_fpu       = _mm_set1_ps(fpu);
                const __m128 s_unum      = _mm_set1_ps(u_num);
                const __m128 s_min_mm_f  = _mm_set1_ps((float)cfg_.min_mm_v);
                const __m128 s_inv_ramp  = _mm_set1_ps(inv_mm_ramp);
                const __m128 s_cur_alpha = _mm_set1_ps(cur_alpha_mm_);
                auto rcp_nr4 = [&](__m128 x) -> __m128 {
                    __m128 r = _mm_rcp_ps(x);
                    return _mm_mul_ps(r, _mm_fnmadd_ps(x, r, s_two));
                };
                __m128 r0 = _mm_load_ps(reinterpret_cast<const float*>(&children[i + 0]));
                __m128 r1 = _mm_load_ps(reinterpret_cast<const float*>(&children[i + 1]));
                __m128 r2 = _mm_load_ps(reinterpret_cast<const float*>(&children[i + 2]));
                __m128 r3 = _mm_load_ps(reinterpret_cast<const float*>(&children[i + 3]));
                _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
                __m128i v_vis_i = _mm_castps_si128(r0);
                __m128  v_wsum  = r1;
                __m128  v_mm    = r2;
                __m128  v_prior = r3;
                __m128i v_inf_i = _mm_loadu_si128(reinterpret_cast<const __m128i*>(inf_ptr + i));
                if (tvl_active) {
                    int hi_m = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(v_vis_i, _mm_set1_epi32(vlt - 1))));
                    if (hi_m) {
                        alignas(16) int32_t add4[4] = {0, 0, 0, 0};
                        uint32_t hm = (uint32_t)hi_m;
                        while (hm) { int k = __builtin_ctz(hm); hm &= hm - 1; add4[k] = tvl_get(*tvl_w, first + i + k); }
                        v_inf_i = _mm_add_epi32(v_inf_i, _mm_load_si128(reinterpret_cast<const __m128i*>(add4)));
                    }
                }

                uint32_t q4;
                std::memcpy(&q4, q_ptr + i, 4);
                uint8_t any_fl4 = children[i + 0].flags | children[i + 1].flags | children[i + 2].flags | children[i + 3].flags;
                uint32_t skip_m = 0, exval_m = 0, exwin_m = 0, exdraw_m = 0;
                if (__builtin_expect((q4 != 0u) || ((any_fl4 & (F_EXACT_VAL | F_EXACT_WIN | F_EXACT_DRAW)) != 0), 0)) {
                    for (int k = 0; k < 4; ++k) {
                        uint8_t fl = children[i + k].flags;
                        if (!(fl & F_EXPANDED) && ((q4 >> (k * 8)) & 0xFFu) != 0u) skip_m |= (1u << k);
                        if (fl & F_EXACT_VAL) exval_m |= (1u << k);
                        if (fl & F_EXACT_WIN) exwin_m |= (1u << k);
                        if (skip_exact_draw && (fl & F_EXACT_DRAW)) exdraw_m |= (1u << k);
                    }
                }
                if (skip_m != 0xFu) {
                    __m128i v_ctot_i = _mm_add_epi32(v_vis_i, v_inf_i);
                    __m128  v_ctot   = _mm_cvtepi32_ps(v_ctot_i);
                    __m128  v_vis_f  = _mm_cvtepi32_ps(v_vis_i);
                    __m128  v_inf_f  = _mm_cvtepi32_ps(v_inf_i);
                    __m128  v_inv_tot  = rcp_nr4(_mm_max_ps(v_ctot, s_one));
                    __m128  v_inv_tot1 = rcp_nr4(_mm_add_ps(v_ctot, s_one));
                    __m128  v_vl_term  = _mm_mul_ps(v_inf_f, s_vl);
                    __m128  v_qmean    = _mm_mul_ps(_mm_sub_ps(s_zero, _mm_add_ps(v_wsum, v_vl_term)), v_inv_tot);
                    __m128  v_q        = v_qmean;
                    if (use_mm) {
                        __m128 v_ge = _mm_cmpge_ps(v_vis_f, s_min_mm_f);
                        __m128 v_alpha;
                        if (use_ramp) {
                            __m128 v_r = _mm_min_ps(s_one, _mm_max_ps(s_zero, _mm_mul_ps(_mm_sub_ps(v_vis_f, s_min_mm_f), s_inv_ramp)));
                            v_alpha = _mm_and_ps(v_ge, _mm_mul_ps(s_cur_alpha, v_r));
                        } else {
                            v_alpha = _mm_and_ps(v_ge, s_cur_alpha);
                        }
                        __m128 v_qmm_vl = _mm_fnmadd_ps(v_vl_term, v_inv_tot, _mm_sub_ps(s_zero, v_mm));
                        v_q = _mm_fmadd_ps(v_alpha, _mm_sub_ps(v_qmm_vl, v_qmean), v_qmean);
                    }
                    v_q = _mm_blendv_ps(v_q, s_fpu, _mm_cmpeq_ps(v_ctot, s_zero));
                    if (exval_m) {
                        alignas(16) float pr4[4];
                        _mm_store_ps(pr4, v_prior);
                        for (int k = 0; k < 4; ++k) if ((exval_m >> k) & 1u) pr4[k] = 0.0f;
                        v_prior = _mm_load_ps(pr4);
                    }
                    __m128 v_sc = _mm_fmadd_ps(_mm_mul_ps(s_unum, v_prior), v_inv_tot1, v_q);
                    if ((skip_m | exwin_m | exdraw_m) == 0u) {
                        __m128 mx = _mm_max_ps(v_sc, _mm_shuffle_ps(v_sc, v_sc, _MM_SHUFFLE(1, 0, 3, 2)));
                        mx = _mm_max_ps(mx, _mm_shuffle_ps(mx, mx, _MM_SHUFFLE(2, 3, 0, 1)));
                        float blk_max = _mm_cvtss_f32(mx);
                        if (blk_max > best_score) {
                            int m_idx = _mm_movemask_ps(_mm_cmpeq_ps(v_sc, mx));
                            if (m_idx) {
                                best_score = blk_max;
                                best_c = first + i + __builtin_ctz((unsigned)m_idx);
                            }
                        }
                    } else {
                        alignas(16) float sc4[4];
                        _mm_store_ps(sc4, v_sc);
                        for (int k = 0; k < 4; ++k) {
                            if ((skip_m >> k) & 1u) continue;
                            float sc = sc4[k];
                            if ((exwin_m >> k) & 1u) {
                                if (sc > fb_score) { fb_score = sc; fb_c = first + i + k; }
                            } else if ((exdraw_m >> k) & 1u) {
                                if (sc > draw_score) { draw_score = sc; draw_c = first + i + k; }
                            } else {
                                if (sc > best_score) { best_score = sc; best_c = first + i + k; }
                            }
                        }
                    }
                }
                i += 4;
            }
        }
#endif

#if !defined(__AVX512F__) || !defined(__AVX512VL__)
        for (; i < n; ++i) {
            if (filter_root && !((root_active_mask_ >> i) & 1ULL)) continue;
            const HotNode& ch = children[i];
            uint8_t fl = ch.flags;
            if (!(fl & F_EXPANDED) && __atomic_load_n(&q_ptr[i], __ATOMIC_RELAXED) != 0) continue;

            int c_inf = __atomic_load_n(&inf_ptr[i], __ATOMIC_RELAXED) + ((tvl_active && ch.visits >= vlt) ? tvl_get(*tvl_w, first + i) : 0);
            int c_tot = ch.visits + c_inf;
            float eff_prior = (fl & F_EXACT_VAL) ? 0.0f : ch.prior;
            float sc;
            if (c_tot == 0) {
                sc = fpu + u_num * eff_prior;
            } else {
                float inv_tot, inv_tot1;
                if (c_tot < LUT_N) {
                    inv_tot = inv_f_[c_tot];
                    inv_tot1 = inv_f_[c_tot + 1];
                } else {
                    inv_tot = 1.0f / (float)c_tot;
                    inv_tot1 = 1.0f / (float)(c_tot + 1);
                }
                float q_mean = -(ch.w_sum + (float)c_inf * cfg_.virtual_loss) * inv_tot;
                float q_for_parent;
                if (ch.visits >= cfg_.min_mm_v && cur_alpha_mm_ > 0.0f) {
                    float alpha_mm;
                    if (ch.visits >= cfg_.mm_ramp || inv_mm_ramp == 0.0f) {
                        alpha_mm = cur_alpha_mm_;
                    } else {
                        alpha_mm = cur_alpha_mm_ * ((float)(ch.visits - cfg_.min_mm_v) * inv_mm_ramp);
                    }
                    float q_mm = -ch.mm_val;
                    float vl_pen = (float)c_inf * cfg_.virtual_loss * inv_tot;
                    q_for_parent = (1.0f - alpha_mm) * q_mean + alpha_mm * (q_mm - vl_pen);
                } else {
                    q_for_parent = q_mean;
                }
                sc = q_for_parent + u_num * eff_prior * inv_tot1;
            }
            if (fl & F_EXACT_WIN) {
                if (sc > fb_score) { fb_score = sc; fb_c = first + i; }
            } else if (skip_exact_draw && (fl & F_EXACT_DRAW)) {
                if (sc > draw_score) { draw_score = sc; draw_c = first + i; }
            } else {
                if (sc > best_score) { best_score = sc; best_c = first + i; }
            }
        }
#endif
        int32_t res = (best_c >= 0) ? best_c : ((draw_c >= 0) ? draw_c : fb_c);
        if (res >= 0 && (hot_[res].flags & F_EXPANDED) && hot_[res].first_child >= 0) {
            int32_t rfc = hot_[res].first_child;
            int rnc = (int)hot_[res].num_children;
            __builtin_prefetch(hot_.data() + rfc, 0, 3);
            if (rnc > 2) __builtin_prefetch(hot_.data() + rfc + 2, 0, 3);
            if (rnc > 4) __builtin_prefetch(hot_.data() + rfc + 4, 0, 3);
            if (rnc > 6) __builtin_prefetch(hot_.data() + rfc + 6, 0, 3);
            if (rnc > 8) __builtin_prefetch(hot_.data() + rfc + 8, 0, 3);
            __builtin_prefetch(in_flight_.data() + rfc, 0, 3);
            __builtin_prefetch(queued_.data() + rfc, 0, 3);
        }
        return res;
    }

    // Shared Zen 4 AVX-512VL exact minimax child rescan (covers nc=1..32 in 1-2 vector passes, 100% bit-exact!)
    inline void rescan_children_mm_exact(
        int32_t cur, int32_t fc, int nc, int mm_mv, float lam, bool do_damp,
        bool& all_exact, int& best_ex, float& best_mm_conf, int& best_conf_ci,
        int32_t& fb_max_v, int& fb_ci
    ) const {
        const HotNode* __restrict children = hot_.data() + fc;
        const ColdMeta* __restrict mdata = meta_.data();
        auto score_nonexact = [&](const HotNode& ch) -> float {
            if ((ch.flags & F_EXACT_WIN) || !do_damp) return -ch.mm_val;
            float inv_v = (ch.visits <= LUT_N) ? inv_f_[ch.visits] : (1.0f / (float)ch.visits);
            return -((1.0f - lam) * (ch.w_sum * inv_v) + lam * ch.mm_val);
        };
        int i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
        if (nc >= 2 && fc + ((nc + 7) & ~7) <= arena_cap_) {
            const __m256  v_zero     = _mm256_setzero_ps();
            const __m256  v_one      = _mm256_set1_ps(1.0f);
            const __m256  v_two      = _mm256_set1_ps(2.0f);
            const __m256  v_lam      = _mm256_set1_ps(lam);
            const __m256  v_om_lam   = _mm256_set1_ps(1.0f - lam);
            const __m256  v_neg1e9   = _mm256_set1_ps(-1e9f);
            const __m256i v_mm_mv_m1 = _mm256_set1_epi32(mm_mv - 1);
            for (; i < nc; i += 8) {
                const int rem = nc - i;
                const int lim = (rem >= 8) ? 8 : rem;
                const __mmask8 valid_m = (rem >= 8) ? (__mmask8)0xFFu : (__mmask8)((1u << rem) - 1u);
                uint8_t any_ex;
                if (rem >= 8) {
                    any_ex = children[i + 0].flags | children[i + 1].flags | children[i + 2].flags | children[i + 3].flags |
                             children[i + 4].flags | children[i + 5].flags | children[i + 6].flags | children[i + 7].flags;
                } else {
                    any_ex = 0;
                    for (int k = 0; k < rem; ++k) any_ex |= children[i + k].flags;
                }
                if (__builtin_expect((any_ex & (F_EXACT_VAL | F_EXACT_WIN)) != 0, 0)) {
                    for (int k = 0; k < lim; ++k) {
                        const HotNode& ch = children[i + k];
                        if (ch.flags & F_EXACT_VAL) {
                            int my_d = -mdata[fc + i + k].exact_disc;
                            if (my_d > best_ex) best_ex = my_d;
                            float cv = exact_disc_to_value_at(my_d, cur);
                            if (cv > best_mm_conf) { best_mm_conf = cv; best_conf_ci = i + k; }
                        } else {
                            all_exact = false;
                            if (ch.visits > 0) {
                                if (ch.visits > fb_max_v) { fb_max_v = ch.visits; fb_ci = i + k; }
                                if ((ch.flags & F_EXACT_WIN) || ch.visits >= mm_mv) {
                                    float cv = score_nonexact(ch);
                                    if (cv > best_mm_conf) { best_mm_conf = cv; best_conf_ci = i + k; }
                                }
                            }
                        }
                    }
                    continue;
                }
                all_exact = false;
                const float* p0 = reinterpret_cast<const float*>(&children[i + 0]);
                const float* p1 = reinterpret_cast<const float*>(&children[i + 1]);
                const float* p2 = reinterpret_cast<const float*>(&children[i + 2]);
                const float* p3 = reinterpret_cast<const float*>(&children[i + 3]);
                const float* p4 = reinterpret_cast<const float*>(&children[i + 4]);
                const float* p5 = reinterpret_cast<const float*>(&children[i + 5]);
                const float* p6 = reinterpret_cast<const float*>(&children[i + 6]);
                const float* p7 = reinterpret_cast<const float*>(&children[i + 7]);
                __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p0)), _mm_load_ps(p4), 1);
                __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p1)), _mm_load_ps(p5), 1);
                __m256 r2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p2)), _mm_load_ps(p6), 1);
                __m256 r3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p3)), _mm_load_ps(p7), 1);
                __m256 t0 = _mm256_unpacklo_ps(r0, r1);
                __m256 t1 = _mm256_unpackhi_ps(r0, r1);
                __m256 t2 = _mm256_unpacklo_ps(r2, r3);
                __m256 t3 = _mm256_unpackhi_ps(r2, r3);
                __m256i v_vis_i = _mm256_castps_si256(_mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)));
                __m256  v_wsum  = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
                __m256  v_mm    = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));

                __mmask8 conf_m = _mm256_cmpgt_epi32_mask(v_vis_i, v_mm_mv_m1) & valid_m;
                if (conf_m) {
                    __m256 v_cv;
                    if (do_damp) {
                        __m256 v_vis_f = _mm256_max_ps(_mm256_cvtepi32_ps(v_vis_i), v_one);
                        __m256 r = _mm256_rcp14_ps(v_vis_f);
                        __m256 v_inv_v = _mm256_mul_ps(r, _mm256_fnmadd_ps(v_vis_f, r, v_two));
                        v_cv = _mm256_sub_ps(v_zero, _mm256_fmadd_ps(v_lam, v_mm, _mm256_mul_ps(v_om_lam, _mm256_mul_ps(v_wsum, v_inv_v))));
                    } else {
                        v_cv = _mm256_sub_ps(v_zero, v_mm);
                    }
                    __m256 vs = _mm256_mask_blend_ps(conf_m, v_neg1e9, v_cv);
                    __m256 mx = _mm256_max_ps(vs, _mm256_permute2f128_ps(vs, vs, 1));
                    mx = _mm256_max_ps(mx, _mm256_permute_ps(mx, _MM_SHUFFLE(1, 0, 3, 2)));
                    mx = _mm256_max_ps(mx, _mm256_permute_ps(mx, _MM_SHUFFLE(2, 3, 0, 1)));
                    float blk_max = _mm_cvtss_f32(_mm256_castps256_ps128(mx));
                    if (blk_max > best_mm_conf) {
                        __mmask8 eq_m = _mm256_cmp_ps_mask(vs, mx, _CMP_EQ_OQ) & conf_m;
                        if (eq_m) { best_mm_conf = blk_max; best_conf_ci = i + __builtin_ctz((unsigned)eq_m); }
                    }
                } else if (best_mm_conf <= -1e8f) {
                    for (int k = 0; k < lim; ++k) {
                        int32_t cv_v = children[i + k].visits;
                        if (cv_v > 0 && cv_v > fb_max_v) { fb_max_v = cv_v; fb_ci = i + k; }
                    }
                }
            }
            return;
        }
#endif
        for (; i < nc; ++i) {
            const HotNode& ch = children[i];
            if (ch.flags & F_EXACT_VAL) {
                int my_d = -mdata[fc + i].exact_disc;
                if (my_d > best_ex) best_ex = my_d;
                float cv = exact_disc_to_value_at(my_d, cur);
                if (cv > best_mm_conf) { best_mm_conf = cv; best_conf_ci = i; }
            } else {
                all_exact = false;
                if (ch.visits > 0) {
                    if (ch.visits > fb_max_v) { fb_max_v = ch.visits; fb_ci = i; }
                    if ((ch.flags & F_EXACT_WIN) || ch.visits >= mm_mv) {
                        float cv = score_nonexact(ch);
                        if (cv > best_mm_conf) { best_mm_conf = cv; best_conf_ci = i; }
                    }
                }
            }
        }
    }

    int backup_path(int32_t leaf, float leaf_v, bool remove_vl, int add_v = 1) {
        float dummy = 0.0f;
        return backup_path_up_to(leaf, leaf_v, remove_vl, root_idx_, dummy, true, add_v);
    }

    int backup_path_up_to(int32_t leaf, float leaf_v, bool remove_vl, int32_t stop_at,
                          float& out_v_for_parent, bool allow_dag_store, int add_v = 1) {
        int32_t cur = leaf, prev = -1;
        float v = leaf_v;
        int depth = 0;
        while (cur != -1) {
            HotNode& nd = hot_[cur];
            int32_t par_p = nd.parent;
            if (par_p >= 0 && cur != stop_at && cur != root_idx_) {
                __builtin_prefetch(&hot_[par_p], 1, 3);
                if (remove_vl) __builtin_prefetch(&in_flight_[par_p], 1, 3);
            }
            if (remove_vl && cur != root_idx_ && in_flight_[cur] > 0) {
                int32_t dec = std::min(in_flight_[cur], (int32_t)add_v);
                in_flight_[cur] -= dec;
            }
            if (nd.flags & F_EXACT_VAL) v = exact_disc_to_value_at(meta_[cur].exact_disc, cur);
            if (cur == leaf && nd.visits == 0 && cfg_.kfpu_raw) nd.raw_v_q = encode_raw_v_q7(v);
            nd.visits += add_v; nd.w_sum += (float)add_v * v;
            if (cfg_.dyn_cpuct) nd.w2_sum += (float)add_v * v * v;
            if (cur == leaf) {
                if (!(nd.flags & F_ONEPLY_SEEDED)) nd.mm_val = leaf_v;
            } else if ((nd.flags & F_EXPANDED) && nd.num_children > 0) {
                int32_t fc = nd.first_child;
                if (cfg_.mm_mode == 0) {
                    const float lam = cfg_.mm_damp;
                    const bool do_damp = (lam < 0.999f);
                    const int mm_mv = do_damp ? std::max(cfg_.mm_min_v, nd.visits >> 4) : cfg_.mm_min_v;
                    auto score_nonexact = [&](const HotNode& ch) -> float {
                        if ((ch.flags & F_EXACT_WIN) || !do_damp) return -ch.mm_val;
                        float inv_v = (ch.visits <= LUT_N) ? inv_f_[ch.visits] : (1.0f / (float)ch.visits);
                        return -((1.0f - lam) * (ch.w_sum * inv_v) + lam * ch.mm_val);
                    };
                    int prev_ci = (prev >= fc) ? (prev - fc) : -1;
                    bool need_rescan = true;
                    const int rescan_mask = (cfg_.fast_mcts > 0) ? 31 : 15;
                    if (prev_ci >= 0 && !(nd.flags & F_EXACT_VAL)) {
                        const HotNode& pc = hot_[prev];
                        if (!(pc.flags & F_EXACT_VAL)) {
                            if (!cfg_.oneply && !(nd.flags & (F_EXACT_WIN | F_ONEPLY_SEEDED)) && nd.best_mm_ci < 0 && nd.visits == 1 + add_v) {
                                // Exact O(1) first child visit after expansion: all other nc-1 siblings are unvisited (visits==0)!
                                nd.mm_val = score_nonexact(pc);
                                nd.best_mm_ci = (int8_t)prev_ci;
                                need_rescan = false;
                            } else if (nd.best_mm_ci >= 0 && nd.best_mm_ci < (int)nd.num_children && (!do_damp || (nd.visits & rescan_mask) != 0)) {
                                bool pc_ref = (pc.flags & F_EXACT_WIN) != 0;
                                const HotNode& bch = hot_[fc + nd.best_mm_ci];
                                bool best_conf = ((bch.flags & (F_EXACT_VAL | F_EXACT_WIN)) != 0) || (bch.visits >= mm_mv);
                                if (prev_ci != (int)nd.best_mm_ci) {
                                    if (best_conf) {
                                        if (!pc_ref && pc.visits < mm_mv) {
                                            need_rescan = false; // 0 divisions!
                                        } else {
                                            float pcv = score_nonexact(pc);
                                            if (pcv >= nd.mm_val) { nd.mm_val = pcv; nd.best_mm_ci = (int8_t)prev_ci; }
                                            need_rescan = false; // 1 division!
                                        }
                                    } else if (!pc_ref && pc.visits < mm_mv) {
                                        if (pc.visits > bch.visits) { nd.mm_val = score_nonexact(pc); nd.best_mm_ci = (int8_t)prev_ci; }
                                        need_rescan = false;
                                    } else if (!(nd.flags & (F_EXACT_WIN | F_ONEPLY_SEEDED))) {
                                        // Exact O(1): !best_conf means NO sibling had >=mm_mv or exact -> pc is sole confirmed child!
                                        nd.mm_val = score_nonexact(pc);
                                        nd.best_mm_ci = (int8_t)prev_ci;
                                        need_rescan = false;
                                    }
                                } else if (pc_ref || pc.visits >= mm_mv) {
                                    float pcv = score_nonexact(pc);
                                    if (pcv >= nd.mm_val) {
                                        nd.mm_val = pcv; need_rescan = false;
                                    } else if (nd.visits <= 2 * mm_mv && cur_root_empties_ > 32 && !(nd.flags & (F_EXACT_WIN | F_ONEPLY_SEEDED))) {
                                        // Exact O(1): sum(other children) < mm_mv and emp>32 (no exact) -> pc is sole confirmed child!
                                        nd.mm_val = pcv; need_rescan = false;
                                    }
                                    // else: best_mm_ci dropped -> ALWAYS rescan siblings for exact max_i!
                                } else if (!best_conf && !(nd.flags & (F_EXACT_WIN | F_ONEPLY_SEEDED))) {
                                    // Exact O(1): prev_ci==best_mm_ci fallback child (<mm_mv) while no sibling is >= mm_mv
                                    nd.mm_val = score_nonexact(pc);
                                    need_rescan = false;
                                }
                            }
                        }
                    }
                    if (need_rescan) {
                        bool all_exact = true; int best_ex = -100;
                        float best_mm_conf = -1e9f; int best_conf_ci = -1;
                        int32_t fb_max_v = -1; int fb_ci = -1;
                        const HotNode* children = hot_.data() + fc;
                        rescan_children_mm_exact(cur, fc, (int)nd.num_children, mm_mv, lam, do_damp,
                                                 all_exact, best_ex, best_mm_conf, best_conf_ci, fb_max_v, fb_ci);
                        if (all_exact && best_ex > -100) {
                            mark_exact(cur, (int8_t)best_ex, false);
                            nd.mm_val = exact_disc_to_value_at(best_ex, cur); nd.best_mm_ci = (int8_t)best_conf_ci; v = nd.mm_val;
                            if (cfg_.dag_exact && cfg_.use_dag_tt && cfg_.use_solver) {
                                int c_emp = 64 - popcnt64(boards_[cur].P | boards_[cur].O);
                                if (c_emp <= 16) dag_tt_.store_exact(boards_[cur].P, boards_[cur].O, (int8_t)best_ex);
                            }
                        } else if (best_ex > 0) {
                            float win_v = exact_disc_to_value(best_ex);
                            nd.flags |= F_EXACT_WIN; // V9 fix: proved win for cur -> proved loss for parent!
                            nd.mm_val = std::max(win_v, (best_mm_conf > -1e8f) ? best_mm_conf : win_v);
                            nd.best_mm_ci = (int8_t)best_conf_ci; if (v < win_v) v = win_v;
                        } else if (best_mm_conf > -1e8f) {
                            nd.mm_val = best_mm_conf; nd.best_mm_ci = (int8_t)best_conf_ci;
                        } else if (fb_ci >= 0) {
                            nd.mm_val = score_nonexact(children[fb_ci]); nd.best_mm_ci = (int8_t)fb_ci;
                        }
                    }
                } else {
                    // H18.1 / V9 Denoised Minimax Backup:
                    //   M1: PropGate, M2: Damped 0.70, M3: Damped 0.50, M4: SoftMM tau=0.08
                    //   M5 (V9 Carbon): PropGate max(8, visits>>4) + 0.75-damped non-exact mm (0.75^20=0.003 kills 0.000 fixed point!)
                    int min_v = (cfg_.mm_mode == 5) ? std::max(8, nd.visits >> 4) : std::max(4, nd.visits >> 4);
                    bool all_exact = true; int best_ex = -100;
                    float best_mm_conf = -1e9f; int best_conf_ci = -1;
                    int32_t fb_max_v = -1; float fb_val = -1e9f; int fb_ci = -1;
                    float conf_vals[34]; int n_conf = 0;
                    const float lam = (cfg_.mm_mode == 5) ? 0.75f : ((cfg_.mm_mode == 2) ? 0.70f : ((cfg_.mm_mode == 3) ? 0.50f : 1.0f));
                    const HotNode* children = hot_.data() + fc;
                    for (int i = 0; i < (int)nd.num_children; ++i) {
                        const HotNode& ch = children[i];
                        if (ch.flags & F_EXACT_VAL) {
                            int my_d = -meta_[fc + i].exact_disc; if (my_d > best_ex) best_ex = my_d;
                            float cv = exact_disc_to_value_at(my_d, cur);
                            if (cv > best_mm_conf) { best_mm_conf = cv; best_conf_ci = i; }
                            if (n_conf < 34) conf_vals[n_conf++] = cv;
                        } else {
                            all_exact = false;
                            if (ch.visits > 0) {
                                bool ch_ref = (ch.flags & F_EXACT_WIN) != 0;
                                float qm = ch.w_sum / (float)ch.visits;
                                float cv = (!ch_ref && (cfg_.mm_mode == 2 || cfg_.mm_mode == 3 || cfg_.mm_mode == 5))
                                           ? -((1.0f - lam) * qm + lam * ch.mm_val)
                                           : -ch.mm_val;
                                if (ch.visits > fb_max_v || (ch.visits == fb_max_v && cv > fb_val)) {
                                    fb_max_v = ch.visits; fb_val = cv; fb_ci = i;
                                }
                                if (ch_ref || ch.visits >= min_v) {
                                    if (cv > best_mm_conf) { best_mm_conf = cv; best_conf_ci = i; }
                                    if (n_conf < 34) conf_vals[n_conf++] = cv;
                                }
                            }
                        }
                    }
                    if (all_exact && best_ex > -100) {
                        mark_exact(cur, (int8_t)best_ex, false);
                        nd.mm_val = exact_disc_to_value_at(best_ex, cur); nd.best_mm_ci = (int8_t)best_conf_ci; v = nd.mm_val;
                        if (allow_dag_store && cfg_.dag_exact && cfg_.use_dag_tt && cfg_.use_solver) {
                            int c_emp = 64 - popcnt64(boards_[cur].P | boards_[cur].O);
                            if (c_emp <= 16) dag_tt_.store_exact(boards_[cur].P, boards_[cur].O, (int8_t)best_ex);
                        }
                    } else if (best_ex > 0) {
                        float win_v = exact_disc_to_value(best_ex);
                        nd.flags |= F_EXACT_WIN; // V9 (Carbon) fix: proved win for cur -> proved loss for parent!
                        nd.mm_val = std::max(win_v, (best_mm_conf > -1e8f) ? best_mm_conf : win_v);
                        nd.best_mm_ci = (int8_t)best_conf_ci; if (v < win_v) v = win_v;
                    } else if (n_conf > 0) {
                        if (cfg_.mm_mode == 4 && n_conf > 1) {
                            // Unbiased Boltzmann Soft-Minimax (tau=0.08, zero positive drift across depth!)
                            constexpr float inv_tau = 1.0f / 0.08f;
                            float wsum = 0.0f, vsum = 0.0f;
                            for (int k = 0; k < n_conf; ++k) {
                                float w = std::exp((conf_vals[k] - best_mm_conf) * inv_tau);
                                wsum += w; vsum += w * conf_vals[k];
                            }
                            nd.mm_val = vsum / wsum;
                        } else {
                            nd.mm_val = best_mm_conf;
                        }
                        nd.best_mm_ci = (int8_t)best_conf_ci;
                    } else if (fb_ci >= 0) {
                        nd.mm_val = fb_val; nd.best_mm_ci = (int8_t)fb_ci;
                    }
                }
                if (allow_dag_store && cfg_.use_dag_tt && nd.visits >= 16 && (nd.visits & 15) == 0) {
                    dag_tt_.store(boards_[cur].P, boards_[cur].O, nd.mm_val, nd.visits);
                }
            }
            if (cur == stop_at || cur == root_idx_) {
                out_v_for_parent = -v;
                break;
            }
            prev = cur; cur = nd.parent; v = -v;
            depth++;
        }
        return depth;
    }

    // Serial 2-step L1-hot merge for plies 1 & 0 after 8T Ply-2 Sharded Parallel Backup!
    int backup_from_ply1(int32_t ply2_node, float v_for_ply1, bool remove_vl) {
        int32_t prev = ply2_node;
        int32_t cur = hot_[ply2_node].parent;
        float v = v_for_ply1;
        int steps = 0;
        while (cur != -1) {
            HotNode& nd = hot_[cur];
            if (remove_vl && cur != root_idx_ && in_flight_[cur] > 0) in_flight_[cur]--;
            if (nd.flags & F_EXACT_VAL) v = exact_disc_to_value_at(meta_[cur].exact_disc, cur);
            nd.visits++; nd.w_sum += v;
            if (cfg_.dyn_cpuct) nd.w2_sum += v * v;
            if ((nd.flags & F_EXPANDED) && nd.num_children > 0) {
                int32_t fc = nd.first_child;
                if (cfg_.mm_mode == 0) {
                    const float lam = cfg_.mm_damp;
                    const bool do_damp = (lam < 0.999f);
                    const int mm_mv = do_damp ? std::max(cfg_.mm_min_v, nd.visits >> 4) : cfg_.mm_min_v;
                    auto score_nonexact = [&](const HotNode& ch) -> float {
                        if ((ch.flags & F_EXACT_WIN) || !do_damp) return -ch.mm_val;
                        float inv_v = (ch.visits <= LUT_N) ? inv_f_[ch.visits] : (1.0f / (float)ch.visits);
                        return -((1.0f - lam) * (ch.w_sum * inv_v) + lam * ch.mm_val);
                    };
                    int prev_ci = (prev >= fc) ? (prev - fc) : -1;
                    bool need_rescan = true;
                    const int rescan_mask = (cfg_.fast_mcts > 0) ? 31 : 15;
                    if (prev_ci >= 0 && !(nd.flags & F_EXACT_VAL) && nd.best_mm_ci >= 0 && nd.best_mm_ci < (int)nd.num_children && (!do_damp || (nd.visits & rescan_mask) != 0)) {
                        const HotNode& pc = hot_[prev];
                        if (!(pc.flags & F_EXACT_VAL)) {
                            bool pc_ref = (pc.flags & F_EXACT_WIN) != 0;
                            const HotNode& bch = hot_[fc + nd.best_mm_ci];
                            bool best_conf = ((bch.flags & (F_EXACT_VAL | F_EXACT_WIN)) != 0) || (bch.visits >= mm_mv);
                            if (prev_ci != (int)nd.best_mm_ci) {
                                if (best_conf) {
                                    if (!pc_ref && pc.visits < mm_mv) { need_rescan = false; }
                                    else {
                                        float pcv = score_nonexact(pc);
                                        if (pcv >= nd.mm_val) { nd.mm_val = pcv; nd.best_mm_ci = (int8_t)prev_ci; }
                                        need_rescan = false;
                                    }
                                } else if (!pc_ref && pc.visits < mm_mv) {
                                    if (pc.visits > bch.visits) { nd.mm_val = score_nonexact(pc); nd.best_mm_ci = (int8_t)prev_ci; }
                                    need_rescan = false;
                                }
                                // else: evict 1-visit lock immediately (need_rescan = true)!
                            } else if (pc_ref || pc.visits >= mm_mv) {
                                float pcv = score_nonexact(pc);
                                if (pcv >= nd.mm_val) { nd.mm_val = pcv; need_rescan = false; }
                                // else: best_mm_ci dropped -> ALWAYS rescan siblings for exact max_i!
                            } else if (cfg_.fast_mcts >= 3) {
                                nd.mm_val = score_nonexact(pc);
                                need_rescan = false;
                            }
                        }
                    }
                    if (need_rescan) {
                        bool all_exact = true; int best_ex = -100;
                        float best_mm_conf = -1e9f; int best_conf_ci = -1;
                        int32_t fb_max_v = -1; int fb_ci = -1;
                        const HotNode* children = hot_.data() + fc;
                        rescan_children_mm_exact(cur, fc, (int)nd.num_children, mm_mv, lam, do_damp,
                                                 all_exact, best_ex, best_mm_conf, best_conf_ci, fb_max_v, fb_ci);
                        if (all_exact && best_ex > -100) {
                            mark_exact(cur, (int8_t)best_ex, false);
                            nd.mm_val = exact_disc_to_value_at(best_ex, cur); nd.best_mm_ci = (int8_t)best_conf_ci; v = nd.mm_val;
                            if (cfg_.dag_exact && cfg_.use_dag_tt && cfg_.use_solver) {
                                int c_emp = 64 - popcnt64(boards_[cur].P | boards_[cur].O);
                                if (c_emp <= 16) dag_tt_.store_exact(boards_[cur].P, boards_[cur].O, (int8_t)best_ex);
                            }
                        } else if (best_ex > 0) {
                            float win_v = exact_disc_to_value(best_ex);
                            nd.flags |= F_EXACT_WIN;
                            nd.mm_val = std::max(win_v, (best_mm_conf > -1e8f) ? best_mm_conf : win_v);
                            nd.best_mm_ci = (int8_t)best_conf_ci; if (v < win_v) v = win_v;
                        } else if (best_mm_conf > -1e8f) {
                            nd.mm_val = best_mm_conf; nd.best_mm_ci = (int8_t)best_conf_ci;
                        } else if (fb_ci >= 0) {
                            nd.mm_val = score_nonexact(children[fb_ci]); nd.best_mm_ci = (int8_t)fb_ci;
                        }
                    }
                }
                if (cfg_.use_dag_tt && nd.visits >= 16 && (nd.visits & 15) == 0) {
                    dag_tt_.store(boards_[cur].P, boards_[cur].O, nd.mm_val, nd.visits);
                }
            }
            steps++;
            if (cur == root_idx_) break;
            prev = cur; cur = nd.parent; v = -v;
        }
        return steps;
    }

    // Coalesced Bottom-Up Exact Upper-Tree Backup for PAR_DRAIN / PAR_INS:
    // Accumulates visits/w_sum/in_flight along the hot upper spine (L1-hot, 0 rescans!),
    // then recomputes EXACT #217 mm_val ONCE per unique dirty upper node from deepest ply up to root!
    // Supports multi-visit coalescing (it.add_v >= 1) and zero in_flight_ touches during PAR_DRAIN (remove_vl = !is_drain)!
    void merge_upper_tree_batch(int active_t, TurboMctsStatsV5& stats, bool is_drain, bool want_ccd1) {
        HotNode* __restrict hdata = hot_.data();
        int32_t* __restrict inf_data = in_flight_.data();
        ColdBoard* __restrict bdata = boards_.data();
        ColdMeta* __restrict mdata = meta_.data();
        const bool remove_vl = true;

        upper_gen_++;
        if (upper_gen_ == 0u) { std::memset(upper_seen_gen_, 0, sizeof(upper_seen_gen_)); upper_gen_ = 1u; }
        int dirty_cnt[64] = {0};
        int max_d = -1;
        int32_t path[64];
        uint8_t path_pre_lt[64];
        const bool track_w2 = cfg_.dyn_cpuct;
        const int32_t min_v_thr = cfg_.mm_min_v;

        auto mark_upper_mm_dirty = [&](int32_t u) {
            uint32_t h = ((uint32_t)u * 2654435761u) >> 23;
            for (int p = 0; p < 16; ++p) {
                int pos = (int)((h + (uint32_t)p) & 511u);
                if (upper_seen_gen_[pos] != upper_gen_) return;
                if (upper_seen_key_[pos] == u) { upper_mm_dirty_[pos] = 1u; return; }
            }
        };

        auto walk_upper_agg = [&](const AncAgg& ag) {
            int32_t cur = hdata[ag.anc].parent;
            int32_t add_v = ag.add_v;
            float wv = ag.sum_wv;
            float w2v = ag.sum_w2v;
            int plen = 0;
            while (cur != -1 && plen < 64) {
                HotNode& nd = hdata[cur];
                if (remove_vl && cur != root_idx_ && inf_data[cur] > 0) {
                    inf_data[cur] -= std::min(inf_data[cur], add_v);
                }
                if (nd.flags & F_EXACT_VAL) {
                    float ev = exact_disc_to_value_at(mdata[cur].exact_disc, cur);
                    wv = (float)add_v * ev;
                    if (track_w2) w2v = (float)add_v * ev * ev;
                }
                path_pre_lt[plen] = (nd.visits < min_v_thr) ? 1u : 0u;
                nd.visits += add_v;
                nd.w_sum += wv;
                if (track_w2) nd.w2_sum += w2v;
                path[plen++] = cur;
                if (cur == root_idx_) break;
                cur = nd.parent;
                wv = -wv;
            }
            if (ag.leaf_cnt > 0) stats.leaf_depth_sum += (uint64_t)ag.leaf_cnt * (uint64_t)plen;
            for (int k = 0; k < plen; ++k) {
                int32_t u = path[k];
                int depth = plen - 1 - k;
                uint8_t is_direct_par_dirty = (k == 0) ? ag.mm_dirty : 0u;
                uint32_t h = ((uint32_t)u * 2654435761u) >> 23;
                bool already = false;
                bool placed = false;
                for (int p = 0; p < 16; ++p) {
                    int pos = (int)((h + (uint32_t)p) & 511u);
                    if (upper_seen_gen_[pos] != upper_gen_) {
                        upper_seen_gen_[pos] = upper_gen_;
                        upper_seen_key_[pos] = u;
                        upper_mm_dirty_[pos] = is_direct_par_dirty;
                        upper_pre_lt_[pos] = path_pre_lt[k];
                        if (dirty_cnt[depth] < 256) {
                            int idx = dirty_cnt[depth]++;
                            upper_dirty_[depth][idx] = u;
                            upper_dirty_pos_[depth][idx] = (uint16_t)pos;
                            if (depth > max_d) max_d = depth;
                        }
                        placed = true;
                        break;
                    }
                    if (upper_seen_key_[pos] == u) {
                        if (is_direct_par_dirty) upper_mm_dirty_[pos] = 1u;
                        already = true; placed = true; break;
                    }
                }
                if (already) break;
                if (!placed && dirty_cnt[depth] < 256) {
                    int idx = dirty_cnt[depth]++;
                    upper_dirty_[depth][idx] = u;
                    upper_dirty_pos_[depth][idx] = 512u; // overflow sentinel -> always rescan
                    if (depth > max_d) max_d = depth;
                }
            }
        };

        // Pass 1: Consume pre-coalesced per-bucket AncAggs (~20 items total instead of 176 cross-core items!)
        for (int t = 0; t < active_t; ++t) {
            const ParBucketSlot& sb = par_buckets_[t];
            stats.leaf_depth_sum += sb.sum_depth;
            stats.leaf_depth_cnt += sb.sum_depth_cnt;
            if (is_drain) {
                stats.nodes      += sb.sum_nodes;
                stats.cache_hits += sb.sum_ch;
                stats.tt_hits    += sb.sum_tt;
            } else if (__builtin_expect(want_ccd1, 0)) {
                for (const auto& it : sb.items) {
                    if (!(hdata[it.leaf].flags & F_EXACT_VAL)) {
                        int lemp = 64 - popcnt64(bdata[it.leaf].P | bdata[it.leaf].O);
                        if (lemp <= cfg_.ccd1_leaf_depth && lemp >= 5) push_ccd1_req(it.leaf, bdata[it.leaf].P, bdata[it.leaf].O);
                    }
                }
            }
            for (int k = 0; k < sb.n_aggs; ++k) {
                walk_upper_agg(sb.aggs[k]);
            }
        }

        // Pass 2: Bottom-up EXACT mm_val recomputation ONCE per unique dirty upper node (deepest -> root)!
        const float lam = cfg_.mm_damp;
        const bool do_damp = (lam < 0.999f);
        auto score_nonexact = [&](const HotNode& ch) -> float {
            if ((ch.flags & F_EXACT_WIN) || !do_damp) return -ch.mm_val;
            float inv_v = (ch.visits <= LUT_N) ? inv_f_[ch.visits] : (1.0f / (float)ch.visits);
            return -((1.0f - lam) * (ch.w_sum * inv_v) + lam * ch.mm_val);
        };
        for (int d = max_d; d >= 0; --d) {
            int cnt = dirty_cnt[d];
            for (int j = 0; j < cnt; ++j) {
                int32_t cur = upper_dirty_[d][j];
                uint16_t upos = upper_dirty_pos_[d][j];
                HotNode& nd = hdata[cur];
                if (!(nd.flags & F_EXPANDED) || nd.num_children == 0 || nd.first_child < 0) continue;
                bool cur_mmd = (upos >= 512u) ? true : (upper_mm_dirty_[upos] != 0u);
                bool cur_pre_lt = (upos >= 512u) ? true : (upper_pre_lt_[upos] != 0u);
                if (!do_damp && !cur_mmd && nd.best_mm_ci >= 0 && !(nd.flags & F_EXACT_VAL)) {
                    // Exact O(1) skip: when mm_damp==1.00, mm_mv is constant and NO child changed mm_val/exact/mm_mv!
                    if (cur_pre_lt && cur != root_idx_ && nd.parent >= 0) mark_upper_mm_dirty(nd.parent);
                    if (cfg_.use_dag_tt && d >= 2 && nd.visits >= 16 && (nd.visits & 15) == 0) {
                        dag_tt_.store(bdata[cur].P, bdata[cur].O, nd.mm_val, nd.visits);
                    }
                    continue;
                }
                if (j + 1 < cnt) {
                    int32_t nxt_u = upper_dirty_[d][j + 1];
                    int32_t nfc = hdata[nxt_u].first_child;
                    if (nfc >= 0) {
                        int nnc = (int)hdata[nxt_u].num_children;
                        __builtin_prefetch(hdata + nfc, 0, 3);
                        if (nnc > 2) __builtin_prefetch(hdata + nfc + 2, 0, 3);
                        if (nnc > 4) __builtin_prefetch(hdata + nfc + 4, 0, 3);
                        if (nnc > 6) __builtin_prefetch(hdata + nfc + 6, 0, 3);
                    }
                }
                float old_mm = nd.mm_val;
                uint8_t old_fl = nd.flags & (F_EXACT_VAL | F_EXACT_WIN);
                int32_t fc = nd.first_child;
                int nc = (int)nd.num_children;
                const int mm_mv = do_damp ? std::max(cfg_.mm_min_v, nd.visits >> 4) : cfg_.mm_min_v;
                bool all_exact = true; int best_ex = -100;
                float best_mm_conf = -1e9f; int best_conf_ci = -1;
                int32_t fb_max_v = -1; int fb_ci = -1;
                const HotNode* children = hdata + fc;
                rescan_children_mm_exact(cur, fc, nc, mm_mv, lam, do_damp,
                                         all_exact, best_ex, best_mm_conf, best_conf_ci, fb_max_v, fb_ci);
                if (all_exact && best_ex > -100) {
                    mark_exact(cur, (int8_t)best_ex, false);
                    nd.mm_val = exact_disc_to_value_at(best_ex, cur);
                    nd.best_mm_ci = (int8_t)best_conf_ci;
                    if (cfg_.dag_exact && cfg_.use_dag_tt && cfg_.use_solver) {
                        int c_emp = 64 - popcnt64(bdata[cur].P | bdata[cur].O);
                        if (c_emp <= 16) dag_tt_.store_exact(bdata[cur].P, bdata[cur].O, (int8_t)best_ex);
                    }
                } else if (best_ex > 0) {
                    float win_v = exact_disc_to_value(best_ex);
                    nd.flags |= F_EXACT_WIN;
                    nd.mm_val = std::max(win_v, (best_mm_conf > -1e8f) ? best_mm_conf : win_v);
                    nd.best_mm_ci = (int8_t)best_conf_ci;
                } else if (best_mm_conf > -1e8f) {
                    nd.mm_val = best_mm_conf;
                    nd.best_mm_ci = (int8_t)best_conf_ci;
                } else if (fb_ci >= 0) {
                    nd.mm_val = score_nonexact(children[fb_ci]);
                    nd.best_mm_ci = (int8_t)fb_ci;
                }
                if (!do_damp && cur != root_idx_ && nd.parent >= 0) {
                    if (cur_pre_lt || nd.mm_val != old_mm || (nd.flags & (F_EXACT_VAL | F_EXACT_WIN)) != old_fl) {
                        mark_upper_mm_dirty(nd.parent);
                    }
                }
                if (cfg_.use_dag_tt && d >= 2 && nd.visits >= 16 && (nd.visits & 15) == 0) {
                    dag_tt_.store(bdata[cur].P, bdata[cur].O, nd.mm_val, nd.visits);
                }
            }
        }
    }

    void undo_vl_atomic(int32_t leaf, int32_t stop_at = -1) {
        int32_t cur = leaf;
        while (cur != -1 && cur != root_idx_ && cur != stop_at) {
            __atomic_fetch_sub(&in_flight_[cur], 1, __ATOMIC_RELAXED);
            cur = hot_[cur].parent;
        }
    }

    void add_vl_atomic(int32_t leaf) {
        int32_t cur = leaf;
        while (cur != -1 && cur != root_idx_) {
            __atomic_fetch_add(&in_flight_[cur], 1, __ATOMIC_RELAXED);
            cur = hot_[cur].parent;
        }
    }

    // H10.1 Lazy Child Board Materialization helper (called ONLY under exclusive queued==1 CAS!)
    // Zero write-allocates to boards_ during expansion: compute directly from L1-hot parent whenever unexpanded!
    inline void materialize_leaf_board(int32_t idx, uint64_t& lP, uint64_t& lO) {
        if (idx == root_idx_ || (hot_[idx].flags & F_EXPANDED)) {
            lP = boards_[idx].P;
            lO = boards_[idx].O;
            return;
        }
        int32_t par = hot_[idx].parent;
        int sq = meta_[idx].move;
        uint64_t pP = boards_[par].P, pO = boards_[par].O;
        if (sq < 0) { lP = pO; lO = pP; }
        else {
            uint64_t fl = calc_flip_v9(pP, pO, sq);
            lP = pO ^ fl; lO = pP | fl | (1ULL << sq);
        }
        boards_[idx].P = lP;
        boards_[idx].O = lO;
    }

    // Read-only lazy board computation for speculative prefetch (V9 fix: NEVER read potentially torn boards_[idx] on unvisited nodes!)
    inline void compute_child_board_ro(int32_t idx, uint64_t parP, uint64_t parO, uint64_t& sP, uint64_t& sO) const {
        int sq = meta_[idx].move;
        if (sq < 0) { sP = parO; sO = parP; }
        else {
            uint64_t fl = calc_flip_v9(parP, parO, sq);
            sP = parO ^ fl; sO = parP | fl | (1ULL << sq);
        }
    }

    void worker_select_shared(int tid, int slot, int target_local, int pref_quota) {
        WorkerBuf& W = wbuf_[tid];
        auto& pend = W.pending[slot];
        auto& pend_p2 = W.pending_p2[slot];
        auto& Pb = W.slice_P[slot];
        auto& Ob = W.slice_O[slot];
        auto& Hb = W.slice_H[slot];
        pend.clear();
        pend_p2.clear();
        W.term_leaves.clear();
        W.exact_leaves.clear();
        W.cache_hits.clear();
        W.dup_paths.clear();
        W.att = 0; W.dups = 0;
        const int inline_ex = (cfg_.use_solver && cfg_.fast_leaf_exact > 0 && cur_root_empties_ <= 30) ? std::min(cfg_.fast_leaf_exact, 7) : 0;
        const HotNode* __restrict hdata = hot_.data();
        int32_t* __restrict inf_data = in_flight_.data();
        uint8_t* __restrict q_data = queued_.data();
        const int32_t sv_thresh = shard_v_thresh_;

        auto w_pref_dedup_h = [&](uint64_t h, uint64_t bP, uint64_t bO) -> bool {
            int idx = (int)(h & 511ULL);
            for (int probe = 0; probe < 4; ++probe) {
                int pos = (idx + probe) & 511;
                if (W.pref_dgen[pos] != W.pref_gen) {
                    W.pref_dgen[pos] = W.pref_gen;
                    W.pref_dP[pos] = bP;
                    W.pref_dO[pos] = bO;
                    return true;
                }
                if (W.pref_dP[pos] == bP && W.pref_dO[pos] == bO) return false;
            }
            return false;
        };

        auto w_scan_pref_siblings = [&](int32_t cur_leaf) {
            if (pref_quota <= 0 || (int)W.pref_P.size() >= pref_quota || cur_leaf == root_idx_) return;
            auto scan_parent = [&](int32_t par_idx, int32_t skip_idx, int max_add) -> int {
                if (par_idx < 0 || max_add <= 0 || (int)W.pref_P.size() >= pref_quota) return 0;
                const HotNode& par = hdata[par_idx];
                if (!(par.flags & F_EXPANDED) || par.first_child < 0) return 0;
                uint64_t parP = boards_[par_idx].P, parO = boards_[par_idx].O;
                int32_t fc = par.first_child;
                int nc = (int)par.num_children;
                const HotNode* chs = hdata + fc;
                int rem_q = std::min(max_add, pref_quota - (int)W.pref_P.size());
                uint64_t cP[32], cO[32], cH[32];
                int n_cand = 0;
                if (cfg_.pref_chain > 0) {
                    // V65: Pick highest-prior unvisited siblings first (avoid low-prior 0.03 noise!)
                    int top_i[16]; float top_p[16]; int nt = 0;
                    int want_t = std::min(16, rem_q + 4);
                    for (int i = 0; i < nc; ++i) {
                        int32_t sidx = fc + i;
                        if (sidx == skip_idx) continue;
                        const HotNode& sh = chs[i];
                        if ((sh.flags & (F_EXPANDED | F_TERMINAL | F_EXACT_VAL)) || sh.visits != 0) continue;
                        if (sh.prior < cfg_.prefetch_pmin) continue;
                        if (__atomic_load_n(&q_data[sidx], __ATOMIC_RELAXED) != 0u) continue;
                        float pr = sh.prior;
                        int pos = nt;
                        if (nt < want_t) nt++;
                        else if (pr <= top_p[nt - 1]) continue;
                        else pos = nt - 1;
                        while (pos > 0 && pr > top_p[pos - 1]) {
                            top_p[pos] = top_p[pos - 1];
                            top_i[pos] = top_i[pos - 1];
                            pos--;
                        }
                        top_p[pos] = pr; top_i[pos] = i;
                    }
                    for (int k = 0; k < nt && n_cand < 32; ++k) {
                        uint64_t sP, sO;
                        compute_child_board_ro(fc + top_i[k], parP, parO, sP, sO);
                        uint64_t shash = hash_pos_tb(sP, sO);
                        if (!w_pref_dedup_h(shash, sP, sO)) continue;
                        cache_.prefetch_hash(shash);
                        cP[n_cand] = sP; cO[n_cand] = sO; cH[n_cand] = shash;
                        n_cand++;
                    }
                } else {
                    for (int i = 0; i < nc && n_cand < 32; ++i) {
                        int32_t sidx = fc + i;
                        if (sidx == skip_idx) continue;
                        const HotNode& sh = chs[i];
                        if ((sh.flags & (F_EXPANDED | F_TERMINAL | F_EXACT_VAL)) || sh.visits != 0) continue;
                        if (sh.prior < cfg_.prefetch_pmin) continue;
                        if (__atomic_load_n(&q_data[sidx], __ATOMIC_RELAXED) != 0u) continue;
                        uint64_t sP, sO;
                        compute_child_board_ro(sidx, parP, parO, sP, sO);
                        uint64_t shash = hash_pos_tb(sP, sO);
                        if (!w_pref_dedup_h(shash, sP, sO)) continue;
                        cache_.prefetch_hash(shash);
                        cP[n_cand] = sP; cO[n_cand] = sO; cH[n_cand] = shash;
                        n_cand++;
                        if (n_cand >= rem_q + 4) break;
                    }
                }
                int added = 0;
                for (int k = 0; k < n_cand && added < rem_q && (int)W.pref_P.size() < pref_quota; ++k) {
                    if (cache_.probe_ptr_hash(cH[k], cP[k], cO[k]) != nullptr) continue;
                    W.pref_P.push_back(cP[k]);
                    W.pref_O.push_back(cO[k]);
                    W.pref_H.push_back(cH[k]);
                    added++;
                }
                return added;
            };
            int32_t par_idx = hdata[cur_leaf].parent;
            int added = scan_parent(par_idx, cur_leaf, pref_quota);
            if (cfg_.pref_chain > 0 && added < 2 && par_idx >= 0 && par_idx != root_idx_ && (int)W.pref_P.size() < pref_quota) {
                scan_parent(hdata[par_idx].parent, par_idx, 2);
            }
        };

        // V65 (#709): Zero-VL Cache-Hit Lookahead Prefetch — when a cache hit is about to expand,
        // immediately prefetch its top-K highest-prior uncached children (100% L1-hot in ce->prob_q[]!)
        auto w_scan_pref_cache_children = [&](uint64_t lP, uint64_t lO, const TurboEvalCacheV5::Entry* ce) {
            if (cfg_.pref_chain <= 0 || pref_quota <= 0 || (int)W.pref_P.size() >= pref_quota) return;
            int nm = (int)ce->n_moves;
            if (nm <= 0 || nm > 32 || ce->moves == 0ULL) return;
            int top_k = std::min((cfg_.pref_chain >= 2) ? 3 : 2, nm);
            uint32_t min_q = (uint32_t)((ce->sum_q * 5u + 99u) / 100u); // prior >= 0.05
            int top_sq[4] = {-1, -1, -1, -1};
            uint32_t top_q[4] = {0, 0, 0, 0};
            int nt = 0;
            uint64_t mv = ce->moves;
            for (int i = 0; i < nm && mv; ++i) {
                int sq = ctz64(mv); mv &= mv - 1;
                uint32_t q = (uint32_t)ce->prob_q[i];
                if (q < min_q) continue;
                int pos = nt;
                if (nt < top_k) nt++;
                else if (q <= top_q[nt - 1]) continue;
                else pos = nt - 1;
                while (pos > 0 && q > top_q[pos - 1]) {
                    top_q[pos] = top_q[pos - 1];
                    top_sq[pos] = top_sq[pos - 1];
                    pos--;
                }
                top_q[pos] = q; top_sq[pos] = sq;
            }
            uint64_t cP[4], cO[4], cH[4];
            int nc = 0;
            for (int k = 0; k < nt; ++k) {
                uint64_t fl = calc_flip_v9(lP, lO, top_sq[k]);
                uint64_t nP = lO ^ fl;
                uint64_t nO = lP | fl | (1ULL << top_sq[k]);
                if (othello_v6::legal_moves_v6(nP, nO) == 0ULL) {
                    if (othello_v6::legal_moves_v6(nO, nP) == 0ULL) continue; // skip terminal
                    std::swap(nP, nO);
                }
                uint64_t h = hash_pos_tb(nP, nO);
                if (!w_pref_dedup_h(h, nP, nO)) continue;
                cache_.prefetch_hash(h);
                cP[nc] = nP; cO[nc] = nO; cH[nc] = h;
                nc++;
            }
            for (int k = 0; k < nc && (int)W.pref_P.size() < pref_quota; ++k) {
                const auto* ce2 = cache_.probe_ptr_hash(cH[k], cP[k], cO[k]);
                if (ce2 == nullptr) {
                    W.pref_P.push_back(cP[k]);
                    W.pref_O.push_back(cO[k]);
                    W.pref_H.push_back(cH[k]);
                } else if (cfg_.pref_chain >= 3 && ce2->n_moves > 0 && ce2->n_moves <= 32 && ce2->moves != 0ULL) {
                    // V65 2-Ply PV Cascade: child is ALREADY cached -> prefetch its top-1/2 uncached grandchildren!
                    int best_sq = -1; uint32_t best_q = 0;
                    int best2_sq = -1; uint32_t best2_q = 0;
                    uint32_t min_q2 = (uint32_t)((ce2->sum_q * 8u + 99u) / 100u);
                    uint64_t mv2 = ce2->moves;
                    for (int j = 0; j < (int)ce2->n_moves && mv2; ++j) {
                        int sq2 = ctz64(mv2); mv2 &= mv2 - 1;
                        uint32_t q2 = (uint32_t)ce2->prob_q[j];
                        if (q2 < min_q2) continue;
                        if (q2 > best_q) { best2_q = best_q; best2_sq = best_sq; best_q = q2; best_sq = sq2; }
                        else if (q2 > best2_q) { best2_q = q2; best2_sq = sq2; }
                    }
                    int gsqs[2] = {best_sq, best2_sq};
                    for (int g = 0; g < 2 && gsqs[g] >= 0 && (int)W.pref_P.size() < pref_quota; ++g) {
                        uint64_t fl2 = calc_flip_v9(cP[k], cO[k], gsqs[g]);
                        uint64_t gP = cO[k] ^ fl2, gO = cP[k] | fl2 | (1ULL << gsqs[g]);
                        if (othello_v6::legal_moves_v6(gP, gO) == 0ULL) {
                            if (othello_v6::legal_moves_v6(gO, gP) == 0ULL) continue;
                            std::swap(gP, gO);
                        }
                        uint64_t gh = hash_pos_tb(gP, gO);
                        if (!w_pref_dedup_h(gh, gP, gO)) continue;
                        if (cache_.probe_ptr_hash(gh, gP, gO) != nullptr) continue;
                        W.pref_P.push_back(gP); W.pref_O.push_back(gO); W.pref_H.push_back(gh);
                    }
                }
            }
        };

        static constexpr float CPUCT_JIT[16] = {
            0.00f, +0.05f, -0.04f, +0.10f, +0.02f, -0.02f, +0.07f, +0.13f,
            -0.06f, +0.03f, +0.08f, -0.03f, +0.11f, +0.01f, -0.05f, +0.06f
        };
        float cpuct_t = std::max(0.9f, cfg_.c_puct + CPUCT_JIT[tid & 15]);

        // Reset thread-local VL hash table (O(1) generation bump, 100% L1-resident!)
        W.tvl_gen++;
        if (W.tvl_gen == 0u) { std::memset(W.tvl_dgen, 0, sizeof(W.tvl_dgen)); W.tvl_gen = 1u; }
        W.tvl_n = 0;

        const int32_t vlt = vl_batch_thresh_;
        const bool use_dyn = dyn_sel_;
        const int tot_tgt = sel_tot_target_;
        int max_att = use_dyn ? (tot_tgt * 2) : (target_local * 4);
        int consec_dups = 0;
        int32_t top_nodes[32];
        const WorkerBuf* tvl_ptr = (vlt < 1000000000) ? &W : nullptr;

        for (int att = 0; att < max_att && (int)pend.size() < 500; ++att) {
            if (use_dyn) {
                if (sel_real_got_.load(std::memory_order_relaxed) >= tot_tgt) break;
                if (sel_term_got_.load(std::memory_order_relaxed) >= tot_tgt) break;
            } else {
                if ((int)pend.size() >= target_local) break;
            }
            W.att++;
            int32_t cur = root_idx_;
            int32_t p2_anc = -1;
            int d_sel = 0;
            int top_n = 0;
            int32_t top_stop = -1;
            bool dead = false;
            while ((hdata[cur].flags & F_EXPANDED) &&
                   !(hdata[cur].flags & (F_TERMINAL | F_EXACT_VAL)) &&
                   hdata[cur].num_children > 0) {
                int32_t nxt;
                if (__builtin_expect(tvl_ptr == nullptr, 1)) {
                    int p_inf = (cur == root_idx_) ? 0 : (__atomic_fetch_add(&inf_data[cur], 1, __ATOMIC_RELAXED) + 1);
                    nxt = select_child_core<false>(cur, cpuct_t, p_inf, nullptr);
                } else {
                    if (cur != root_idx_) {
                        if (hdata[cur].visits >= vlt && top_n < 32) {
                            top_nodes[top_n++] = cur;
                            top_stop = cur;
                        } else {
                            __atomic_fetch_add(&inf_data[cur], 1, __ATOMIC_RELAXED);
                        }
                    }
                    nxt = select_child_core<true>(cur, cpuct_t, -1, tvl_ptr);
                }
                if (nxt < 0) { dead = true; break; }
                cur = nxt;
                d_sel++;
                if (p2_anc < 0 && d_sel >= 2 && hdata[cur].visits <= sv_thresh) p2_anc = cur;
            }
            if (dead) {
                if (cur != root_idx_ && cur != top_stop) W.dup_paths.push_back({cur, top_stop});
                W.dups++; consec_dups++;
                if ((consec_dups >= 10 && (!pend.empty() || (use_dyn && sel_real_got_.load(std::memory_order_relaxed) > 0))) || consec_dups >= 20) break;
                continue;
            }
            if (p2_anc < 0 && d_sel >= 2) p2_anc = cur;

            if (hdata[cur].flags & (F_TERMINAL | F_EXACT_VAL)) {
                if (cur != root_idx_) {
                    if (hdata[cur].visits >= vlt && top_n < 32) {
                        top_nodes[top_n++] = cur;
                        top_stop = cur;
                    } else {
                        __atomic_fetch_add(&inf_data[cur], 1, __ATOMIC_RELAXED);
                    }
                }
                for (int k = 0; k < top_n; ++k) tvl_add_top(W, top_nodes[k], inf_data);
                W.term_leaves.push_back({cur, p2_anc});
                consec_dups = 0;
                if (use_dyn) {
                    if (sel_term_got_.fetch_add(1, std::memory_order_relaxed) + 1 >= tot_tgt) break;
                } else if ((int)W.term_leaves.size() >= target_local) {
                    break;
                }
                continue;
            }

            // Claim queued_[cur] BEFORE incrementing in_flight_[cur] -> rejected dups do 0 LOCK XADD/SUB on cur!
            uint8_t prev_q = __atomic_exchange_n(&q_data[cur], 1u, __ATOMIC_ACQ_REL);
            if (prev_q != 0u) {
                int32_t par_u = hdata[cur].parent;
                if (par_u >= 0 && par_u != root_idx_ && par_u != top_stop) W.dup_paths.push_back({par_u, top_stop});
                W.dups++; consec_dups++;
                if (consec_dups >= 16 && (!pend.empty() || (use_dyn && sel_real_got_.load(std::memory_order_relaxed) > 0))) break;
                continue;
            }
            if (cur != root_idx_) {
                if (hdata[cur].visits >= vlt && top_n < 32) {
                    top_nodes[top_n++] = cur;
                    top_stop = cur;
                } else {
                    __atomic_fetch_add(&inf_data[cur], 1, __ATOMIC_RELAXED);
                }
            }

            for (int k = 0; k < top_n; ++k) tvl_add_top(W, top_nodes[k], inf_data);

            uint64_t lP, lO;
            materialize_leaf_board(cur, lP, lO);
            if (cur != root_idx_ && cfg_.use_solver) {
                int lemp = 64 - popcnt64(lP | lO);
                if (inline_ex > 0 && lemp <= inline_ex) {
                    int sc = fast_exact_le6(lP, lO, -64, 64, lemp, false);
                    W.exact_leaves.push_back({cur, (int8_t)sc});
                    consec_dups = 0;
                    continue;
                }
                if (cfg_.dag_exact && cfg_.use_dag_tt && lemp <= 16) {
                    int8_t tt_disc = 0;
                    if (dag_tt_.probe_exact(lP, lO, tt_disc)) {
                        W.exact_leaves.push_back({cur, tt_disc});
                        consec_dups = 0;
                        continue;
                    }
                }
            }
            uint64_t lhash = hash_pos_tb(lP, lO);
            if (const auto* ce = cache_.probe_ptr_hash(lhash, lP, lO)) {
                uint8_t lfl = hdata[cur].flags;
                uint8_t nexp = (!(lfl & F_EXPANDED) && !(lfl & F_EXACT_VAL) && ce->moves != 0ULL) ? 1u : 0u;
                uint8_t isex = (lfl & F_EXACT_VAL) ? 1u : 0u;
                W.cache_hits.push_back({cur, ce, p2_anc, nexp, isex});
                consec_dups = 0;
                if (cfg_.pref_chain > 0 && pref_quota > 0 && (int)W.pref_P.size() < pref_quota) {
                    if (nexp) w_scan_pref_cache_children(lP, lO, ce);
                    if ((int)W.pref_P.size() < pref_quota) w_scan_pref_siblings(cur);
                }
            } else {
                consec_dups = 0;
                int bi = (int)pend.size();
                Pb[bi] = lP; Ob[bi] = lO; Hb[bi] = lhash;
                pend.push_back(cur);
                pend_p2.push_back(p2_anc);
                if (use_dyn) sel_real_got_.fetch_add(1, std::memory_order_relaxed);
                if (pref_quota > 0) w_scan_pref_siblings(cur);
            }

            // H6.2 / H7.2 Gated Unbiased Sibling-Bundle Selection:
            if (cfg_.k_sib > 1 && cur != root_idx_ && (int)pend.size() < target_local) {
                int32_t par_idx = hdata[cur].parent;
                if (par_idx >= 0 && (cfg_.sib_max_v <= 0 || hdata[par_idx].visits < cfg_.sib_max_v)) {
                    const HotNode& par = hdata[par_idx];
                    int fc = par.first_child, nc = (int)par.num_children;
                    int want = std::min(cfg_.k_sib - 1, target_local - (int)pend.size());
                    int32_t best_s[4] = {-1, -1, -1, -1};
                    float best_p[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
                    int n_cand = 0;
                    const HotNode* children = hdata + fc;
                    for (int i = 0; i < nc; ++i) {
                        int32_t sidx = fc + i;
                        if (sidx == cur) continue;
                        const HotNode& sh = children[i];
                        if ((sh.flags & (F_EXPANDED | F_TERMINAL | F_EXACT_VAL)) || sh.visits != 0) continue;
                        if (sh.prior < cfg_.sib_pmin) continue;
                        if (__atomic_load_n(&q_data[sidx], __ATOMIC_RELAXED) != 0u) continue;
                        float pr = sh.prior;
                        int pos = n_cand;
                        if (pos < want) n_cand++;
                        else if (pr <= best_p[want - 1]) continue;
                        else pos = want - 1;
                        while (pos > 0 && pr > best_p[pos - 1]) {
                            best_p[pos] = best_p[pos - 1];
                            best_s[pos] = best_s[pos - 1];
                            pos--;
                        }
                        best_p[pos] = pr;
                        best_s[pos] = sidx;
                    }
                    for (int k = 0; k < n_cand && (int)pend.size() < target_local; ++k) {
                        int32_t sidx = best_s[k];
                        if (__atomic_exchange_n(&q_data[sidx], 1u, __ATOMIC_ACQ_REL) != 0u) continue;
                        add_vl_atomic(sidx);
                        uint64_t sP, sO;
                        materialize_leaf_board(sidx, sP, sO);
                        int32_t s_anc = (p2_anc >= 0 && p2_anc != cur) ? p2_anc : ((d_sel >= 2) ? sidx : -1);
                        uint64_t shash = hash_pos_tb(sP, sO);
                        if (const auto* sce = cache_.probe_ptr_hash(shash, sP, sO)) {
                            uint8_t sfl = hdata[sidx].flags;
                            uint8_t snexp = (!(sfl & F_EXPANDED) && !(sfl & F_EXACT_VAL) && sce->moves != 0ULL) ? 1u : 0u;
                            uint8_t sisex = (sfl & F_EXACT_VAL) ? 1u : 0u;
                            W.cache_hits.push_back({sidx, sce, s_anc, snexp, sisex});
                        } else {
                            int bi = (int)pend.size();
                            Pb[bi] = sP; Ob[bi] = sO; Hb[bi] = shash;
                            pend.push_back(sidx);
                            pend_p2.push_back(s_anc);
                        }
                    }
                }
            }
        }

        // Single batched flush of upper-tree (visits >= vlt) VL into global in_flight_[] (~5-15 ops instead of ~1500!)
        for (int k = 0; k < W.tvl_n; ++k) {
            uint16_t pos = W.tvl_slots[k];
            int16_t av = W.tvl_all[pos];
            if (av > 0) __atomic_fetch_add(&inf_data[W.tvl_key[pos]], (int32_t)av, __ATOMIC_RELAXED);
        }
        for (const auto& d : W.dup_paths) undo_vl_atomic(d.leaf, d.stop_at);
        W.dup_paths.clear();
    }

    // H11.2 Zero-Atomic Single-Thread Select Child (reuses Zen 4 AVX-512VL vector selector with USE_TVL=false!)
    int32_t select_child_non_atomic(int32_t idx, float cpuct_base) const {
#if defined(__AVX512F__) && defined(__AVX512VL__)
        return select_child_core<false>(idx, cpuct_base, -1, nullptr);
#endif
        const HotNode& parent = hot_[idx];
        int32_t first = parent.first_child;
        int n = parent.num_children;
        const uint8_t* __restrict q_ptr = queued_.data() + first;
        const int32_t* __restrict inf_ptr = in_flight_.data() + first;
        if (n == 1) {
            const HotNode& ch = hot_[first];
            if (!(ch.flags & F_EXPANDED) && q_ptr[0] != 0) return -1;
            return first;
        }
        int p_inf = (idx == root_idx_) ? 0 : in_flight_[idx];
        int N_parent = parent.visits + p_inf + ((parent.flags & F_ONEPLY_SEEDED) ? (int)parent.num_children : 0);
        float cpuct = (N_parent < LUT_N) ? (cpuct_base + cpuct_add_[N_parent])
                                         : (cpuct_base + 0.18f * fast_log1pf_tb((float)N_parent * (1.0f / 1200.0f)));
        float sqrt_n = (N_parent < LUT_N) ? sqrt_np1_[N_parent] : sqrtf((float)N_parent + 1.0f);
        float parent_q = (parent.visits > 0)
                         ? (parent.w_sum * ((parent.visits <= LUT_N) ? inv_f_[parent.visits] : (1.0f / (float)parent.visits)))
                         : 0.0f;
        if (cfg_.dyn_cpuct && parent.visits > 1) {
            constexpr float prior_sd = 0.40f;
            constexpr float var_prior = prior_sd * prior_sd;
            constexpr float pwt = 2.0f;
            float nv = (float)parent.visits;
            float q2 = parent_q * parent_q;
            float u2_avg = std::max(parent.w2_sum / nv, q2);
            float var = (var_prior * pwt + (u2_avg - q2) * nv) / (pwt + nv - 1.0f);
            float stdev = sqrtf(std::max(0.0f, var));
            float stdev_fac = 1.0f + cfg_.cpuct_stdev_scale * (stdev * (1.0f / prior_sd) - 1.0f);
            cpuct *= std::max(0.5f, std::min(2.0f, stdev_fac));
        }
        const HotNode* children = hot_.data() + first;
        float fpu;
        if (cfg_.dyn_fpu > 0.0f) {
            float vp = 0.0f;
            for (int i = 0; i < n; ++i) {
                if (children[i].visits > 0) vp += children[i].prior;
            }
            if (cfg_.kfpu_raw) {
                float vpc = std::min(1.0f, vp);
                float avg_w = vpc * vpc;
                float raw_v = (float)parent.raw_v_q * (1.0f / 127.0f);
                float base_u = avg_w * parent_q + (1.0f - avg_w) * raw_v;
                fpu = base_u - cfg_.dyn_fpu * sqrtf(vpc);
            } else {
                fpu = parent_q - cfg_.dyn_fpu * sqrtf(vp);
            }
        } else if (cfg_.kfpu_raw) {
            float vp = 0.0f;
            for (int i = 0; i < n; ++i) {
                if (children[i].visits > 0) vp += children[i].prior;
            }
            float vpc = std::min(1.0f, vp);
            float avg_w = vpc * vpc;
            float raw_v = (float)parent.raw_v_q * (1.0f / 127.0f);
            float base_u = avg_w * parent_q + (1.0f - avg_w) * raw_v;
            fpu = base_u - cfg_.fpu_reduction * sqrtf(vpc);
        } else {
            fpu = parent_q - cfg_.fpu_reduction;
        }
        int32_t best_c = -1, draw_c = -1, fb_c = -1;
        float best_score = -1e30f, draw_score = -1e30f, fb_score = -1e30f;
        const bool skip_exact_draw = cfg_.wdl_backup;
        const bool filter_root = (idx == root_idx_ && root_active_mask_ != ~0ULL);

        for (int i = 0; i < n; ++i) {
            if (filter_root && !((root_active_mask_ >> i) & 1ULL)) continue;
            const HotNode& ch = children[i];
            uint8_t fl = ch.flags;
            if (!(fl & F_EXPANDED) && q_ptr[i] != 0) continue;

            int c_inf = inf_ptr[i];
            int c_tot = ch.visits + c_inf;
            float q_for_parent;
            if (c_tot == 0) {
                q_for_parent = fpu;
            } else {
                float inv_tot = 1.0f / (float)c_tot;
                float q_mean = -(ch.w_sum + (float)c_inf * cfg_.virtual_loss) * inv_tot;
                if (ch.visits >= cfg_.min_mm_v && cur_alpha_mm_ > 0.0f) {
                    float alpha_mm;
                    if (ch.visits >= cfg_.mm_ramp || cfg_.mm_ramp <= cfg_.min_mm_v) {
                        alpha_mm = cur_alpha_mm_;
                    } else {
                        alpha_mm = cur_alpha_mm_ * ((float)(ch.visits - cfg_.min_mm_v) / (float)(cfg_.mm_ramp - cfg_.min_mm_v));
                    }
                    float q_mm = -ch.mm_val;
                    float vl_pen = (float)c_inf * cfg_.virtual_loss * inv_tot;
                    q_for_parent = (1.0f - alpha_mm) * q_mean + alpha_mm * (q_mm - vl_pen);
                } else {
                    q_for_parent = q_mean;
                }
            }
            float eff_prior = (fl & F_EXACT_VAL) ? 0.0f : ch.prior;
            float sc = q_for_parent + cpuct * eff_prior * sqrt_n / (1.0f + (float)c_tot);
            if (fl & F_EXACT_WIN) {
                if (sc > fb_score) { fb_score = sc; fb_c = first + i; }
            } else if (skip_exact_draw && (fl & F_EXACT_DRAW)) {
                if (sc > draw_score) { draw_score = sc; draw_c = first + i; }
            } else {
                if (sc > best_score) { best_score = sc; best_c = first + i; }
            }
        }
        return (best_c >= 0) ? best_c : ((draw_c >= 0) ? draw_c : fb_c);
    }

    // H11.2 Zero-Atomic 1T Selection (plain in_flight++, ZERO atomic RMW, ZERO thread sync!)
    void select_single_thread(int slot, int target_B, int pref_quota) {
        WorkerBuf& W = wbuf_[0];
        auto& pend = W.pending[slot];
        auto& pend_p2 = W.pending_p2[slot];
        auto& Pb = W.slice_P[slot];
        auto& Ob = W.slice_O[slot];
        auto& Hb = W.slice_H[slot];
        pend.clear();
        pend_p2.clear();
        W.term_leaves.clear();
        W.exact_leaves.clear();
        W.cache_hits.clear();
        W.dup_paths.clear();
        W.att = 0; W.dups = 0;
        const int inline_ex = (cfg_.use_solver && cfg_.fast_leaf_exact > 0 && cur_root_empties_ <= 30) ? std::min(cfg_.fast_leaf_exact, 7) : 0;
        HotNode* __restrict hdata = hot_.data();
        int32_t* __restrict inf_data = in_flight_.data();
        uint8_t* __restrict q_data = queued_.data();
        const int32_t sv_thresh = shard_v_thresh_;

        auto w_pref_dedup_h = [&](uint64_t h, uint64_t bP, uint64_t bO) -> bool {
            int idx = (int)(h & 511ULL);
            for (int probe = 0; probe < 4; ++probe) {
                int pos = (idx + probe) & 511;
                if (W.pref_dgen[pos] != W.pref_gen) {
                    W.pref_dgen[pos] = W.pref_gen; W.pref_dP[pos] = bP; W.pref_dO[pos] = bO; return true;
                }
                if (W.pref_dP[pos] == bP && W.pref_dO[pos] == bO) return false;
            }
            return false;
        };
        auto w_scan_pref_siblings = [&](int32_t cur_leaf) {
            if (pref_quota <= 0 || (int)W.pref_P.size() >= pref_quota || cur_leaf == root_idx_) return;
            int32_t par_idx = hdata[cur_leaf].parent;
            if (par_idx < 0) return;
            const HotNode& par = hdata[par_idx];
            if (!(par.flags & F_EXPANDED) || par.first_child < 0) return;
            uint64_t parP = boards_[par_idx].P, parO = boards_[par_idx].O;
            int32_t fc = par.first_child;
            int nc = (int)par.num_children;
            const HotNode* chs = hdata + fc;
            uint64_t cP[32], cO[32], cH[32];
            int n_cand = 0;
            int rem_q = pref_quota - (int)W.pref_P.size();
            for (int i = 0; i < nc && n_cand < 32; ++i) {
                int32_t sidx = fc + i;
                if (sidx == cur_leaf) continue;
                const HotNode& sh = chs[i];
                if ((sh.flags & (F_EXPANDED | F_TERMINAL | F_EXACT_VAL)) || sh.visits != 0) continue;
                if (sh.prior < cfg_.prefetch_pmin || q_data[sidx] != 0u) continue;
                uint64_t sP, sO;
                compute_child_board_ro(sidx, parP, parO, sP, sO);
                uint64_t shash = hash_pos_tb(sP, sO);
                if (!w_pref_dedup_h(shash, sP, sO)) continue;
                cache_.prefetch_hash(shash);
                cP[n_cand] = sP; cO[n_cand] = sO; cH[n_cand] = shash;
                n_cand++;
                if (n_cand >= rem_q + 4) break;
            }
            for (int k = 0; k < n_cand && (int)W.pref_P.size() < pref_quota; ++k) {
                if (cache_.probe_ptr_hash(cH[k], cP[k], cO[k]) != nullptr) continue;
                W.pref_P.push_back(cP[k]); W.pref_O.push_back(cO[k]); W.pref_H.push_back(cH[k]);
            }
        };

        auto w_scan_pref_cache_children = [&](uint64_t lP, uint64_t lO, const TurboEvalCacheV5::Entry* ce) {
            if (cfg_.pref_chain <= 0 || pref_quota <= 0 || (int)W.pref_P.size() >= pref_quota) return;
            int nm = (int)ce->n_moves;
            if (nm <= 0 || nm > 32 || ce->moves == 0ULL) return;
            int top_k = std::min((cfg_.pref_chain >= 2) ? 3 : 2, nm);
            uint32_t min_q = (uint32_t)((ce->sum_q * 5u + 99u) / 100u);
            int top_sq[4] = {-1, -1, -1, -1};
            uint32_t top_q[4] = {0, 0, 0, 0};
            int nt = 0;
            uint64_t mv = ce->moves;
            for (int i = 0; i < nm && mv; ++i) {
                int sq = ctz64(mv); mv &= mv - 1;
                uint32_t q = (uint32_t)ce->prob_q[i];
                if (q < min_q) continue;
                int pos = nt;
                if (nt < top_k) nt++;
                else if (q <= top_q[nt - 1]) continue;
                else pos = nt - 1;
                while (pos > 0 && q > top_q[pos - 1]) {
                    top_q[pos] = top_q[pos - 1]; top_sq[pos] = top_sq[pos - 1]; pos--;
                }
                top_q[pos] = q; top_sq[pos] = sq;
            }
            for (int k = 0; k < nt && (int)W.pref_P.size() < pref_quota; ++k) {
                uint64_t fl = calc_flip_v9(lP, lO, top_sq[k]);
                uint64_t nP = lO ^ fl, nO = lP | fl | (1ULL << top_sq[k]);
                if (othello_v6::legal_moves_v6(nP, nO) == 0ULL) {
                    if (othello_v6::legal_moves_v6(nO, nP) == 0ULL) continue;
                    std::swap(nP, nO);
                }
                uint64_t h = hash_pos_tb(nP, nO);
                if (!w_pref_dedup_h(h, nP, nO)) continue;
                const auto* ce2 = cache_.probe_ptr_hash(h, nP, nO);
                if (ce2 == nullptr) {
                    W.pref_P.push_back(nP); W.pref_O.push_back(nO); W.pref_H.push_back(h);
                } else if (cfg_.pref_chain >= 3 && ce2->n_moves > 0 && ce2->n_moves <= 32 && ce2->moves != 0ULL) {
                    int best_sq = -1; uint32_t best_q = 0;
                    int best2_sq = -1; uint32_t best2_q = 0;
                    uint32_t min_q2 = (uint32_t)((ce2->sum_q * 8u + 99u) / 100u);
                    uint64_t mv2 = ce2->moves;
                    for (int j = 0; j < (int)ce2->n_moves && mv2; ++j) {
                        int sq2 = ctz64(mv2); mv2 &= mv2 - 1;
                        uint32_t q2 = (uint32_t)ce2->prob_q[j];
                        if (q2 < min_q2) continue;
                        if (q2 > best_q) { best2_q = best_q; best2_sq = best_sq; best_q = q2; best_sq = sq2; }
                        else if (q2 > best2_q) { best2_q = q2; best2_sq = sq2; }
                    }
                    int gsqs[2] = {best_sq, best2_sq};
                    for (int g = 0; g < 2 && gsqs[g] >= 0 && (int)W.pref_P.size() < pref_quota; ++g) {
                        uint64_t fl2 = calc_flip_v9(nP, nO, gsqs[g]);
                        uint64_t gP = nO ^ fl2, gO = nP | fl2 | (1ULL << gsqs[g]);
                        if (othello_v6::legal_moves_v6(gP, gO) == 0ULL) {
                            if (othello_v6::legal_moves_v6(gO, gP) == 0ULL) continue;
                            std::swap(gP, gO);
                        }
                        uint64_t gh = hash_pos_tb(gP, gO);
                        if (!w_pref_dedup_h(gh, gP, gO)) continue;
                        if (cache_.probe_ptr_hash(gh, gP, gO) != nullptr) continue;
                        W.pref_P.push_back(gP); W.pref_O.push_back(gO); W.pref_H.push_back(gh);
                    }
                }
            }
        };

        float cpuct_t = std::max(0.9f, cfg_.c_puct);
        int max_att = target_B * 4;
        int consec_dups = 0;
        int32_t path[64];

        for (int att = 0; att < max_att && (int)pend.size() < target_B; ++att) {
            W.att++;
            int32_t cur = root_idx_;
            int32_t p2_anc = -1;
            int d_sel = 0;
            int plen = 0;
            bool dead = false;
            while ((hdata[cur].flags & F_EXPANDED) &&
                   !(hdata[cur].flags & (F_TERMINAL | F_EXACT_VAL)) &&
                   hdata[cur].num_children > 0) {
                int32_t nxt = select_child_non_atomic(cur, cpuct_t);
                if (nxt < 0) { dead = true; break; }
                cur = nxt;
                d_sel++;
                if (plen < 64) path[plen++] = cur;
                if (p2_anc < 0 && d_sel >= 2 && hdata[cur].visits <= sv_thresh) p2_anc = cur;
            }
            if (dead) {
                W.dups++; consec_dups++;
                if ((consec_dups >= 10 && !pend.empty()) || consec_dups >= 20) break;
                continue;
            }
            if (p2_anc < 0 && d_sel >= 2) p2_anc = cur;

            if (hdata[cur].flags & (F_TERMINAL | F_EXACT_VAL)) {
                for (int k = 0; k < plen; ++k) inf_data[path[k]]++;
                W.term_leaves.push_back({cur, p2_anc});
                consec_dups = 0;
                if ((int)W.term_leaves.size() >= target_B) break;
                continue;
            }
            if (q_data[cur] != 0u) {
                W.dups++; consec_dups++;
                if (consec_dups >= 16 && !pend.empty()) break;
                continue;
            }
            q_data[cur] = 1u;
            for (int k = 0; k < plen; ++k) inf_data[path[k]]++;

            uint64_t lP, lO;
            materialize_leaf_board(cur, lP, lO);
            if (cur != root_idx_ && cfg_.use_solver) {
                int lemp = 64 - popcnt64(lP | lO);
                if (inline_ex > 0 && lemp <= inline_ex) {
                    int sc = fast_exact_le6(lP, lO, -64, 64, lemp, false);
                    W.exact_leaves.push_back({cur, (int8_t)sc});
                    consec_dups = 0;
                    continue;
                }
                if (cfg_.dag_exact && cfg_.use_dag_tt && lemp <= 16) {
                    int8_t tt_disc = 0;
                    if (dag_tt_.probe_exact(lP, lO, tt_disc)) {
                        W.exact_leaves.push_back({cur, tt_disc});
                        consec_dups = 0;
                        continue;
                    }
                }
            }
            uint64_t lhash = hash_pos_tb(lP, lO);
            if (const auto* ce = cache_.probe_ptr_hash(lhash, lP, lO)) {
                uint8_t lfl = hdata[cur].flags;
                uint8_t nexp = (!(lfl & F_EXPANDED) && !(lfl & F_EXACT_VAL) && ce->moves != 0ULL) ? 1u : 0u;
                uint8_t isex = (lfl & F_EXACT_VAL) ? 1u : 0u;
                W.cache_hits.push_back({cur, ce, p2_anc, nexp, isex});
                consec_dups = 0;
                if (cfg_.pref_chain > 0 && pref_quota > 0 && (int)W.pref_P.size() < pref_quota) {
                    if (nexp) w_scan_pref_cache_children(lP, lO, ce);
                    if ((int)W.pref_P.size() < pref_quota) w_scan_pref_siblings(cur);
                }
            } else {
                consec_dups = 0;
                int bi = (int)pend.size();
                Pb[bi] = lP; Ob[bi] = lO; Hb[bi] = lhash;
                pend.push_back(cur);
                pend_p2.push_back(p2_anc);
                if (pref_quota > 0) w_scan_pref_siblings(cur);
            }
        }
        W.dup_paths.clear();
    }

    int parallel_collect_batch(int slot, int target_B, int active_t, TurboMctsStatsV5& stats) {
        if (nodes_size_ >= arena_cap_ - 8192) return 0;
        auto tc0 = std::chrono::steady_clock::now();

        int sel_t = std::max(1, (cfg_.sel_threads > 0) ? std::min(cfg_.sel_threads, active_t) : active_t);
        int pref_cap = cfg_.oneply ? 0 : (cfg_.dual_tree ? std::min(cfg_.dual_pref_b, 512) : std::min(cfg_.prefetch_b, 1024));

        auto& sl_leaves = slot_leaves_[slot];
        auto& sl_p2 = slot_leaves_p2_[slot];
        sl_leaves.clear();
        sl_p2.clear();
        // Reset per-thread prefetch staging ONCE per batch (preserving Pass-0 sibling prefetches across Pass-1!)
        const int est_real_cap = (cfg_.pref_chain > 0) ? (target_B / 2) : target_B;
        for (int t = 0; t < sel_t; ++t) {
            wbuf_[t].pref_P.clear();
            wbuf_[t].pref_O.clear();
            wbuf_[t].pref_H.clear();
            if (pref_cap > est_real_cap) {
                wbuf_[t].pref_gen++;
                if (wbuf_[t].pref_gen == 0) {
                    std::memset(wbuf_[t].pref_dgen, 0, sizeof(wbuf_[t].pref_dgen));
                    wbuf_[t].pref_gen = 1;
                }
            }
        }
        int total = 0;
        HotNode* __restrict hdata = hot_.data();
        uint8_t* __restrict qdata = queued_.data();
        ColdBoard* __restrict bdata = boards_.data();
        ColdMeta* __restrict mdata = meta_.data();
        const uint64_t cmask = cache_.mask();

        // V9 2-Pass T_wait Batch-Fill: pass 1 expands cache hits inline; if B_real < 0.85*target_B,
        // pass 2 descends deeper through newly-expanded cache hits to fill GPU waves (B_real 94 -> ~124)!
        const int max_passes = cfg_.two_pass_collect ? 2 : 1;
        for (int pass = 0; pass < max_passes; ++pass) {
            int rem_target = target_B - total;
            if (rem_target <= 0 || nodes_size_ >= arena_cap_ - 8192) break;
            shard_v_thresh_ = std::max(4, std::min(shard_cap_, hdata[root_idx_].visits >> shard_shift_));
            sel_tot_target_ = rem_target;
            sel_real_got_.store(0, std::memory_order_relaxed);
            sel_term_got_.store(0, std::memory_order_relaxed);
            auto tp_s0 = std::chrono::steady_clock::now();
            if (sel_t <= 1) {
                int est_real = (cfg_.pref_chain > 0) ? (target_B / 2) : target_B;
                int pref_q = (pref_cap > est_real) ? (pref_cap - est_real + 16) : 0;
                select_single_thread(slot, rem_target, pref_q);
                sel_t = 1;
            } else {
                int per_t = (rem_target + sel_t - 1) / sel_t;
                int est_real = (cfg_.pref_chain > 0) ? (target_B / 2) : target_B;
                int slack = (cfg_.pref_chain > 0) ? 8 : ((sel_t >= 4) ? 5 : 10);
                int per_t_pref = (pref_cap > est_real) ? (((pref_cap - est_real + sel_t - 1) / sel_t) + slack) : 0;
                ParallelTask tk;
                tk.kind = JobKind::SELECT; tk.active_t = sel_t; tk.slot = slot; tk.per_t = per_t; tk.per_t_pref = per_t_pref;
                dispatch_parallel(tk);
            }
            auto tsel1 = std::chrono::steady_clock::now();
            stats.select_us += std::chrono::duration<double, std::micro>(tsel1 - tp_s0).count();

            int ch_this_pass = 0;
            const bool use_par_drain = (cfg_.fast_mcts >= 2 && active_t > 1 && cfg_.mm_mode == 0);
            int par_total = 0;
            int bucket_load[MAX_THREADS] = {0};
            if (use_par_drain) {
                for (int t = 0; t < active_t; ++t) { par_buckets_[t].items.clear(); par_buckets_[t].alloc_lo = 0; par_buckets_[t].alloc_hi = 0; }
                shard_gen_++;
                if (shard_gen_ == 0u) { std::memset(shard_gen_tab_, 0, sizeof(shard_gen_tab_)); shard_gen_ = 1u; }
            }
            auto assign_shard_owner = [&](int32_t anc) -> int {
                uint32_t h = ((uint32_t)anc * 2654435761u) >> 23;
                for (int p = 0; p < 16; ++p) {
                    int pos = (int)((h + (uint32_t)p) & 511u);
                    if (shard_gen_tab_[pos] != shard_gen_) {
                        int best_t = 0;
                        for (int tt = 1; tt < active_t; ++tt) {
                            if (bucket_load[tt] < bucket_load[best_t]) best_t = tt;
                        }
                        shard_gen_tab_[pos] = shard_gen_;
                        shard_key_[pos] = anc;
                        shard_owner_[pos] = (uint8_t)best_t;
                        bucket_load[best_t]++;
                        return best_t;
                    }
                    if (shard_key_[pos] == anc) {
                        int own = (int)shard_owner_[pos];
                        bucket_load[own]++;
                        return own;
                    }
                }
                int own = (int)((uint32_t)anc % (uint32_t)active_t);
                bucket_load[own]++;
                return own;
            };
            // Coalesce identical term_leaves across all threads (144 hits -> ~5-10 distinct leaves!) & shard into PAR_DRAIN!
            struct TermCoalesce { int32_t leaf; int32_t anc; int16_t cnt; };
            TermCoalesce tc_list[512];
            int tc_n = 0;
            uint16_t tc_ht_gen_val = ++term_coal_gen_;
            if (tc_ht_gen_val == 0u) { std::memset(term_coal_gen_tab_, 0, sizeof(term_coal_gen_tab_)); tc_ht_gen_val = term_coal_gen_ = 1u; }
            for (int t = 0; t < sel_t; ++t) {
                stats.sel_att += wbuf_[t].att;
                stats.sel_dups += wbuf_[t].dups;
                for (const auto& tr : wbuf_[t].term_leaves) {
                    uint32_t h = ((uint32_t)tr.leaf * 2654435761u) >> 23;
                    bool merged = false;
                    for (int p = 0; p < 16; ++p) {
                        int pos = (int)((h + (uint32_t)p) & 511u);
                        if (term_coal_gen_tab_[pos] != tc_ht_gen_val) {
                            if (tc_n < 512) {
                                term_coal_gen_tab_[pos] = tc_ht_gen_val;
                                term_coal_key_[pos] = tr.leaf;
                                term_coal_idx_[pos] = (uint16_t)tc_n;
                                tc_list[tc_n++] = {tr.leaf, tr.ply2_anc, 1};
                                merged = true;
                            }
                            break;
                        }
                        if (term_coal_key_[pos] == tr.leaf) {
                            tc_list[term_coal_idx_[pos]].cnt++;
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        backup_path(tr.leaf, exact_disc_to_value_at(mdata[tr.leaf].exact_disc, tr.leaf), true, 1);
                        stats.nodes++;
                    }
                }
                for (const auto& ex : wbuf_[t].exact_leaves) {
                    int32_t leaf = ex.leaf;
                    qdata[leaf] = 0;
                    mark_exact(leaf, ex.exact_disc, true);
                    if (cfg_.dag_exact && cfg_.use_dag_tt && cfg_.use_solver) {
                        dag_tt_.store_exact(bdata[leaf].P, bdata[leaf].O, ex.exact_disc);
                    }
                    int d = backup_path(leaf, exact_disc_to_value_at(ex.exact_disc, leaf), true);
                    stats.leaf_depth_sum += (uint64_t)d; stats.leaf_depth_cnt++;
                    stats.nodes++; stats.fast_ex_leaves++;
                    ch_this_pass++;
                }
                for (const auto& ch : wbuf_[t].cache_hits) {
                    int32_t leaf = ch.leaf;
                    if (use_par_drain && ch.ply2_anc >= 0 && ch.entry->moves != 0ULL &&
                        !ch.is_exact && nodes_size_ + 36 < arena_cap_) {
                        int32_t fc_flag = ch.need_expand ? 1 : -1;
                        int own = assign_shard_owner(ch.ply2_anc);
                        par_buckets_[own].items.push_back({leaf, ch.ply2_anc, fc_flag, -1, ch.entry, 0.0f, 0.0f, 0, 1, 0, 0});
                        par_total++;
                        ch_this_pass++;
                        continue;
                    }
                    qdata[leaf] = 0;
                    if (nodes_size_ + 36 < arena_cap_) {
                        expand_node_from_cache(leaf, *ch.entry);
                    }
                    float v;
                    if (hdata[leaf].flags & F_EXACT_VAL) {
                        v = exact_disc_to_value_at(mdata[leaf].exact_disc, leaf);
                    } else {
                        float dag_v = 0.0f;
                        v = ch.entry->eval_v;
                        if (cfg_.use_dag_tt) {
                            if (cfg_.dag_exact) {
                                int dag_vis = 0; bool dag_ex = false; int8_t dag_d = 0;
                                if (dag_tt_.probe_ex(bdata[leaf].P, bdata[leaf].O, 16, dag_v, dag_vis, dag_ex, dag_d)) {
                                    if (dag_ex && cfg_.use_solver && leaf != root_idx_) {
                                        mark_exact(leaf, dag_d, true);
                                        v = exact_disc_to_value_at(dag_d, leaf);
                                    } else if (!dag_ex) {
                                        float w_dag = 0.45f;
                                        if (dag_vis >= 64) {
                                            float t = std::min(1.0f, std::log2((float)dag_vis * (1.0f / 64.0f)) * 0.25f);
                                            w_dag = 0.45f + 0.25f * t;
                                        }
                                        v = (1.0f - w_dag) * v + w_dag * dag_v;
                                    }
                                    stats.tt_hits++;
                                }
                            } else if (dag_tt_.probe(bdata[leaf].P, bdata[leaf].O, 16, dag_v)) {
                                v = 0.55f * v + 0.45f * dag_v;
                                stats.tt_hits++;
                            }
                        }
                    }
                    int d = backup_path(leaf, v, true);
                    stats.leaf_depth_sum += (uint64_t)d; stats.leaf_depth_cnt++;
                    stats.nodes++; stats.cache_hits++;
                    ch_this_pass++;
                }
            }
            // Dispatch coalesced term_leaves into PAR_DRAIN buckets (or 1-call coalesced serial backup if ply < 2)
            for (int k = 0; k < tc_n; ++k) {
                const auto& tc = tc_list[k];
                if (use_par_drain && tc.anc >= 0) {
                    int own = assign_shard_owner(tc.anc);
                    par_buckets_[own].items.push_back({tc.leaf, tc.anc, -1, -1, nullptr, 0.0f, 0.0f, 0, tc.cnt, 0, 0});
                    par_total++;
                } else {
                    backup_path(tc.leaf, exact_disc_to_value_at(mdata[tc.leaf].exact_disc, tc.leaf), true, (int)tc.cnt);
                    stats.nodes += (uint64_t)tc.cnt;
                }
            }
            if (use_par_drain && par_total > 0) {
                // V20 Zero-False-Sharing Per-Bucket 32-node (64B meta_/512B boards_/1KB hot_) Arena Allocation!
                for (int t = 0; t < active_t; ++t) {
                    if (par_buckets_[t].items.empty()) continue;
                    int32_t aligned = (nodes_size_ + 31) & ~31;
                    if (aligned + 64 < arena_cap_) nodes_size_ = aligned;
                    int32_t lo = nodes_size_;
                    for (auto& it : par_buckets_[t].items) {
                        if (it.first_child > 0 && nodes_size_ + (int32_t)it.ce->n_moves < arena_cap_) {
                            it.first_child = nodes_size_;
                            nodes_size_ += (int32_t)it.ce->n_moves;
                        } else {
                            it.first_child = -1;
                        }
                    }
                    par_buckets_[t].alloc_lo = lo;
                    par_buckets_[t].alloc_hi = nodes_size_;
                }
                ParallelTask ptk;
                ptk.kind = JobKind::PAR_DRAIN; ptk.active_t = active_t;
                dispatch_parallel(ptk);
                merge_upper_tree_batch(active_t, stats, true, false);
            }
            auto tdr1 = std::chrono::steady_clock::now();
            stats.drain_us += std::chrono::duration<double, std::micro>(tdr1 - tsel1).count();

            // V23 BUGFIX: iterate ALL sel_t threads even after total == target_B so excess claimed leaves in
            // trailing threads ALWAYS have queued=0 + undo_vl_atomic() released (prevents permanent VL/queued leaks!)
            for (int t = 0; t < sel_t; ++t) {
                int cnt = std::min((int)wbuf_[t].pending[slot].size(), target_B - total);
                if (cnt > 0) {
                    std::memcpy(slot_P_[slot].data() + total, wbuf_[t].slice_P[slot].data(), (size_t)cnt * 8);
                    std::memcpy(slot_O_[slot].data() + total, wbuf_[t].slice_O[slot].data(), (size_t)cnt * 8);
                    const uint64_t* srcH = wbuf_[t].slice_H[slot].data();
                    uint32_t* dstB = slot_bucket_[slot].data() + total;
                    for (int k = 0; k < cnt; ++k) dstB[k] = (uint32_t)(srcH[k] & cmask);
                    sl_leaves.insert(sl_leaves.end(), wbuf_[t].pending[slot].begin(), wbuf_[t].pending[slot].begin() + cnt);
                    sl_p2.insert(sl_p2.end(), wbuf_[t].pending_p2[slot].begin(), wbuf_[t].pending_p2[slot].begin() + cnt);
                    total += cnt;
                }
                // Release any excess claimed leaves beyond target_B
                for (int k = cnt; k < (int)wbuf_[t].pending[slot].size(); ++k) {
                    int32_t ex_l = wbuf_[t].pending[slot][k];
                    qdata[ex_l] = 0;
                    undo_vl_atomic(ex_l);
                }
            }
            if (total >= (target_B * 7) / 8 || ch_this_pass == 0) break;
        }

        stats.gpu_leaves += total;

        // V10/V22 On-GPU 1-Ply All-Child Expansion: pack ALL legal children of the `total` parent leaves into slots [total .. b_tot-1]!
        int b_tot = total;
        if (cfg_.oneply && total > 0) {
            constexpr int MAX_1PLY = 4096;
            int op_n = 0;
            for (int i = 0; i < total; ++i) {
                uint64_t pP = slot_P_[slot][i], pO = slot_O_[slot][i];
                uint64_t mv = othello_v6::legal_moves_v6(pP, pO);
                int k_cnt = popcnt64(mv);
                if (mv == 0ULL || b_tot + k_cnt > MAX_1PLY || op_n + k_cnt > MAX_1PLY) {
                    op_off_[slot][i] = 0;
                    op_cnt_[slot][i] = 0;
                    continue;
                }
                op_off_[slot][i] = op_n;
                op_cnt_[slot][i] = k_cnt;
                uint64_t m = mv;
                while (m) {
                    int sq = ctz64(m); m &= m - 1;
                    uint64_t fl = calc_flip_v9(pP, pO, sq);
                    uint64_t nP = pO ^ fl, nO = pP | fl | (1ULL << sq);
                    uint64_t om = othello_v6::legal_moves_v6(nP, nO);
                    if (om == 0ULL) {
                        if (othello_v6::legal_moves_v6(nO, nP) == 0ULL) {
                            op_ch_[slot][op_n++] = {-2, (int8_t)sq, 1, (int8_t)final_score(nO, nP)};
                        } else {
                            int bi = b_tot++;
                            slot_P_[slot][bi] = nO;
                            slot_O_[slot][bi] = nP;
                            op_ch_[slot][op_n++] = {(int16_t)bi, (int8_t)sq, +1, 0};
                        }
                    } else {
                        int bi = b_tot++;
                        slot_P_[slot][bi] = nP;
                        slot_O_[slot][bi] = nO;
                        op_ch_[slot][op_n++] = {(int16_t)bi, (int8_t)sq, -1, 0};
                    }
                }
            }
            stats.pref_leaves += (uint64_t)(b_tot - total);
        } else if (total > 0 && pref_cap > total) {
            pref_gen_++;
            if (pref_gen_ == 0) { std::memset(pref_dedup_gen_, 0, sizeof(pref_dedup_gen_)); pref_gen_ = 1; }
            auto dedup_insert_h = [&](uint64_t h, uint64_t bP, uint64_t bO) -> bool {
                int idx = (int)(h & 1023ULL);
                for (int probe = 0; probe < 8; ++probe) {
                    int pos = (idx + probe) & 1023;
                    if (pref_dedup_gen_[pos] != pref_gen_) {
                        pref_dedup_gen_[pos] = pref_gen_;
                        pref_dedup_P_[pos] = bP;
                        pref_dedup_O_[pos] = bO;
                        return true;
                    }
                    if (pref_dedup_P_[pos] == bP && pref_dedup_O_[pos] == bO) return false;
                }
                return false;
            };
            for (int i = 0; i < total; ++i) dedup_insert_h((uint64_t)slot_bucket_[slot][i], slot_P_[slot][i], slot_O_[slot][i]);

            if (cfg_.pref_chain > 0 && sel_t > 1) {
                // V65 (#709): Round-robin merge across threads so every thread's earliest (highest-PUCT PV)
                // lookahead prefetches enter the GPU batch before any thread's late tail prefetches!
                int max_k = 0;
                for (int t = 0; t < sel_t; ++t) max_k = std::max(max_k, (int)wbuf_[t].pref_P.size());
                for (int k = 0; k < max_k && b_tot < pref_cap; ++k) {
                    for (int t = 0; t < sel_t && b_tot < pref_cap; ++t) {
                        const auto& pP = wbuf_[t].pref_P;
                        if (k >= (int)pP.size()) continue;
                        uint64_t h = wbuf_[t].pref_H[k];
                        uint64_t bp = pP[k], bo = wbuf_[t].pref_O[k];
                        if (dedup_insert_h(h, bp, bo)) {
                            slot_P_[slot][b_tot] = bp;
                            slot_O_[slot][b_tot] = bo;
                            slot_bucket_[slot][b_tot] = (uint32_t)(h & cmask);
                            b_tot++;
                        }
                    }
                }
            } else {
                for (int t = 0; t < sel_t && b_tot < pref_cap; ++t) {
                    const auto& pP = wbuf_[t].pref_P;
                    const auto& pO = wbuf_[t].pref_O;
                    const auto& pH = wbuf_[t].pref_H;
                    int mcnt = (int)pP.size();
                    for (int k = 0; k < mcnt && b_tot < pref_cap; ++k) {
                        if (dedup_insert_h(pH[k], pP[k], pO[k])) {
                            slot_P_[slot][b_tot] = pP[k];
                            slot_O_[slot][b_tot] = pO[k];
                            slot_bucket_[slot][b_tot] = (uint32_t)(pH[k] & cmask);
                            b_tot++;
                        }
                    }
                }
            }
            // Pass 2: top up from root grandchildren (+ depth-2 great-grandchildren when pref_deep=1!)
            if (b_tot < pref_cap && root_idx_ >= 0 && (hdata[root_idx_].flags & F_EXPANDED)) {
                int32_t rfc = hdata[root_idx_].first_child;
                int rnc = (int)hdata[root_idx_].num_children;
                float pmin_eff = cfg_.pref_deep ? std::min(cfg_.prefetch_pmin, 0.015f) : cfg_.prefetch_pmin;
                for (int i = 0; i < rnc && b_tot < pref_cap; ++i) {
                    int32_t par_idx = rfc + i;
                    const HotNode& par = hdata[par_idx];
                    if (!(par.flags & F_EXPANDED) || par.first_child < 0) continue;
                    uint64_t parP = bdata[par_idx].P, parO = bdata[par_idx].O;
                    int32_t fc = par.first_child;
                    int nc = (int)par.num_children;
                    const HotNode* chs = hdata + fc;
                    for (int j = 0; j < nc && b_tot < pref_cap; ++j) {
                        int32_t sidx = fc + j;
                        const HotNode& sh = chs[j];
                        if ((sh.flags & (F_TERMINAL | F_EXACT_VAL))) continue;
                        if (!(sh.flags & F_EXPANDED) && sh.visits == 0) {
                            if (sh.prior < pmin_eff) continue;
                            if (__atomic_load_n(&qdata[sidx], __ATOMIC_RELAXED) != 0u) continue;
                            uint64_t sP, sO;
                            compute_child_board_ro(sidx, parP, parO, sP, sO);
                            uint64_t shash = hash_pos_tb(sP, sO);
                            if (cache_.probe_ptr_hash(shash, sP, sO) != nullptr) continue;
                            if (!dedup_insert_h(shash, sP, sO)) continue;
                            slot_P_[slot][b_tot] = sP;
                            slot_O_[slot][b_tot] = sO;
                            slot_bucket_[slot][b_tot] = (uint32_t)(shash & cmask);
                            b_tot++;
                        } else if (cfg_.pref_deep && (sh.flags & F_EXPANDED) && sh.first_child >= 0 && b_tot < pref_cap) {
                            uint64_t gP = bdata[sidx].P, gO = bdata[sidx].O;
                            int32_t gfc = sh.first_child;
                            int gnc = (int)sh.num_children;
                            const HotNode* gchs = hdata + gfc;
                            for (int k = 0; k < gnc && b_tot < pref_cap; ++k) {
                                int32_t ggidx = gfc + k;
                                const HotNode& ggh = gchs[k];
                                if ((ggh.flags & (F_EXPANDED | F_TERMINAL | F_EXACT_VAL)) || ggh.visits != 0) continue;
                                if (ggh.prior < pmin_eff) continue;
                                if (__atomic_load_n(&qdata[ggidx], __ATOMIC_RELAXED) != 0u) continue;
                                uint64_t ggP, ggO;
                                compute_child_board_ro(ggidx, gP, gO, ggP, ggO);
                                uint64_t gghash = hash_pos_tb(ggP, ggO);
                                if (cache_.probe_ptr_hash(gghash, ggP, ggO) != nullptr) continue;
                                if (!dedup_insert_h(gghash, ggP, ggO)) continue;
                                slot_P_[slot][b_tot] = ggP;
                                slot_O_[slot][b_tot] = ggO;
                                slot_bucket_[slot][b_tot] = (uint32_t)(gghash & cmask);
                                b_tot++;
                            }
                        }
                    }
                }
            }
            stats.pref_leaves += (uint64_t)(b_tot - total);
        }
        slot_tot_B_[slot] = b_tot;
        stats.collect_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc0).count();
        return b_tot;
    }

    void cancel_batch(int slot) {
        for (int32_t leaf : slot_leaves_[slot]) {
            queued_[leaf] = 0;
            undo_vl_atomic(leaf);
        }
        slot_leaves_[slot].clear();
        slot_leaves_p2_[slot].clear();
        slot_tot_B_[slot] = 0;
    }

    inline float apply_lq_blend(float v_nn, const LeafQuiesceResult& r) const {
        if ((r.flags & LQ_CORNER_TRAP) || std::fabs(r.swing) >= cfg_.lq_thresh) {
            float sw = std::max(-24.0f, std::min(24.0f, r.swing));
            return std::max(-64.0f, std::min(64.0f, v_nn + cfg_.lq_w * sw));
        }
        return v_nn;
    }

    // Parallel bucket-partitioned PREP_FINISH:
    //   - legal_moves + softmax + apply_move
    //   - 100% race-free parallel EvalCache store (partitioned by bucket % active_t == tid!)
    //   - 100% read-only parallel DAG TT probe!
    void worker_prep_finish(int tid, int active_t, int slot, const float* vals, const float* wins, const float* pols) {
        const auto& sl_leaves = slot_leaves_[slot];
        int B = (int)sl_leaves.size();
        const float inv_t = 1.0f / std::max(0.1f, cfg_.pol_temp);
        const uint64_t cmask = cache_.mask();
        const LeafQuiesceResult* lq_res = task_.lq_res;
        const int lq_B = task_.lq_B;

        const uint32_t* __restrict sb = slot_bucket_[slot].data();
        const uint64_t* __restrict sP = slot_P_[slot].data();
        const uint64_t* __restrict sO = slot_O_[slot].data();
        const uint8_t*  __restrict sSym = slot_sym_[slot].data();
        const bool pow2_t = ((active_t & (active_t - 1)) == 0);
        const uint64_t tmask = (uint64_t)(active_t - 1);
        auto bucket_owner = [&](uint64_t bkt) -> int {
            return pow2_t ? (int)(bkt & tmask) : (int)(bkt % (uint64_t)active_t);
        };

        // Pre-collect thread-local real indices so we can issue 2-ahead EvalCache write-prefetch & pols L1 prefetch!
        int my_real[1024];
        int n_my_real = 0;
        for (int i = 0; i < B; ++i) {
            if (bucket_owner((uint64_t)sb[i]) == tid) my_real[n_my_real++] = i;
        }
        WorkerBuf& W = wbuf_[tid];
        W.prep_sum_n = 0;

        for (int mi = 0; mi < n_my_real; ++mi) {
            if (mi + 2 < n_my_real) {
                int ni = my_real[mi + 2];
                cache_.prefetch_bucket_w((uint64_t)sb[ni]);
                __builtin_prefetch(pols + ni * 64, 0, 3);
                __builtin_prefetch(pols + ni * 64 + 16, 0, 3);
                __builtin_prefetch(pols + ni * 64 + 32, 0, 3);
                __builtin_prefetch(pols + ni * 64 + 48, 0, 3);
            }
            int i = my_real[mi];
            uint64_t bucket = (uint64_t)sb[i];
            int32_t leaf = sl_leaves[i];
            uint64_t P = sP[i], O = sO[i];

            float vi = vals[i];
            if (lq_res && i < lq_B) vi = apply_lq_blend(vi, lq_res[i]);

            uint64_t moves = othello_v6::legal_moves_v6(P, O);
            PreparedLeaf& pl = prep_buf_[i];
            pl.leaf = leaf;
            pl.is_terminal = false;
            pl.exact_disc = 0;
            pl.tt_hit = false;
            pl.has_oneply = false;
            uint8_t lfl = hot_[leaf].flags;
            queued_[leaf] = 0; // 100% race-free: sl_leaves has unique leaves!
            pl.already_exp = (lfl & F_EXPANDED) ? 1u : 0u;
            pl.already_ex  = (lfl & F_EXACT_VAL) ? 1u : 0u;

            // V11/V15 (Carbon Rank #3): Lock-free same-CCD exact solve for emp <= 7 ONLY when root_empties <= 29 (or explicit exact_leaf_6)!
            int leaf_emp = 64 - popcnt64(P | O);
            int eff_el = (cfg_.v15_endmcts && cur_root_empties_ <= 29) ? std::max(cfg_.exact_leaf_6, 7) : cfg_.exact_leaf_6;
            if (eff_el > 0 && leaf_emp <= eff_el) {
                int sc = fast_exact_le6(P, O, -64, 64, leaf_emp, false);
                pl.is_terminal = true;
                pl.exact_disc = (int8_t)sc;
                pl.n_ch = 0;
                pl.leaf_v = exact_disc_to_value_at(sc, leaf);
                if (W.prep_sum_n < 512) W.prep_sum[W.prep_sum_n++] = {(uint16_t)i, 0u, 1u};
                continue;
            }

            if (moves == 0ULL) {
                if (othello_v6::legal_moves_v6(O, P) == 0ULL) {
                    pl.is_terminal = true;
                    pl.exact_disc = (int8_t)final_score(P, O);
                    pl.n_ch = 0;
                    pl.leaf_v = exact_disc_to_value_at(pl.exact_disc, leaf);
                } else {
                    pl.n_ch = 1;
                    pl.sqs[0] = -1; pl.priors[0] = 1.0f;
                    pl.leaf_v = eval_leaf_value(vi, wins[i]);
                }
                cache_.store_bucket(bucket, P, O, 0ULL, 0, vi, wins[i], nullptr);
            } else {
                const float* lp = pols + i * 64;
                uint8_t sym = sSym[i];
                int n = 0; float max_l = -1e30f; float lgs[34];
                uint64_t m = moves;
                if (sym == 0u) {
                    while (m) {
                        int sq = ctz64(m); m &= m - 1;
                        pl.sqs[n] = (int8_t)sq;
                        float l = lp[sq]; lgs[n] = l;
                        if (l > max_l) max_l = l;
                        n++;
                    }
                } else {
                    const uint8_t* fwd = d4_fwd_lut_[sym];
                    while (m) {
                        int sq = ctz64(m); m &= m - 1;
                        pl.sqs[n] = (int8_t)sq;
                        float l = lp[fwd[sq]]; lgs[n] = l;
                        if (l > max_l) max_l = l;
                        n++;
                    }
                }
                softmax_tb_fast(lgs, n, max_l, inv_t, pl.priors);
                pl.n_ch = (int8_t)n;

                if (cfg_.oneply && op_cnt_[slot][i] == n) {
                    int off = op_off_[slot][i];
                    float u_p = eval_leaf_value(vals[i], wins[i]);
                    float dk_arr[34];
                    float q_max = -1e9f, d_max = -1e9f;
                    int best_k = 0;
                    bool all_ch_exact = true;
                    int best_ex_disc = -100;
                    for (int k = 0; k < n; ++k) {
                        const OnePlyChildRef& cr = op_ch_[slot][off + k];
                        float qk, dk;
                        if (cr.bi == -2) {
                            qk = exact_disc_to_value_at(cr.exact_disc, leaf);
                            dk = (float)cr.exact_disc;
                            pl.child_is_exact[k] = 1;
                            pl.child_exact[k] = cr.exact_disc;
                            if ((int)cr.exact_disc > best_ex_disc) best_ex_disc = (int)cr.exact_disc;
                        } else {
                            all_ch_exact = false;
                            float uc = eval_leaf_value(vals[cr.bi], wins[cr.bi]);
                            qk = (cr.sign > 0) ? uc : -uc;
                            dk = (cr.sign > 0) ? vals[cr.bi] : -vals[cr.bi];
                            pl.child_is_exact[k] = 0;
                            pl.child_exact[k] = 0;
                        }
                        pl.child_q[k] = qk;
                        dk_arr[k] = dk;
                        if (qk > q_max) { q_max = qk; best_k = k; }
                        if (dk > d_max) d_max = dk;
                    }
                    if (all_ch_exact && best_ex_disc > -100) {
                        pl.is_terminal = true;
                        pl.exact_disc = (int8_t)best_ex_disc;
                        pl.n_ch = 0;
                        pl.leaf_v = exact_disc_to_value_at(best_ex_disc, leaf);
                        cache_.store_bucket(bucket, P, O, moves, n, (float)best_ex_disc, wins[i], pl.priors);
                    } else {
                        // V22 (Carbon Bug #1 fix): Soft-Minimax q_1ply instead of prior-weighted average u_exp!
                        const float inv_tau = 1.0f / std::max(0.02f, cfg_.oneply_tau);
                        float wsum = 0.0f, q_soft = 0.0f, d_soft = 0.0f;
                        for (int k = 0; k < n; ++k) {
                            float w = fast_expf_tb((pl.child_q[k] - q_max) * inv_tau);
                            wsum += w; q_soft += w * pl.child_q[k]; d_soft += w * dk_arr[k];
                        }
                        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : (1.0f / (float)n);
                        q_soft *= inv_w; d_soft *= inv_w;
                        const float mm_w = std::max(0.0f, std::min(1.0f, cfg_.oneply_mm));
                        float q_1ply = mm_w * q_max + (1.0f - mm_w) * q_soft;
                        float d_1ply = mm_w * d_max + (1.0f - mm_w) * d_soft;
                        float lam = cfg_.oneply_lam;
                        pl.leaf_v = (1.0f - lam) * u_p + lam * q_1ply;
                        pl.oneply_best_ci = (int8_t)best_k;
                        pl.oneply_mm_val = q_max;
                        // 1-Ply Value-Verified Soft-Q Priors: softmax(log(pi0) + beta * (d_k - d_max))
                        if (cfg_.oneply_beta > 0.0f) {
                            float max_l1 = -1e30f; float l1[34];
                            for (int k = 0; k < n; ++k) {
                                float v1 = logf(fmaxf(pl.priors[k], 1e-6f)) + cfg_.oneply_beta * (dk_arr[k] - d_max);
                                l1[k] = v1;
                                if (v1 > max_l1) max_l1 = v1;
                            }
                            float s1 = 0.0f;
                            for (int k = 0; k < n; ++k) { pl.priors[k] = fast_expf_tb(l1[k] - max_l1); s1 += pl.priors[k]; }
                            float is1 = (s1 > 0.0f) ? (1.0f / s1) : (1.0f / (float)n);
                            for (int k = 0; k < n; ++k) pl.priors[k] *= is1;
                        }
                        pl.has_oneply = true;
                        float d_cache = (1.0f - lam) * vals[i] + lam * d_1ply;
                        cache_.store_bucket(bucket, P, O, moves, n, d_cache, wins[i], pl.priors);
                    }
                } else {
                    float ev = eval_leaf_value(vi, wins[i]);
                    cache_.store_bucket_ev(bucket, P, O, moves, n, ev, pl.priors);
                    pl.leaf_v = ev;
                }
            }

            if (!pl.is_terminal && cfg_.use_dag_tt) {
                float dag_v = 0.0f;
                if (cfg_.dag_exact) {
                    int dag_vis = 0; bool dag_ex = false; int8_t dag_d = 0;
                    if (dag_tt_.probe_ex(P, O, 16, dag_v, dag_vis, dag_ex, dag_d)) {
                        if (dag_ex && cfg_.use_solver && pl.leaf != root_idx_) {
                            pl.is_terminal = true;
                            pl.exact_disc = dag_d;
                            pl.leaf_v = exact_disc_to_value_at(dag_d, pl.leaf);
                        } else if (!dag_ex) {
                            float w_dag = 0.45f;
                            if (dag_vis >= 64) {
                                float t = std::min(1.0f, std::log2((float)dag_vis * (1.0f / 64.0f)) * 0.25f);
                                w_dag = 0.45f + 0.25f * t;
                            }
                            pl.leaf_v = (1.0f - w_dag) * pl.leaf_v + w_dag * dag_v;
                        }
                        pl.tt_hit = true;
                    }
                } else if (dag_tt_.probe(P, O, 16, dag_v)) {
                    pl.leaf_v = 0.55f * pl.leaf_v + 0.45f * dag_v;
                    pl.tt_hit = true;
                }
            }
            if (W.prep_sum_n < 512) {
                uint8_t sfl = (pl.is_terminal || pl.already_ex) ? 1u : 0u;
                if (pl.tt_hit) sfl |= 2u;
                uint8_t anch = (!pl.already_exp && !pl.is_terminal && !pl.already_ex && pl.n_ch > 0) ? (uint8_t)pl.n_ch : 0u;
                W.prep_sum[W.prep_sum_n++] = {(uint16_t)i, anch, sfl};
            }
        }

        if (!task_.skip_pref_in_prep) {
            worker_pref_store(tid, active_t, slot, vals, wins, pols);
        }
    }

    // Parallel bucket-partitioned speculative prefetch + cross-tree EvalCache store!
    // Runs on idle workers 1..active_t-1 IN PARALLEL with Thread 0's merge_upper_tree_batch (100% race-free)!
    void worker_pref_store(int wid, int n_workers, int slot, const float* vals, const float* wins, const float* pols) {
        if (n_workers <= 0 || wid < 0 || wid >= n_workers) return;
        const int B = (int)slot_leaves_[slot].size();
        const int B_tot = cfg_.oneply ? B : slot_tot_B_[slot];
        const float inv_t = 1.0f / std::max(0.1f, cfg_.pol_temp);
        const uint64_t cmask = cache_.mask();
        const LeafQuiesceResult* lq_res = task_.lq_res;
        const int lq_B = task_.lq_B;
        const uint32_t* __restrict sb = slot_bucket_[slot].data();
        const uint64_t* __restrict sP = slot_P_[slot].data();
        const uint64_t* __restrict sO = slot_O_[slot].data();
        const bool pow2_w = ((n_workers & (n_workers - 1)) == 0);
        const uint64_t wmask = (uint64_t)(n_workers - 1);
        auto bkt_own = [&](uint64_t bkt) -> int {
            return pow2_w ? (int)(bkt & wmask) : (int)(bkt % (uint64_t)n_workers);
        };

        if (B < B_tot) {
            int my_pref[1024];
            int n_my_pref = 0;
            for (int i = B; i < B_tot; ++i) {
                if (bkt_own((uint64_t)sb[i]) == wid) my_pref[n_my_pref++] = i;
            }
            for (int mi = 0; mi < n_my_pref; ++mi) {
                if (mi + 2 < n_my_pref) {
                    int ni = my_pref[mi + 2];
                    cache_.prefetch_bucket_w((uint64_t)sb[ni]);
                    __builtin_prefetch(pols + ni * 64, 0, 3);
                    __builtin_prefetch(pols + ni * 64 + 16, 0, 3);
                    __builtin_prefetch(pols + ni * 64 + 32, 0, 3);
                    __builtin_prefetch(pols + ni * 64 + 48, 0, 3);
                }
                int i = my_pref[mi];
                uint64_t bucket = (uint64_t)sb[i];
                uint64_t P = sP[i], O = sO[i];
                float vi = vals[i];
                if (lq_res && i < lq_B) vi = apply_lq_blend(vi, lq_res[i]);
                uint64_t moves = othello_v6::legal_moves_v6(P, O);
                float ev = eval_leaf_value(vi, wins[i]);
                if (moves == 0ULL) {
                    cache_.store_bucket_ev(bucket, P, O, 0ULL, 0, ev, nullptr);
                } else {
                    const float* lp = pols + i * 64;
                    int n = 0; float max_l = -1e30f; float lgs[34]; float prs[34];
                    uint64_t m = moves;
                    while (m) {
                        int sq = ctz64(m); m &= m - 1;
                        float l = lp[sq]; lgs[n++] = l;
                        if (l > max_l) max_l = l;
                    }
                    softmax_tb_fast(lgs, n, max_l, inv_t, prs);
                    cache_.store_bucket_ev(bucket, P, O, moves, n, ev, prs);
                }
            }
        }

        // V23b Zero-Atomic Cross-Tree EvalCache Mirroring
        if (task_.xc.B > 0) {
            const int xB = task_.xc.B;
            const uint64_t* __restrict xP   = task_.xc.P;
            const uint64_t* __restrict xO   = task_.xc.O;
            const uint8_t*  __restrict xS   = task_.xc.sym;
            const float*    __restrict xV   = task_.xc.vals;
            const float*    __restrict xW   = task_.xc.wins;
            const float*    __restrict xPol = task_.xc.pols;
            for (int i = 0; i < xB; ++i) {
                uint64_t P = xP[i], O = xO[i];
                uint64_t bucket = hash_pos_tb(P, O) & cmask;
                if (bkt_own(bucket) != wid) continue;
                uint64_t moves = othello_v6::legal_moves_v6(P, O);
                float ev = eval_leaf_value(xV[i], xW[i]);
                if (moves == 0ULL) {
                    cache_.store_bucket_ev(bucket, P, O, 0ULL, 0, ev, nullptr);
                } else {
                    const float* lp = xPol + (size_t)i * 64;
                    const uint8_t* fwd = d4_fwd_lut_[xS ? xS[i] : 0];
                    int n = 0; float max_l = -1e30f; float lgs[34]; float prs[34];
                    uint64_t m = moves;
                    while (m) {
                        int sq = ctz64(m); m &= m - 1;
                        float l = lp[fwd[sq]]; lgs[n++] = l;
                        if (l > max_l) max_l = l;
                    }
                    softmax_tb_fast(lgs, n, max_l, inv_t, prs);
                    cache_.store_bucket_ev(bucket, P, O, moves, n, ev, prs);
                }
            }
        }
    }

    // Unified child initialization (2x 128-bit SSE stores/child in fast path, zero partial-store stalls!)
    inline void init_expanded_children(int32_t leaf, int32_t first, const PreparedLeaf& pl, bool skip_zero_inf_q = false) {
        HotNode* __restrict hdata = hot_.data();
        ColdBoard* __restrict bdata = boards_.data();
        ColdMeta* __restrict mdata = meta_.data();
        const int n = (int)pl.n_ch;
        if (!skip_zero_inf_q) {
            std::memset(in_flight_.data() + first, 0, (size_t)n * sizeof(int32_t));
            std::memset(queued_.data() + first, 0, (size_t)n);
        }
        const bool do_seed = (pl.has_oneply && cfg_.oneply_seed);
        bool any_exact_win = false;
        if (!do_seed) {
#if defined(__SSE2__)
            HotNode hi_tmpl{};
            hi_tmpl.first_child = -1;
            hi_tmpl.parent = leaf;
            hi_tmpl.best_mm_ci = -1;
            const __m128i v_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&hi_tmpl.first_child));
            for (int k = 0; k < n; ++k) {
                int32_t cidx = first + k;
                float* dst = reinterpret_cast<float*>(&hdata[cidx]);
                _mm_store_ps(dst, _mm_set_ps(pl.priors[k], 0.0f, 0.0f, 0.0f));
                _mm_store_si128(reinterpret_cast<__m128i*>(dst + 4), v_hi);
                mdata[cidx] = ColdMeta{pl.sqs[k], 0};
            }
#else
            for (int k = 0; k < n; ++k) {
                int32_t cidx = first + k;
                HotNode& ch = hdata[cidx];
                ch.visits = 0; ch.w_sum = 0.0f; ch.mm_val = 0.0f; ch.flags = 0u;
                ch.raw_v_q = 0; ch.w2_sum = 0.0f;
                ch.prior = pl.priors[k]; ch.first_child = -1; ch.parent = leaf;
                ch.num_children = 0; ch.best_mm_ci = -1;
                mdata[cidx] = ColdMeta{pl.sqs[k], 0};
            }
#endif
        } else {
            for (int k = 0; k < n; ++k) {
                int32_t cidx = first + k;
                HotNode& ch = hdata[cidx];
                ch.first_child = -1;
                ch.visits = 1;
                ch.w_sum = -pl.child_q[k];
                ch.mm_val = -pl.child_q[k];
                ch.w2_sum = ch.w_sum * ch.w_sum;
                ch.raw_v_q = encode_raw_v_q7(ch.w_sum);
                if (pl.child_is_exact[k]) {
                    int8_t opp_d = (int8_t)(-pl.child_exact[k]);
                    ch.flags = (uint8_t)(F_EXPANDED | F_TERMINAL | F_EXACT_VAL | ((opp_d > 0) ? F_EXACT_WIN : 0u));
                    mdata[cidx].exact_disc = opp_d;
                    if (pl.child_exact[k] > 0) any_exact_win = true;
                } else {
                    ch.flags = 0u;
                    mdata[cidx].exact_disc = 0;
                }
                bdata[cidx].P = 0ULL;
                bdata[cidx].O = 0ULL;
                ch.prior = pl.priors[k];
                ch.parent = leaf;
                ch.num_children = 0;
                ch.best_mm_ci = -1;
                mdata[cidx].move = pl.sqs[k];
            }
        }
        HotNode& par = hdata[leaf];
        par.first_child = first;
        par.num_children = (uint8_t)n;
        par.flags |= F_EXPANDED;
        if (do_seed) {
            par.flags |= F_ONEPLY_SEEDED;
            if (any_exact_win) par.flags |= F_EXACT_WIN;
            par.best_mm_ci = pl.oneply_best_ci;
            par.mm_val = pl.oneply_mm_val;
        }
    }

    void parallel_finish_batch(int slot, int active_t, const float* vals, const float* wins, const float* pols,
                               TurboMctsStatsV5& stats, const XCacheSlice* xc = nullptr,
                               const LeafQuiesceResult* lq_res = nullptr, int lq_B = 0) {
        auto tf0 = std::chrono::steady_clock::now();
        int B = (int)slot_leaves_[slot].size();
        if (B <= 0) return;

        const bool use_par_ins = (cfg_.fast_mcts >= 2 && active_t > 1 && cfg_.mm_mode == 0 && cfg_.leaf_solve_depth == 0);
        const bool defer_pref = (use_par_ins && ((!cfg_.oneply && slot_tot_B_[slot] > B) || (xc && xc->B > 0)));
        ParallelTask tk;
        tk.kind = JobKind::PREP_FINISH; tk.active_t = active_t; tk.slot = slot;
        tk.vals = vals; tk.wins = wins; tk.pols = pols;
        if (xc && xc->B > 0) tk.xc = *xc;
        tk.lq_res = lq_res;
        tk.lq_B = lq_B;
        tk.skip_pref_in_prep = defer_pref;
        dispatch_parallel(tk);
        auto tp1 = std::chrono::steady_clock::now();
        stats.prep_us += std::chrono::duration<double, std::micro>(tp1 - tf0).count();

        // Ultra-lean sequential flat-arena insert + O(1) minimax backup!
        // Zero EvalCache writes, zero DAG TT probes, zero vector reallocs!
        HotNode* __restrict hdata = hot_.data();
        ColdBoard* __restrict bdata = boards_.data();
        ColdMeta* __restrict mdata = meta_.data();

        // V19/V41 FAST_MCTS>=2: Dynamic Balanced Subtree-Sharded Parallel Expand & Backup + Coalesced Upper Merge!
        if (use_par_ins) {
            for (int t = 0; t < active_t; ++t) { par_buckets_[t].items.clear(); par_buckets_[t].alloc_lo = 0; par_buckets_[t].alloc_hi = 0; }
            int bucket_load[MAX_THREADS] = {0};
            shard_gen_++;
            if (shard_gen_ == 0u) { std::memset(shard_gen_tab_, 0, sizeof(shard_gen_tab_)); shard_gen_ = 1u; }
            auto assign_shard_owner = [&](int32_t anc) -> int {
                uint32_t h = ((uint32_t)anc * 2654435761u) >> 23;
                for (int p = 0; p < 16; ++p) {
                    int pos = (int)((h + (uint32_t)p) & 511u);
                    if (shard_gen_tab_[pos] != shard_gen_) {
                        int best_t = 0;
                        for (int tt = 1; tt < active_t; ++tt) {
                            if (bucket_load[tt] < bucket_load[best_t]) best_t = tt;
                        }
                        shard_gen_tab_[pos] = shard_gen_;
                        shard_key_[pos] = anc;
                        shard_owner_[pos] = (uint8_t)best_t;
                        bucket_load[best_t]++;
                        return best_t;
                    }
                    if (shard_key_[pos] == anc) {
                        int own = (int)shard_owner_[pos];
                        bucket_load[own]++;
                        return own;
                    }
                }
                int own = (int)((uint32_t)anc % (uint32_t)active_t);
                bucket_load[own]++;
                return own;
            };
            int par_total = 0;
            const auto& sl_leaves = slot_leaves_[slot];
            const auto& sl_p2 = slot_leaves_p2_[slot];
            const int sl_p2_sz = (int)sl_p2.size();
            for (int t = 0; t < active_t; ++t) {
                const PrepSum* ps = wbuf_[t].prep_sum;
                const int n_ps = wbuf_[t].prep_sum_n;
                for (int k = 0; k < n_ps; ++k) {
                    int i = (int)ps[k].idx;
                    uint8_t sfl = ps[k].flags;
                    if (sfl & 2u) stats.tt_hits++;
                    int32_t leaf = sl_leaves[i];
                    int32_t p2 = (i < sl_p2_sz) ? sl_p2[i] : -1;
                    if (p2 >= 0 && !(sfl & 1u)) {
                        int32_t fc_nch = (ps[k].alloc_nch > 0) ? (int32_t)ps[k].alloc_nch : -1;
                        int own = assign_shard_owner(p2);
                        par_buckets_[own].items.push_back({leaf, p2, fc_nch, i, nullptr, 0.0f, 0.0f, 0, 1, 0, 0});
                        par_total++;
                    } else {
                        const PreparedLeaf& pl = prep_buf_[i];
                        if (!(hdata[leaf].flags & F_EXPANDED)) {
                            if (pl.is_terminal) {
                                mark_exact(leaf, pl.exact_disc, true);
                            } else if (nodes_size_ + pl.n_ch < arena_cap_) {
                                int32_t first = nodes_size_;
                                nodes_size_ += pl.n_ch;
                                init_expanded_children(leaf, first, pl);
                            }
                        }
                        int d = backup_path(leaf, pl.leaf_v, true);
                        stats.leaf_depth_sum += (uint64_t)d; stats.leaf_depth_cnt++;
                    }
                }
            }
            if (par_total > 0) {
                // V20 Zero-False-Sharing Per-Bucket 32-node (64B) Arena Allocation (0 prep_buf_ reads on Thread 0!)
                for (int t = 0; t < active_t; ++t) {
                    if (par_buckets_[t].items.empty()) continue;
                    int32_t aligned = (nodes_size_ + 31) & ~31;
                    if (aligned + 64 < arena_cap_) nodes_size_ = aligned;
                    int32_t lo = nodes_size_;
                    for (auto& it : par_buckets_[t].items) {
                        int32_t n_ch = it.first_child;
                        if (n_ch > 0 && nodes_size_ + n_ch < arena_cap_) {
                            it.first_child = nodes_size_;
                            nodes_size_ += n_ch;
                        } else {
                            it.first_child = -1;
                        }
                    }
                    par_buckets_[t].alloc_lo = lo;
                    par_buckets_[t].alloc_hi = nodes_size_;
                }
                ParallelTask ptk;
                ptk.kind = JobKind::PAR_INS; ptk.active_t = active_t;
                dispatch_parallel(ptk);
                const bool want_ccd1 = (cfg_.ccd1_leaf_depth > 0 && ccd1_active_.load(std::memory_order_relaxed));
                if (defer_pref) {
                    ParallelTask mtk = tk;
                    mtk.kind = JobKind::MERGE_AND_PREF;
                    mtk.stats_ptr = &stats;
                    mtk.want_ccd1 = want_ccd1;
                    mtk.do_merge = true;
                    dispatch_parallel(mtk);
                } else {
                    merge_upper_tree_batch(active_t, stats, false, want_ccd1);
                }
            } else if (defer_pref) {
                ParallelTask mtk = tk;
                mtk.kind = JobKind::MERGE_AND_PREF;
                mtk.stats_ptr = &stats;
                mtk.want_ccd1 = false;
                mtk.do_merge = false;
                dispatch_parallel(mtk);
            }
            stats.nodes += (uint64_t)B;
            slot_leaves_[slot].clear();
            slot_leaves_p2_[slot].clear();
            auto tf1 = std::chrono::steady_clock::now();
            stats.ins_us += std::chrono::duration<double, std::micro>(tf1 - tp1).count();
            stats.finish_us += std::chrono::duration<double, std::micro>(tf1 - tf0).count();
            return;
        }

        int leaf_solves_this_batch = 0;
        for (int i = 0; i < B; ++i) {
            const PreparedLeaf& pl = prep_buf_[i];
            int32_t leaf = pl.leaf;
            queued_[leaf] = 0;
            float leaf_v = pl.leaf_v;
            if (!(hdata[leaf].flags & F_EXPANDED)) {
                if (pl.is_terminal) {
                    mark_exact(leaf, pl.exact_disc, true);
                } else if (cfg_.use_solver && cfg_.leaf_solve_depth > 0 && leaf_solves_this_batch < 8 &&
                           (64 - popcnt64(bdata[leaf].P | bdata[leaf].O)) <= cfg_.leaf_solve_depth) {
                    int ex_sc = 0, ex_mv = -1;
                    if (solver_.solve_shallow_exact(bdata[leaf].P, bdata[leaf].O, ex_sc, ex_mv, 0.04)) {
                        mark_exact(leaf, (int8_t)ex_sc, true);
                        leaf_v = exact_disc_to_value_at(ex_sc, leaf);
                        leaf_solves_this_batch++;
                    } else if (nodes_size_ + pl.n_ch < arena_cap_) {
                        int32_t first = nodes_size_;
                        nodes_size_ += pl.n_ch;
                        init_expanded_children(leaf, first, pl);
                    }
                } else if (nodes_size_ + pl.n_ch < arena_cap_) {
                    int32_t first = nodes_size_;
                    nodes_size_ += pl.n_ch;
                    init_expanded_children(leaf, first, pl);
                }
            }
            if (pl.tt_hit) stats.tt_hits++;
            int d = backup_path(leaf, leaf_v, true);
            stats.leaf_depth_sum += (uint64_t)d; stats.leaf_depth_cnt++;
            // V10 Step 2B: Enqueue newly expanded emp <= ccd1_leaf_depth leaves to idle CCD1 exact-solver daemon (0.02 us!)
            if (cfg_.ccd1_leaf_depth > 0 && ccd1_active_.load(std::memory_order_relaxed) &&
                !(hdata[leaf].flags & F_EXACT_VAL)) {
                int lemp = 64 - popcnt64(bdata[leaf].P | bdata[leaf].O);
                if (lemp <= cfg_.ccd1_leaf_depth && lemp >= 5) {
                    push_ccd1_req(leaf, bdata[leaf].P, bdata[leaf].O);
                }
            }
        }
        stats.nodes += (uint64_t)B;
        slot_leaves_[slot].clear();
        slot_leaves_p2_[slot].clear();
        auto tf1 = std::chrono::steady_clock::now();
        stats.ins_us += std::chrono::duration<double, std::micro>(tf1 - tp1).count();
        stats.finish_us += std::chrono::duration<double, std::micro>(tf1 - tf0).count();
    }

    template <typename GpuEval>
    void submit_gpu(GpuEval& gpu, int slot, int B) {
        BoardInputV5* hb = gpu.host_boards_ptr(slot);
        if (cfg_.use_d4_leaf_rand) {
            const auto& sl_leaves = slot_leaves_[slot];
            int n_real = (int)sl_leaves.size();
            for (int i = 0; i < B; ++i) {
                uint64_t P = slot_P_[slot][i], O = slot_O_[slot][i];
                uint8_t sym = (i < n_real)
                              ? (uint8_t)((hash_pos_tb(P, O) ^ ((uint64_t)sl_leaves[i] * 0x9E3779B97F4A7C15ULL)) & 7ULL)
                              : 0;
                slot_sym_[slot][i] = sym;
                hb[i].P = (sym == 0) ? P : d4_transform_bb_v5(P, sym);
                hb[i].O = (sym == 0) ? O : d4_transform_bb_v5(O, sym);
            }
        } else {
            for (int i = 0; i < B; ++i) {
                slot_sym_[slot][i] = 0;
                hb[i].P = slot_P_[slot][i];
                hb[i].O = slot_O_[slot][i];
            }
        }
        if (cfg_.oneply) {
            gpu.submit_batch_mixed(slot, (int)slot_leaves_[slot].size(), B);
        } else {
            gpu.submit_batch(slot, B, true);
        }
    }

    // V23 Dual-Tree GPU Batch Packer: Tree 0 (CCD0) [0..B0-1] + Tree 1 (CCD1) [B0..B0+B1-1] -> ONE B=256 launch!
    template <typename GpuEval>
    void submit_gpu_dual(GpuEval& gpu, int slot, int B0, int B1) {
        BoardInputV5* hb = gpu.host_boards_ptr(slot);
        auto pack_tree = [&](TurboMctsEngineV5& tr, int B, int dst_off) {
            if (B <= 0) return;
            if (tr.cfg_.use_d4_leaf_rand) {
                const auto& sl_leaves = tr.slot_leaves_[slot];
                int n_real = (int)sl_leaves.size();
                for (int i = 0; i < B; ++i) {
                    uint64_t P = tr.slot_P_[slot][i], O = tr.slot_O_[slot][i];
                    uint8_t sym = (i < n_real)
                                  ? (uint8_t)((hash_pos_tb(P, O) ^ ((uint64_t)sl_leaves[i] * 0x9E3779B97F4A7C15ULL)) & 7ULL)
                                  : 0;
                    tr.slot_sym_[slot][i] = sym;
                    hb[dst_off + i].P = (sym == 0) ? P : d4_transform_bb_v5(P, sym);
                    hb[dst_off + i].O = (sym == 0) ? O : d4_transform_bb_v5(O, sym);
                }
            } else {
                for (int i = 0; i < B; ++i) {
                    tr.slot_sym_[slot][i] = 0;
                    hb[dst_off + i].P = tr.slot_P_[slot][i];
                    hb[dst_off + i].O = tr.slot_O_[slot][i];
                }
            }
        };
        pack_tree(*this, B0, 0);
        if (peer_tree_ && B1 > 0) pack_tree(*peer_tree_, B1, B0);
        gpu.submit_batch(slot, B0 + B1, true);
    }

    // V11 Phase 2: GPU-Seeded Top-K-Ply NeuralHintTT (0.7..1.4ms across 64/64 CUs -> 2x-4x faster & sharper 16T YBWC!)
    template <typename GpuEval>
    bool gpu_seed_neural_hints(uint64_t P, uint64_t O, int empties, GpuEval& gpu, int max_plies, double max_ms, bool preserve_existing = false) {
        auto ts0 = std::chrono::steady_clock::now();
        if (!preserve_existing) solver_.clear_neural_hints();
        const int max_b = std::min(512, gpu.max_batch());
        struct NodeB { uint64_t P, O; };
        std::vector<NodeB> cur, nxt;
        cur.reserve(512); nxt.reserve(1024);
        cur.push_back({P, O});
        static constexpr int BEAM_W[6] = {16, 8, 4, 2, 2, 1};
        int inserted = 0;

        for (int ply = 0; ply < max_plies && !cur.empty(); ++ply) {
            if (ply > 0 && elapsed_since_ms(ts0) >= max_ms) break;
            int B = std::min((int)cur.size(), max_b);
            BoardInputV5* hb = gpu.host_boards_ptr(0);
            for (int i = 0; i < B; ++i) hb[i] = {cur[i].P, cur[i].O};
            gpu.submit_batch(0, B, true);
            gpu.wait_batch(0);
            const float* vals = gpu.host_values_ptr(0);
            const float* pols = gpu.host_policies_ptr(0);

            nxt.clear();
            int bw = BEAM_W[std::min(ply, 5)];
            bool do_expand = (ply + 1 < max_plies) && (empties - ply - 1 >= 15);
            for (int i = 0; i < B; ++i) {
                uint64_t bP = cur[i].P, bO = cur[i].O;
                uint64_t mv = othello_v6::legal_moves_v6(bP, bO);
                if (!mv) {
                    if (do_expand && othello_v6::legal_moves_v6(bO, bP) != 0ULL &&
                        !solver_.has_neural_hint(bO, bP) && (int)nxt.size() < max_b) {
                        nxt.push_back({bO, bP});
                    }
                    continue;
                }
                const float* lp = pols + (size_t)i * 64;
                int sqs[32]; float lgs[32]; int n = 0;
                uint64_t m = mv;
                while (m) { int sq = ctz64(m); m &= m - 1; sqs[n] = sq; lgs[n] = lp[sq]; n++; }
                int top_k = std::min(n, std::max(2, do_expand ? bw : 2));
                for (int k = 0; k < top_k; ++k) {
                    int bi = k;
                    for (int j = k + 1; j < n; ++j) if (lgs[j] > lgs[bi]) bi = j;
                    if (bi != k) { std::swap(sqs[k], sqs[bi]); std::swap(lgs[k], lgs[bi]); }
                }
                int b1 = (n >= 1) ? sqs[0] : -1;
                int b2 = (n >= 2) ? sqs[1] : -1;
                // Preserve crisp 8x D4-TTA ply-0+1 hints when preserve_existing is true!
                if (!preserve_existing || ply >= 2 || !solver_.has_neural_hint(bP, bO)) {
                    solver_.insert_neural_hint(bP, bO, vals[i], b1, b2);
                    inserted++;
                }
                if (do_expand) {
                    int push_k = std::min(n, bw);
                    for (int k = 0; k < push_k && (int)nxt.size() < max_b; ++k) {
                        uint64_t fl = calc_flip_v9(bP, bO, sqs[k]);
                        uint64_t nP = bO ^ fl, nO = bP | fl | (1ULL << sqs[k]);
                        if (!solver_.has_neural_hint(nP, nO)) {
                            nxt.push_back({nP, nO});
                        }
                    }
                }
            }
            cur.swap(nxt);
        }
        if (inserted > 0) {
            solver_.set_neural_hints_active(true);
            return true;
        }
        return false;
    }

    // H7.2 Free 8x D4-TTA Root + Ply-1 Seeding (ONE ~70us GPU batch!)
    template <typename GpuEval>
    void seed_root_d4_tta8(uint64_t P, uint64_t O, GpuEval& gpu, TurboMctsStatsV5& stats) {
        auto tb0 = std::chrono::steady_clock::now();
        int max_b = std::min(512, gpu.max_batch());
        uint64_t moves = legal_moves(P, O);
        uint64_t child_P[34], child_O[34]; int K = 0; uint64_t m = moves;
        while (m) { int sq = ctz64(m); m &= m - 1; apply_move(P, O, sq, child_P[K], child_O[K]); K++; }
        int K_tta = std::min(K, (max_b / 8) - 1);
        int B = (1 + K_tta) * 8;
        BoardInputV5* hb = gpu.host_boards_ptr(0);
        for (int sym = 0; sym < 8; ++sym) {
            hb[sym] = {d4_transform_bb_v5(P, sym), d4_transform_bb_v5(O, sym)};
        }
        for (int i = 0; i < K_tta; ++i) {
            for (int sym = 0; sym < 8; ++sym) {
                hb[(1 + i) * 8 + sym] = {d4_transform_bb_v5(child_P[i], sym), d4_transform_bb_v5(child_O[i], sym)};
            }
        }
        gpu.submit_batch(0, B, true);
        gpu.wait_batch(0);
        const float* vals = gpu.host_values_ptr(0);
        const float* wins = gpu.host_wins_ptr(0);
        const float* pols = gpu.host_policies_ptr(0);
        stats.gpu_batches++; stats.nodes += (uint64_t)(1 + K_tta);
        double dt = elapsed_since_ms(tb0);
        est_batch_ms_ = std::max(0.04, std::min(0.45, 0.70 * est_batch_ms_ + 0.30 * dt));

        auto avg_tta = [&](int group_idx, float& out_v, float& out_w, float out_p[64]) {
            float sv = 0.0f, sw = 0.0f;
            std::memset(out_p, 0, 64 * sizeof(float));
            int base = group_idx * 8;
            for (int sym = 0; sym < 8; ++sym) {
                sv += vals[base + sym];
                sw += wins[base + sym];
                const float* lp = pols + (size_t)(base + sym) * 64;
                const uint8_t* fwd = d4_fwd_lut_[sym];
                for (int sq = 0; sq < 64; ++sq) out_p[sq] += lp[fwd[sq]];
            }
            out_v = sv * 0.125f;
            out_w = sw * 0.125f;
            for (int sq = 0; sq < 64; ++sq) out_p[sq] *= 0.125f;
        };

        float rv, rw, rp[64], tmp_p[34]; int tmp_n = 0;
        avg_tta(0, rv, rw, rp);
        uint64_t lm0 = expand_node_eager(root_idx_, rp, tmp_p, tmp_n);
        cache_.store_bucket(hash_pos_tb(P, O) & cache_.mask(), P, O, lm0, tmp_n, rv, rw, tmp_p);
        float v0 = (hot_[root_idx_].flags & F_EXACT_VAL)
                   ? exact_disc_to_value_at(meta_[root_idx_].exact_disc, root_idx_)
                   : eval_leaf_value(rv, rw);
        backup_path(root_idx_, v0, false);

        int32_t fc = hot_[root_idx_].first_child;
        if (fc < 0 || hot_[root_idx_].num_children != K) return;
        for (int i = 0; i < K_tta; ++i) {
            int32_t cidx = fc + i;
            float cv, cw, cp[64];
            avg_tta(1 + i, cv, cw, cp);
            uint64_t lmc = expand_node_eager(cidx, cp, tmp_p, tmp_n);
            cache_.store_bucket(hash_pos_tb(child_P[i], child_O[i]) & cache_.mask(), child_P[i], child_O[i], lmc, tmp_n, cv, cw, tmp_p);
            float vc = (hot_[cidx].flags & F_EXACT_VAL)
                       ? exact_disc_to_value_at(meta_[cidx].exact_disc, cidx)
                       : eval_leaf_value(cv, cw);
            backup_path(cidx, vc, false);
        }
    }

    // Refresh reused root + ply-1 priors with 8x D4-TTA (1 ~70us GPU batch!)
    template <typename GpuEval>
    void refresh_root_d4_tta8(uint64_t P, uint64_t O, GpuEval& gpu, TurboMctsStatsV5& stats) {
        HotNode& r = hot_[root_idx_];
        int K = (int)r.num_children;
        if (K <= 0 || r.first_child < 0) return;
        int max_b = std::min(512, gpu.max_batch());
        int K_tta = std::min(K, (max_b / 8) - 1);
        int B = (1 + K_tta) * 8;
        BoardInputV5* hb = gpu.host_boards_ptr(0);
        for (int sym = 0; sym < 8; ++sym) {
            hb[sym] = {d4_transform_bb_v5(P, sym), d4_transform_bb_v5(O, sym)};
        }
        int32_t fc = r.first_child;
        for (int i = 0; i < K_tta; ++i) {
            uint64_t cP, cO;
            materialize_leaf_board(fc + i, cP, cO); // V9 fix: materialize lazy child boards!
            for (int sym = 0; sym < 8; ++sym) {
                hb[(1 + i) * 8 + sym] = {d4_transform_bb_v5(cP, sym), d4_transform_bb_v5(cO, sym)};
            }
        }
        gpu.submit_batch(0, B, true);
        gpu.wait_batch(0);
        const float* vals = gpu.host_values_ptr(0);
        const float* wins = gpu.host_wins_ptr(0);
        const float* pols = gpu.host_policies_ptr(0);
        stats.gpu_batches++;

        const float inv_t = 1.0f / std::max(0.1f, cfg_.pol_temp);
        auto update_priors = [&](int32_t nidx, int group_idx) {
            HotNode& nd = hot_[nidx];
            float sv = 0.0f, sw = 0.0f, avg_p[64] = {0};
            int base = group_idx * 8;
            for (int sym = 0; sym < 8; ++sym) {
                sv += vals[base + sym]; sw += wins[base + sym];
                const float* lp = pols + (size_t)(base + sym) * 64;
                const uint8_t* fwd = d4_fwd_lut_[sym];
                for (int sq = 0; sq < 64; ++sq) avg_p[sq] += lp[fwd[sq]];
            }
            sv *= 0.125f; sw *= 0.125f;
            for (int sq = 0; sq < 64; ++sq) avg_p[sq] *= 0.125f;
            if (!(nd.flags & F_EXPANDED)) {
                if (!(nd.flags & F_EXACT_VAL) && nodes_size_ + 36 < arena_cap_) {
                    float tmp_p[34]; int tmp_n = 0;
                    uint64_t lmc = expand_node_eager(nidx, avg_p, tmp_p, tmp_n);
                    uint64_t nP = boards_[nidx].P, nO = boards_[nidx].O;
                    cache_.store_bucket(hash_pos_tb(nP, nO) & cache_.mask(), nP, nO, lmc, tmp_n, sv, sw, tmp_p);
                    float vc = (hot_[nidx].flags & F_EXACT_VAL)
                               ? exact_disc_to_value_at(meta_[nidx].exact_disc, nidx)
                               : eval_leaf_value(sv, sw);
                    backup_path(nidx, vc, false);
                    stats.nodes++;
                }
                return;
            }
            if (nd.num_children <= 0 || nd.first_child < 0) return;
            int nc = (int)nd.num_children;
            float lgs[34], prs[34], max_l = -1e30f;
            bool is_pass = (nc == 1 && meta_[nd.first_child].move < 0);
            if (is_pass) return;
            for (int k = 0; k < nc; ++k) {
                int sq = meta_[nd.first_child + k].move;
                float l = (sq >= 0 && sq < 64) ? avg_p[sq] : -10.0f;
                lgs[k] = l; if (l > max_l) max_l = l;
            }
            float sum_e = 0.0f;
            for (int k = 0; k < nc; ++k) { prs[k] = fast_expf_tb((lgs[k] - max_l) * inv_t); sum_e += prs[k]; }
            float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / (float)nc);
            for (int k = 0; k < nc; ++k) {
                prs[k] *= inv_s;
                hot_[nd.first_child + k].prior = prs[k];
            }
            uint64_t nP = boards_[nidx].P, nO = boards_[nidx].O;
            cache_.store_bucket(hash_pos_tb(nP, nO) & cache_.mask(), nP, nO, legal_moves(nP, nO), nc, sv, sw, prs);
            if (nidx != root_idx_ && nd.visits < 4 && !(nd.flags & F_EXACT_VAL)) {
                backup_path(nidx, eval_leaf_value(sv, sw), false);
                stats.nodes++;
            }
        };

        update_priors(root_idx_, 0);
        for (int i = 0; i < K_tta; ++i) update_priors(fc + i, 1 + i);
    }

    template <typename GpuEval>
    void seed_root_2ply_bfs(uint64_t P, uint64_t O, GpuEval& gpu, TurboMctsStatsV5& stats) {
        auto tb0 = std::chrono::steady_clock::now();
        int max_b = std::min(512, gpu.max_batch());
        uint64_t moves = legal_moves(P, O);
        uint64_t child_P[34], child_O[34]; int K = 0; uint64_t m = moves;
        while (m) { int sq = ctz64(m); m &= m - 1; apply_move(P, O, sq, child_P[K], child_O[K]); K++; }

        int B = 0;
        slot_P_[0][B] = P; slot_O_[0][B] = O; B++;
        for (int i = 0; i < K && B < max_b; ++i) { slot_P_[0][B] = child_P[i]; slot_O_[0][B] = child_O[i]; B++; }
        struct GCRef { int ci; int gi; int bi; };
        GCRef gc_refs[512]; int n_gc = 0;
        uint64_t cmask[34]; int ccur[34]; bool cpass[34];
        for (int i = 0; i < K; ++i) {
            cmask[i] = legal_moves(child_P[i], child_O[i]); ccur[i] = 0;
            cpass[i] = (cmask[i] == 0ULL && legal_moves(child_O[i], child_P[i]) != 0ULL);
        }
        bool prog = true;
        while (prog && B < max_b && n_gc < 512) {
            prog = false;
            for (int i = 0; i < K && B < max_b && n_gc < 512; ++i) {
                if (cmask[i]) {
                    int gsq = ctz64(cmask[i]); cmask[i] &= cmask[i] - 1;
                    uint64_t gP, gO; apply_move(child_P[i], child_O[i], gsq, gP, gO);
                    int bi = B++; slot_P_[0][bi] = gP; slot_O_[0][bi] = gO;
                    gc_refs[n_gc++] = {i, ccur[i]++, bi}; prog = true;
                } else if (cpass[i] && ccur[i] == 0) {
                    int bi = B++; slot_P_[0][bi] = child_O[i]; slot_O_[0][bi] = child_P[i];
                    gc_refs[n_gc++] = {i, 0, bi}; ccur[i] = 1; prog = true;
                }
            }
        }
        BoardInputV5* hb = gpu.host_boards_ptr(0);
        for (int i = 0; i < B; ++i) hb[i] = {slot_P_[0][i], slot_O_[0][i]};
        gpu.submit_batch(0, B, true);
        gpu.wait_batch(0);
        const float* vals = gpu.host_values_ptr(0);
        const float* wins = gpu.host_wins_ptr(0);
        const float* pols = gpu.host_policies_ptr(0);

        double dt = elapsed_since_ms(tb0);
        est_batch_ms_ = std::max(0.04, std::min(0.45, 0.70 * est_batch_ms_ + 0.30 * dt));
        stats.gpu_batches++; stats.nodes += (uint64_t)B;

        float tmp_p[34]; int tmp_n = 0;
        uint64_t lm0 = expand_node_eager(root_idx_, pols, tmp_p, tmp_n);
        cache_.store_bucket(hash_pos_tb(P, O) & cache_.mask(), P, O, lm0, tmp_n, vals[0], wins[0], tmp_p);
        float v0 = (hot_[root_idx_].flags & F_EXACT_VAL)
                   ? exact_disc_to_value_at(meta_[root_idx_].exact_disc, root_idx_)
                   : eval_leaf_value(vals[0], wins[0]);
        backup_path(root_idx_, v0, false);

        int32_t fc = hot_[root_idx_].first_child;
        if (fc < 0 || hot_[root_idx_].num_children != K) return;
        float c1v[34], cmm[34]; int cgc[34];
        for (int i = 0; i < K; ++i) {
            int32_t cidx = fc + i;
            uint64_t lmc = expand_node_eager(cidx, pols + (1 + i) * 64, tmp_p, tmp_n);
            cache_.store_bucket(hash_pos_tb(child_P[i], child_O[i]) & cache_.mask(), child_P[i], child_O[i], lmc, tmp_n, vals[1 + i], wins[1 + i], tmp_p);
            c1v[i] = (hot_[cidx].flags & F_EXACT_VAL)
                     ? exact_disc_to_value_at(meta_[cidx].exact_disc, cidx)
                     : eval_leaf_value(vals[1 + i], wins[1 + i]);
            cmm[i] = -1e9f; cgc[i] = 0;
        }
        for (int g = 0; g < n_gc; ++g) {
            const auto& gr = gc_refs[g];
            int32_t cidx = fc + gr.ci;
            int32_t gfc = hot_[cidx].first_child;
            if (gfc < 0 || gr.gi >= (int)hot_[cidx].num_children) continue;
            int32_t gcidx = gfc + gr.gi;
            expand_node_eager(gcidx, pols + gr.bi * 64, tmp_p, tmp_n);
            float vg = (hot_[gcidx].flags & F_EXACT_VAL)
                       ? exact_disc_to_value_at(meta_[gcidx].exact_disc, gcidx)
                       : eval_leaf_value(vals[gr.bi], wins[gr.bi]);
            hot_[gcidx].visits = 1; hot_[gcidx].w_sum = vg; hot_[gcidx].mm_val = vg;
            float opp_v = -vg;
            if (opp_v > cmm[gr.ci]) cmm[gr.ci] = opp_v;
            cgc[gr.ci]++;
        }
        for (int i = 0; i < K; ++i) {
            int32_t cidx = fc + i;
            float vc;
            if (hot_[cidx].flags & F_EXACT_VAL) vc = exact_disc_to_value_at(meta_[cidx].exact_disc, cidx);
            else if (cgc[i] > 0 && cgc[i] == (int)hot_[cidx].num_children) vc = cmm[i];
            else if (cgc[i] > 0) vc = std::max(c1v[i], cmm[i]);
            else vc = c1v[i];
            backup_path(cidx, vc, false);
        }
    }

    // Pillar B: Exact D=5..6 Negamax Alpha-Beta over Denoised MCTS Subtree Means (sigma <= 0.35 d -> 0 Winner's Curse!)
    float subtree_mean_ab(int32_t idx, int depth, float alpha, float beta, int vmin) const {
        const HotNode& nd = hot_[idx];
        if (nd.flags & F_EXACT_VAL) return exact_disc_to_value_at(meta_[idx].exact_disc, idx);
        if (nd.flags & F_EXACT_WIN) return std::max(nd.mm_val, exact_disc_to_value(1));
        if (depth <= 0 || !(nd.flags & F_EXPANDED) || nd.num_children == 0 || nd.first_child < 0 || nd.visits < vmin) {
            return (nd.visits > 0) ? (nd.w_sum / (float)nd.visits) : 0.0f;
        }
        int c_vmin = std::max(16, std::min(vmin, nd.visits / 12));
        float best = -1e30f;
        bool any = false;
        int32_t fc = nd.first_child;
        int nc = (int)nd.num_children;
        for (int i = 0; i < nc; ++i) {
            int32_t cidx = fc + i;
            const HotNode& ch = hot_[cidx];
            if (!(ch.flags & (F_EXACT_VAL | F_EXACT_WIN)) && ch.visits < c_vmin) continue;
            any = true;
            float v = -subtree_mean_ab(cidx, depth - 1, -beta, -alpha, vmin);
            if (v > best) best = v;
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }
        if (!any) return (nd.visits > 0) ? (nd.w_sum / (float)nd.visits) : 0.0f;
        return best;
    }

    // Pillar B+: Refresh plies 1..max_ply mm_val with denoised SMAB inside idle T_wait (all helpers idle -> 0 races!)
    float refresh_smab_top3(int32_t idx, int ply, int max_ply, int d_rem, int vmin) {
        HotNode& nd = hot_[idx];
        if (nd.flags & F_EXACT_VAL) return exact_disc_to_value_at(meta_[idx].exact_disc, idx);
        if (nd.flags & F_EXACT_WIN) return std::max(nd.mm_val, exact_disc_to_value(1));
        if (d_rem <= 0 || !(nd.flags & F_EXPANDED) || nd.num_children == 0 || nd.first_child < 0 || nd.visits < vmin) {
            return (nd.visits > 0) ? (nd.w_sum / (float)nd.visits) : 0.0f;
        }
        int c_vmin = std::max(16, std::min(vmin, nd.visits / 12));
        float best = -1e30f;
        bool any = false;
        int32_t fc = nd.first_child;
        int nc = (int)nd.num_children;
        for (int i = 0; i < nc; ++i) {
            int32_t cidx = fc + i;
            const HotNode& ch = hot_[cidx];
            if (!(ch.flags & (F_EXACT_VAL | F_EXACT_WIN)) && ch.visits < c_vmin) continue;
            any = true;
            float v = (ply + 1 <= max_ply)
                      ? -refresh_smab_top3(cidx, ply + 1, max_ply, d_rem - 1, vmin)
                      : -subtree_mean_ab(cidx, d_rem - 1, -2.0f, 2.0f, vmin);
            if (v > best) best = v;
        }
        float out = any ? best : ((nd.visits > 0) ? (nd.w_sum / (float)nd.visits) : 0.0f);
        if (ply >= 1 && ply <= max_ply) nd.mm_val = out;
        return out;
    }

    void pick_root_move(TurboMctsStatsV5& stats) const {
        const HotNode& r = hot_[root_idx_];
        if (r.num_children == 0 || r.first_child < 0) {
            uint64_t m = legal_moves(boards_[root_idx_].P, boards_[root_idx_].O);
            stats.best_move = m ? ctz64(m) : -1; return;
        }
        int proved_win_sq = -1, proved_win_disc = -100;
        int proved_draw_sq = -1; int32_t proved_draw_v = -1;
        int best_sq = -1; int32_t max_v = -1; double best_q = -1e30; float best_p = -1.0f;
        int loss_fb_sq = -1; int loss_fb_disc = 100;

        for (int i = 0; i < (int)r.num_children; ++i) {
            int32_t cidx = r.first_child + i;
            const HotNode& ch = hot_[cidx];
            int sq = meta_[cidx].move;
            if (sq < 0 || sq >= 64) continue;
            if ((ch.flags & F_EXACT_VAL) && meta_[cidx].exact_disc < 0) {
                int my_d = -meta_[cidx].exact_disc;
                if (my_d > proved_win_disc) { proved_win_disc = my_d; proved_win_sq = sq; }
            }
            // V9 fix (Carbon #5): NEVER pick a proved-loss (F_EXACT_WIN) move in Loop 1 if any non-losing move exists!
            if (ch.flags & F_EXACT_WIN) {
                int opp_d = (ch.flags & F_EXACT_VAL) ? (int)meta_[cidx].exact_disc : 64;
                if (opp_d < loss_fb_disc) { loss_fb_disc = opp_d; loss_fb_sq = sq; }
                continue;
            }
            if (cfg_.wdl_backup && (ch.flags & F_EXACT_DRAW)) {
                if (ch.visits > proved_draw_v) { proved_draw_v = ch.visits; proved_draw_sq = sq; }
            }
            double q = (ch.visits > 0) ? (-ch.w_sum / (double)ch.visits) : -1e9;
            bool better = (ch.visits > max_v) || (ch.visits == max_v && ((ch.visits > 0) ? (q > best_q) : (ch.prior > best_p)));
            if (better) { max_v = ch.visits; best_q = q; best_p = ch.prior; best_sq = sq; }
        }
        if (proved_win_sq >= 0) { stats.best_move = proved_win_sq; stats.score_disc = (float)proved_win_disc; return; }
        if (best_sq < 0) {
            // Every move is a proved loss -> play the one losing by the fewest discs!
            stats.best_move = loss_fb_sq;
            stats.score_disc = (float)(-loss_fb_disc);
            return;
        }

        if (cfg_.wdl_backup) {
            // V43 Aurel 5-tier lexicographic root pick:
            //   1. proven WIN (handled above)
            //   2. OPEN(n >= 32, Q > +0.03)
            //   3. proven DRAW
            //   4. OPEN(Q <= +0.03 or n < 32)
            //   5. proven LOSS (handled above)
            int min_v_cut = (!cfg_.pure_maxv && max_v >= 24)
                ? (cfg_.lcb_root ? std::max(1, (max_v * 25) / 100) : std::max(1, (int)((double)max_v * (double)cfg_.root_min_v_frac)))
                : 1;
            if (!cfg_.pure_maxv && cfg_.smab_depth > 0 && max_v >= 128) {
                if (cfg_.smab_minv_frac > 0.0f) {
                    min_v_cut = std::max(std::min(cfg_.smab_vmin * 2, max_v),
                                         (int)((double)max_v * (double)cfg_.smab_minv_frac));
                } else {
                    min_v_cut = std::max(std::min(cfg_.smab_vmin, max_v), min_v_cut);
                }
            }
            int t2_cut_sq = -1, t2_any_sq = -1, t4_cut_sq = -1, t4_any_sq = -1;
            double t2_cut_bl = -1e30, t2_cut_q = 0.0, t2_any_q = -1e30;
            int32_t t2_any_v = -1;
            double t4_cut_bl = -1e30, t4_cut_q = 0.0, t4_any_q = -1e30;
            int32_t t4_any_v = -1; float t4_any_p = -1.0f;

            for (int i = 0; i < (int)r.num_children; ++i) {
                int32_t cidx = r.first_child + i;
                const HotNode& ch = hot_[cidx];
                int sq = meta_[cidx].move;
                if (sq < 0 || sq >= 64) continue;
                if (ch.flags & (F_EXACT_WIN | F_EXACT_DRAW)) continue;
                double q_m = (ch.visits > 0) ? (-ch.w_sum / (double)ch.visits) : -1e9;
                double q_mm = (ch.visits > 0) ? (-ch.mm_val) : -1e9;
                double q_chk = (cfg_.pure_maxv || ch.visits < cfg_.min_mm_v)
                    ? q_m : ((1.0 - (double)cur_root_mm_) * q_m + (double)cur_root_mm_ * q_mm);
                bool is_t2 = (ch.visits >= 32 && q_chk > 0.03);

                double bl = q_m;
                if (!cfg_.pure_maxv && max_v >= 24 && ch.visits >= min_v_cut) {
                    bl = (1.0 - (double)cur_root_mm_) * q_m + (double)cur_root_mm_ * q_mm;
                    if (cfg_.smab_depth > 0 && max_v >= 128) {
                        double q_smab = (double)(-subtree_mean_ab(cidx, cfg_.smab_depth - 1, -2.0f, 2.0f, cfg_.smab_vmin));
                        bl = (1.0 - (double)cfg_.smab_w) * bl + (double)cfg_.smab_w * q_smab;
                    }
                    if (cfg_.smab_prior > 0.0f && !(ch.flags & F_EXACT_VAL)) {
                        bl += (double)cfg_.smab_prior * std::max(-5.0, std::log((double)ch.prior + 1e-4));
                    }
                    if (cfg_.lcb_root) {
                        bl -= (double)cfg_.lcb_c / std::sqrt((double)ch.visits);
                    } else if (cfg_.smab_minv_frac > 0.0f && cfg_.smab_depth > 0) {
                        bl -= 0.35 / std::sqrt((double)ch.visits);
                    }
                }
                if (is_t2) {
                    if (!cfg_.pure_maxv && max_v >= 24 && ch.visits >= min_v_cut) {
                        if (bl > t2_cut_bl) { t2_cut_bl = bl; t2_cut_sq = sq; t2_cut_q = q_m; }
                    }
                    if (ch.visits > t2_any_v || (ch.visits == t2_any_v && q_m > t2_any_q)) {
                        t2_any_v = ch.visits; t2_any_q = q_m; t2_any_sq = sq;
                    }
                } else {
                    if (!cfg_.pure_maxv && max_v >= 24 && ch.visits >= min_v_cut) {
                        if (bl > t4_cut_bl) { t4_cut_bl = bl; t4_cut_sq = sq; t4_cut_q = q_m; }
                    }
                    bool better4 = (ch.visits > t4_any_v) || (ch.visits == t4_any_v && ((ch.visits > 0) ? (q_m > t4_any_q) : (ch.prior > t4_any_p)));
                    if (better4) { t4_any_v = ch.visits; t4_any_q = q_m; t4_any_p = ch.prior; t4_any_sq = sq; }
                }
            }
            if (t2_cut_sq >= 0)      { best_sq = t2_cut_sq; best_q = t2_cut_q; }
            else if (t2_any_sq >= 0) { best_sq = t2_any_sq; best_q = t2_any_q; }
            else if (proved_draw_sq >= 0) { best_sq = proved_draw_sq; best_q = 0.0; }
            else if (t4_cut_sq >= 0) { best_sq = t4_cut_sq; best_q = t4_cut_q; }
            else if (t4_any_sq >= 0) { best_sq = t4_any_sq; best_q = t4_any_q; }
        } else if (!cfg_.pure_maxv && max_v >= 24) {
            double best_bl = -1e30; int bl_sq = best_sq;
            int min_v_cut = cfg_.lcb_root ? std::max(1, (max_v * 25) / 100) : std::max(1, (int)((double)max_v * (double)cfg_.root_min_v_frac));
            if (cfg_.smab_depth > 0 && max_v >= 128) {
                if (cfg_.smab_minv_frac > 0.0f) {
                    min_v_cut = std::max(std::min(cfg_.smab_vmin * 2, max_v),
                                         (int)((double)max_v * (double)cfg_.smab_minv_frac));
                } else {
                    min_v_cut = std::max(std::min(cfg_.smab_vmin, max_v), min_v_cut);
                }
            }
            const bool protect_ex = (cfg_.dag_exact || cfg_.dyn_clock_v53 || cfg_.root_mm_end >= 0.0f);
            for (int i = 0; i < (int)r.num_children; ++i) {
                int32_t cidx = r.first_child + i;
                const HotNode& ch = hot_[cidx];
                int sq = meta_[cidx].move;
                const bool is_ex_ch = protect_ex && ((ch.flags & F_EXACT_VAL) != 0);
                if (sq < 0 || sq >= 64 || ch.visits <= 0 || (!is_ex_ch && ch.visits < min_v_cut)) continue;
                if (ch.flags & F_EXACT_WIN) continue; // skip proved opponent win (= our loss)
                double q_m = -ch.w_sum / (double)ch.visits;
                double q_mm = is_ex_ch ? (double)exact_disc_to_value_at(-meta_[cidx].exact_disc, root_idx_) : (-ch.mm_val);
                double bl = is_ex_ch ? q_mm : ((1.0 - (double)cur_root_mm_) * q_m + (double)cur_root_mm_ * q_mm);
                if (cfg_.smab_depth > 0 && max_v >= 128 && !is_ex_ch) {
                    double q_smab = (double)(-subtree_mean_ab(cidx, cfg_.smab_depth - 1, -2.0f, 2.0f, cfg_.smab_vmin));
                    bl = (1.0 - (double)cfg_.smab_w) * bl + (double)cfg_.smab_w * q_smab;
                }
                if (cfg_.smab_prior > 0.0f && !is_ex_ch) {
                    bl += (double)cfg_.smab_prior * std::max(-5.0, std::log((double)ch.prior + 1e-4));
                }
                if (!is_ex_ch) {
                    if (cfg_.lcb_root) {
                        bl -= (double)cfg_.lcb_c / std::sqrt((double)ch.visits);
                    } else if (cfg_.smab_minv_frac > 0.0f && cfg_.smab_depth > 0) {
                        bl -= 0.35 / std::sqrt((double)ch.visits);
                    }
                }
                if (bl > best_bl) { best_bl = bl; bl_sq = sq; best_q = is_ex_ch ? q_mm : q_m; }
            }
            best_sq = bl_sq;
        }
        stats.best_move = best_sq;
        stats.score_disc = (best_sq >= 0 && max_v > 0) ? value_to_disc_approx((float)best_q, cfg_.value_temp) : 0.0f;
        if (cfg_.audit_root) {
            stats.root_children.clear();
            stats.root_children.reserve(r.num_children);
            for (int i = 0; i < (int)r.num_children; ++i) {
                int32_t cidx = r.first_child + i;
                const HotNode& ch = hot_[cidx];
                int sq = meta_[cidx].move;
                if (sq < 0 || sq >= 64) continue;
                float qm = (ch.visits > 0) ? (float)(-ch.w_sum / (double)ch.visits) : -2.0f;
                float qmm = (ch.visits > 0) ? (float)(-ch.mm_val) : -2.0f;
                float qbl = (1.0f - cur_root_mm_) * qm + cur_root_mm_ * qmm;
                stats.root_children.push_back({sq, ch.visits, qm, qmm, qbl, ch.prior, ch.flags, meta_[cidx].exact_disc});
            }
        }
        // Compute MCTS PV depth (plies along highest-visit line from root)
        int pvd = 0;
        int32_t pcur = root_idx_;
        while (pcur >= 0 && (hot_[pcur].flags & F_EXPANDED) && hot_[pcur].num_children > 0 && pvd < 64) {
            int32_t fc = hot_[pcur].first_child;
            int32_t best_c = -1; int32_t mv_c = 0;
            for (int i = 0; i < (int)hot_[pcur].num_children; ++i) {
                if (hot_[fc + i].visits > mv_c) { mv_c = hot_[fc + i].visits; best_c = fc + i; }
            }
            if (best_c < 0) break;
            pcur = best_c;
            pvd++;
        }
        stats.pv_depth = pvd;
    }

    // V23 Root-Parallel Dual-Tree Root Fusion (CCD0 Tree 0 + CCD1 Tree 1): exact wins, proved losses,
    // combined visits, combined Q_mean, visit-weighted Q_mm & SMAB, and combined profiling counters!
    void pick_root_move_dual(TurboMctsStatsV5& stats, const TurboMctsEngineV5& peer) const {
        stats.nodes          += dual_stats_.nodes;
        stats.gpu_leaves     += dual_stats_.gpu_leaves;
        stats.cache_hits     += dual_stats_.cache_hits;
        stats.tt_hits        += dual_stats_.tt_hits;
        stats.leaf_depth_sum += dual_stats_.leaf_depth_sum;
        stats.leaf_depth_cnt += dual_stats_.leaf_depth_cnt;
        stats.sel_att        += dual_stats_.sel_att;
        stats.sel_dups       += dual_stats_.sel_dups;
        stats.fast_ex_leaves += dual_stats_.fast_ex_leaves;
        stats.reused_visits  += dual_stats_.reused_visits;

        const HotNode& r0 = hot_[root_idx_];
        if (r0.num_children == 0 || r0.first_child < 0) {
            uint64_t m = legal_moves(boards_[root_idx_].P, boards_[root_idx_].O);
            stats.best_move = m ? ctz64(m) : -1; return;
        }
        int32_t p_cidx[64];
        for (int s = 0; s < 64; ++s) p_cidx[s] = -1;
        if (peer.root_idx_ >= 0 && peer.root_idx_ < peer.nodes_size_) {
            const HotNode& r1 = peer.hot_[peer.root_idx_];
            if ((r1.flags & F_EXPANDED) && r1.first_child >= 0) {
                for (int j = 0; j < (int)r1.num_children; ++j) {
                    int psq = peer.meta_[r1.first_child + j].move;
                    if (psq >= 0 && psq < 64) p_cidx[psq] = r1.first_child + j;
                }
            }
        }

        int proved_win_sq = -1, proved_win_disc = -100;
        int best_sq = -1; int32_t max_v = -1; double best_q = -1e30; float best_p = -1.0f;
        int loss_fb_sq = -1; int loss_fb_disc = 100;

        for (int i = 0; i < (int)r0.num_children; ++i) {
            int32_t c0 = r0.first_child + i;
            const HotNode& ch0 = hot_[c0];
            int sq = meta_[c0].move;
            if (sq < 0 || sq >= 64) continue;
            int32_t c1 = p_cidx[sq];
            const HotNode* ch1 = (c1 >= 0) ? &peer.hot_[c1] : nullptr;

            if ((ch0.flags & F_EXACT_VAL) && meta_[c0].exact_disc < 0) {
                int my_d = -meta_[c0].exact_disc;
                if (my_d > proved_win_disc) { proved_win_disc = my_d; proved_win_sq = sq; }
            }
            if (ch1 && (ch1->flags & F_EXACT_VAL) && peer.meta_[c1].exact_disc < 0) {
                int my_d = -peer.meta_[c1].exact_disc;
                if (my_d > proved_win_disc) { proved_win_disc = my_d; proved_win_sq = sq; }
            }
            bool is_loss = ((ch0.flags & F_EXACT_WIN) != 0) || (ch1 && ((ch1->flags & F_EXACT_WIN) != 0));
            if (is_loss) {
                int opp_d = 64;
                if (ch0.flags & F_EXACT_VAL) opp_d = std::min(opp_d, (int)meta_[c0].exact_disc);
                if (ch1 && (ch1->flags & F_EXACT_VAL)) opp_d = std::min(opp_d, (int)peer.meta_[c1].exact_disc);
                if (opp_d < loss_fb_disc) { loss_fb_disc = opp_d; loss_fb_sq = sq; }
                continue;
            }
            int32_t v_tot = ch0.visits + (ch1 ? ch1->visits : 0);
            double w_tot = (double)ch0.w_sum + (ch1 ? (double)ch1->w_sum : 0.0);
            double q = (v_tot > 0) ? (-w_tot / (double)v_tot) : -1e9;
            bool better = (v_tot > max_v) || (v_tot == max_v && ((v_tot > 0) ? (q > best_q) : (ch0.prior > best_p)));
            if (better) { max_v = v_tot; best_q = q; best_p = ch0.prior; best_sq = sq; }
        }
        if (proved_win_sq >= 0) { stats.best_move = proved_win_sq; stats.score_disc = (float)proved_win_disc; return; }
        if (best_sq < 0) {
            stats.best_move = loss_fb_sq;
            stats.score_disc = (float)(-loss_fb_disc);
            return;
        }

        if (!cfg_.pure_maxv && max_v >= 24) {
            double best_bl = -1e30; int bl_sq = best_sq;
            int min_v_cut = cfg_.lcb_root ? std::max(1, (max_v * 25) / 100) : std::max(1, (int)((double)max_v * (double)cfg_.root_min_v_frac));
            if (cfg_.smab_depth > 0 && max_v >= 128) {
                if (cfg_.smab_minv_frac > 0.0f) {
                    min_v_cut = std::max(std::min(cfg_.smab_vmin * 2, max_v),
                                         (int)((double)max_v * (double)cfg_.smab_minv_frac));
                } else {
                    min_v_cut = std::max(std::min(cfg_.smab_vmin, max_v), min_v_cut);
                }
            }
            const bool protect_ex = (cfg_.dag_exact || cfg_.dyn_clock_v53 || cfg_.root_mm_end >= 0.0f);
            for (int i = 0; i < (int)r0.num_children; ++i) {
                int32_t c0 = r0.first_child + i;
                const HotNode& ch0 = hot_[c0];
                int sq = meta_[c0].move;
                if (sq < 0 || sq >= 64) continue;
                int32_t c1 = p_cidx[sq];
                const HotNode* ch1 = (c1 >= 0) ? &peer.hot_[c1] : nullptr;
                if ((ch0.flags & F_EXACT_WIN) || (ch1 && (ch1->flags & F_EXACT_WIN))) continue;

                int32_t v0 = ch0.visits;
                int32_t v1 = ch1 ? ch1->visits : 0;
                int32_t v_tot = v0 + v1;
                bool is_ex = ((ch0.flags & F_EXACT_VAL) != 0) || (ch1 && ((ch1->flags & F_EXACT_VAL) != 0));
                bool is_ex_ch = protect_ex && is_ex;
                if (v_tot <= 0 || (!is_ex_ch && v_tot < min_v_cut)) continue;

                double q_m = -((double)ch0.w_sum + (ch1 ? (double)ch1->w_sum : 0.0)) / (double)v_tot;
                int8_t ex_d_ch = (ch0.flags & F_EXACT_VAL) ? meta_[c0].exact_disc : ((ch1 && (ch1->flags & F_EXACT_VAL)) ? peer.meta_[c1].exact_disc : 0);
                double q_mm = is_ex_ch
                    ? (double)exact_disc_to_value_at(-ex_d_ch, root_idx_)
                    : ((((v0 > 0) ? ((double)v0 * (double)(-ch0.mm_val)) : 0.0) +
                        ((v1 > 0) ? ((double)v1 * (double)(-ch1->mm_val)) : 0.0)) / (double)v_tot);
                double bl = is_ex_ch ? q_mm : ((1.0 - (double)cur_root_mm_) * q_m + (double)cur_root_mm_ * q_mm);
                if (cfg_.smab_depth > 0 && max_v >= 128 && !is_ex_ch) {
                    double sm_num = 0.0, sm_den = 0.0;
                    if (v0 > 0) {
                        sm_num += (double)v0 * (double)(-subtree_mean_ab(c0, cfg_.smab_depth - 1, -2.0f, 2.0f, cfg_.smab_vmin));
                        sm_den += (double)v0;
                    }
                    if (v1 > 0 && c1 >= 0) {
                        sm_num += (double)v1 * (double)(-peer.subtree_mean_ab(c1, cfg_.smab_depth - 1, -2.0f, 2.0f, cfg_.smab_vmin));
                        sm_den += (double)v1;
                    }
                    if (sm_den > 0.0) {
                        double q_smab = sm_num / sm_den;
                        bl = (1.0 - (double)cfg_.smab_w) * bl + (double)cfg_.smab_w * q_smab;
                    }
                }
                if (cfg_.smab_prior > 0.0f && !is_ex) {
                    bl += (double)cfg_.smab_prior * std::max(-5.0, std::log((double)ch0.prior + 1e-4));
                }
                if (!is_ex_ch) {
                    if (cfg_.lcb_root) {
                        bl -= (double)cfg_.lcb_c / std::sqrt((double)v_tot);
                    } else if (cfg_.smab_minv_frac > 0.0f && cfg_.smab_depth > 0) {
                        bl -= 0.35 / std::sqrt((double)v_tot);
                    }
                }
                if (bl > best_bl) { best_bl = bl; bl_sq = sq; best_q = is_ex_ch ? q_mm : q_m; }
            }
            best_sq = bl_sq;
        }
        stats.best_move = best_sq;
        stats.score_disc = (best_sq >= 0 && max_v > 0) ? value_to_disc_approx((float)best_q, cfg_.value_temp) : 0.0f;
        if (cfg_.audit_root) {
            stats.root_children.clear();
            stats.root_children.reserve(r0.num_children);
            for (int i = 0; i < (int)r0.num_children; ++i) {
                int32_t c0 = r0.first_child + i;
                const HotNode& ch0 = hot_[c0];
                int sq = meta_[c0].move;
                if (sq < 0 || sq >= 64) continue;
                int32_t c1 = p_cidx[sq];
                const HotNode* ch1 = (c1 >= 0) ? &peer.hot_[c1] : nullptr;
                int32_t v0 = ch0.visits, v1 = ch1 ? ch1->visits : 0, vt = v0 + v1;
                float qm = (vt > 0) ? (float)(-((double)ch0.w_sum + (ch1 ? (double)ch1->w_sum : 0.0)) / (double)vt) : -2.0f;
                float qmm = (vt > 0) ? (float)((((v0 > 0) ? ((double)v0 * (-ch0.mm_val)) : 0.0) + ((v1 > 0) ? ((double)v1 * (-ch1->mm_val)) : 0.0)) / (double)vt) : -2.0f;
                float qbl = (1.0f - cur_root_mm_) * qm + cur_root_mm_ * qmm;
                uint8_t fl = (uint8_t)(ch0.flags | (ch1 ? ch1->flags : 0u));
                int8_t ed = (ch0.flags & F_EXACT_VAL) ? meta_[c0].exact_disc : ((ch1 && (ch1->flags & F_EXACT_VAL)) ? peer.meta_[c1].exact_disc : 0);
                stats.root_children.push_back({sq, vt, qm, qmm, qbl, ch0.prior, fl, ed});
            }
        }
        auto calc_pv = [](const TurboMctsEngineV5& tr) -> int {
            int pvd = 0;
            int32_t pcur = tr.root_idx_;
            while (pcur >= 0 && pcur < tr.nodes_size_ && (tr.hot_[pcur].flags & F_EXPANDED) && tr.hot_[pcur].num_children > 0 && pvd < 64) {
                int32_t fc = tr.hot_[pcur].first_child;
                int32_t best_c = -1; int32_t mv_c = 0;
                for (int i = 0; i < (int)tr.hot_[pcur].num_children; ++i) {
                    if (tr.hot_[fc + i].visits > mv_c) { mv_c = tr.hot_[fc + i].visits; best_c = fc + i; }
                }
                if (best_c < 0) break;
                pcur = best_c;
                pvd++;
            }
            return pvd;
        };
        stats.pv_depth = std::max(calc_pv(*this), calc_pv(peer));
    }

    void worker_par_drain(int tid, int /*active_t*/) {
        HotNode* __restrict hdata = hot_.data();
        int32_t* __restrict inf_data = in_flight_.data();
        uint8_t* __restrict qdata = queued_.data();
        ColdBoard* __restrict bdata = boards_.data();
        ColdMeta* __restrict mdata = meta_.data();
        auto& slot_b = par_buckets_[tid];
        slot_b.reset_agg();
        auto& bucket = slot_b.items;
        const size_t n_it = bucket.size();
        const bool track_w2 = cfg_.dyn_cpuct;
        const int32_t min_v_thr = cfg_.mm_min_v;
        if (slot_b.alloc_hi > slot_b.alloc_lo) {
            size_t cnt = (size_t)(slot_b.alloc_hi - slot_b.alloc_lo);
            std::memset(inf_data + slot_b.alloc_lo, 0, cnt * sizeof(int32_t));
            std::memset(qdata + slot_b.alloc_lo, 0, cnt);
        }
        for (size_t idx = 0; idx < n_it; ++idx) {
            if (idx + 2 < n_it) {
                int32_t nl = bucket[idx + 2].leaf;
                __builtin_prefetch(&hdata[nl], 1, 3);
                __builtin_prefetch(&bdata[nl], 0, 3);
                if (bucket[idx + 2].ce) __builtin_prefetch(bucket[idx + 2].ce, 0, 3);
            }
            auto& it = bucket[idx];
            int32_t leaf = it.leaf;
            int32_t p2 = it.ply2_anc;
            const HotNode& anc_nd = hdata[p2];
            float prev_mm = anc_nd.mm_val;
            uint8_t prev_fl = anc_nd.flags & (F_EXACT_VAL | F_EXACT_WIN);
            int32_t prev_v = anc_nd.visits;
            if (it.ce == nullptr) {
                // Coalesced exact/terminal leaf backup (exact VL decrement by add_v!)
                float v = exact_disc_to_value_at(mdata[leaf].exact_disc, leaf);
                int d = backup_path_up_to(leaf, v, true, p2, it.out_v_ply1, true, (int)it.add_v);
                it.out_depth = (int16_t)d;
                uint8_t mmd = (anc_nd.mm_val != prev_mm || (anc_nd.flags & (F_EXACT_VAL | F_EXACT_WIN)) != prev_fl || prev_v < min_v_thr) ? 1u : 0u;
                int32_t add_v = (int32_t)it.add_v;
                float wv = (float)add_v * it.out_v_ply1;
                float w2v = track_w2 ? (wv * it.out_v_ply1) : 0.0f;
                slot_b.sum_nodes += (uint64_t)add_v;
                slot_b.push_agg(p2, add_v, 0, wv, w2v, mmd);
                continue;
            }
            qdata[leaf] = 0;
            const auto& e = *it.ce;
            float v = e.eval_v;
            float dag_v = 0.0f;
            bool par_marked_exact = false;
            if (cfg_.use_dag_tt) {
                if (cfg_.dag_exact) {
                    int dag_vis = 0; bool dag_ex = false; int8_t dag_d = 0;
                    if (dag_tt_.probe_ex(bdata[leaf].P, bdata[leaf].O, 16, dag_v, dag_vis, dag_ex, dag_d)) {
                        if (dag_ex && cfg_.use_solver && leaf != root_idx_) {
                            mark_exact(leaf, dag_d, true);
                            v = exact_disc_to_value_at(dag_d, leaf);
                            par_marked_exact = true;
                        } else if (!dag_ex) {
                            float w_dag = 0.45f;
                            if (dag_vis >= 64) {
                                float t = std::min(1.0f, std::log2((float)dag_vis * (1.0f / 64.0f)) * 0.25f);
                                w_dag = 0.45f + 0.25f * t;
                            }
                            v = (1.0f - w_dag) * v + w_dag * dag_v;
                        }
                        slot_b.sum_tt++;
                    }
                } else if (dag_tt_.probe(bdata[leaf].P, bdata[leaf].O, 16, dag_v)) {
                    v = 0.55f * v + 0.45f * dag_v;
                    slot_b.sum_tt++;
                }
            }
            if (!par_marked_exact && it.first_child >= 0 && !(hdata[leaf].flags & F_EXPANDED)) {
                int n = (int)e.n_moves;
                int sum_q = (int)e.sum_q;
                float inv_s = (sum_q > 0) ? (1.0f / (float)sum_q) : (1.0f / (float)n);
                int32_t first = it.first_child;
                uint64_t m = e.moves;
#if defined(__SSE2__)
                HotNode hi_tmpl{};
                hi_tmpl.first_child = -1;
                hi_tmpl.parent = leaf;
                hi_tmpl.best_mm_ci = -1;
                const __m128i v_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&hi_tmpl.first_child));
                for (int k = 0; k < n; ++k) {
                    int sq = ctz64(m); m &= m - 1;
                    int32_t cidx = first + k;
                    float pr = (sum_q > 0) ? ((float)e.prob_q[k] * inv_s) : inv_s;
                    float* dst = reinterpret_cast<float*>(&hdata[cidx]);
                    _mm_store_ps(dst, _mm_set_ps(pr, 0.0f, 0.0f, 0.0f));
                    _mm_store_si128(reinterpret_cast<__m128i*>(dst + 4), v_hi);
                    mdata[cidx] = ColdMeta{(int8_t)sq, 0};
                }
#else
                for (int k = 0; k < n; ++k) {
                    int sq = ctz64(m); m &= m - 1;
                    int32_t cidx = first + k;
                    HotNode& ch = hdata[cidx];
                    ch.visits = 0; ch.w_sum = 0.0f; ch.mm_val = 0.0f;
                    ch.prior = (sum_q > 0) ? ((float)e.prob_q[k] * inv_s) : inv_s;
                    ch.first_child = -1; ch.parent = leaf;
                    ch.num_children = 0; ch.flags = 0; ch.best_mm_ci = -1;
                    ch.raw_v_q = 0; ch.w2_sum = 0.0f;
                    mdata[cidx].move = (int8_t)sq; mdata[cidx].exact_disc = 0;
                }
#endif
                hdata[leaf].first_child = first;
                hdata[leaf].num_children = (uint8_t)n;
                hdata[leaf].flags |= F_EXPANDED;
            }
            int d = backup_path_up_to(leaf, v, true, p2, it.out_v_ply1, true, 1);
            it.out_depth = (int16_t)d;
            uint8_t mmd = (anc_nd.mm_val != prev_mm || (anc_nd.flags & (F_EXACT_VAL | F_EXACT_WIN)) != prev_fl || prev_v < min_v_thr) ? 1u : 0u;
            float wv = it.out_v_ply1;
            float w2v = track_w2 ? (wv * wv) : 0.0f;
            slot_b.sum_nodes++;
            slot_b.sum_ch++;
            slot_b.sum_depth += (uint64_t)d;
            slot_b.sum_depth_cnt++;
            slot_b.push_agg(p2, 1, 1, wv, w2v, mmd);
        }
    }

    void worker_par_ins(int tid, int /*active_t*/) {
        HotNode* __restrict hdata = hot_.data();
        auto& slot_b = par_buckets_[tid];
        slot_b.reset_agg();
        auto& bucket = slot_b.items;
        const size_t n_it = bucket.size();
        const bool track_w2 = cfg_.dyn_cpuct;
        const int32_t min_v_thr = cfg_.mm_min_v;
        if (slot_b.alloc_hi > slot_b.alloc_lo) {
            size_t cnt = (size_t)(slot_b.alloc_hi - slot_b.alloc_lo);
            std::memset(in_flight_.data() + slot_b.alloc_lo, 0, cnt * sizeof(int32_t));
            std::memset(queued_.data() + slot_b.alloc_lo, 0, cnt);
        }
        for (size_t idx = 0; idx < n_it; ++idx) {
            if (idx + 2 < n_it) {
                __builtin_prefetch(&hdata[bucket[idx + 2].leaf], 1, 3);
                __builtin_prefetch(&prep_buf_[bucket[idx + 2].src_idx], 0, 3);
                int32_t nfc = bucket[idx + 2].first_child;
                if (nfc >= 0) __builtin_prefetch(&hdata[nfc], 1, 0);
            }
            auto& it = bucket[idx];
            int32_t leaf = it.leaf;
            int32_t p2 = it.ply2_anc;
            const PreparedLeaf& pl = prep_buf_[it.src_idx];
            const HotNode& anc_nd = hdata[p2];
            float prev_mm = anc_nd.mm_val;
            uint8_t prev_fl = anc_nd.flags & (F_EXACT_VAL | F_EXACT_WIN);
            int32_t prev_v = anc_nd.visits;
            if (it.first_child >= 0 && !(hdata[leaf].flags & F_EXPANDED)) {
                init_expanded_children(leaf, it.first_child, pl, /*skip_zero_inf_q=*/true);
            }
            int d = backup_path_up_to(leaf, pl.leaf_v, true, p2, it.out_v_ply1, true);
            it.out_depth = (int16_t)d;
            uint8_t mmd = (anc_nd.mm_val != prev_mm || (anc_nd.flags & (F_EXACT_VAL | F_EXACT_WIN)) != prev_fl || prev_v < min_v_thr) ? 1u : 0u;
            float wv = it.out_v_ply1;
            float w2v = track_w2 ? (wv * wv) : 0.0f;
            slot_b.sum_depth += (uint64_t)d;
            slot_b.sum_depth_cnt++;
            slot_b.push_agg(p2, 1, 1, wv, w2v, mmd);
        }
    }

    enum class JobKind : int { NONE = 0, SELECT = 1, PREP_FINISH = 2, PAR_DRAIN = 3, PAR_INS = 4, MERGE_AND_PREF = 5 };
    struct ParallelTask {
        JobKind kind = JobKind::NONE;
        int active_t = 1;
        int slot = 0;
        int per_t = 128;
        int per_t_pref = 0;
        const float *vals = nullptr, *wins = nullptr, *pols = nullptr;
        XCacheSlice xc;
        const LeafQuiesceResult* lq_res = nullptr;
        int lq_B = 0;
        bool skip_pref_in_prep = false;
        TurboMctsStatsV5* stats_ptr = nullptr;
        bool want_ccd1 = false;
        bool do_merge = false;
    };

    void run_task(int tid) {
        if (tid >= task_.active_t) return;
        if (task_.kind == JobKind::SELECT) worker_select_shared(tid, task_.slot, task_.per_t, task_.per_t_pref);
        else if (task_.kind == JobKind::PREP_FINISH) worker_prep_finish(tid, task_.active_t, task_.slot, task_.vals, task_.wins, task_.pols);
        else if (task_.kind == JobKind::PAR_DRAIN) worker_par_drain(tid, task_.active_t);
        else if (task_.kind == JobKind::PAR_INS) worker_par_ins(tid, task_.active_t);
        else if (task_.kind == JobKind::MERGE_AND_PREF) {
            if (task_.do_merge) {
                if (tid == 0) merge_upper_tree_batch(task_.active_t, *task_.stats_ptr, false, task_.want_ccd1);
                else worker_pref_store(tid - 1, task_.active_t - 1, task_.slot, task_.vals, task_.wins, task_.pols);
            } else {
                worker_pref_store(tid, task_.active_t, task_.slot, task_.vals, task_.wins, task_.pols);
            }
        }
    }

    // 100% lock-free, syscall-free, ZERO-contended-RMW dispatch when helpers are hot-spinning!
    void dispatch_parallel(const ParallelTask& tk) {
        task_ = tk;
        if (tk.active_t <= 1 || helpers_.empty()) { run_task(0); return; }
        uint64_t target_ep = job_epoch_.fetch_add(1, std::memory_order_seq_cst) + 1;
        if (sleeping_helpers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mtx_);
            cv_.notify_all();
        }
        run_task(0);
        for (int i = 1; i < tk.active_t; ++i) {
            while (done_epoch_[i].v.load(std::memory_order_acquire) < target_ep) cpu_pause();
        }
    }

    static void pin_this_thread_cpu(int cpu_id, int ccd_off = 0) {
#if defined(__linux__)
        cpu_set_t cs;
        CPU_ZERO(&cs);
        int phys = cpu_id & 7;
        int smt  = (cpu_id >= 8) ? 16 : 0; // CCD0: 0..7 + SMT 16..23 (96MB 3D V-Cache!); CCD1: 8..15 + SMT 24..31
        CPU_SET(ccd_off + phys + smt, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cs);
#else
        (void)cpu_id; (void)ccd_off;
#endif
    }

    void set_helpers_parked(bool p, bool include_peer = true) {
        park_helpers_.store(p, std::memory_order_release);
        if (p && lq_pool_) lq_pool_->set_parked(true);
        if (include_peer) {
            dual_park_.store(p, std::memory_order_release);
            if (peer_tree_) peer_tree_->park_helpers_.store(p, std::memory_order_release);
        }
    }

    void start_helpers() {
        for (int i = 1; i < n_threads_; ++i) {
            helpers_.emplace_back([this, tid = i]() {
                if (cfg_.pin_ccd0) pin_this_thread_cpu(tid, cfg_.ccd_offset);
                uint64_t seen = 0;
                while (true) {
                    bool got = false;
                    // ~1.5 ms active spin during MCTS (0 syscalls, ~0.3 us latency); instant sleep when parked!
                    for (int sp = 0; sp < 160000; ++sp) {
                        if (shutdown_.load(std::memory_order_acquire)) return;
                        if (job_epoch_.load(std::memory_order_acquire) > seen) { got = true; break; }
                        if (park_helpers_.load(std::memory_order_relaxed)) break;
                        cpu_pause();
                    }
                    if (!got) {
                        std::unique_lock<std::mutex> lk(mtx_);
                        sleeping_helpers_.fetch_add(1, std::memory_order_seq_cst);
                        cv_.wait(lk, [&]() { return shutdown_.load(std::memory_order_acquire) || job_epoch_.load(std::memory_order_seq_cst) > seen; });
                        sleeping_helpers_.fetch_sub(1, std::memory_order_seq_cst);
                        if (shutdown_.load(std::memory_order_acquire)) return;
                    }
                    seen = job_epoch_.load(std::memory_order_acquire);
                    if (tid < task_.active_t) {
                        run_task(tid);
                        done_epoch_[tid].v.store(seen, std::memory_order_release);
                    }
                }
            });
        }
    }

    void stop_helpers() {
        if (helpers_.empty()) return;
        park_helpers_.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(mtx_); shutdown_.store(true, std::memory_order_release); }
        cv_.notify_all();
        for (auto& h : helpers_) if (h.joinable()) h.join();
        helpers_.clear();
    }

    // V23 Root-Parallel Dual-Tree Helpers (runs on CCD1 cpu 8..15, 0 cross-CCD atomics, 0 extra GPU calls!)
    void sync_active_mask_from_master(const TurboMctsEngineV5& master) {
        if (master.root_active_mask_ == ~0ULL || root_idx_ < 0 || !(hot_[root_idx_].flags & F_EXPANDED) || hot_[root_idx_].first_child < 0) {
            root_active_mask_ = master.root_active_mask_;
            return;
        }
        const HotNode& mr = master.hot_[master.root_idx_];
        uint64_t active_sqs = 0ULL;
        for (int i = 0; i < (int)mr.num_children && i < 64; ++i) {
            if ((master.root_active_mask_ >> i) & 1ULL) {
                int sq = master.meta_[mr.first_child + i].move;
                if (sq >= 0 && sq < 64) active_sqs |= (1ULL << sq);
            }
        }
        const HotNode& rr = hot_[root_idx_];
        uint64_t mask = 0ULL;
        for (int i = 0; i < (int)rr.num_children && i < 64; ++i) {
            int sq = meta_[rr.first_child + i].move;
            if (sq >= 0 && sq < 64 && ((active_sqs >> sq) & 1ULL)) mask |= (1ULL << i);
        }
        root_active_mask_ = (mask != 0ULL) ? mask : ~0ULL;
    }

    void sync_root_from_master(const TurboMctsEngineV5& master, uint64_t P, uint64_t O, TurboMctsStatsV5& pstats) {
        cur_root_empties_ = master.cur_root_empties_;
        cur_alpha_mm_     = master.cur_alpha_mm_;
        cur_root_mm_      = master.cur_root_mm_;
        root_active_mask_ = ~0ULL;

        int32_t reused = find_reusable_root(P, O);
        if (reused >= 0 && hot_[reused].visits >= 1) {
            pstats.reused_visits = hot_[reused].visits;
            if (nodes_size_ > cfg_.compact_threshold) {
                compact_subtree(reused);
            } else {
                root_idx_ = reused;
                hot_[root_idx_].parent = -1;
                in_flight_[root_idx_] = 0;
                queued_[root_idx_] = 0;
            }
        } else {
            nodes_size_ = 1;
            root_idx_ = 0;
            hot_[0] = HotNode{};
            in_flight_[0] = 0;
            queued_[0] = 0;
            boards_[0] = ColdBoard{P, O};
            meta_[0] = ColdMeta{-1, 0};
        }

        const HotNode& mr = master.hot_[master.root_idx_];
        if (!(mr.flags & F_EXPANDED) || mr.num_children == 0 || mr.first_child < 0) return;

        if (!(hot_[root_idx_].flags & F_EXPANDED)) {
            int n = (int)mr.num_children;
            if (nodes_size_ + n >= arena_cap_) return;
            int32_t first = nodes_size_;
            nodes_size_ += n;
            std::memset(in_flight_.data() + first, 0, (size_t)n * sizeof(int32_t));
            std::memset(queued_.data() + first, 0, (size_t)n);
            for (int i = 0; i < n; ++i) {
                int32_t mcidx = mr.first_child + i;
                int32_t cidx = first + i;
                hot_[cidx] = HotNode{};
                hot_[cidx].parent = root_idx_;
                hot_[cidx].prior = master.hot_[mcidx].prior;
                int sq = master.meta_[mcidx].move;
                meta_[cidx] = ColdMeta{(int8_t)sq, 0};
                if ((master.hot_[mcidx].visits > 0 || (master.hot_[mcidx].flags & F_EXPANDED)) &&
                    (master.boards_[mcidx].P | master.boards_[mcidx].O) != 0ULL) {
                    boards_[cidx] = master.boards_[mcidx];
                } else {
                    master.compute_child_board_ro(mcidx, P, O, boards_[cidx].P, boards_[cidx].O);
                }
            }
            hot_[root_idx_].first_child = first;
            hot_[root_idx_].num_children = (uint8_t)n;
            hot_[root_idx_].flags |= F_EXPANDED;
            float v0 = (mr.visits > 0) ? (mr.w_sum / (float)mr.visits) : 0.0f;
            backup_path(root_idx_, v0, false);
            for (int i = 0; i < n; ++i) {
                int32_t mcidx = mr.first_child + i;
                const HotNode& mc = master.hot_[mcidx];
                int32_t cidx = first + i;
                if (mc.flags & F_EXACT_VAL) {
                    mark_exact(cidx, master.meta_[mcidx].exact_disc, (mc.flags & F_TERMINAL) != 0);
                    backup_path(cidx, exact_disc_to_value_at(master.meta_[mcidx].exact_disc, cidx), false);
                } else if (mc.visits > 0) {
                    if (mc.flags & F_EXACT_WIN) hot_[cidx].flags |= F_EXACT_WIN;
                    // V23b: Also copy master's 8x D4-TTA ply-1 expansion (priors + lazy child moves, 0 extra GPU calls!)
                    if ((mc.flags & F_EXPANDED) && mc.num_children > 0 && mc.first_child >= 0 &&
                        nodes_size_ + (int)mc.num_children < arena_cap_) {
                        int gnc = (int)mc.num_children;
                        int32_t gfc = nodes_size_;
                        nodes_size_ += gnc;
                        std::memset(in_flight_.data() + gfc, 0, (size_t)gnc * sizeof(int32_t));
                        std::memset(queued_.data() + gfc, 0, (size_t)gnc);
                        for (int j = 0; j < gnc; ++j) {
                            int32_t mgc = mc.first_child + j;
                            int32_t gc = gfc + j;
                            hot_[gc] = HotNode{};
                            hot_[gc].parent = cidx;
                            hot_[gc].prior = master.hot_[mgc].prior;
                            meta_[gc] = ColdMeta{master.meta_[mgc].move, 0};
                        }
                        hot_[cidx].first_child = gfc;
                        hot_[cidx].num_children = (uint8_t)gnc;
                        hot_[cidx].flags |= F_EXPANDED;
                    }
                    backup_path(cidx, mc.w_sum / (float)mc.visits, false);
                }
            }
        } else {
            // Reused deep CCD1 tree: refresh root priors & propagate any exact flags from master's 8x D4-TTA!
            int32_t m_by_sq[64];
            for (int s = 0; s < 64; ++s) m_by_sq[s] = -1;
            for (int i = 0; i < (int)mr.num_children; ++i) {
                int sq = master.meta_[mr.first_child + i].move;
                if (sq >= 0 && sq < 64) m_by_sq[sq] = mr.first_child + i;
            }
            HotNode& rr = hot_[root_idx_];
            if (rr.first_child >= 0) {
                for (int i = 0; i < (int)rr.num_children; ++i) {
                    int32_t cidx = rr.first_child + i;
                    int sq = meta_[cidx].move;
                    if (sq < 0 || sq >= 64 || m_by_sq[sq] < 0) continue;
                    int32_t mcidx = m_by_sq[sq];
                    const HotNode& mc = master.hot_[mcidx];
                    hot_[cidx].prior = mc.prior;
                    if ((mc.flags & F_EXACT_VAL) && !(hot_[cidx].flags & F_EXACT_VAL)) {
                        mark_exact(cidx, master.meta_[mcidx].exact_disc, (mc.flags & F_TERMINAL) != 0);
                        backup_path(cidx, exact_disc_to_value_at(master.meta_[mcidx].exact_disc, cidx), false);
                    } else if (mc.flags & F_EXACT_WIN) {
                        hot_[cidx].flags |= F_EXACT_WIN;
                    }
                }
            }
        }
        sync_active_mask_from_master(master);
    }

    enum class DualCmd : int { NONE = 0, SYNC_ROOT = 1, COLLECT = 2, FINISH = 3, CANCEL = 4 };

    void start_dual_coord() {
        if (!peer_tree_) return;
        dual_th_ = std::thread([this]() {
            if (cfg_.pin_ccd0) pin_this_thread_cpu(0, 8); // CCD1 coordinator pinned to cpu 8!
            uint64_t seen = 0;
            while (true) {
                bool got = false;
                for (int sp = 0; sp < 160000; ++sp) {
                    if (dual_shutdown_.load(std::memory_order_acquire)) return;
                    if (dual_epoch_.load(std::memory_order_acquire) > seen) { got = true; break; }
                    if (dual_park_.load(std::memory_order_relaxed)) break;
                    cpu_pause();
                }
                if (!got) {
                    std::unique_lock<std::mutex> lk(dual_mtx_);
                    dual_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    dual_cv_.wait(lk, [&]() { return dual_shutdown_.load(std::memory_order_acquire) || dual_epoch_.load(std::memory_order_seq_cst) > seen; });
                    dual_sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                    if (dual_shutdown_.load(std::memory_order_acquire)) return;
                }
                seen = dual_epoch_.load(std::memory_order_acquire);
                if (dual_cmd_ == DualCmd::SYNC_ROOT) {
                    peer_tree_->sync_root_from_master(*this, dual_sync_P_, dual_sync_O_, dual_stats_);
                } else if (dual_cmd_ == DualCmd::COLLECT) {
                    dual_res_B_ = peer_tree_->parallel_collect_batch(dual_slot_, dual_target_B_, dual_active_t_, dual_stats_);
                } else if (dual_cmd_ == DualCmd::FINISH) {
                    peer_tree_->parallel_finish_batch(dual_slot_, dual_active_t_, dual_vals_, dual_wins_, dual_pols_, dual_stats_, &dual_xc_);
                } else if (dual_cmd_ == DualCmd::CANCEL) {
                    peer_tree_->cancel_batch(dual_slot_);
                }
                dual_busy_.store(false, std::memory_order_release);
            }
        });
    }

    void stop_dual_coord() {
        if (!dual_th_.joinable()) return;
        dual_park_.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(dual_mtx_); dual_shutdown_.store(true, std::memory_order_release); }
        dual_cv_.notify_all();
        dual_th_.join();
    }

    void dual_kick(DualCmd cmd, int slot, int target_B, int active_t) {
        dual_cmd_ = cmd;
        dual_slot_ = slot;
        dual_target_B_ = target_B;
        dual_active_t_ = active_t;
        dual_busy_.store(true, std::memory_order_release);
        dual_epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (dual_sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(dual_mtx_);
            dual_cv_.notify_one();
        }
    }

    void dual_wait() {
        while (dual_busy_.load(std::memory_order_acquire)) cpu_pause();
    }

    // V10 Step 2B: Async CCD1-8T Exact-Leaf Daemon (cpu8..15, 0 us stall to CCD0+GPU!)
    static constexpr uint32_t CCD1_RING_SZ = 4096;
    static constexpr uint32_t CCD1_RING_MASK = CCD1_RING_SZ - 1;
    struct Ccd1Req { uint64_t P, O; int32_t node_idx; uint32_t gen; };
    struct Ccd1Res { int32_t node_idx; int8_t exact_disc; uint32_t gen; };

    inline void push_ccd1_req(int32_t node_idx, uint64_t P, uint64_t O) {
        uint32_t tail = ccd1_req_tail_.load(std::memory_order_relaxed);
        uint32_t head = ccd1_req_head_.load(std::memory_order_acquire);
        if (tail - head >= CCD1_RING_SZ - 1) return;
        ccd1_req_ring_[tail & CCD1_RING_MASK] = {P, O, node_idx, ccd1_gen_.load(std::memory_order_relaxed)};
        ccd1_req_tail_.store(tail + 1, std::memory_order_release);
    }

    void drain_ccd1_exact_results(TurboMctsStatsV5& stats) {
        uint32_t cur_g = ccd1_gen_.load(std::memory_order_relaxed);
        uint32_t head = ccd1_res_head_.load(std::memory_order_relaxed);
        uint32_t tail = ccd1_res_tail_.load(std::memory_order_acquire);
        while (head != tail) {
            const Ccd1Res& r = ccd1_res_ring_[head & CCD1_RING_MASK];
            head++;
            if (r.gen != cur_g) continue;
            int32_t idx = r.node_idx;
            if (idx < 0 || idx >= nodes_size_) continue;
            if (hot_[idx].flags & F_EXACT_VAL) continue;
            mark_exact(idx, r.exact_disc, true);
            float ev = exact_disc_to_value_at(r.exact_disc, idx);
            hot_[idx].mm_val = ev;
            backup_path(idx, ev, false);
            if (cfg_.use_dag_tt) dag_tt_.store(boards_[idx].P, boards_[idx].O, ev, 4096);
            stats.nodes++;
        }
        ccd1_res_head_.store(head, std::memory_order_release);
    }

    void start_ccd1_daemon() {
        constexpr int N_CCD1 = 8;
        ccd1_threads_.reserve(N_CCD1);
        for (int i = 0; i < N_CCD1; ++i) {
            ccd1_threads_.emplace_back([this, wid = i]() {
#if defined(__linux__)
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(8 + (wid & 7), &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#endif
                FastExactLeafSolver1T lsolver;
                uint32_t last_g = 0;
                while (true) {
                    if (!ccd1_active_.load(std::memory_order_acquire)) {
                        std::unique_lock<std::mutex> lk(ccd1_mtx_);
                        ccd1_cv_.wait(lk, [&]() { return ccd1_shutdown_.load(std::memory_order_acquire) || ccd1_active_.load(std::memory_order_acquire); });
                        if (ccd1_shutdown_.load(std::memory_order_acquire)) return;
                    }
                    uint32_t g = ccd1_gen_.load(std::memory_order_acquire);
                    if (g != last_g) { lsolver.reset_gen(); last_g = g; }
                    // Pop atomically from req_ring_ (MPMC consumer across 8 CCD1 threads)
                    uint32_t head = ccd1_req_head_.load(std::memory_order_relaxed);
                    uint32_t tail = ccd1_req_tail_.load(std::memory_order_acquire);
                    if (head == tail) { cpu_pause(); continue; }
                    if (!ccd1_req_head_.compare_exchange_weak(head, head + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        continue;
                    }
                    Ccd1Req req = ccd1_req_ring_[head & CCD1_RING_MASK];
                    if (req.gen != ccd1_gen_.load(std::memory_order_relaxed)) continue;
                    int sc = 0;
                    // Abort immediately if move ended (ccd1_active_ flipped false!)
                    if (lsolver.solve_exact(req.P, req.O, sc, 30000, nullptr)) {
                        if (ccd1_active_.load(std::memory_order_relaxed) && req.gen == ccd1_gen_.load(std::memory_order_relaxed)) {
                            std::lock_guard<std::mutex> rl(ccd1_res_mtx_);
                            uint32_t rt = ccd1_res_tail_.load(std::memory_order_relaxed);
                            uint32_t rh = ccd1_res_head_.load(std::memory_order_acquire);
                            if (rt - rh < CCD1_RING_SZ - 1) {
                                ccd1_res_ring_[rt & CCD1_RING_MASK] = {req.node_idx, (int8_t)sc, req.gen};
                                ccd1_res_tail_.store(rt + 1, std::memory_order_release);
                            }
                        }
                    }
                }
            });
        }
    }

    void stop_ccd1_daemon() {
        if (ccd1_threads_.empty()) return;
        ccd1_active_.store(false, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(ccd1_mtx_); ccd1_shutdown_.store(true, std::memory_order_release); }
        ccd1_cv_.notify_all();
        for (auto& t : ccd1_threads_) if (t.joinable()) t.join();
        ccd1_threads_.clear();
    }

    TurboMctsConfigV5 cfg_;
    TurboEvalCacheV5 cache_;
    TurboDagTTV5 dag_tt_;
    ExactEndgameSolverV5 solver_;
    std::unique_ptr<ExactEndgameSolverV5> ccd1_solver_;
    std::unique_ptr<MidgamePatternABV5> midab_;
    std::unique_ptr<AbMctsEngineV12> ab_mcts_;
    std::unique_ptr<GpuPvsEngineV19> gpu_pvs_;
    const IPatternOrdererV4* orderer_ = nullptr;
    static constexpr int LUT_N = 4096;
    uint8_t d4_fwd_lut_[8][64] = {{0}};
    float inv_f_[LUT_N + 1] = {0};
    float sqrt_np1_[LUT_N] = {0};
    float cpuct_add_[LUT_N] = {0};
    int n_threads_ = 4;
    float cur_alpha_mm_ = 0.50f;
    float cur_root_mm_ = 0.45f;
    int cur_root_empties_ = 60;
    double est_batch_ms_ = 0.10;
    double fork_bank_ms_ = 0.0;

    int32_t arena_cap_ = 2200000;
    int32_t nodes_size_ = 0;
    int32_t root_idx_ = -1;
    uint64_t root_active_mask_ = ~0ULL;
    std::vector<HotNode> hot_, hot_tmp_;
    std::vector<int32_t> in_flight_;
    std::vector<uint8_t> queued_;
    std::vector<ColdBoard> boards_, boards_tmp_;
    std::vector<ColdMeta> meta_, meta_tmp_;
    std::vector<CompactPair> compact_q_;

    WorkerBuf wbuf_[MAX_THREADS];
    std::vector<PreparedLeaf> prep_buf_;
    ParBucketSlot par_buckets_[MAX_THREADS];
    static constexpr int MAX_PIPE_SLOTS = 4;
    std::vector<uint64_t> slot_P_[MAX_PIPE_SLOTS], slot_O_[MAX_PIPE_SLOTS];
    std::vector<uint32_t> slot_bucket_[MAX_PIPE_SLOTS];
    std::vector<uint8_t> slot_sym_[MAX_PIPE_SLOTS];
    int32_t shard_v_thresh_ = 8;
    int32_t vl_batch_thresh_ = 1000000000;
    int shard_shift_ = 7;
    int shard_cap_ = 160;
    bool dyn_sel_ = true;
    int sel_tot_target_ = 176;
    alignas(64) std::atomic<int> sel_real_got_{0};
    alignas(64) std::atomic<int> sel_term_got_{0};
    uint16_t shard_gen_ = 0;
    uint16_t shard_gen_tab_[512] = {0};
    int32_t  shard_key_[512] = {0};
    uint8_t  shard_owner_[512] = {0};
    uint16_t upper_gen_ = 0;
    uint16_t upper_seen_gen_[512] = {0};
    int32_t  upper_seen_key_[512] = {0};
    uint8_t  upper_mm_dirty_[512] = {0};
    uint8_t  upper_pre_lt_[512] = {0};
    int32_t  upper_dirty_[64][256];
    uint16_t upper_dirty_pos_[64][256];
    uint16_t term_coal_gen_ = 0;
    uint16_t term_coal_gen_tab_[512] = {0};
    int32_t  term_coal_key_[512] = {0};
    uint16_t term_coal_idx_[512] = {0};
    std::vector<int32_t> slot_leaves_[MAX_PIPE_SLOTS];
    std::vector<int32_t> slot_leaves_p2_[MAX_PIPE_SLOTS];
    std::vector<int> op_off_[MAX_PIPE_SLOTS], op_cnt_[MAX_PIPE_SLOTS];
    std::vector<OnePlyChildRef> op_ch_[MAX_PIPE_SLOTS];
    int slot_tot_B_[MAX_PIPE_SLOTS] = {};
    uint16_t pref_gen_ = 0;
    uint16_t pref_dedup_gen_[1024] = {0};
    uint64_t pref_dedup_P_[1024] = {0};
    uint64_t pref_dedup_O_[1024] = {0};

    std::vector<std::thread> helpers_;
    std::mutex mtx_;
    std::condition_variable cv_;
    struct alignas(64) AlignedEpoch { std::atomic<uint64_t> v{0}; };
    alignas(64) std::atomic<uint64_t> job_epoch_{0};
    AlignedEpoch done_epoch_[MAX_THREADS];
    alignas(64) std::atomic<int> sleeping_helpers_{0};
    alignas(64) std::atomic<bool> park_helpers_{true};
    std::atomic<bool> shutdown_{false};
    ParallelTask task_;

    // V23 Root-Parallel Dual-Tree state (CCD1 8T cpu 8..15 sharing ONE B=256 GPU launch!)
    std::unique_ptr<TurboMctsEngineV5> peer_tree_;
    std::unique_ptr<LeafQuiescePoolV24> lq_pool_;
    LeafQuiesceResult lq_cur_buf_[LeafQuiescePoolV24::MAX_BATCH];
    std::thread dual_th_;
    std::mutex dual_mtx_;
    std::condition_variable dual_cv_;
    alignas(64) std::atomic<uint64_t> dual_epoch_{0};
    alignas(64) std::atomic<bool> dual_busy_{false};
    alignas(64) std::atomic<int> dual_sleeping_{0};
    alignas(64) std::atomic<bool> dual_park_{true};
    std::atomic<bool> dual_shutdown_{false};
    DualCmd dual_cmd_ = DualCmd::NONE;
    int dual_slot_ = 0, dual_target_B_ = 128, dual_active_t_ = 8, dual_res_B_ = 0;
    uint64_t dual_sync_P_ = 0, dual_sync_O_ = 0;
    const float *dual_vals_ = nullptr, *dual_wins_ = nullptr, *dual_pols_ = nullptr;
    XCacheSlice dual_xc_;
    TurboMctsStatsV5 dual_stats_;

    // V10 Step 2B: Async CCD1-8T Exact-Leaf Daemon state
    std::vector<std::thread> ccd1_threads_;
    std::mutex ccd1_mtx_, ccd1_res_mtx_;
    std::condition_variable ccd1_cv_;
    alignas(64) std::atomic<bool> ccd1_active_{false};
    alignas(64) std::atomic<bool> ccd1_shutdown_{false};
    alignas(64) std::atomic<uint32_t> ccd1_gen_{1};
    alignas(64) std::atomic<uint32_t> ccd1_req_head_{0};
    alignas(64) std::atomic<uint32_t> ccd1_req_tail_{0};
    alignas(64) std::atomic<uint32_t> ccd1_res_head_{0};
    alignas(64) std::atomic<uint32_t> ccd1_res_tail_{0};
    Ccd1Req ccd1_req_ring_[CCD1_RING_SZ];
    Ccd1Res ccd1_res_ring_[CCD1_RING_SZ];
};

} // namespace othello_v5
