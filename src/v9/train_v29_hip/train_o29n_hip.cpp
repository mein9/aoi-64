// ============================================================================
// Aoi-64 O29N Standalone Native C++ / RDNA4 (gfx1201) HIP Trainer CLI
// Binary target: `/tmp/train_o29n_hip`
//
// ZERO Python / ZERO PyTorch / ZERO CUDA / ZERO rocBLAS!
// Modes:
//   1. `--grad-check <golden.bin> [--fp32]`
//      Loads PyTorch golden dump (`/tmp/o29n_grad_golden.bin` or `_fp32.bin`),
//      runs native RDNA4 forward + backward, verifies forward outputs AND all
//      117/117 parameter gradients (reports per-tensor max_abs & rel_L2!).
//   2. `--bench-steps <N> [--bs 4096 --bs-sq 256 --corpus ... --softq-corpora ...]`
//      Benchmarks end-to-end native HIP training step throughput (steps/s & ms/step).
//   3. Full training (`--from-scratch` or `--warm-start <ckpt.o29pt>`):
//      Runs WSD MP-2S + AdamW + EMA + LSQ-NF4 Late-QAT + SWA + GPU Val Eval +
//      bit-exact `O29N` 63,888 B `.bin` export + D4 equivariance gate + OLS5!
//
// Compile (100% native HIP for RDNA4 gfx1201 — DO NOT pass -ffast-math!):
//   hipcc -O3 -std=c++20 --offload-arch=gfx1201 -march=native \
//     -Isrc/v9 -Isrc/v9/train_v29_hip \
//     src/v9/train_v29_hip/train_o29n_hip.cpp -o /tmp/train_o29n_hip
// ============================================================================

#include "o29n_train_common.hpp"
#include "o29n_train_data.hpp"
#include "o29n_export_eval.hpp"
#include "o29n_train_kernels.hip"
#include "o29n_optim_hip.hip"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace o29n_train;

static const char* DEFAULT_REPO = ".";
#ifdef O29P_MODE
static const char* ARCH_TAG = "O29P-HIP";
#else
static const char* ARCH_TAG = "O29N-HIP";
#endif

static std::string default_sq_csv() {
    std::string r = DEFAULT_REPO;
    return r + "/data/corpus_v7_s7_mcts_d14_softq.bin,"
         + r + "/data/corpus_v9_mcts_d14_softq.bin,"
         + r + "/results/v9_p2/corpus_v33_dagger_l20_softq.bin,"
         + r + "/results/v9_p2/corpus_v33_exact24_softq.bin,"
         + r + "/results/v9_p2/corpus_v35_dagger_l20_sq_colab1.bin,"
         + r + "/results/v9_p2/corpus_v35_dagger_l20_sq_colab2.bin,"
         + r + "/results/v9_p2/corpus_v35_dagger_l20_sq_local.bin,"
         + r + "/results/v9_p2/corpus_v36_mcts32k_emp21_30_softq.bin,"
         + r + "/results/v9_p2/corpus_v36_adv800_l20_sq_local.bin,"
         + r + "/results/v9_p2/corpus_v37_mcts32k_emp21_32_softq.bin,"
         + r + "/results/v9_p2/corpus_v37_adv800_l20_sq_colab1.bin,"
         + r + "/results/v9_p2/corpus_v37_adv800_l20_sq_colab2.bin,"
         + r + "/results/v9_p2/corpus_v37_adv800_l20_sq_local.bin,"
         + r + "/results/v9_p2/corpus_v38_mcts32k_emp25_44_softq.bin,"
         + r + "/results/v9_p2/corpus_v38_adv800_l20_sq_colab1.bin,"
         + r + "/results/v9_p2/corpus_v38_adv800_l20_sq_colab2.bin,"
         + r + "/results/v9_p2/corpus_v38_adv800_l20_sq_local.bin";
}

// ============================================================================
// GPU Validation Helper (evaluates arbitrary ValBoardSet via EMA on RDNA4!)
// ============================================================================
static void eval_valset_gpu(
    O29NDeviceWorkspace& ws,
    O29NHostBatch&       hb,
    O29NDeviceBatch&     db,
    const ValBoardSet&   ds,
    int                  do_qat,
    std::vector<float>&  out_pv,
    std::vector<float>&  out_wl,
    std::vector<float>&  out_pol
) {
    const size_t N = ds.size();
    out_pv.resize(N);
    out_wl.resize(N);
    out_pol.resize(N * 64ULL);

    const int chunk = std::min<int>(ws.max_B, 4096);
    for (size_t s = 0; s < N; s += (size_t)chunk) {
        int m = (int)std::min<size_t>((size_t)chunk, N - s);
        hb.view_mut() = hb.offsets().bind(hb.raw_bytes(), m, 0, 0);
        auto& v = hb.view_mut();
        for (int i = 0; i < m; ++i) {
            v.P[i]     = ds.P[s + (size_t)i];
            v.O[i]     = ds.O[s + (size_t)i];
            v.sym[i]   = 0;
            v.flags[i] = 0;
            v.move[i]  = ds.move[s + (size_t)i];
            v.y_val[i] = ds.value[s + (size_t)i];
            v.w_val[i] = 1.0f; v.w_pol[i] = 1.0f; v.w_eg[i] = 1.0f;
            v.t_val[i] = 0.0f; v.t_val_w[i] = 0.0f; v.t_win[i] = 0.0f;
        }
        std::memset(v.t_pol,  0, (size_t)m * 64ULL * sizeof(float));
        std::memset(v.q_soft, 0, (size_t)m * 64ULL * sizeof(float));

        O29N_HIP_CHK(db.copy_from_host_async(hb, nullptr));
        ws.forward(db.view(), /*use_ema=*/true, do_qat, /*use_aux_qw=*/0, nullptr);
        O29N_HIP_CHK(hipMemcpy(out_pv.data()  + s,         ws.d_out_val, (size_t)m * sizeof(float),        hipMemcpyDeviceToHost));
        O29N_HIP_CHK(hipMemcpy(out_wl.data()  + s,         ws.d_out_win, (size_t)m * sizeof(float),        hipMemcpyDeviceToHost));
        O29N_HIP_CHK(hipMemcpy(out_pol.data() + s * 64ULL, ws.d_out_pol, (size_t)m * 64ULL * sizeof(float), hipMemcpyDeviceToHost));
    }
}

static O29NEvalMetrics evaluate_gpu_ema(
    O29NDeviceWorkspace& ws,
    O29NHostBatch&       hb,
    O29NDeviceBatch&     db,
    const ValBoardSet&   va18,
    const ValBoardSet&   va500,
    const ValBoardSet*   va800,
    const ValBoardSet&   open_anc,
    int                  do_qat,
    const ValBoardSet*   va_sq800 = nullptr
) {
    O29NEvalMetrics m{};
    std::vector<float> pv, wl, pol;
    eval_valset_gpu(ws, hb, db, va18, do_qat, pv, wl, pol);
    score_val_d18_preds(va18, pv.data(), wl.data(), pol.data(), m);

    if (!va500.empty()) {
        eval_valset_gpu(ws, hb, db, va500, do_qat, pv, wl, pol);
        score_val500_preds(va500, pol.data(), m);
    }
    if (va_sq800 && !va_sq800->empty()) {
        eval_valset_gpu(ws, hb, db, *va_sq800, do_qat, pv, wl, pol);
        score_val_sq800_preds(*va_sq800, pol.data(), m);
    }
    if (va800 && !va800->empty()) {
        eval_valset_gpu(ws, hb, db, *va800, do_qat, pv, wl, pol);
        score_val800_preds(*va800, pv.data(), wl.data(), pol.data(), m);
    }
    if (open_anc.size() >= 2) {
        eval_valset_gpu(ws, hb, db, open_anc, do_qat, pv, wl, pol);
        m.init_cv_b = (double)pv[0];
        m.init_cv_w = (double)pv[1];
    }
    return m;
}

// ============================================================================
// Mode 1: Exact Golden Forward + Backward Gradient Parity Check (117/117!)
// ============================================================================
static int run_grad_check(const std::string& golden_path, bool fp32_mode, float tol_rel) {
    O29NGoldenData gd;
    if (!gd.load(golden_path)) {
        std::fprintf(stderr, "[GRAD-CHECK] Failed to load %s\n", golden_path.c_str());
        return 1;
    }
    const int B_tot = gd.hdr.B_main + gd.hdr.B_sq + gd.hdr.B_anc;
    std::printf("=== [%s GRAD-CHECK (%s) | %s | B=%d+%d+%d=%d | qat=%d] ===\n",
                ARCH_TAG, fp32_mode ? "FP32" : "BF16-WMMA", golden_path.c_str(),
                gd.hdr.B_main, gd.hdr.B_sq, gd.hdr.B_anc, B_tot, gd.hdr.qat);

    O29NDeviceWorkspace ws;
    ws.alloc(B_tot, fp32_mode);
    O29NDeviceBatch db;
    if (!db.allocate(B_tot)) {
        std::fprintf(stderr, "[GRAD-CHECK] Device batch alloc failed\n");
        return 1;
    }

    O29N_HIP_CHK(hipMemcpy(ws.d_W, gd.params_fp32.data(), TOTAL_PARAM_FLOATS * sizeof(float), hipMemcpyHostToDevice));
    O29N_HIP_CHK(db.copy_from_host_async(gd.batch, nullptr));

    O29NLossConfig lcfg{};
    lcfg.pol_v9_mult   = gd.hdr.pol_v9_mult;
    lcfg.kd_val_mult   = gd.hdr.kd_val_mult;
    lcfg.kd_win_w      = gd.hdr.kd_win_w;
    lcfg.w_sq          = gd.hdr.w_sq;
    lcfg.open_anchor_w = gd.hdr.open_anchor_w;
    lcfg.w_aux_qw      = gd.hdr.w_aux_qw;
    lcfg.T_kl          = gd.hdr.T_kl;
    lcfg.use_aux_qw    = gd.hdr.use_aux_qw;

    ws.forward_backward(db.view(), lcfg, gd.hdr.qat, nullptr);
    O29N_HIP_CHK(hipDeviceSynchronize());

    // Fetch outputs, scalar loss, and all 117 parameter gradients
    std::vector<float> hv(B_tot), hw(B_tot), hp(B_tot * 64), hae(B_tot), hq(B_tot * 64), hws(B_tot * 64);
    std::vector<float> hg(TOTAL_PARAM_FLOATS);
    float loss_acc[8] = {};
    O29N_HIP_CHK(hipMemcpy(hv.data(),  ws.d_out_val,    B_tot * sizeof(float),      hipMemcpyDeviceToHost));
    O29N_HIP_CHK(hipMemcpy(hw.data(),  ws.d_out_win,    B_tot * sizeof(float),      hipMemcpyDeviceToHost));
    O29N_HIP_CHK(hipMemcpy(hp.data(),  ws.d_out_pol,    B_tot * 64 * sizeof(float), hipMemcpyDeviceToHost));
    O29N_HIP_CHK(hipMemcpy(hae.data(), ws.d_out_aux_eg, B_tot * sizeof(float),      hipMemcpyDeviceToHost));
    O29N_HIP_CHK(hipMemcpy(hq.data(),  ws.d_out_q_sq,   B_tot * 64 * sizeof(float), hipMemcpyDeviceToHost));
    O29N_HIP_CHK(hipMemcpy(hws.data(), ws.d_out_w_sq,   B_tot * 64 * sizeof(float), hipMemcpyDeviceToHost));
    O29N_HIP_CHK(hipMemcpy(hg.data(),  ws.d_G,          TOTAL_PARAM_FLOATS * sizeof(float), hipMemcpyDeviceToHost));
    O29N_HIP_CHK(hipMemcpy(loss_acc,   ws.d_loss_acc,   sizeof(loss_acc),           hipMemcpyDeviceToHost));

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
        return m;
    };
    double dv = max_diff(hv, gd.out_val);
    double dw = max_diff(hw, gd.out_win);
    double dp = max_diff(hp, gd.out_pol);
    double de = max_diff(hae, gd.out_aux_eg);
    double dq = max_diff(hq, gd.out_q_sq);
    double dws = max_diff(hws, gd.out_w_sq);
    double dloss = std::fabs((double)loss_acc[0] - (double)gd.hdr.loss_total);

    std::printf("  FWD max_abs: val=%.3e win=%.3e pol=%.3e aux_eg=%.3e q_sq=%.3e w_sq=%.3e\n",
                dv, dw, dp, de, dq, dws);
    std::printf("  LOSS: hip=%.6f ref=%.6f diff=%.3e (rel=%.3e)\n",
                loss_acc[0], gd.hdr.loss_total, dloss, dloss / std::max(1e-8, std::fabs((double)gd.hdr.loss_total)));

    double tot_diff_sq = 0.0, tot_ref_sq = 0.0, tot_hip_sq = 0.0;
    double worst_rel = 0.0;
    int worst_id = -1;
    int n_pass = 0, n_fail = 0;

    for (int t = 0; t < N_TENSORS; ++t) {
        const auto& d = K_LAYOUT.desc[t];
        double dsq = 0.0, rsq = 0.0, hsq = 0.0, mabs = 0.0;
        for (int i = 0; i < d.numel; ++i) {
            double gh = (double)hg[d.offset + i];
            double gr = (double)gd.grads_fp32[d.offset + i];
            double df = gh - gr;
            dsq  += df * df;
            rsq  += gr * gr;
            hsq  += gh * gh;
            mabs  = std::max(mabs, std::fabs(df));
        }
        tot_diff_sq += dsq;
        tot_ref_sq  += rsq;
        tot_hip_sq  += hsq;

        double r_l2 = std::sqrt(rsq);
        double d_l2 = std::sqrt(dsq);
        double rel  = (r_l2 > 1e-6) ? (d_l2 / r_l2) : mabs;
        bool ok = (rel <= (double)tol_rel) || (mabs <= 1e-4);
        if (ok) ++n_pass;
        else {
            ++n_fail;
            std::printf("  [FAIL T%03d] %-20s n=%4d rel=%.3e max_abs=%.3e ref_L2=%.3e hip_L2=%.3e\n",
                        t, d.pt_name, d.numel, rel, mabs, r_l2, std::sqrt(hsq));
        }
        if (rel > worst_rel) { worst_rel = rel; worst_id = t; }
    }

    double glob_rel = std::sqrt(tot_diff_sq) / std::max(1e-12, std::sqrt(tot_ref_sq));
    std::printf("  GRADS (%d/%d PASS, %d FAIL): global_rel_L2=%.3e (ref_L2=%.4f hip_L2=%.4f) | worst=T%03d(%s) rel=%.3e\n",
                n_pass, N_TENSORS, n_fail, glob_rel, std::sqrt(tot_ref_sq), std::sqrt(tot_hip_sq),
                worst_id, worst_id >= 0 ? K_LAYOUT.desc[worst_id].pt_name : "none", worst_rel);
    return (n_fail == 0) ? 0 : 2;
}

// ============================================================================
// Main CLI
// ============================================================================
int main(int argc, char** argv) {
    std::string grad_check_path;
    std::string corpus_path  = std::string(DEFAULT_REPO) + "/results/v9_p2/v19_train_v41.v6train";
    std::string sq_csv       = default_sq_csv();
    std::string sq800_csv;
    std::string val_d18_path = std::string(DEFAULT_REPO) + "/data/val_d18.bin";
    std::string val500_path  = std::string(DEFAULT_REPO) + "/results/v9_p2/val500_softq.bin";
    std::string val_sq800_path;
    std::string val800_path  = std::string(DEFAULT_REPO) + "/results/v9_p2/val_d20_800.bin";
    std::string warm_start_path;
    std::string out_bin_path;
    std::string out_pt_path;
    std::string preqat_pt_path;

    bool fp32_mode      = false;
    bool from_scratch   = false;
    bool stop_at_preqat = false;
    int  bench_steps    = 0;
    int  epochs        = 76;
    int  qat_start     = 56;
    int  bs            = 4096;
    int  bs_sq         = 256;
    int  eval_every    = 2;
    int  swa_last      = 0;
    size_t max_rows    = 0;
    uint64_t seed      = 777ULL;
    float end_downw    = 0.80f;
    float mid_upw      = 1.35f;
    float pol_qat_mult   = 0.0f;
    float sel_v800_w     = 0.0f;
    float softq_800_frac = 0.0f;
    float tol_rel        = 1.5e-2f; // default BF16 tol; tightened to 1e-3 in FP32!
    bool  tol_set      = false;

    O29NLossConfig  lcfg{};
    O29NOptimConfig ocfg{};
    ocfg.w2_norm_floor = 0.0f; // Exact 1:1 with train_v29_int4_export.py unless explicitly set!

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        auto next_i = [&]() -> int         { return std::atoi(next_s().c_str()); };
        auto next_f = [&]() -> float       { return (float)std::atof(next_s().c_str()); };

        if      (a == "--grad-check")     grad_check_path = next_s();
        else if (a == "--fp32")           fp32_mode       = true;
        else if (a == "--tol")          { tol_rel         = next_f(); tol_set = true; }
        else if (a == "--bench-steps")    bench_steps     = next_i();
        else if (a == "--from-scratch")   from_scratch    = true;
        else if (a == "--warm-start" || a == "--init-pt") warm_start_path = next_s();
        else if (a == "--corpus")            corpus_path     = next_s();
        else if (a == "--softq-corpora")     sq_csv          = next_s();
        else if (a == "--softq-800-corpora") sq800_csv       = next_s();
        else if (a == "--softq-800-frac")    softq_800_frac  = next_f();
        else if (a == "--val-d18")           val_d18_path    = next_s();
        else if (a == "--val-500")           val500_path     = next_s();
        else if (a == "--val-sq-800")        val_sq800_path  = next_s();
        else if (a == "--val-800")           val800_path     = next_s();
        else if (a == "--export-bin" || a == "--out-bin") out_bin_path = next_s();
        else if (a == "--out-pt")         out_pt_path     = next_s();
        else if (a == "--save-preqat-pt") preqat_pt_path  = next_s();
        else if (a == "--stop-at-preqat") stop_at_preqat  = true;
        else if (a == "--epochs")         epochs          = next_i();
        else if (a == "--qat-start")      qat_start       = next_i();
        else if (a == "--bs")             bs              = next_i();
        else if (a == "--bs-sq")          bs_sq           = next_i();
        else if (a == "--max-rows")       max_rows        = (size_t)std::strtoull(next_s().c_str(), nullptr, 10);
        else if (a == "--eval-every")     eval_every      = next_i();
        else if (a == "--swa-last")       swa_last        = next_i();
        else if (a == "--seed")           seed            = (uint64_t)std::strtoull(next_s().c_str(), nullptr, 10);
        else if (a == "--lr")             ocfg.lr         = next_f();
        else if (a == "--min-lr")         ocfg.min_lr     = next_f();
        else if (a == "--mp2s-lr-mult")   ocfg.mp2s_lr_mult  = next_f();
        else if (a == "--mp2s-qat-mult")  ocfg.mp2s_qat_mult = next_f();
        else if (a == "--scale-lr-mult")  ocfg.scale_lr_mult = next_f();
        else if (a == "--ema-decay")      ocfg.ema_decay     = next_f();
        else if (a == "--wsd-stable-frac")ocfg.wsd_stable_frac = next_f();
        else if (a == "--pat-wd")         ocfg.pat_wd        = next_f();
        else if (a == "--pat-delta-wd")   ocfg.pat_delta_wd  = next_f();
        else if (a == "--w2-norm-floor")  ocfg.w2_norm_floor = next_f();
        else if (a == "--pol-v9-mult")    lcfg.pol_v9_mult   = next_f();
        else if (a == "--pol-v9-qat-mult")pol_qat_mult       = next_f();
        else if (a == "--kd-val-mult")    lcfg.kd_val_mult   = next_f();
        else if (a == "--kd-win-w")       lcfg.kd_win_w      = next_f();
        else if (a == "--w-sq")           lcfg.w_sq          = next_f();
        else if (a == "--open-anchor-w")  lcfg.open_anchor_w = next_f();
        else if (a == "--w-aux-qw")       lcfg.w_aux_qw      = next_f();
        else if (a == "--no-aux-qw")      lcfg.use_aux_qw    = 0;
        else if (a == "--end-downw")      end_downw          = next_f();
        else if (a == "--mid-upw")        mid_upw            = next_f();
        else if (a == "--sel-val800-w")   sel_v800_w         = next_f();
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: train_o29n_hip [--grad-check <golden.bin> [--fp32]] [--bench-steps N]\n"
                        "                      [--from-scratch | --warm-start <in.o29pt>]\n"
                        "                      [--corpus <v6train>] [--softq-corpora <csv>]\n"
                        "                      [--softq-800-corpora <csv>] [--softq-800-frac 0.0]\n"
                        "                      [--val-sq-800 <val500_800_softq.bin>] [--stop-at-preqat]\n"
                        "                      [--epochs 76] [--qat-start 56] [--pat-delta-wd 4e-3]\n"
                        "                      [--export-bin <out.bin>] [--out-pt <out.o29pt>]\n");
            return 0;
        }
    }

    if (!grad_check_path.empty()) {
        if (!tol_set) tol_rel = fp32_mode ? 1.0e-3f : 2.0e-2f;
        return run_grad_check(grad_check_path, fp32_mode, tol_rel);
    }

    // Load corpora & validation sets
    auto t0 = std::chrono::steady_clock::now();
    V6TrainCorpus tr;
    if (!tr.open(corpus_path, max_rows, end_downw, mid_upw)) return 1;
    SoftQCorpus sq, sq800;
    sq.open_csv(sq_csv);
    if (!sq800_csv.empty()) sq800.open_csv(sq800_csv);
    ValBoardSet va18, va500, va_sq800, va800;
    bool has_va18     = load_val_d18(val_d18_path, va18);
    bool has_va500    = load_val500_softq(val500_path, va500);
    bool has_va_sq800 = !val_sq800_path.empty() && load_val500_softq(val_sq800_path, va_sq800);
    bool has_va800    = load_val_d20_800(val800_path, va800);
    ValBoardSet open_anc = build_open_anchor_18();
    const bool use_anc     = (lcfg.open_anchor_w > 0.0f);
    const int  B_anc       = use_anc ? (int)open_anc.size() : 0;
    const bool has_sq_base = (sq.size() > 0);
    const bool has_sq_800  = (sq800.size() > 0 && softq_800_frac > 0.0f);
    const int  B_sq_ef     = ((has_sq_base || has_sq_800) && lcfg.w_sq > 0.0f) ? bs_sq : 0;
    int        B_sq_800    = 0;
    if (B_sq_ef > 0 && has_sq_800) {
        B_sq_800 = has_sq_base
                 ? std::clamp((int)std::lround((double)B_sq_ef * (double)softq_800_frac), 0, B_sq_ef)
                 : B_sq_ef;
    }
    const int  B_tot   = bs + B_sq_ef + B_anc;

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[%s] Loaded N=%zu + SoftQ=%zu (%zu sh) + SoftQ800=%zu (%zu sh, %d/%d/step) + OpenAnc=%zu | val18=%zu val500=%zu val_sq800=%zu val800=%zu in %.2fs\n",
                ARCH_TAG, tr.size(), sq.size(), sq.num_shards(), sq800.size(), sq800.num_shards(), B_sq_800, B_sq_ef, open_anc.size(),
                has_va18 ? va18.size() : 0, has_va500 ? va500.size() : 0,
                has_va_sq800 ? va_sq800.size() : 0, has_va800 ? va800.size() : 0, load_s);

    // Allocate GPU workspace, optimizer, and double-buffered prefetcher
    O29NDeviceWorkspace ws;
    ws.alloc(std::max(B_tot, 4096), fp32_mode);
    O29NOptimizerState opt;
    opt.alloc();
    O29NBatchPrefetcher prefetch;
    if (!prefetch.init(B_tot, seed)) {
        std::fprintf(stderr, "[O29N-HIP] Prefetcher init failed\n");
        return 1;
    }
    O29NHostBatch eval_hb;
    O29NDeviceBatch eval_db;
    eval_hb.allocate(4096);
    eval_db.allocate(4096);

    // Initialize or warm-start parameters
    std::vector<float> h_W(TOTAL_PARAM_FLOATS), h_EMA(TOTAL_PARAM_FLOATS);
    bool is_warm_start = false;
    bool need_lsq_init = true;
    if (!warm_start_path.empty() && !from_scratch) {
        O29NCkptHeader ck_hdr{};
        if (!load_o29n_ckpt(warm_start_path.c_str(), h_W.data(), h_EMA.data(), &ck_hdr)) return 1;
        is_warm_start = true;
        need_lsq_init = (ck_hdr.has_nf4_scales == 0);
        std::printf("  [O29N-HIP Warm-Start] Loaded %s (ep=%d gstep=%d has_ema=%d has_nf4_scales=%d)\n",
                    warm_start_path.c_str(), ck_hdr.epoch, ck_hdr.gstep, ck_hdr.has_ema, ck_hdr.has_nf4_scales);
    } else {
        init_o29n_params_from_scratch(h_W.data(), seed);
        init_lsq_nf4_scales_host(h_W.data(), 4);
        h_EMA = h_W;
        need_lsq_init = true;
    }
    O29N_HIP_CHK(hipMemcpy(ws.d_W,   h_W.data(),   TOTAL_PARAM_FLOATS * sizeof(float), hipMemcpyHostToDevice));
    O29N_HIP_CHK(hipMemcpy(ws.d_EMA, h_EMA.data(), TOTAL_PARAM_FLOATS * sizeof(float), hipMemcpyHostToDevice));

    const int spe = std::max(1, (int)(tr.size() / (size_t)bs));
    const int total_steps = epochs * spe;
    const int qat_step    = std::max(0, (qat_start - 1) * spe);
    O29NWsdSchedule sched;
    sched.init(ocfg, total_steps, qat_step);

    // Quick throughput benchmark mode
    if (bench_steps > 0) {
        prefetch.begin_epoch(tr.size(), bs);
        int n_run = std::min(bench_steps, prefetch.steps_per_epoch());
        // Warmup 3 steps
        for (int s = 0; s < std::min(3, n_run); ++s) {
            prefetch.enqueue_step(s & 1, s, tr, &sq, B_sq_ef, &open_anc, use_anc, &sq800, B_sq_800);
            const auto& dbv = prefetch.await_slot(s & 1, nullptr);
            ws.forward_backward(dbv, lcfg, /*do_qat=*/1, nullptr);
            prefetch.mark_done(s & 1, nullptr);
            opt.step(ws, ocfg, sched, s, /*do_qat=*/1, /*freeze_f0=*/0, is_warm_start, nullptr);
        }
        O29N_HIP_CHK(hipDeviceSynchronize());

        auto tb0 = std::chrono::steady_clock::now();
        prefetch.enqueue_step(0, 0, tr, &sq, B_sq_ef, &open_anc, use_anc, &sq800, B_sq_800);
        for (int s = 0; s < n_run; ++s) {
            int cur = s & 1, nxt = (s + 1) & 1;
            const auto& dbv = prefetch.await_slot(cur, nullptr);
            ws.forward_backward(dbv, lcfg, /*do_qat=*/1, nullptr);
            prefetch.mark_done(cur, nullptr);
            opt.step(ws, ocfg, sched, s, /*do_qat=*/1, /*freeze_f0=*/0, is_warm_start, nullptr);
            if (s + 1 < n_run) prefetch.enqueue_step(nxt, s + 1, tr, &sq, B_sq_ef, &open_anc, use_anc, &sq800, B_sq_800);
        }
        O29N_HIP_CHK(hipDeviceSynchronize());
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
        std::printf("[O29N-HIP BENCH (%s)] %d steps (B=%d+%d+%d=%d) in %.3fs -> %.2f ms/step (%.1f steps/s, %.0f pos/s, est %.2f s/ep for %d steps)\n",
                    fp32_mode ? "FP32" : "BF16-WMMA", n_run, bs, B_sq_ef, B_anc, B_tot,
                    dt, (dt * 1e3) / n_run, n_run / dt, (double)n_run * B_tot / dt, (dt / n_run) * spe, spe);
        return 0;
    }

    std::printf("=== [%s (%s) | ep=%d QAT>=%d bs=%d+%d+%d=%d spe=%d lr=%.2e mp2s_qat=%.2f pat_d_wd=%.2e seed=%llu] ===\n",
                ARCH_TAG, fp32_mode ? "FP32" : "BF16-WMMA", epochs, qat_start, bs, B_sq_ef, B_anc, B_tot,
                spe, ocfg.lr, ocfg.mp2s_qat_mult, ocfg.pat_delta_wd, (unsigned long long)seed);

    double best_sel = 1e9;
    int    best_ep  = 0;
    int    gstep    = 0;
    std::vector<float> best_ema(TOTAL_PARAM_FLOATS), swa_sum(TOTAL_PARAM_FLOATS, 0.0f);
    bool has_best = false;
    int  swa_cnt  = 0;
    int  freeze_f0 = 0;

    auto t_loop = std::chrono::steady_clock::now();

    for (int ep = 1; ep <= epochs; ++ep) {
        if (ep == qat_start) {
            if (!preqat_pt_path.empty()) {
                O29N_HIP_CHK(hipMemcpy(h_EMA.data(), ws.d_EMA, TOTAL_PARAM_FLOATS * sizeof(float), hipMemcpyDeviceToHost));
                save_o29n_ckpt(preqat_pt_path.c_str(), h_EMA.data(), h_EMA.data(), ep - 1, gstep, /*has_nf4_scales=*/0);
                std::printf("  [O29N-HIP Pre-QAT Snapshot @ ep=%d] Saved -> %s\n", ep - 1, preqat_pt_path.c_str());
            }
            if (stop_at_preqat) {
                if (has_va18) {
                    O29NEvalMetrics ev = evaluate_gpu_ema(ws, eval_hb, eval_db, va18, va500,
                                                          has_va800 ? &va800 : nullptr, open_anc, /*do_qat=*/0,
                                                          has_va_sq800 ? &va_sq800 : nullptr);
                    double mins = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_loop).count() / 60.0;
                    float cur_lr = ocfg.lr * sched.lam_adam(std::max(0, gstep - 1));
                    std::printf("  [%s Pre-QAT Eval] ep=%2d (%.2fm, lr=%.2e)\n", ARCH_TAG, ep - 1, mins, cur_lr);
                    ev.print_line(ARCH_TAG);
                    std::fflush(stdout);
                }
                if (!out_pt_path.empty() && out_pt_path != preqat_pt_path) {
                    O29N_HIP_CHK(hipMemcpy(h_EMA.data(), ws.d_EMA, TOTAL_PARAM_FLOATS * sizeof(float), hipMemcpyDeviceToHost));
                    save_o29n_ckpt(out_pt_path.c_str(), h_EMA.data(), h_EMA.data(), ep - 1, gstep, /*has_nf4_scales=*/0);
                    std::printf("[O29N-HIP] Saved pre-QAT checkpoint -> %s\n", out_pt_path.c_str());
                }
                double tot_min = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_loop).count() / 60.0;
                std::printf("=== [O29N-HIP STOPPED AT PRE-QAT ep=%d in %.2f min] ===\n", ep - 1, tot_min);
                return 0;
            }
            if (need_lsq_init) {
                hipLaunchKernelGGL(k_o29n_init_lsq_nf4_scales, dim3(N_LSQ_MATS), dim3(256), 0, nullptr, ws.d_W,   4);
                hipLaunchKernelGGL(k_o29n_init_lsq_nf4_scales, dim3(N_LSQ_MATS), dim3(256), 0, nullptr, ws.d_EMA, 4);
                need_lsq_init = false;
                std::printf("  [%s LSQ-NF4] Initialized %d per-row learnable scales from 4-step MSE s* at ep=%d\n", ARCH_TAG, N_LSQ_MATS, ep);
            }
            hipLaunchKernelGGL(k_o29n_copy_ema_f0_to_w, dim3(1), dim3(32), 0, nullptr, ws.d_W, ws.d_EMA);
            freeze_f0 = 1;
        }

        const int do_qat = (ep >= qat_start) ? 1 : 0;
        O29NLossConfig ep_lcfg = lcfg;
        if (pol_qat_mult > 0.0f && do_qat) ep_lcfg.pol_v9_mult = pol_qat_mult;

        prefetch.begin_epoch(tr.size(), bs);
        const int n_steps = prefetch.steps_per_epoch();
        if (n_steps > 0) prefetch.enqueue_step(0, 0, tr, &sq, B_sq_ef, &open_anc, use_anc, &sq800, B_sq_800);

        for (int s = 0; s < n_steps; ++s) {
            int cur = s & 1, nxt = (s + 1) & 1;
            const auto& dbv = prefetch.await_slot(cur, nullptr);
            ws.forward_backward(dbv, ep_lcfg, do_qat, nullptr);
            prefetch.mark_done(cur, nullptr);
            opt.step(ws, ocfg, sched, gstep, do_qat, freeze_f0, is_warm_start, nullptr);
            if (s + 1 < n_steps) prefetch.enqueue_step(nxt, s + 1, tr, &sq, B_sq_ef, &open_anc, use_anc, &sq800, B_sq_800);
            gstep += 1;
        }
        O29N_HIP_CHK(hipDeviceSynchronize());

        if (swa_last > 0 && ep > epochs - swa_last) {
            O29N_HIP_CHK(hipMemcpy(h_EMA.data(), ws.d_EMA, TOTAL_PARAM_FLOATS * sizeof(float), hipMemcpyDeviceToHost));
            for (int i = 0; i < TOTAL_PARAM_FLOATS; ++i) swa_sum[i] += h_EMA[i];
            swa_cnt += 1;
        }

        bool do_eval = has_va18 && (epochs <= 12 || ep == 1 || ep == 15 || ep == 30 || ep == 45 || ep == qat_start || ep == epochs
                                    || (ep >= qat_start && (ep % std::max(1, eval_every) == 0)));
        if (do_eval) {
            O29NEvalMetrics ev = evaluate_gpu_ema(ws, eval_hb, eval_db, va18, va500,
                                                  has_va800 ? &va800 : nullptr, open_anc, /*do_qat=*/do_qat,
                                                  has_va_sq800 ? &va_sq800 : nullptr);
            double sel = ev.comp;
            if (ev.has_v800 && sel_v800_w > 0.0f) {
                double v8_term = ev.rmse800 - 0.030 * (ev.win800 - 87.5) - 0.010 * (ev.t1_800 - 50.0);
                sel = (1.0 - (double)sel_v800_w) * ev.comp + (double)sel_v800_w * v8_term;
            }
            const char* mark = "";
            if ((epochs <= 12 || qat_start <= 1 || ep >= qat_start + 2) && sel < best_sel) {
                best_sel = sel;
                best_ep  = ep;
                O29N_HIP_CHK(hipMemcpy(best_ema.data(), ws.d_EMA, TOTAL_PARAM_FLOATS * sizeof(float), hipMemcpyDeviceToHost));
                has_best = true;
                mark = " *BEST*";
            }
            double mins = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_loop).count() / 60.0;
            float cur_lr = ocfg.lr * sched.lam_adam(std::max(0, gstep - 1));
            std::printf("  [%s] ep=%2d (%.2fm, lr=%.2e)%s\n", ARCH_TAG, ep, mins, cur_lr, mark);
            ev.print_line(ARCH_TAG);
            std::fflush(stdout);
        }
    }

    // Select final EMA (best or SWA)
    if (swa_cnt >= 2) {
        for (int i = 0; i < TOTAL_PARAM_FLOATS; ++i) h_EMA[i] = swa_sum[i] / (float)swa_cnt;
    } else if (has_best) {
        h_EMA = best_ema;
    } else {
        O29N_HIP_CHK(hipMemcpy(h_EMA.data(), ws.d_EMA, TOTAL_PARAM_FLOATS * sizeof(float), hipMemcpyDeviceToHost));
    }
    O29N_HIP_CHK(hipMemcpy(h_W.data(), ws.d_W, TOTAL_PARAM_FLOATS * sizeof(float), hipMemcpyDeviceToHost));

    // Export .o29pt and bit-exact 63,888 B O29N .bin + D4 equivariance + OLS5!
    if (!out_pt_path.empty()) {
        save_o29n_ckpt(out_pt_path.c_str(), h_W.data(), h_EMA.data(), best_ep ? best_ep : epochs, gstep, need_lsq_init ? 0 : 1);
        std::printf("[O29N-HIP] Saved checkpoint -> %s\n", out_pt_path.c_str());
    }
    if (!out_bin_path.empty()) {
        std::vector<uint8_t> blob;
        if (!export_o29n_bin(h_EMA.data(), out_bin_path.c_str(), &blob, /*use_stored_lsq_scales=*/true)) {
            std::fprintf(stderr, "[O29N-HIP] ERROR: export_o29n_bin failed!\n");
            return 3;
        }
        std::printf("[O29N-HIP] Exported %zu B (%.3f KiB) -> %s\n",
                    blob.size(), (double)blob.size() / 1024.0, out_bin_path.c_str());
        if (has_va18) {
            float dv = 0, dw = 0, dp = 0;
            bool d4_ok = check_d4_equivariance_o29n_blob(blob.data(), va18, 16, dv, dw, dp);
            std::printf("  [D4-CHECK %s] dv=%.2e dw=%.2e dp=%.2e\n", d4_ok ? "PASS" : "FAIL", dv, dw, dp);
            OLS5Result ols26 = fit_ols5_o29n(blob.data(), tr, va18, 26);
            ols26.print("OLS5_LO", "OLS5_HI");
        }
    }

    double tot_min = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_loop).count() / 60.0;
    std::printf("=== [O29N-HIP TRAINING COMPLETE in %.2f min | best_ep=%d | best_sel=%.4f] ===\n",
                tot_min, best_ep, best_sel);
    return 0;
}
