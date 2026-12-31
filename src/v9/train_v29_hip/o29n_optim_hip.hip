#pragma once
// ============================================================================
// Aoi-64 O29N Standalone Native C++ / RDNA4 (gfx1201) HIP Trainer
// Native GPU-Resident MP-2S (Coupled Newton-Schulz p=1/4, strict FP32 in LDS)
// + Fused AdamW + Global Grad-Norm Clip + EMA + WSD Schedule + LSQ-NF4 Init
//
// ZERO Python / ZERO PyTorch / ZERO CUDA / ZERO rocBLAS!
// Exact 1:1 match with `MP2SOptimizer` (train_v25_swar_export.py:404-466) and
// `train_v29_int4_export.py` optimizer/scheduler/EMA setup!
// ============================================================================

#include "o29n_train_common.hpp"
#include "o29n_train_kernels.hip"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace o29n_train {

struct DevMp2sMeta {
    int offset;
    int R;
    int K;
};

struct DevOptimTensorMeta {
    int offset;
    int numel;
    int opt_grp; // OptGroup
};

__constant__ DevMp2sMeta        c_o29n_mp2s_meta[13];
__constant__ DevOptimTensorMeta c_o29n_opt_meta[N_TENSORS];

inline void init_o29n_optim_constants() {
    DevMp2sMeta        h_mp[13];
    DevOptimTensorMeta h_om[N_TENSORS];
    int mp_idx = 0;
    for (int i = 0; i < N_TENSORS; ++i) {
        const auto& d = K_LAYOUT.desc[i];
        h_om[i] = {d.offset, d.numel, (int)d.opt_grp};
        if (d.opt_grp == OptGroup::MP2S) {
            h_mp[mp_idx++] = {d.offset, d.d0, d.d1};
        }
    }
    O29N_HIP_CHK(hipMemcpyToSymbol(HIP_SYMBOL(c_o29n_mp2s_meta), h_mp, sizeof(h_mp)));
    O29N_HIP_CHK(hipMemcpyToSymbol(HIP_SYMBOL(c_o29n_opt_meta),  h_om, sizeof(h_om)));
}

// ============================================================================
// Kernel 1: Global Gradient Norm^2 (with optional F0 freeze)
// Grid = 1, Block = 256 (85,642 floats = 335 floats/thread -> < 3 us!)
// ============================================================================
__global__ void k_o29n_grad_norm_and_clip(
    float* __restrict__ G,
    int freeze_f0,
    float max_norm,
    float* __restrict__ d_clip_scale_out // [2]: [0]=clip_scale, [1]=gnorm
) {
    const int tx = threadIdx.x;
    if (freeze_f0) {
        const int f0_lo_off = K_LAYOUT.desc[P_F0_LO].offset;
        const int f0_hi_off = K_LAYOUT.desc[P_F0_HI].offset;
        if (tx < F0_DIM) {
            G[f0_lo_off + tx] = 0.0f;
            G[f0_hi_off + tx] = 0.0f;
        }
    }
    __syncthreads();

    float sq = 0.0f;
    for (int i = tx; i < TOTAL_PARAM_FLOATS; i += blockDim.x) {
        float g = G[i];
        sq = fmaf(g, g, sq);
    }
    sq = o29n_wave32_sum(sq);
    __shared__ float s_w[8];
    if ((tx & 31) == 0) s_w[tx >> 5] = sq;
    __syncthreads();

    if (tx == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        float gnorm = sqrtf(tot);
        float scale = (max_norm > 0.0f && gnorm > max_norm) ? (max_norm / (gnorm + 1e-6f)) : 1.0f;
        d_clip_scale_out[0] = scale;
        d_clip_scale_out[1] = gnorm;
    }
}

// ============================================================================
// Kernel 2: Native GPU-Resident MP-2S Step (13 matrices, m<=48, n<=96, strict FP32 in LDS!)
// Grid = 13, Block = 256 (55.3 KB LDS, 100% resident in CU-LDS, < 30 us total!)
// Exact match with `MP2SOptimizer.step` in train_v25_swar_export.py:404-466!
// ============================================================================
__global__ void k_o29n_mp2s_step(
    float* __restrict__ W,
    float* __restrict__ EMA,
    const float* __restrict__ G,
    float* __restrict__ mp2s_buf,         // [TOTAL_PARAM_FLOATS] (indexed by param offset)
    const float* __restrict__ d_clip_info, // [0]=clip_scale
    float lr,
    float beta,
    float wd,
    float eps,
    int   ns_iters,
    float ema_decay,
    float w2_norm_floor
) {
    const int mat_id = blockIdx.x;
    if (mat_id >= 13) return;
    const DevMp2sMeta mm = c_o29n_mp2s_meta[mat_id];
    const int tx = threadIdx.x;

    const int R = mm.R;
    const int K = mm.K;
    const bool transp = (R > K);
    const int m = transp ? K : R; // <= 48!
    const int n = transp ? R : K; // <= 96!
    const int mn = m * n;
    const int mm_sz = m * m;

    // 55,296 B exact CU-LDS (fits in 64 KB with headroom!)
    __shared__ float s_X[48 * 96];
    __shared__ float s_Y[48 * 48];
    __shared__ float s_tmp[48 * 48];
    __shared__ union {
        struct {
            float Z[48 * 48];
            float T[48 * 48];
        } ns;
        float out[48 * 96];
    } s_u;
    __shared__ float s_red[8];

    const float clip_sc = d_clip_info[0];
    const float* g_ptr  = G        + mm.offset;
    float*       w_ptr  = W        + mm.offset;
    float*       e_ptr  = EMA      + mm.offset;
    float*       b_ptr  = mp2s_buf + mm.offset;

    // 1. Nesterov momentum update + transpose into s_X[m, n] + L2 norm
    float sq_sum = 0.0f;
    for (int i = tx; i < mn; i += blockDim.x) {
        float g   = g_ptr[i] * clip_sc;
        float buf = fmaf(beta, b_ptr[i], g);
        b_ptr[i]  = buf;
        float xv  = fmaf(beta, buf, g);
        sq_sum    = fmaf(xv, xv, sq_sum);

        int r = i / K;
        int k = i - r * K;
        int dst_idx = transp ? (k * n + r) : (r * n + k);
        s_X[dst_idx] = xv;
    }
    sq_sum = o29n_wave32_sum(sq_sum);
    if ((tx & 31) == 0) s_red[tx >> 5] = sq_sum;
    __syncthreads();
    if (tx == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = 1.0f / fmaxf(sqrtf(tot), 1e-8f);
    }
    __syncthreads();

    const float inv_nrm = s_red[0];
    for (int i = tx; i < mn; i += blockDim.x) s_X[i] *= inv_nrm;
    __syncthreads();

    // 2. Z = (Xn @ Xn^T + eps * I) / (1 + eps), Y = I
    const float scale     = 1.0f + eps;
    const float inv_scale = 1.0f / scale;
    for (int i = tx; i < mm_sz; i += blockDim.x) {
        int r = i / m;
        int c = i - r * m;
        float dot = 0.0f;
        const float* xr = s_X + r * n;
        const float* xc = s_X + c * n;
        for (int k = 0; k < n; ++k) dot = fmaf(xr[k], xc[k], dot);
        if (r == c) dot += eps;
        s_u.ns.Z[i] = dot * inv_scale;
        s_Y[i]      = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // 3. Coupled Newton-Schulz p = 1/4 iterations
    for (int it = 0; it < ns_iters; ++it) {
        // T = 0.25 * (5*I - Z)
        for (int i = tx; i < mm_sz; i += blockDim.x) {
            int r = i / m, c = i - r * m;
            float diag5 = (r == c) ? 5.0f : 0.0f;
            s_u.ns.T[i] = 0.25f * (diag5 - s_u.ns.Z[i]);
        }
        __syncthreads();

        // tmp = Y @ T
        for (int i = tx; i < mm_sz; i += blockDim.x) {
            int r = i / m, c = i - r * m;
            float s = 0.0f;
            for (int k = 0; k < m; ++k) s = fmaf(s_Y[r * m + k], s_u.ns.T[k * m + c], s);
            s_tmp[i] = s;
        }
        __syncthreads();
        for (int i = tx; i < mm_sz; i += blockDim.x) s_Y[i] = s_tmp[i];
        __syncthreads();

        // tmp = T @ T (T2)
        for (int i = tx; i < mm_sz; i += blockDim.x) {
            int r = i / m, c = i - r * m;
            float s = 0.0f;
            for (int k = 0; k < m; ++k) s = fmaf(s_u.ns.T[r * m + k], s_u.ns.T[k * m + c], s);
            s_tmp[i] = s;
        }
        __syncthreads();

        // T = T2 @ T2 (T4)
        for (int i = tx; i < mm_sz; i += blockDim.x) {
            int r = i / m, c = i - r * m;
            float s = 0.0f;
            for (int k = 0; k < m; ++k) s = fmaf(s_tmp[r * m + k], s_tmp[k * m + c], s);
            s_u.ns.T[i] = s;
        }
        __syncthreads();

        // tmp = Z @ T4
        for (int i = tx; i < mm_sz; i += blockDim.x) {
            int r = i / m, c = i - r * m;
            float s = 0.0f;
            for (int k = 0; k < m; ++k) s = fmaf(s_u.ns.Z[r * m + k], s_u.ns.T[k * m + c], s);
            s_tmp[i] = s;
        }
        __syncthreads();
        for (int i = tx; i < mm_sz; i += blockDim.x) s_u.ns.Z[i] = s_tmp[i];
        __syncthreads();
    }

    // 4. out = (Y * (1+eps)^-0.25) @ Xn -> write into s_u.out[m, n] & compute RMS
    const float inv_scale_q = powf(scale, -0.25f);
    float out_sq = 0.0f;
    for (int i = tx; i < mn; i += blockDim.x) {
        int r = i / n;
        int c = i - r * n;
        float s = 0.0f;
        for (int k = 0; k < m; ++k) s = fmaf(s_Y[r * m + k], s_X[k * n + c], s);
        float v = s * inv_scale_q;
        s_u.out[i] = v;
        out_sq = fmaf(v, v, out_sq);
    }
    out_sq = o29n_wave32_sum(out_sq);
    if ((tx & 31) == 0) s_red[tx >> 5] = out_sq;
    __syncthreads();
    if (tx == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = 1.0f / fmaxf(sqrtf(tot / (float)mn), 1e-8f);
    }
    __syncthreads();

    // 5. Divide by RMS, decoupled WD, step W, update EMA!
    const float inv_rms = s_red[0];
    const float wd_fac  = 1.0f - lr * wd;
    const float one_m_e = 1.0f - ema_decay;
    for (int i = tx; i < mn; i += blockDim.x) {
        int r = i / K;
        int k = i - r * K;
        int src_idx = transp ? (k * n + r) : (r * n + k);
        float step_v = s_u.out[src_idx] * inv_rms;
        float p = w_ptr[i] * wd_fac - lr * step_v;
        w_ptr[i] = p;
        e_ptr[i] = fmaf(ema_decay, e_ptr[i], one_m_e * p);
    }

    // Optional per-row norm floor (disabled when w2_norm_floor <= 0.0f)
    if (w2_norm_floor > 0.0f) {
        __syncthreads();
        const int n_waves = blockDim.x >> 5;
        const int wid = tx >> 5;
        const int lane = tx & 31;
        for (int r = wid; r < R; r += n_waves) {
            float rs = 0.0f;
            for (int k = lane; k < K; k += 32) {
                float v = w_ptr[r * K + k];
                rs = fmaf(v, v, rs);
            }
            float rn = sqrtf(o29n_wave32_sum(rs));
            if (rn > 1e-8f && rn < w2_norm_floor) {
                float sc = w2_norm_floor / rn;
                for (int k = lane; k < K; k += 32) w_ptr[r * K + k] *= sc;
            }
        }
    }
}

// ============================================================================
// Kernel 3: Fused AdamW + EMA Step for ALL Non-MP2S Tensors (OTH, PAT, F0, SCALE)
// Grid = N_TENSORS (117), Block = 256
// ============================================================================
__global__ void k_o29n_adamw_ema_step(
    float* __restrict__ W,
    float* __restrict__ EMA,
    const float* __restrict__ G,
    float* __restrict__ adam_m,
    float* __restrict__ adam_v,
    const float* __restrict__ d_clip_info,
    float lr_oth, float wd_oth,
    float lr_pat, float wd_pat,
    float lr_pat_d, float wd_pat_d,
    float lr_f0,  float wd_f0,
    float lr_sc,  float wd_sc,
    float beta1, float beta2, float eps,
    float bc1_inv, float bc2_inv,
    float sc_bc1_inv, float sc_bc2_inv,
    float ema_decay,
    int   freeze_f0,
    int   do_qat
) {
    const int tid = blockIdx.x;
    if (tid >= N_TENSORS) return;
    const DevOptimTensorMeta om = c_o29n_opt_meta[tid];
    if (om.opt_grp == (int)OptGroup::MP2S) return;
    if (om.opt_grp == (int)OptGroup::F0 && freeze_f0) return;
    if (om.opt_grp == (int)OptGroup::SCALE && !do_qat) return;

    float lr = lr_oth, wd = wd_oth;
    float b1_inv = bc1_inv, b2_inv = bc2_inv;
    if (om.opt_grp == (int)OptGroup::PAT)            { lr = lr_pat;   wd = wd_pat;   }
    else if (om.opt_grp == (int)OptGroup::PAT_DELTA) { lr = lr_pat_d; wd = wd_pat_d; }
    else if (om.opt_grp == (int)OptGroup::F0)        { lr = lr_f0;    wd = wd_f0;    }
    else if (om.opt_grp == (int)OptGroup::SCALE)     { lr = lr_sc;    wd = wd_sc; b1_inv = sc_bc1_inv; b2_inv = sc_bc2_inv; }

    const float clip_sc  = d_clip_info[0];
    const float wd_fac   = 1.0f - lr * wd;
    const float step_sz  = lr * b1_inv;
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float one_m_e  = 1.0f - ema_decay;

    for (int i = threadIdx.x; i < om.numel; i += blockDim.x) {
        int idx = om.offset + i;
        float g = G[idx] * clip_sc;
        float m = fmaf(beta1, adam_m[idx], one_m_b1 * g);
        float v = fmaf(beta2, adam_v[idx], one_m_b2 * g * g);
        adam_m[idx] = m;
        adam_v[idx] = v;

        float denom = sqrtf(v * b2_inv) + eps;
        float p = W[idx] * wd_fac - step_sz * (m / denom);
        W[idx] = p;
        EMA[idx] = fmaf(ema_decay, EMA[idx], one_m_e * p);
    }
}

// ============================================================================
// Kernel 4: GPU-Resident 4-Step Alternating MSE LSQ-NF4 Scale Initializer
// Grid = N_LSQ_MATS, Block = 256 (initializes BOTH W and EMA scales at ep == qat_start!)
// ============================================================================
__global__ void k_o29n_init_lsq_nf4_scales(float* __restrict__ params, int n_opt_steps) {
    const int m_id = blockIdx.x;
    if (m_id >= N_LSQ_MATS) return;
    const DevLsqNf4Meta lm = c_o29n_lsq_meta[m_id];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw   = blockDim.x >> 5;

    for (int r = wid; r < lm.R; r += nw) {
        float s = 0.0f;
        for (int k = lane; k < lm.K; k += 32) s = fmaxf(s, fabsf(params[lm.w_off + r * lm.K + k]));
        s = fmaxf(o29n_wave32_max(s), 1e-7f);

        if (lm.K > 256) {
            // Heavy-tailed sparse pattern delta tables (C24_DELTA K=3280, D7_DELTA K=560):
            // Exact 24-step binary-search P95(|w|) init cures the 9-sigma outlier MSE trap (#714)!
            float lo = 0.0f, hi = s;
            const float target = ceilf(0.95f * (float)lm.K);
            for (int it = 0; it < 24; ++it) {
                float mid = 0.5f * (lo + hi);
                float c_loc = 0.0f;
                for (int k = lane; k < lm.K; k += 32) {
                    if (fabsf(params[lm.w_off + r * lm.K + k]) <= mid) c_loc += 1.0f;
                }
                float c_tot = o29n_wave32_sum(c_loc);
                if (c_tot >= target) hi = mid;
                else                 lo = mid;
            }
            s = fmaxf(hi, 1e-7f);
        } else {
            for (int it = 0; it < n_opt_steps; ++it) {
                float inv_s = 1.0f / fmaxf(s, 1e-7f);
                float num = 0.0f, den = 0.0f;
                for (int k = lane; k < lm.K; k += 32) {
                    float w = params[lm.w_off + r * lm.K + k];
                    float q = c_o29n_nf4_lut[o29n_nf4_nearest(w * inv_s)];
                    num = fmaf(w, q, num);
                    den = fmaf(q, q, den);
                }
                num = o29n_wave32_sum(num);
                den = fmaxf(o29n_wave32_sum(den), 1e-12f);
                s   = fmaxf(num / den, 1e-7f);
            }
        }
        if (lane == 0) params[lm.sc_off + r] = s;
    }
}

__global__ void k_o29n_copy_ema_f0_to_w(float* __restrict__ W, const float* __restrict__ EMA) {
    int tx = threadIdx.x;
    if (tx < F0_DIM) {
        W[K_LAYOUT.desc[P_F0_LO].offset + tx] = EMA[K_LAYOUT.desc[P_F0_LO].offset + tx];
        W[K_LAYOUT.desc[P_F0_HI].offset + tx] = EMA[K_LAYOUT.desc[P_F0_HI].offset + tx];
    }
}

// ============================================================================
// Host WSD Learning Rate Schedule (Exact 1:1 with train_v29_int4_export.py!)
// ============================================================================
struct O29NWsdSchedule {
    int   total_steps = 1;
    int   qat_step    = 0;
    int   w_steps     = 30;
    int   cool_start  = 1;
    float min_lr_frac = 6.0e-5f / 9.5e-3f;
    float mp2s_qat_mult = 0.10f;

    void init(const O29NOptimConfig& cfg, int total_steps_, int qat_step_) {
        total_steps   = std::max(1, total_steps_);
        qat_step      = std::max(0, qat_step_);
        min_lr_frac   = cfg.min_lr / std::max(cfg.lr, 1e-12f);
        w_steps       = std::max(30, (int)(cfg.wsd_warmup_frac * (float)total_steps));
        cool_start    = (int)((cfg.wsd_warmup_frac + cfg.wsd_stable_frac) * (float)total_steps);
        mp2s_qat_mult = cfg.mp2s_qat_mult;
    }

    inline float lam_adam(int step) const {
        if (step < w_steps) return (float)(step + 1) / (float)w_steps;
        if (step < cool_start) return 1.0f;
        float denom = (float)std::max(1, total_steps - cool_start);
        float q = std::min(1.0f, std::max(0.0f, (float)(step - cool_start) / denom));
        return min_lr_frac + (1.0f - min_lr_frac) * (1.0f - std::sqrt(q));
    }

    inline float lam_mp2s(int step) const {
        float base = lam_adam(step);
        return (step >= qat_step) ? (base * mp2s_qat_mult) : base;
    }
};

// ============================================================================
// Optimizer Device State Wrapper
// ============================================================================
struct O29NOptimizerState {
    float* d_mp2s_buf  = nullptr;
    float* d_adam_m    = nullptr;
    float* d_adam_v    = nullptr;
    float* d_clip_info = nullptr; // [2]: clip_scale, gnorm
    int    adam_t       = 0;
    int    scale_adam_t = 0;

    void alloc() {
        free_all();
        init_o29n_optim_constants();
        O29N_HIP_CHK(hipMalloc(&d_mp2s_buf,  TOTAL_PARAM_FLOATS * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_adam_m,    TOTAL_PARAM_FLOATS * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_adam_v,    TOTAL_PARAM_FLOATS * sizeof(float)));
        O29N_HIP_CHK(hipMalloc(&d_clip_info, 2 * sizeof(float)));
        reset();
    }

    void reset(hipStream_t stream = nullptr) {
        O29N_HIP_CHK(hipMemsetAsync(d_mp2s_buf,  0, TOTAL_PARAM_FLOATS * sizeof(float), stream));
        O29N_HIP_CHK(hipMemsetAsync(d_adam_m,    0, TOTAL_PARAM_FLOATS * sizeof(float), stream));
        O29N_HIP_CHK(hipMemsetAsync(d_adam_v,    0, TOTAL_PARAM_FLOATS * sizeof(float), stream));
        O29N_HIP_CHK(hipMemsetAsync(d_clip_info, 0, 2 * sizeof(float), stream));
        adam_t       = 0;
        scale_adam_t = 0;
    }

    void free_all() {
        auto f = [](float*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        f(d_mp2s_buf); f(d_adam_m); f(d_adam_v); f(d_clip_info);
        adam_t       = 0;
        scale_adam_t = 0;
    }
    ~O29NOptimizerState() { free_all(); }

    void step(
        O29NDeviceWorkspace& ws,
        const O29NOptimConfig& cfg,
        const O29NWsdSchedule& sched,
        int gstep,
        int do_qat,
        int freeze_f0,
        bool is_warm_start,
        hipStream_t stream = nullptr
    ) {
        const float la = sched.lam_adam(gstep);
        const float lm = sched.lam_mp2s(gstep);
        const float cur_lr      = cfg.lr * la;
        const float cur_mp2s_lr = cfg.lr * cfg.mp2s_lr_mult * lm;
        const float ema_d       = is_warm_start
                                ? cfg.ema_decay
                                : std::min(cfg.ema_decay, (1.0f + (float)(gstep + 1)) / (10.0f + (float)(gstep + 1)));

        adam_t += 1;
        const float bc1_inv = 1.0f / (1.0f - std::pow(cfg.adam_beta1, (float)adam_t));
        const float bc2_inv = 1.0f / (1.0f - std::pow(cfg.adam_beta2, (float)adam_t));
        if (do_qat) scale_adam_t += 1;
        const float sc_bc1_inv = (scale_adam_t > 0) ? (1.0f / (1.0f - std::pow(cfg.adam_beta1, (float)scale_adam_t))) : 1.0f;
        const float sc_bc2_inv = (scale_adam_t > 0) ? (1.0f / (1.0f - std::pow(cfg.adam_beta2, (float)scale_adam_t))) : 1.0f;

        hipLaunchKernelGGL(k_o29n_grad_norm_and_clip, dim3(1), dim3(256), 0, stream,
                           ws.d_G, freeze_f0, cfg.grad_clip_norm, d_clip_info);

        hipLaunchKernelGGL(k_o29n_mp2s_step, dim3(13), dim3(256), 0, stream,
                           ws.d_W, ws.d_EMA, ws.d_G, d_mp2s_buf, d_clip_info,
                           cur_mp2s_lr, cfg.mp2s_momentum, cfg.oth_wd, cfg.mp2s_eps,
                           cfg.mp2s_ns_iters, ema_d, cfg.w2_norm_floor);

        hipLaunchKernelGGL(k_o29n_adamw_ema_step, dim3(N_TENSORS), dim3(256), 0, stream,
                           ws.d_W, ws.d_EMA, ws.d_G, d_adam_m, d_adam_v, d_clip_info,
                           cur_lr, cfg.oth_wd,
                           cur_lr * cfg.pat_lr_mult, cfg.pat_wd,
                           cur_lr * cfg.pat_lr_mult, cfg.pat_delta_wd,
                           cur_lr * cfg.f0_lr_mult,  cfg.f0_wd,
                           cur_lr * cfg.scale_lr_mult, 0.0f,
                           cfg.adam_beta1, cfg.adam_beta2, cfg.adam_eps,
                           bc1_inv, bc2_inv, sc_bc1_inv, sc_bc2_inv, ema_d, freeze_f0, do_qat);
    }
};

// ============================================================================
// Exact PyTorch Aoi64V30Mixed Parameter Initializer (--from-scratch!)
// ============================================================================
inline void init_o29n_params_from_scratch(float* params, uint64_t seed = 777ULL) {
    std::mt19937_64 rng(seed);
    auto fill_norm = [&](int pid, float std_dev) {
        std::normal_distribution<float> nd(0.0f, std_dev);
        const auto& d = K_LAYOUT.desc[pid];
        for (int i = 0; i < d.numel; ++i) params[d.offset + i] = nd(rng);
    };
    auto fill_const = [&](int pid, float v) {
        const auto& d = K_LAYOUT.desc[pid];
        for (int i = 0; i < d.numel; ++i) params[d.offset + i] = v;
    };
    auto fill_unif = [&](int pid, float bound) {
        std::uniform_real_distribution<float> ud(-bound, bound);
        const auto& d = K_LAYOUT.desc[pid];
        for (int i = 0; i < d.numel; ++i) params[d.offset + i] = ud(rng);
    };

    std::memset(params, 0, TOTAL_PARAM_FLOATS * sizeof(float));

    fill_norm(P_PAT_C24,  0.02f);
    fill_norm(P_PAT_EDGE, 0.02f);
    fill_norm(P_PAT_ROW2, 0.02f);
    fill_norm(P_PAT_D8,   0.02f);
    fill_norm(P_PAT_D7,   0.02f);
#ifdef O29P_MODE
    fill_norm(P_PAT_C24_DELTA, 1.0e-3f);
    fill_norm(P_PAT_D7_DELTA,  1.0e-3f);
    fill_const(P_PAT_C24_DELTA_SC, 0.04f);
    fill_const(P_PAT_D7_DELTA_SC,  0.04f);
    // P_PAT_FILM stays zero-initialized
#endif

    fill_norm(P_STEM_W,     std::sqrt(2.0f / (float)C_IN));
    fill_norm(P_STEM_PAT_G, 0.10f);
    fill_norm(P_STEM_Q_G,   0.15f);
    fill_norm(P_GLOB_W,     std::sqrt(2.0f / 32.0f));
    fill_const(P_TICK_RMS_G, 1.0f);

    for (int b = 0; b < N_TICKS; ++b) {
        fill_norm(blk_pid(b, 0), 0.25f);
        fill_norm(blk_pid(b, 5), std::sqrt(2.0f / (float)C));
        fill_norm(blk_pid(b, 7), std::sqrt(1.0f / (float)PW_H) * 0.45f);
        if (b < 5) {
            fill_const(blk_pid(b, 9),  0.25f);
            fill_const(blk_pid(b, 10), 0.25f);
        }
    }
    for (int s = 0; s < N_SE; ++s) {
        fill_norm(P_SE0_W1 + s, std::sqrt(2.0f / (float)SE_IN));
        fill_const(P_SE0_W2 + s, 0.0f);
    }
    fill_const(P_FINAL_RMS_G, 1.0f);

    fill_norm(P_POL_W1,    std::sqrt(2.0f / (float)C));
    fill_norm(P_POL_XM_W1, std::sqrt(2.0f / (float)C));
    fill_norm(P_POL_W2,    std::sqrt(1.0f / (float)POL_H));

    fill_norm(P_VAL_W1, std::sqrt(2.0f / (float)VAL_IN));
    fill_norm(P_VAL_W2, std::sqrt(1.0f / (float)VAL_H) * 0.5f);
    fill_norm(P_WIN_W2, std::sqrt(1.0f / (float)VAL_H) * 0.5f);

    // PyTorch nn.Linear default Kaiming-uniform(-1/sqrt(fan_in), +1/sqrt(fan_in))
    fill_unif(P_AUX_QW_FC1_W, 1.0f / std::sqrt((float)C));
    fill_unif(P_AUX_QW_FC1_B, 1.0f / std::sqrt((float)C));
    fill_unif(P_AUX_QW_FC2_W, 1.0f / std::sqrt((float)AUX_QW_H));
    fill_unif(P_AUX_QW_FC2_B, 1.0f / std::sqrt((float)AUX_QW_H));
}

} // namespace o29n_train
