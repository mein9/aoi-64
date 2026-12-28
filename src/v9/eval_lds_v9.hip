#pragma once

#include "eval_lds_v7g2.hip"
#include "eval_lds_v7l48.hip"
#include "eval_lds_p7l32.hip"

namespace othello_v9 {

using namespace othello_v4;
using namespace othello_v5;
using namespace othello_v7;

// ============================================================================
// Aoi-64 v9 GPU Evaluator:
//   Adds runtime-selectable Zero-Copy Mapped Pinned Memory (OTHELLO_TB_ZEROCOPY=1)
//   eliminating 4 separate hipMemcpyAsync DMA submissions per ~125 us batch!
//   Default: OTHELLO_TB_ZEROCOPY=0 (exact v7 memcpy path) until microbenchmarked.
// ============================================================================
class HipLdsEvaluatorV9 {
public:
    HipLdsEvaluatorV9() = default;
    ~HipLdsEvaluatorV9() { destroy(); }

    void init(const std::vector<int16_t>& model, int v7_arch, int max_batch = 2048) {
        destroy();
        v7_arch_ = v7_arch;
        max_batch_ = max_batch;
        const char* zc = std::getenv("OTHELLO_TB_ZEROCOPY");
        zero_copy_ = (zc && std::atoi(zc) != 0);

        HIP_CHECK_V7(hipMalloc(&d_model_, model.size() * sizeof(int16_t)));
        HIP_CHECK_V7(hipMemcpy(d_model_, model.data(), model.size() * sizeof(int16_t), hipMemcpyHostToDevice));
        unsigned int hflags = zero_copy_ ? (hipHostMallocMapped | hipHostMallocWriteCombined) : hipHostMallocDefault;
        unsigned int out_hflags = zero_copy_ ? hipHostMallocMapped : hipHostMallocDefault;
        for (int s = 0; s < 2; ++s) {
            HIP_CHECK_V7(hipStreamCreateWithFlags(&streams_[s], hipStreamNonBlocking));
            HIP_CHECK_V7(hipHostMalloc(&h_boards_[s],   (size_t)max_batch_ * sizeof(BoardInputV5), hflags));
            HIP_CHECK_V7(hipHostMalloc(&h_values_[s],   (size_t)max_batch_ * sizeof(float), out_hflags));
            HIP_CHECK_V7(hipHostMalloc(&h_wins_[s],     (size_t)max_batch_ * sizeof(float), out_hflags));
            HIP_CHECK_V7(hipHostMalloc(&h_policies_[s], (size_t)max_batch_ * 64 * sizeof(float), out_hflags));
            if (zero_copy_) {
                HIP_CHECK_V7(hipHostGetDevicePointer((void**)&d_boards_[s],   h_boards_[s],   0));
                HIP_CHECK_V7(hipHostGetDevicePointer((void**)&d_values_[s],   h_values_[s],   0));
                HIP_CHECK_V7(hipHostGetDevicePointer((void**)&d_wins_[s],     h_wins_[s],     0));
                HIP_CHECK_V7(hipHostGetDevicePointer((void**)&d_policies_[s], h_policies_[s], 0));
            } else {
                HIP_CHECK_V7(hipMalloc(&d_boards_[s],   (size_t)max_batch_ * sizeof(BoardInputV5)));
                HIP_CHECK_V7(hipMalloc(&d_values_[s],   (size_t)max_batch_ * sizeof(float)));
                HIP_CHECK_V7(hipMalloc(&d_wins_[s],     (size_t)max_batch_ * sizeof(float)));
                HIP_CHECK_V7(hipMalloc(&d_policies_[s], (size_t)max_batch_ * 64 * sizeof(float)));
            }
        }
        inited_ = true;
    }

    void destroy() {
        if (!inited_) return;
        for (int s = 0; s < 2; ++s) {
            if (streams_[s])    { (void)hipStreamSynchronize(streams_[s]); (void)hipStreamDestroy(streams_[s]); streams_[s] = nullptr; }
            if (!zero_copy_) {
                if (d_boards_[s])   { (void)hipFree(d_boards_[s]); }
                if (d_values_[s])   { (void)hipFree(d_values_[s]); }
                if (d_wins_[s])     { (void)hipFree(d_wins_[s]); }
                if (d_policies_[s]) { (void)hipFree(d_policies_[s]); }
            }
            d_boards_[s] = nullptr; d_values_[s] = nullptr; d_wins_[s] = nullptr; d_policies_[s] = nullptr;
            if (h_boards_[s])   { (void)hipHostFree(h_boards_[s]); h_boards_[s] = nullptr; }
            if (h_values_[s])   { (void)hipHostFree(h_values_[s]); h_values_[s] = nullptr; }
            if (h_wins_[s])     { (void)hipHostFree(h_wins_[s]);   h_wins_[s] = nullptr; }
            if (h_policies_[s]) { (void)hipHostFree(h_policies_[s]); h_policies_[s] = nullptr; }
        }
        if (d_model_) { (void)hipFree(d_model_); d_model_ = nullptr; }
        inited_ = false;
    }

    int max_batch() const { return max_batch_; }
    BoardInputV5* host_boards_ptr(int slot)   { return h_boards_[slot]; }
    const float*  host_values_ptr(int slot)   const { return h_values_[slot]; }
    const float*  host_wins_ptr(int slot)     const { return h_wins_[slot]; }
    const float*  host_policies_ptr(int slot) const { return h_policies_[slot]; }

    void submit_batch(int slot, int B, bool need_policy = true) {
        if (B <= 0) return;
        hipStream_t st = streams_[slot];
        if (!zero_copy_) {
            HIP_CHECK_V7(hipMemcpyAsync(d_boards_[slot], h_boards_[slot], (size_t)B * sizeof(BoardInputV5), hipMemcpyHostToDevice, st));
        }
        constexpr int WG = 256;
        int blocks = (B + 7) / 8;
        float* dpol = need_policy ? d_policies_[slot] : nullptr;
        if (v7_arch_ == 0) {
            if (need_policy) hipLaunchKernelGGL((eval_lds_v7_kernel<WG, 0, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], dpol);
            else             hipLaunchKernelGGL((eval_lds_v7_kernel<WG, 0, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
        } else if (v7_arch_ == 1) {
            if (need_policy) hipLaunchKernelGGL((eval_lds_v7_kernel<WG, 1, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], dpol);
            else             hipLaunchKernelGGL((eval_lds_v7_kernel<WG, 1, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
        } else if (v7_arch_ == 2) {
            if (need_policy) hipLaunchKernelGGL((eval_lds_v7g2_kernel<WG, true>),   dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], dpol);
            else             hipLaunchKernelGGL((eval_lds_v7g2_kernel<WG, false>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
        } else if (v7_arch_ == 3) {
            if (need_policy) hipLaunchKernelGGL((eval_lds_v7l48_kernel<WG, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], dpol);
            else             hipLaunchKernelGGL((eval_lds_v7l48_kernel<WG, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
        } else {
            if (need_policy) hipLaunchKernelGGL((eval_lds_p7l32_kernel<WG, true>),  dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], dpol);
            else             hipLaunchKernelGGL((eval_lds_p7l32_kernel<WG, false>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B, d_values_[slot], d_wins_[slot], nullptr);
        }
        if (!zero_copy_) {
            HIP_CHECK_V7(hipMemcpyAsync(h_values_[slot], d_values_[slot], (size_t)B * sizeof(float), hipMemcpyDeviceToHost, st));
            HIP_CHECK_V7(hipMemcpyAsync(h_wins_[slot],   d_wins_[slot],   (size_t)B * sizeof(float), hipMemcpyDeviceToHost, st));
            if (need_policy) {
                HIP_CHECK_V7(hipMemcpyAsync(h_policies_[slot], d_policies_[slot], (size_t)B * 64 * sizeof(float), hipMemcpyDeviceToHost, st));
            }
        }
    }

    // V10 1-Ply Mixed Batch: evaluates B_pol parents (V+W+Pol) + (B_tot - B_pol) children (V+W only) in ONE 64-CU launch!
    void submit_batch_mixed(int slot, int B_pol, int B_tot) {
        if (B_tot <= 0) return;
        hipStream_t st = streams_[slot];
        if (!zero_copy_) {
            HIP_CHECK_V7(hipMemcpyAsync(d_boards_[slot], h_boards_[slot], (size_t)B_tot * sizeof(BoardInputV5), hipMemcpyHostToDevice, st));
        }
        constexpr int WG = 256;
        int blocks = (B_tot + 7) / 8;
        if (v7_arch_ == 2) {
            hipLaunchKernelGGL((eval_lds_v7g2_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (v7_arch_ == 3) {
            hipLaunchKernelGGL((eval_lds_v7l48_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else if (v7_arch_ == 4) {
            hipLaunchKernelGGL((eval_lds_p7l32_mixed_kernel<WG>), dim3(blocks), dim3(WG), 0, st,
                               d_model_, d_boards_[slot], B_pol, B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        } else {
            // Fallback for V7-B / V7-A
            if (v7_arch_ == 0) hipLaunchKernelGGL((eval_lds_v7_kernel<WG, 0, true>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
            else               hipLaunchKernelGGL((eval_lds_v7_kernel<WG, 1, true>), dim3(blocks), dim3(WG), 0, st, d_model_, d_boards_[slot], B_tot, d_values_[slot], d_wins_[slot], d_policies_[slot]);
        }
        if (!zero_copy_) {
            HIP_CHECK_V7(hipMemcpyAsync(h_values_[slot], d_values_[slot], (size_t)B_tot * sizeof(float), hipMemcpyDeviceToHost, st));
            HIP_CHECK_V7(hipMemcpyAsync(h_wins_[slot],   d_wins_[slot],   (size_t)B_tot * sizeof(float), hipMemcpyDeviceToHost, st));
            if (B_pol > 0) {
                HIP_CHECK_V7(hipMemcpyAsync(h_policies_[slot], d_policies_[slot], (size_t)B_pol * 64 * sizeof(float), hipMemcpyDeviceToHost, st));
            }
        }
    }

    void wait_batch(int slot) {
        HIP_CHECK_V7(hipStreamSynchronize(streams_[slot]));
    }

private:
    bool inited_ = false;
    bool zero_copy_ = false;
    int v7_arch_ = 0;
    int max_batch_ = 2048;
    int16_t* d_model_ = nullptr;
    hipStream_t streams_[2] = {nullptr, nullptr};
    BoardInputV5* h_boards_[2] = {nullptr, nullptr};
    float* h_values_[2] = {nullptr, nullptr};
    float* h_wins_[2]   = {nullptr, nullptr};
    float* h_policies_[2] = {nullptr, nullptr};
    BoardInputV5* d_boards_[2] = {nullptr, nullptr};
    float* d_values_[2] = {nullptr, nullptr};
    float* d_wins_[2]   = {nullptr, nullptr};
    float* d_policies_[2] = {nullptr, nullptr};
};

} // namespace othello_v9
