#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include "eval_lds_v25.hip"

using namespace othello_v5;
using namespace othello_v9;

static inline uint64_t apply_d4_bb(uint64_t b, int sym) {
    uint64_t out = 0ULL;
    while (b) {
        int sq = __builtin_ctzll(b);
        b &= b - 1;
        int r = sq >> 3, c = sq & 7;
        if (sym & 4) std::swap(r, c);
        if (sym & 2) r = 7 - r;
        if (sym & 1) c = 7 - c;
        out |= (1ULL << (r * 8 + c));
    }
    return out;
}

static inline int map_sq_d4(int sq, int sym) {
    int r = sq >> 3, c = sq & 7;
    if (sym & 4) std::swap(r, c);
    if (sym & 2) r = 7 - r;
    if (sym & 1) c = 7 - c;
    return r * 8 + c;
}

int main(int argc, char** argv) {
    bool cpu_only = false;
    const char* model_path = "/tmp/test_v25_rand.bin";
    const char* val_path   = "data/val_d18.bin";
    int pos_arg = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        } else if (pos_arg == 0) {
            model_path = argv[i];
            ++pos_arg;
        } else if (pos_arg == 1) {
            val_path = argv[i];
            ++pos_arg;
        }
    }

    FILE* fm = std::fopen(model_path, "rb");
    if (!fm) { std::fprintf(stderr, "Cannot open model %s\n", model_path); return 1; }
    std::vector<int16_t> h_model(Aoi64V25Layout::TOTAL_I16);
    if (std::fread(h_model.data(), sizeof(int16_t), h_model.size(), fm) != h_model.size()) {
        std::fprintf(stderr, "Short model read\n"); std::fclose(fm); return 1;
    }
    std::fclose(fm);

    uint32_t magic = (uint32_t)(uint16_t)h_model[0] | ((uint32_t)(uint16_t)h_model[1] << 16);
    if (magic != MAGIC_AOI64_V25) {
        std::fprintf(stderr, "Bad magic: 0x%08X (expected 0x%08X)\n", magic, MAGIC_AOI64_V25);
        return 1;
    }

    FILE* fv = std::fopen(val_path, "rb");
    if (!fv) { std::fprintf(stderr, "Cannot open val %s\n", val_path); return 1; }
    constexpr int N = 256;
    std::vector<BoardInputV5> h_boards(512);
    for (int i = 0; i < 512; ++i) {
        uint8_t rec[24];
        if (std::fread(rec, 1, 24, fv) != 24) {
            std::fseek(fv, 0, SEEK_SET);
            (void)std::fread(rec, 1, 24, fv);
        }
        std::memcpy(&h_boards[i].P, rec + 0, 8);
        std::memcpy(&h_boards[i].O, rec + 8, 8);
    }
    std::fclose(fv);

    // 0. Always run C++ 8-way D4 equivariance check on CPU (0 GPU touches!)
    float d4_dv = 0.0f, d4_dw = 0.0f, d4_dp = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float v0, w0, p0[64];
        cpu_eval_single_v25(h_model.data(), h_boards[i].P, h_boards[i].O, v0, w0, p0);
        for (int sy = 1; sy < 8; ++sy) {
            uint64_t Ps = apply_d4_bb(h_boards[i].P, sy);
            uint64_t Os = apply_d4_bb(h_boards[i].O, sy);
            float vs, ws, ps[64];
            cpu_eval_single_v25(h_model.data(), Ps, Os, vs, ws, ps);
            d4_dv = std::max(d4_dv, std::fabs(v0 - vs));
            d4_dw = std::max(d4_dw, std::fabs(w0 - ws));
            for (int sq = 0; sq < 64; ++sq) {
                d4_dp = std::max(d4_dp, std::fabs(p0[sq] - ps[map_sq_d4(sq, sy)]));
            }
        }
    }
    std::printf("[V25-SWAR14-P32 ('OX25') C++ 8-way D4 CPU] max_dv=%.2e d | max_dw=%.2e | max_dp=%.2e\n",
                d4_dv, d4_dw, d4_dp);
    if (cpu_only) {
        return (d4_dv < 1e-3f && d4_dw < 1e-3f && d4_dp < 1e-3f) ? 0 : 2;
    }

    int16_t* d_model = nullptr;
    BoardInputV5* d_boards = nullptr;
    float *d_val = nullptr, *d_win = nullptr, *d_pol = nullptr;
    (void)hipMalloc(&d_model, Aoi64V25Layout::TOTAL_BYTES);
    (void)hipMalloc(&d_boards, 512 * sizeof(BoardInputV5));
    (void)hipMalloc(&d_val, 512 * sizeof(float));
    (void)hipMalloc(&d_win, 512 * sizeof(float));
    (void)hipMalloc(&d_pol, 512 * 64 * sizeof(float));
    auto gpu_model = othello_v9::prebake_v25_model_for_gpu(h_model);
    (void)hipMemcpy(d_model, gpu_model.data(), Aoi64V25Layout::TOTAL_BYTES, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_boards, h_boards.data(), 512 * sizeof(BoardInputV5), hipMemcpyHostToDevice);

    // 1. Full Policy+Value kernel <256, true> on 256 boards
    hipLaunchKernelGGL((eval_lds_v25_kernel<256, true>), dim3((N + 7) / 8), dim3(256), 0, 0,
                       d_model, d_boards, N, d_val, d_win, d_pol);
    (void)hipDeviceSynchronize();

    std::vector<float> g_val(N), g_win(N), g_pol(N * 64);
    (void)hipMemcpy(g_val.data(), d_val, N * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(g_win.data(), d_win, N * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(g_pol.data(), d_pol, N * 64 * sizeof(float), hipMemcpyDeviceToHost);

    std::vector<float> c_val(N), c_win(N), c_pol(N * 64);
    float max_dv = 0.0f, max_dw = 0.0f, max_dp = 0.0f;
    int top1 = 0;
    for (int i = 0; i < N; ++i) {
        cpu_eval_single_v25(h_model.data(), h_boards[i].P, h_boards[i].O, c_val[i], c_win[i], &c_pol[i * 64]);
        max_dv = std::max(max_dv, std::fabs(c_val[i] - g_val[i]));
        max_dw = std::max(max_dw, std::fabs(c_win[i] - g_win[i]));
        uint64_t lm = legal_moves(h_boards[i].P, h_boards[i].O);
        int bc = -1, bg = -1;
        float bcv = -1e30f, bgv = -1e30f;
        for (int s = 0; s < 64; ++s) {
            max_dp = std::max(max_dp, std::fabs(c_pol[i * 64 + s] - g_pol[i * 64 + s]));
            if ((lm >> s) & 1ULL) {
                if (c_pol[i * 64 + s] > bcv) { bcv = c_pol[i * 64 + s]; bc = s; }
                if (g_pol[i * 64 + s] > bgv) { bgv = g_pol[i * 64 + s]; bg = s; }
            }
        }
        if (bc == bg) ++top1;
    }
    std::printf("[V25-SWAR14-P32 ('OX25') 256/256 Parity] Top1=%d/%d | max_dv=%.4f d | max_dw=%.4f | max_dp=%.4f\n",
                top1, N, max_dv, max_dw, max_dp);

    // 2. Mixed kernel <256> on unaligned multi-block boundary (B_pol=109, B_tot=256)
    constexpr int B_POL = 109;
    hipLaunchKernelGGL((eval_lds_v25_mixed_kernel<256>), dim3((N + 7) / 8), dim3(256), 0, 0,
                       d_model, d_boards, B_POL, N, d_val, d_win, d_pol);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(g_val.data(), d_val, N * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(g_win.data(), d_win, N * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(g_pol.data(), d_pol, B_POL * 64 * sizeof(float), hipMemcpyDeviceToHost);
    float m_dv = 0.0f, m_dw = 0.0f, m_dp = 0.0f;
    for (int i = 0; i < N; ++i) {
        m_dv = std::max(m_dv, std::fabs(c_val[i] - g_val[i]));
        m_dw = std::max(m_dw, std::fabs(c_win[i] - g_win[i]));
        if (i < B_POL) {
            for (int s = 0; s < 64; ++s) m_dp = std::max(m_dp, std::fabs(c_pol[i * 64 + s] - g_pol[i * 64 + s]));
        }
    }
    std::printf("[V25-SWAR16-P32 ('OX25') Mixed Parity (109/256)] max_dv=%.4f d | max_dw=%.4f | max_dp=%.4f\n", m_dv, m_dw, m_dp);

    // 3. Value-only kernel <256, false>
    hipLaunchKernelGGL((eval_lds_v25_kernel<256, false>), dim3((N + 7) / 8), dim3(256), 0, 0,
                       d_model, d_boards, N, d_val, d_win, nullptr);
    (void)hipDeviceSynchronize();

    // 4. Warmed display-safe latency benchmark (B=128, 256, 512)
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
    for (int B : {128, 256, 512}) {
        int blocks = (B + 7) / 8;
        for (int w = 0; w < 20; ++w) {
            hipLaunchKernelGGL((eval_lds_v25_kernel<256, true>), dim3(blocks), dim3(256), 0, 0,
                               d_model, d_boards, B, d_val, d_win, d_pol);
        }
        (void)hipDeviceSynchronize();
        (void)hipEventRecord(e0, 0);
        constexpr int ITERS = 100;
        for (int it = 0; it < ITERS; ++it) {
            hipLaunchKernelGGL((eval_lds_v25_kernel<256, true>), dim3(blocks), dim3(256), 0, 0,
                               d_model, d_boards, B, d_val, d_win, d_pol);
        }
        (void)hipEventRecord(e1, 0);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        float us = (ms * 1000.0f) / (float)ITERS;
        std::printf("[V25-SWAR16-P32 ('OX25') B=%d Latency] %.2f us/batch (%.2f M boards/s)\n", B, us, (float)B / us);
    }

    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    (void)hipFree(d_model); (void)hipFree(d_boards); (void)hipFree(d_val); (void)hipFree(d_win); (void)hipFree(d_pol);
    return (top1 == N && d4_dv < 1e-3f && max_dv < 0.25f && max_dw < 0.08f && max_dp < 0.15f && m_dv < 0.25f) ? 0 : 2;
}
