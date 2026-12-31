// ============================================================================
// Aoi-64 V29 ("O29B": O29b-6B-SE6-Q4) Parity & Latency Verification Harness
// Supports both --cpu-only (zero GPU!) and full GPU parity + WG=128/256 timing.
// ============================================================================
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "model_spec_v29.hpp"
#include "eval_lds_v29.hip"

using namespace othello_v9;

static uint64_t d4_transform_bb(uint64_t bb, int sym) {
    uint64_t out = 0ULL;
    while (bb) {
        int sq = swar_v25_detail::ctz64(bb);
        bb &= bb - 1;
        int r = sq >> 3, c = sq & 7;
        if (sym & 1) std::swap(r, c);
        if (sym & 2) r = 7 - r;
        if (sym & 4) c = 7 - c;
        out |= 1ULL << (r * 8 + c);
    }
    return out;
}

static int d4_map_sq(int sq, int sym) {
    int r = sq >> 3, c = sq & 7;
    if (sym & 1) std::swap(r, c);
    if (sym & 2) r = 7 - r;
    if (sym & 4) c = 7 - c;
    return r * 8 + c;
}

static std::vector<BoardInputV5> generate_test_boards(int N) {
    std::vector<BoardInputV5> out;
    out.reserve(N);
    out.push_back({(1ULL << 28) | (1ULL << 35), (1ULL << 27) | (1ULL << 36)});
    std::mt19937_64 rng(292929ULL);
    while ((int)out.size() < N) {
        uint64_t P = (1ULL << 28) | (1ULL << 35), O = (1ULL << 27) | (1ULL << 36);
        int plies = 1 + (int)(rng() % 54);
        for (int p = 0; p < plies; ++p) {
            uint64_t leg = swar_v25_detail::legal_moves(P, O);
            if (!leg) { std::swap(P, O); leg = swar_v25_detail::legal_moves(P, O); if (!leg) break; }
            int n = swar_v25_detail::popcnt64(leg);
            int pick = (int)(rng() % n);
            int sq = 0; uint64_t it = leg;
            for (int k = 0; k <= pick; ++k) { sq = swar_v25_detail::ctz64(it); it &= it - 1; }
            uint64_t fl = swar_v25_detail::calc_flip(P, O, sq);
            uint64_t nP = P | fl | (1ULL << sq), nO = O ^ fl;
            P = nO; O = nP;
        }
        out.push_back({P, O});
    }
    return out;
}

template <bool LAST_BLK_Q8, bool USE_NF4 = false, bool USE_P2 = false>
static std::vector<uint8_t> make_deterministic_v29_blob(uint32_t seed) {
    using L = Aoi64V29LayoutT<LAST_BLK_Q8, USE_NF4, USE_P2>;
    std::vector<uint8_t> buf(L::TOTAL_BYTES, 0);
    Aoi64V29Header hdr{};
    hdr.magic       = L::MAGIC;
    hdr.version     = VER_AOI64_V29;
    hdr.c_dim       = L::C;
    hdr.pw_h        = L::PW_H;
    hdr.n_ticks     = L::N_TICKS;
    hdr.n_pat_ph    = L::N_PAT_PH;
    hdr.val_h       = L::VAL_H;
    hdr.pol_h       = L::POL_H;
    hdr.n_se        = L::N_SE;
    hdr.total_bytes = L::TOTAL_BYTES;
    hdr.n_scales    = L::N_SCALES;
    hdr.off_scales  = L::OFF_SCALES;
    hdr.off_weights = L::OFF_WEIGHTS;
    std::memcpy(buf.data(), &hdr, sizeof(hdr));

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sc_dist(0.0015f, 0.0065f);
    std::uniform_int_distribution<int> w8_dist(-127, 127);
    std::uniform_int_distribution<int> w4_dist(-7, 7);
    uint16_t* sc_u16 = reinterpret_cast<uint16_t*>(buf.data() + L::OFF_SCALES);
    for (int i = 0; i < L::N_SCALES; ++i) sc_u16[i] = v28_f32_to_fp16_host(sc_dist(rng));
    int8_t* wb = reinterpret_cast<int8_t*>(buf.data());
    for (int i = L::OFF_WEIGHTS; i < L::RAW_BYTES; ++i) wb[i] = (int8_t)w8_dist(rng);

    if constexpr (USE_P2) {
        std::uniform_int_distribution<int> u4_dist(0, 15);
        for (int i = 0; i < 1640; ++i) {
            buf[L::OFF_PAT_C24_DELTA + i] = (uint8_t)((u4_dist(rng) & 0x0F) | ((u4_dist(rng) & 0x0F) << 4));
        }
        for (int i = 0; i < 280; ++i) {
            buf[L::OFF_PAT_D7_DELTA + i] = (uint8_t)((u4_dist(rng) & 0x0F) | ((u4_dist(rng) & 0x0F) << 4));
        }
    }

    for (int blk = 0; blk < L::N_TICKS; ++blk) {
        if (LAST_BLK_Q8 && blk == L::N_TICKS - 1) continue; // INT8 already filled by w8_dist!
        int boff = L::blk_off(blk);
        auto fill_q4 = [&](int off, int rows, int cols, int stride) {
            std::uniform_int_distribution<int> u4_dist(0, 15);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; c += 8) {
                    if constexpr (USE_NF4) {
                        uint8_t u8[8];
                        for (int k = 0; k < 8; ++k) u8[k] = (uint8_t)u4_dist(rng);
                        v29_pack8_nf4_seq(u8, buf.data() + off + r * stride + (c >> 1));
                    } else {
                        int8_t w8[8];
                        for (int k = 0; k < 8; ++k) w8[k] = (int8_t)w4_dist(rng);
                        v29_pack8_i4_deinterleaved(w8, buf.data() + off + r * stride + (c >> 1));
                    }
                }
            }
        };
        fill_q4(boff + L::BO_PW1_W, L::PW_H, L::C, L::PW1_STRIDE);
        fill_q4(boff + L::BO_PW2_W, L::C, L::PW_H, L::PW2_STRIDE);
    }
    return buf;
}

template <bool LAST_BLK_Q8, bool USE_NF4 = false, bool USE_P2 = false>
static int run_verify_v29(const std::vector<uint8_t>& blob, bool cpu_only,
                          bool do_eval_pos, uint64_t eval_P, uint64_t eval_O) {
    using L = Aoi64V29LayoutT<LAST_BLK_Q8, USE_NF4, USE_P2>;
    const char* tag = USE_P2 ? "O29P" : (USE_NF4 ? "O29N" : (LAST_BLK_Q8 ? "O29C" : "O29B"));
    if (!validate_v29_blob<LAST_BLK_Q8, USE_NF4, USE_P2>(blob.data(), blob.size())) {
        std::fprintf(stderr, "[%s] Header/size validation FAILED!\n", tag);
        return 1;
    }
    std::printf("[%s] Verified header (%d B = %.3f KiB, +LUT=%d B <= 65,331 B | C=%d PW=%d 6B SE6 %s VAL_H=%d POL_PB=%d | n_sc=%d)\n",
                tag, L::TOTAL_BYTES, (double)L::TOTAL_BYTES / 1024.0, L::TOTAL_BYTES + (USE_NF4 ? 1024 : 0),
                L::C, L::PW_H,
                USE_P2 ? "P2-BaseI8+DeltaNF4+LeanSc++" : (USE_NF4 ? "B0..4-NF4+B5-INT8" : (LAST_BLK_Q8 ? "B0..4-INT4+B5-INT8" : "INT4-PW")),
                L::VAL_H, L::POL_PB, L::N_SCALES);

    if (do_eval_pos) {
        float vd = 0.0f, wl = 0.0f, pol[64]{};
        cpu_eval_dual_v29<LAST_BLK_Q8, USE_NF4, USE_P2>(blob.data(), eval_P, eval_O, vd, wl, pol);
        std::printf("EVAL_POS val_disc=%.7f win_logit=%.7f pol=", vd, wl);
        for (int sq = 0; sq < 64; ++sq) std::printf("%.7f%c", pol[sq], (sq == 63) ? '\n' : ',');
        return 0;
    }

    auto boards32 = generate_test_boards(32);
    float max_dv_d4 = 0.0f, max_dw_d4 = 0.0f, max_dp_d4 = 0.0f;
    for (int b = 0; b < 32; ++b) {
        float v0 = 0, w0 = 0, p0[64]{};
        cpu_eval_dual_v29<LAST_BLK_Q8, USE_NF4, USE_P2>(blob.data(), boards32[b].P, boards32[b].O, v0, w0, p0);
        for (int sym = 1; sym < 8; ++sym) {
            float vs = 0, ws = 0, ps[64]{};
            cpu_eval_dual_v29<LAST_BLK_Q8, USE_NF4, USE_P2>(blob.data(),
                d4_transform_bb(boards32[b].P, sym), d4_transform_bb(boards32[b].O, sym), vs, ws, ps);
            max_dv_d4 = std::max(max_dv_d4, std::fabs(v0 - vs));
            max_dw_d4 = std::max(max_dw_d4, std::fabs(w0 - ws));
            for (int sq = 0; sq < 64; ++sq) max_dp_d4 = std::max(max_dp_d4, std::fabs(p0[sq] - ps[d4_map_sq(sq, sym)]));
        }
    }
    bool d4_ok = (max_dv_d4 < 1e-4f && max_dw_d4 < 1e-4f && max_dp_d4 < 1e-4f);
    std::printf("[%s CPU_D4_EQUIV] 32x8: max_dv=%.2e max_dw=%.2e max_dp=%.2e -> %s\n",
                tag, max_dv_d4, max_dw_d4, max_dp_d4, d4_ok ? "PASS" : "FAIL");
    if (cpu_only) return d4_ok ? 0 : 2;

    auto boards256 = generate_test_boards(256);
    uint8_t* d_blob = nullptr;
    BoardInputV5* d_boards = nullptr;
    float *d_vals = nullptr, *d_wins = nullptr, *d_pols = nullptr;
    (void)hipMalloc(&d_blob, blob.size());
    (void)hipMalloc(&d_boards, 512 * sizeof(BoardInputV5));
    (void)hipMalloc(&d_vals, 512 * sizeof(float));
    (void)hipMalloc(&d_wins, 512 * sizeof(float));
    (void)hipMalloc(&d_pols, 512 * 64 * sizeof(float));
    (void)hipMemcpy(d_blob, blob.data(), blob.size(), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_boards, boards256.data(), 256 * sizeof(BoardInputV5), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_boards + 256, boards256.data(), 256 * sizeof(BoardInputV5), hipMemcpyHostToDevice);

    auto check_parity_wg = [&](auto wg_tag) -> bool {
        constexpr int WG_PAR = decltype(wg_tag)::value;
        int grid = (256 + (WG_PAR / 32) - 1) / (WG_PAR / 32);
        hipLaunchKernelGGL((eval_lds_v29_kernel<WG_PAR, true, LAST_BLK_Q8, USE_NF4, USE_P2>), dim3(grid), dim3(WG_PAR), 0, 0,
                           d_blob, d_boards, 256, d_vals, d_wins, d_pols);
        (void)hipDeviceSynchronize();

        std::vector<float> h_vals(256), h_wins(256), h_pols(256 * 64);
        (void)hipMemcpy(h_vals.data(), d_vals, 256 * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_wins.data(), d_wins, 256 * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_pols.data(), d_pols, 256 * 64 * sizeof(float), hipMemcpyDeviceToHost);

        float max_dv = 0.0f, max_dw = 0.0f, max_dp = 0.0f, sum_dv = 0.0f;
        int top1_ok = 0;
        for (int b = 0; b < 256; ++b) {
            float cv = 0, cw = 0, cp[64]{};
            cpu_eval_dual_v29<LAST_BLK_Q8, USE_NF4, USE_P2>(blob.data(), boards256[b].P, boards256[b].O, cv, cw, cp);
            float dv = std::fabs(cv - h_vals[b]);
            sum_dv += dv;
            max_dv = std::max(max_dv, dv);
            max_dw = std::max(max_dw, std::fabs(cw - h_wins[b]));
            uint64_t leg = swar_v25_detail::legal_moves(boards256[b].P, boards256[b].O);
            int cb = -1, gb = -1; float cbest = -1e30f, gbest = -1e30f;
            for (int sq = 0; sq < 64; ++sq) {
                max_dp = std::max(max_dp, std::fabs(cp[sq] - h_pols[b * 64 + sq]));
                if ((leg >> sq) & 1ULL) {
                    if (cp[sq] > cbest) { cbest = cp[sq]; cb = sq; }
                    if (h_pols[b * 64 + sq] > gbest) { gbest = h_pols[b * 64 + sq]; gb = sq; }
                }
            }
            if (cb == gb) top1_ok++;
        }
        bool ok = (max_dv < 0.15f && max_dw < 0.08f && max_dp < 0.08f);
        std::printf("[%s GPU_PARITY_256 WG=%d] top1=%d/256 mean_dv=%.5f max_dv=%.5f max_dw=%.5f max_dp=%.5f -> %s\n",
                    tag, WG_PAR, top1_ok, sum_dv / 256.0f, max_dv, max_dw, max_dp, ok ? "PASS" : "FAIL");
        return ok;
    };
    bool gpu_ok = check_parity_wg(std::integral_constant<int, 256>{})
               && check_parity_wg(std::integral_constant<int, 128>{});

    auto bench_wg = [&](auto wg_tag) {
        constexpr int WG = decltype(wg_tag)::value;
        int gw = (512 + (WG / 32) - 1) / (WG / 32);
        for (int w = 0; w < 500; ++w) {
            hipLaunchKernelGGL((eval_lds_v29_kernel<WG, false, LAST_BLK_Q8, USE_NF4, USE_P2>), dim3(gw), dim3(WG), 0, 0,
                               d_blob, d_boards, 512, d_vals, d_wins, nullptr);
        }
        (void)hipDeviceSynchronize();
        for (int B : {128, 160, 176, 256, 512}) {
            int g = (B + (WG / 32) - 1) / (WG / 32);
            constexpr int ITERS = 200;
            hipEvent_t e0, e1; (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
            (void)hipEventRecord(e0);
            for (int it = 0; it < ITERS; ++it)
                hipLaunchKernelGGL((eval_lds_v29_kernel<WG, true, LAST_BLK_Q8, USE_NF4, USE_P2>), dim3(g), dim3(WG), 0, 0,
                                   d_blob, d_boards, B, d_vals, d_wins, d_pols);
            (void)hipEventRecord(e1); (void)hipEventSynchronize(e1);
            float ms_pol = 0; (void)hipEventElapsedTime(&ms_pol, e0, e1);

            (void)hipEventRecord(e0);
            for (int it = 0; it < ITERS; ++it)
                hipLaunchKernelGGL((eval_lds_v29_kernel<WG, false, LAST_BLK_Q8, USE_NF4, USE_P2>), dim3(g), dim3(WG), 0, 0,
                                   d_blob, d_boards, B, d_vals, d_wins, nullptr);
            (void)hipEventRecord(e1); (void)hipEventSynchronize(e1);
            float ms_val = 0; (void)hipEventElapsedTime(&ms_val, e0, e1);

            (void)hipEventRecord(e0);
            for (int it = 0; it < ITERS; ++it)
                hipLaunchKernelGGL((eval_lds_v29_mixed_kernel<WG, LAST_BLK_Q8, USE_NF4, USE_P2>), dim3(g), dim3(WG), 0, 0,
                                   d_blob, d_boards, B / 2, B, d_vals, d_wins, d_pols);
            (void)hipEventRecord(e1); (void)hipEventSynchronize(e1);
            float ms_mix = 0; (void)hipEventElapsedTime(&ms_mix, e0, e1);

            std::printf("[%s GPU_LAT WG=%3d] B=%3d: pol=%.2f us  val=%.2f us  mixed(50%%)=%.2f us\n",
                        tag, WG, B, ms_pol * 1000.0f / ITERS, ms_val * 1000.0f / ITERS, ms_mix * 1000.0f / ITERS);
            (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
        }
    };
    bench_wg(std::integral_constant<int, 128>{});
    bench_wg(std::integral_constant<int, 256>{});

    (void)hipFree(d_blob); (void)hipFree(d_boards);
    (void)hipFree(d_vals); (void)hipFree(d_wins); (void)hipFree(d_pols);
    return (d4_ok && gpu_ok) ? 0 : 3;
}

int main(int argc, char** argv) {
    bool cpu_only = false;
    bool test_o29c = false;
    bool test_o29n = false;
    bool test_o29p = false;
    std::string model_path;
    bool do_eval_pos = false;
    uint64_t eval_P = 0, eval_O = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cpu-only") cpu_only = true;
        else if (a == "--o29c") test_o29c = true;
        else if (a == "--o29n") test_o29n = true;
        else if (a == "--o29p") test_o29p = true;
        else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--eval-pos" && i + 2 < argc) {
            do_eval_pos = true;
            eval_P = std::strtoull(argv[++i], nullptr, 0);
            eval_O = std::strtoull(argv[++i], nullptr, 0);
        } else if (a[0] != '-' && model_path.empty()) {
            model_path = a;
        }
    }

    if (!model_path.empty()) {
        FILE* fp = std::fopen(model_path.c_str(), "rb");
        if (!fp) { std::fprintf(stderr, "Cannot open %s\n", model_path.c_str()); return 1; }
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> blob((size_t)sz);
        if (std::fread(blob.data(), 1, blob.size(), fp) != blob.size()) {
            std::fclose(fp); std::fprintf(stderr, "Short read %s\n", model_path.c_str()); return 1;
        }
        std::fclose(fp);
        uint32_t magic = 0;
        if (blob.size() >= 4) std::memcpy(&magic, blob.data(), 4);
        if (magic == MAGIC_AOI64_V29P) return run_verify_v29<true, true, true>(blob, cpu_only, do_eval_pos, eval_P, eval_O);
        if (magic == MAGIC_AOI64_V29N) return run_verify_v29<true, true, false>(blob, cpu_only, do_eval_pos, eval_P, eval_O);
        if (magic == MAGIC_AOI64_V29C) return run_verify_v29<true, false, false>(blob, cpu_only, do_eval_pos, eval_P, eval_O);
        return run_verify_v29<false, false, false>(blob, cpu_only, do_eval_pos, eval_P, eval_O);
    }

    if (test_o29p) {
        auto blob = make_deterministic_v29_blob<true, true, true>(292932u);
        return run_verify_v29<true, true, true>(blob, cpu_only, do_eval_pos, eval_P, eval_O);
    }
    if (test_o29n) {
        auto blob = make_deterministic_v29_blob<true, true, false>(292931u);
        return run_verify_v29<true, true, false>(blob, cpu_only, do_eval_pos, eval_P, eval_O);
    }
    if (test_o29c) {
        auto blob = make_deterministic_v29_blob<true, false, false>(292930u);
        return run_verify_v29<true, false, false>(blob, cpu_only, do_eval_pos, eval_P, eval_O);
    }
    auto blob = make_deterministic_v29_blob<false, false, false>(292929u);
    return run_verify_v29<false, false, false>(blob, cpu_only, do_eval_pos, eval_P, eval_O);
}
