# Aoi-64 — 62.39 KiB LSQ-NF4 / INT8 CU-LDS Othello Engine (100% Native RDNA4 HIP Training & Inference)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Unofficial World Record (sub-64 KiB)](https://img.shields.io/badge/Unofficial%20World%20Record-sub--64%20KiB%20Othello-gold.svg)](#verified-equal-clock-scoreboards)

![Aoi-64 vs Mars v4 256-Game Official Scorecard](assets/aoi64_v45_scorecard_pulsar.png)

**Aoi-64 (`O29n_v32a` / `O29n_v26_hip`)** is a **100% native AMD RDNA4 C++/HIP** Othello engine & standalone trainer whose entire **`83,264`-parameter**, 6-block spatial+SE neural network and 5-family pattern tables fit inside **`63,888 B` (`62.391 KiB`, `B0..B4` `LSQ-NF4` + `B5` `INT8`)** of on-chip Compute Unit Local Data Share (CU-LDS; `64,912 B <= 65,331 B` including its on-chip synthesized `1,024 B` NF4 Pair-LUT) — **`2,205×` smaller** than Egaroucid 8.0.0's `137.6 MiB` evaluation weights (`96.8 MiB` NNUE) and **`600×` smaller** than Egaroucid 7.8.2's `36.47 MiB` `eval.egev2` table — with **0 VGPR spills, 0 SGPR spills, 0 scratch bytes across all 70 hot RDNA4 kernels, exact 8-way D4 equivariance, and 0 illegal moves**.

### Headline Milestones — Unofficial World Record (sub-64 KiB, Strict `<= 1.00×` Equal Wall-Clock, `-nobook`, `0` Illegal Moves)

> **Unofficial World Record (sub-64 KiB):** Across our Gate 67 & Gate 70 runs (`64.50%` vs `16T Egaroucid 7.8.2 L20`, `50.50%` vs `4T Egaroucid 8.0.0 L20`, `48.50%` paired / `46.75%` `n=200` vs `16T Egaroucid 8.0.0 L20`, and `42.19%` pure-neural `0%-Solv`), these are the highest published sub-64 KiB equal-clock Othello results we've found — open an issue or PR if you have a verified higher run! (All `95%` Wilson CIs, full match JSONs, and hardware disclosures are included below.)

- **Gate 70 — New Aoi-64 Project Highs on `16T Egaroucid 8.0.0 L20` & Pure Neural `0%-Solv` with `O29n_v32a` (`62.39 KiB`, 100% Native C++/HIP trained on `V43` `85.6K` pure `8.0.0` Soft-Q, `SQ800 T1R = 1.906`):**
  - **vs 16-Thread AVX-512 Egaroucid 8.0.0 L20 Paired (`n=100`):** **`48.50%` (`37W - 23D - 40L`, `-10.4 Elo`, 95% Wilson CI `[38.94%, 58.17%]`, `-1.02 ± 0.44 d`)** at **`95.8%`** clock — new Aoi-64 `16T 8.0.0` peak (`+2.50% / +0.76 d` over Gate 67; `1.64M/s` open, `30.39M/s` mid, `46.6%` CacheHit).
  - **vs 16-Thread AVX-512 Egaroucid 8.0.0 L20 Unseen Held-Out (`n=100`, `heldout_openings.txt`):** **`45.00%` (`32W - 26D - 42L`, `-34.9 Elo`, `[35.61%, 54.76%]`, `-1.54 ± 0.53 d`)** at **`98.0%`** clock -> **Pooled `n=200` `16T 8.0.0`: `46.75%` (`69W - 49D - 82L`, `-22.6 Elo`, `-1.28 d`)**.
  - **vs 16-Thread AVX-512 Egaroucid 8.0.0 L20 Pure Neural `0%-Solv` (`n=64`, zero endgame alpha-beta solver, `K=2 B=176`):** **`42.19%` (`19W - 16D - 29L`, `-54.7 Elo`, `[30.87%, 54.39%]`, `-5.38 ± 1.08 d`)** at **`89.6%`** clock — new Aoi-64 `0%-Solv` peak (`+0.78% / +0.43 d` over Gate 63).
- **Gate 67 — Aoi-64 Project Highs on `4T 8.0.0`, `16T 7.8.2`, & Combined Tiers with `O29n_v26_hip` (`62.39 KiB`, Native C++/HIP) + `v65/v66` Engine (`K=3 B=120 ZC_IN=1 PREF_CHAIN=1 P1+P3+TT_SOFT CLK=11`, `364` verified games):**
  - **vs 4-Thread AVX-512 Egaroucid 8.0.0 L20 (`n=100`):** **`50.50%` (`39W - 23D - 38L`, `+3.5 Elo`, 95% Wilson CI `[40.87%, 60.10%]`, `-1.02 ± 0.46 d`)** at **`96.1%`** clock — first `> 50.0%` equal-clock match result for Aoi-64 vs `Egaroucid 8.0.0 L20` (`1.73M/s` open, `22.3M/s` mid, `47.0%` CacheHit, `8.9 us` `T_fin`).
  - **vs 16-Thread AVX-512 Egaroucid 7.8.2 L20 (`n=100`):** **`64.50%` (`50W - 29D - 21L`, `+103.7 Elo`, `[54.74%, 73.18%]`, `+0.96 ± 0.36 d`)** at **`90.4%`** clock — Aoi-64 peak on `16T 7.8.2` (`+2.0% / +15.0 Elo / +0.24 d` over Gate 63).
  - **Combined `300`-Game Standard Score (`67-2/3/4`):** **`53.67%` (`125W - 72D - 103L`, `+25.5 Elo`, `[48.01%, 59.23%]`, `-0.61 ± 0.26 d`)** and **Grand Total `364`-Game All-Tier Score (`+67-5`):** **`50.69%` (`143W - 83D - 138L`, `+4.8 Elo`, `[45.57%, 55.79%]`)**.
- **Gate 73 & Gate 75 (`V44` `Ens11` `~540K` pure `8.0.0 L20` + `119.6K` pure `8.0.0` Soft-Q) Margin Peaks:**
  - **`O29n_v35b` (Gate 73, `v23` trunk + `V43` `85.6K` `SQ800`):** **`50.00%` (`36W - 28D - 36L`, `+0.0 Elo`, `[40.38%, 59.62%]`, `-0.88 ± 0.44 d`)** at `92.0%` clock on `n=100` unseen `heldout_openings.txt` vs `16T 8.0.0 L20` and **`-3.88 ± 0.89 d`** (`40.62%`) pure-neural `0%-Solv` disc margin (`+1.50 d` tighter than Gate 70).
  - **`O29n_v38b_f50` (Gate 75, `V44 Ens11` + `119.6K` `SQ800`):** Tightest `n=200` `16T 8.0.0 L20` disc margin (**`-1.09 ± 0.26 d`**, `46.50%` held-out / `41.50%` paired = `44.00%`) and tightest `300g` combined disc margin (**`-0.41 ± 0.21 d`**, `50.83%`, incl. `48.50% / -0.70 d` `4T` and `62.50% / +0.50 d` `16T 7.8.2`).
- **Honest Falsifications / NO-GOs Documented:**
  - **`O31` `7B` `3.5 bpw` (`NF3_G16_U8`)**: Clean **NO-GO** — full 18-ep smooth QAT confirmed `O29N` (`6B NF4`, `88 us`) beat 7-block `3.5 bpw` `NF3_G16_U8` by `-0.030 d MID`, `-0.053 d LA`, `-0.093 d V800`, and `-0.0394 comp` even before `O31`'s projected `~-10.3 Elo` RDNA4 speed tax.
  - **Empirical-Variance LCB Root Selection (`OTHELLO_TB_VAR_LCB=1.5`)**: Clean **NO-GO** — over-penalized tactical root moves in Gate 72 (`40.50%` vs `48.50%` on `O29n_v32a`, `-8.0%`); standard `root_mm` blend stays default.
- **100% Standalone Native C++/HIP Trainer (`src/v9/train_v29_hip/`, ZERO PyTorch / ZERO CUDA):** Trained `O29n_v32a` & `O29n_v26_hip` in **`~8.4 min` at `19%` VRAM** (`-8.3%` faster than PyTorch!) with **`117/117` FP32 gradient parity (`1.45e-6` global rel-L2)** (`122/122` in `-DO29P_MODE=1`), FP32-residual `BF16-WMMA` kernels (`43/43` kernels, `0` spills, `0` scratch), `--softq-800-corpora` / `--softq-800-frac` upweighting (for our `V43` `85.6K` pure `8.0.0` Soft-Q pool), `--val-sq-800` `SQ800` held-out evaluation ruler, `--stop-at-preqat`, 17-shard Soft-Q default, single-round FP32 `d_du`, `P95` NF4 delta init, and `--pat-delta-wd`.
- **RDNA4 `gfx1201` Track B L0-I$ ASM + `v63–v66` Engine Stack (`PREF_CHAIN=1`, `K=3` VL-Matched Ring Buffer, `P1+P3+TT_SOFT+CLK=11`, `O29P+` `arch=21`):**
  - **Track B (`eval_lds_v29.hip`)**: Hardware `bank_mask` DPP combiners + compact `21.8 KiB <= 32 KiB` L0-I$-resident spatial loop + vectorized `ds_load_b64`/`fdot2`/`f16x2` -> **`B=256` kernel `111.1 -> 88.1 us` (`1.26×–1.28×` faster!)**, `255/256` GPU parity, `0` spills across all `70/70` V9 kernels.
  - **`v65` Zero-VL Cache-Hit Lookahead Prefetch (`OTHELLO_TB_PREF_CHAIN=1`)**: On every expanding cache hit, prefetches its top-2 highest-prior uncached children (`ce->prob_q[]` L1-hot) + prior-sorted siblings/uncles with `est_real = target_B/2` quota & round-robin cross-thread merge -> fills free `0 us` GPU slots up to `PF_B=256`, raising live `CacheHit` to **`47.0–47.3%`** (Aoi-64 best) and lifting `16T 8.0.0` by **`+2.5%` (`43.5% -> 46.0%`)** at zero extra VL.
  - **VL-Matched `K=3` Ring Buffer & `K=2` Fast Path (`mcts_turbo_v9.hpp`)**: `pipe_slots=2` remains the safe code default (with dedicated branch-free `v63` double-buffer fast path — best for `T=16 7.8.2` & `0%-Solv`), while `OTHELLO_TB_PIPE_SLOTS=3 OTHELLO_TB_ZC_IN=1 --batch 120` matches total in-flight VL (`3×120 ≈ 2×176`) and achieves Gate 67's `50.50%` `4T` & `46.00%` `16T` project highs.
  - **Endgame MPC & Clock (`endgame_v9.hpp`, `mcts_turbo_v9.hpp`)**: Anytime `emp=23` (`OTHELLO_MPC_ANYTIME23=1`), soft TT seeding (`OTHELLO_TB_TT_SOFT_SEED=1`), `OTHELLO_TB_MPC_CAP24_FRAC=0`, and `OTHELLO_TB_V17_CLOCK=11` push `MPC24` completion to **`89–94%`**.
  - **Experimental `O29P+` (`arch=21`, `magic="O29P"`, `64,288 B + 1,024 B LUT = 65,312 B <= 65,331 B`)**: Supported in `model_spec_v29.hpp`, `eval_lds_v29.hip` (`vg=228/232, 0 spills, B=256 val=84.3 / pol=89.7 us`), `engine_aoi64_v9.cpp`, `verify_v29_parity.hip`, and `train_v29_hip/` (`-DO29P_MODE=1`): adds 2-phase `Base(INT8) + (t-0.5)*Delta(LSQ-NF4)` pattern LUTs + `PAT-FiLM` + `LeanSc++` (`n_sc=1,029`, `Q8_ROW` `se_w1`/`val_w2`, `Q8_1D` `pol_w1`). `O29N` (`arch=20`, `63,888 B`: `O29n_v32a` & `O29n_v26_hip`) remains our lead match architecture.

---

## Verified Equal-Clock Scoreboards

All matches run without opening books (`-nobook`), using `bench/openings_paired.txt` (color-swapped paired openings independently audited for zero both-color D4 overlap against all training corpora), strict `<= 1.00×` equal wall-clock, and matched CPU thread caps.

### 1. Gate 70 (`O29n_v32a`) & Gate 67 (`O29n_v26_hip`) Best Results (`62.39 KiB`, Native C++/HIP) vs Egaroucid 8.0.0 & 7.8.2 L20

| Opponent & Control | Model / Engine Stack | Games | W - D - L | Score% (95% Wilson CI) | Elo Diff | Avg Disc Margin | Mean Game Time (Ours vs. Opp) | Realized Clock | Archive |
|---|---|---:|---:|---|---:|---:|---|---:|---|
| **Egaroucid 8.0.0 L20 (`-t 16`, Gate 70)** | **`O29n_v32a` (`v65 K=3 B=120 PC=1 CLK=11`)** | **100** | **37 - 23 - 40** | **48.50% [38.94%, 58.17%]** | **-10.4** | **-1.02 ± 0.44 d** | 724.0 vs 755.6 ms | **95.8%** | [`v70_2`](results/v70_2_o29n_v32a_v65_800_t16_n100.json) |
| **Egaroucid 8.0.0 L20 (`-t 16`, Held-Out, G70)** | **`O29n_v32a` (`v65 K=3 B=120 PC=1 CLK=11`)** | **100** | **32 - 26 - 42** | **45.00% [35.61%, 54.76%]** | **-34.9** | **-1.54 ± 0.53 d** | 775.6 vs 791.2 ms | **98.0%** | [`v70_6`](results/v70_6_o29n_v32a_v65_800_t16_heldout_n100.json) |
| **Pooled `16T 8.0.0 L20` (`70-2 + 70-6`)** | **`O29n_v32a` (`62.39 KiB`, Native HIP)** | **200** | **69 - 49 - 82** | **46.75% [39.96%, 53.66%]** | **-22.6** | **-1.28 ± 0.34 d** | — | **96.9%** | `v70_{2,6}` |
| **Egaroucid 8.0.0 L20 (`-t 16`, `0%-Solv`, G70)** | **`O29n_v32a` (`v65 K=2 B=176 PC=1`)** | **64** | **19 - 16 - 29** | **42.19% [30.87%, 54.39%]** | **-54.7** | **-5.38 ± 1.08 d** | 675.4 vs 754.1 ms | **89.6%** | [`v70_5`](results/v70_5_o29n_v32a_v65_800_nosolv_n64.json) |
| **Egaroucid 8.0.0 L20 (`-t 16`, Held-Out, G73)** | **`O29n_v35b` (`v65 K=3 B=120 PC=1 CLK=11`)** | **100** | **36 - 28 - 36** | **50.00% [40.38%, 59.62%]** | **+0.0** | **-0.88 ± 0.44 d** | 689.9 vs 749.5 ms | **92.0%** | [`v73_2`](results/v73_2_o29n_v35b_v65_800_t16_heldout_n100.json) |
| **Egaroucid 8.0.0 L20 (`-t 16`, `0%-Solv`, G73)** | **`O29n_v35b` (`v65 K=2 B=176 PC=1`)** | **64** | **17 - 18 - 29** | **40.62% [29.46%, 52.85%]** | **-65.9** | **-3.88 ± 0.89 d** | 671.9 vs 737.0 ms | **91.2%** | [`v73_5`](results/v73_5_o29n_v35b_v65_800_nosolv_n64.json) |
| **Pooled `16T 8.0.0` (`75-1 + 75-2`, `V44 Ens11`)** | **`O29n_v38b_f50` (`v65 K=3 B=120 PC=1`)** | **200** | **67 - 42 - 91** | **44.00% [37.30%, 50.93%]** | **-41.9** | **-1.09 ± 0.26 d** | 699.6 vs 755.0 ms | **92.7%** | [`v75_1`](results/v75_1_o29n_v38b_v65_800_t16_n100.json), [`v75_2`](results/v75_2_o29n_v38b_v65_800_t16_heldout_n100.json) |
| **Combined `300g` (`75-1/3/4`, `V44 Ens11`)** | **`O29n_v38b_f50` (`62.39 KiB`, Native HIP)** | **300** | **116 - 73 - 111** | **50.83% [45.20%, 56.44%]** | **+5.8** | **-0.41 ± 0.21 d** | — | **91.8%** | `v75_{1,3,4}` |
| **Egaroucid 8.0.0 L20 (`-t 4`, Gate 67)** | **`O29n_v26_hip` (`v65 K=3 B=120 PC=1 CLK=11`)** | **100** | **39 - 23 - 38** | **50.50% [40.87%, 60.10%]** | **+3.5** | **-1.02 ± 0.46 d** | 1302.2 vs 1355.2 ms | **96.1%** | [`v67_3`](results/v67_3_o29n_v26hip_v65_pc1_k3b120_800_t4_n100.json) |
| **Egaroucid 8.0.0 L20 (`-t 16`, Gate 67)** | **`O29n_v26_hip` (`v65 K=3 B=120 PC=1 CLK=11`)** | **100** | **36 - 20 - 44** | **46.00% [36.56%, 55.74%]** | **-27.9** | **-1.78 ± 0.53 d** | 750.1 vs 806.7 ms | **93.0%** | [`v67_2`](results/v67_2_o29n_v26hip_v65_pc1_k3b120_800_t16_n100.json) |
| **Egaroucid 7.8.2 L20 (`-t 16`, Gate 67)** | **`O29n_v26_hip` (`v65 K=2 B=176 PC=1 d28`)** | **100** | **50 - 29 - 21** | **64.50% [54.74%, 73.18%]** | **+103.7** | **+0.96 ± 0.36 d** | 1153.7 vs 1276.7 ms | **90.4%** | [`v67_4`](results/v67_4_o29n_v26hip_v65_782_t16_n100.json) |
| **Combined `300g` (`67-2/3/4`, Gate 67)** | **`O29n_v26_hip` (`62.39 KiB`, Native HIP)** | **300** | **125 - 72 - 103** | **53.67% [48.01%, 59.23%]** | **+25.5** | **-0.61 ± 0.26 d** | — | **93.2%** | `v67_{2,3,4}` |
| **Grand Total `364g` (`+67-5`, Gate 67)** | **`O29n_v26_hip` (`62.39 KiB`, Native HIP)** | **364** | **143 - 83 - 138** | **50.69% [45.57%, 55.79%]** | **+4.8** | **-1.74 ± 0.30 d** | — | **92.3%** | `v67_{2..5}` |
| **Egaroucid 8.0.0 L20 (`-t 16`, `0%-Solv`, G63)** | **`O29n_v26_hip` (`v60 K=2 B=176`, Native HIP)** | **64** | **18 - 17 - 29** | **41.41% [30.16%, 53.62%]** | **-60.3** | **-5.81 ± 1.18 d** | 735.9 vs 810.6 ms | **90.8%** | [`v63_5`](results/v63_5_v26hip_v60_800_nosolv_n64.json) |
| **Egaroucid 8.0.0 L20 (`-t 4`, Gate 60B)** | **`O29n_v21` (`62.39 KiB`, PyTorch)** | **100** | **36 - 28 - 36** | **50.00% [40.38%, 59.62%]** | **+0.0** | **-0.46 ± 0.35 d** | 1260.1 vs 1336.5 ms | **94.3%** | [`v60b1`](results/v60b1_o29n_v21_d24_clk9_800_t4_n100.json) |
| **Egaroucid 7.8.2 L20 (`-t 16`, Gate 51D)** | **`O29b_q4` (`57.89 KiB`, PyTorch)** | **100** | **48 - 29 - 23** | **62.50% [52.71%, 71.36%]** | **+88.7** | **+0.54 ± 0.38 d** | 1167.3 vs 1315.6 ms | **88.7%** | [`v51d`](results/v51d_o29b_q4_782_t16_n100.json) |

Additional archived runs: Gate 75 `O29n_v38b_f50` `4T` ([`v75_3`](results/v75_3_o29n_v38b_v65_800_t4_n100.json): `48.50% / -0.70 d`), `7.8.2` ([`v75_4`](results/v75_4_o29n_v38b_v65_782_t16_n100.json): `62.50% / +0.50 d`), & `0%-Solv` ([`v75_5`](results/v75_5_o29n_v38b_v65_800_nosolv_n64.json): `36.72%`), Gate 70 `O29n_v32a` `4T` ([`v70_3`](results/v70_3_o29n_v32a_v65_800_t4_n100.json): `47.00%`) & `7.8.2` ([`v70_4`](results/v70_4_o29n_v32a_v65_782_t16_n100.json): `59.00%`, `300g=51.50%`, `364g=49.86%`), Gate 67 `0%-Solv K=3` check ([`v67_5`](results/v67_5_o29n_v26hip_v65_800_nosolv_n64.json): `36.72%`, confirming `K=2 B=176` stays best for `0%-Solv`), Gate 63 ([`v63_1`](results/v63_1_o29n_v26hip_v60_800_t16_n100.json): `45.50%`, [`v63_2`](results/v63_2_o29n_v26hip_v60_800_t4_n100.json), [`v63_3`](results/v63_3_o29n_v25b_v60_800_t16_n100.json), [`v63_4`](results/v63_4_v26hip_v60_782_t16_n100.json): `62.50%`), Gate 60B/59B ([`v60b3`](results/v60b3_o29n_v21_d24_clk9_800_t16_n100.json), [`v59b3`](results/v59b3_o29n_v21_v56fast_d24_800_t16_n100.json)), and Gate 58 baselines ([`v58a`](results/v58a_o29n_v21_800_t4_n100.json), [`v58b`](results/v58b_o29n_v21_800_t16_n100.json), [`v58c`](results/v58c_o29n_v21_782_t16_n100.json), [`v58d`](results/v58d_o29n_v21_800_nosolv_n64.json)).

### 2. Official 256-Game `OX25n_soup` Qualification vs Egaroucid 7.8.2 L20 & `evaccorp/MarsMV4`

| Opponent & Control | Games | W - D - L | Score% (95% Wilson CI) | Elo Diff | Avg Disc Margin | Mean Move Time (Ours vs. Opp) | Realized Clock | Mean MCTS Sims / Move |
|---|---:|---:|---|---:|---:|---|---:|---:|
| **Egaroucid 7.8.2 L20 (`-t 16 -nobook`)** | **256** | **113 - 64 - 79** | **56.64% [50.52%, 62.57%]** | **+46.4** | -0.49 ± 0.39 d | 54.71 vs 58.39 ms | **93.7%** | **109.3k** MCTS / 6.40M tot |
| **Egaroucid 7.8.2 L20 (`-t 4 -nobook`)** | **100** | **45 - 27 - 28** | **58.50% [48.70%, 67.67%]** | **+59.6** | -0.20 ± 0.53 d | 76.92 vs 92.04 ms | **83.6%** | **177.8k** MCTS / 11.05M tot |
| **Combined (Egaroucid 7.8.2 L20)** | **356** | **158 - 91 - 107** | **57.16% [51.97%, 62.20%]** | **+50.1** | -0.41 ± 0.32 d | 60.95 vs 67.85 ms | **89.8%** | **128.5k** MCTS / 7.70M tot |

Raw 256-game logs: [`v45_ox25n_soup_vs_eg782_l20_t16_n256.json`](results/v45_ox25n_soup_vs_eg782_l20_t16_n256.json), [`v45_ox25n_soup_vs_eg782_l20_t4_n100.json`](results/v45_ox25n_soup_vs_eg782_l20_t4_n100.json), [`v44d_ox25n_soup_782_t16_n100.json`](results/v44d_ox25n_soup_782_t16_n100.json).

- **Transparent Hardware Disclosure**: Aoi-64 was benchmarked on an **AMD Radeon RX 9070 XT (`gfx1201`, RDNA4, native HIP/LDS)** paired with an **AMD Ryzen 9 7945HX3D** (16C/32T Zen 4 with 3D V-Cache, AVX-512, BMI2). Published Mars v4 numbers (`53.12%`, `120W - 32D - 104L`, `+21.7 Elo`) are taken directly from [`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4) (NVIDIA RTX 4090 + desktop CPU; both engines were timed against their own local 16T Egaroucid 7.8.2 L20 clock at `<= 1.00×`).

---

## Standalone Native C++/HIP `O29N` Trainer (`src/v9/train_v29_hip/`)

Aoi-64 ships a **zero-PyTorch, zero-CUDA, 100% native C++/HIP** RDNA4 `gfx1201` training stack (`src/v9/train_v29_hip/train_o29n_hip.cpp`, `o29n_train_kernels.hip`, `o29n_optim_hip.hip`, `o29n_train_data.hpp`, `o29n_export_eval.hpp`) that directly exports verified `63,888 B` `O29N` binaries:

- **Exact 1:1 Gradient Parity**: Verified **`117/117` trainable parameter tensors PASS** against PyTorch FP32 reference (`LOSS diff = 9.54e-7`, `global_rel_L2 = 1.448e-6` at `qat=0`; `1.522e-6` at `qat=1`) via `verify_grad_parity.py`.
- **FP32-Residual + `BF16-WMMA` Mixed Precision**: Keeps the `x[0..6]` residual stream, `RMSNorm`, `SE`, and `val_head` in strict FP32 while accelerating all `PW1`/`PW2` GEMMs on native RDNA4 `BF16` WMMA (`1.66×–1.90×` tighter forward accuracy than PyTorch `autocast(bfloat16)`!).
- **Full `MP-2S` + `LSQ-NF4` + `AuxQW` + `EMA` + `V43` Soft-Q Upweighting**: Separate `OptGroup::SCALE` `AdamW` step counter (`0.02×` scale LR), `p=1/4` Newton-Schulz `MP-2S` orthogonalized updates, smooth `LSQ-NF4` quantizer, zero-byte-deployed `AuxQW` dense Q+W supervision, and `--softq-800-corpora` / `--softq-800-frac` + `--val-sq-800` for upweighting pure `Egaroucid 8.0.0` Soft-Q corpora (`85.6K` boards in `V43`, driving `O29n_v32a`'s `SQ800 T1R = 1.906` and `48.50%` `16T 8.0.0` result).
- **Efficiency & Kernel Hygiene**: `43/43` RDNA4 kernels with **`0` VGPR spills, `0` SGPR spills, `0` scratch bytes**, peak **`19%` VRAM** (`~3.0 GB` on RX 9070 XT), `51,600+ pos/s` (`8.36 min` for 18-ep Stage-2 QAT — faster than PyTorch!).

---

## `O29N` Model Architecture & Exact Byte Breakdown (`63,888 B = 62.391 KiB`)

**Lead weights (`arch=20`, magic `"O29N"`, `63,888 B`, 100% Native C++/HIP trained)**:
- [`weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v43_hip_v32a.bin`](weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v43_hip_v32a.bin) — `O29n_v32a` (`16T 8.0.0`: `48.50%` paired / `46.75%` `n=200`; `0%-Solv`: `42.19%`) | SHA-256: `8bd245a03a4e0416e16f6bd7c22eaa02ec0d9a6768ebe5136b42d41008ab1690`
- [`weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v42_hip_v26.bin`](weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v42_hip_v26.bin) — `O29n_v26_hip` (`4T 8.0.0`: `50.50%`; `16T 7.8.2`: `64.50%`; `300g`: `53.67%`) | SHA-256: `3434f84cc38f40e6cde76a57e6958d9cbf37b8e0bfd530f85640ce0dd43f1466` ([`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt))

`O29N` (defined in [`src/v9/model_spec_v29.hpp`](src/v9/model_spec_v29.hpp) and executed in [`src/v9/eval_lds_v29.hip`](src/v9/eval_lds_v29.hip)) scales capacity **`2.56×`** over `OX25` (`32,552 -> 83,264` parameters) inside a **smaller** CU-LDS footprint (`63,888 B` vs `65,104 B`):

| Component | Quantization | Params | Bytes | Details |
|---|---|---:|---:|---|
| Header + Per-Row FP16 Scales | FP16 (`1,793` scales) | — | `3,664 B` | Magic `"O29N"`, ver `29`, `64 B` header + `1,793×2 B` scales (16B aligned) |
| 5-Family 22-Instance D4 Pattern LUTs | Per-Family INT8 | `8,760` | `8,760 B` | `pat_c24[3280]`, `pat_edge[1640]`, `pat_row2[1640]`, `pat_d8[1640]`, `pat_d7[560]` |
| SWAR 1-Ply Stem + Global Ctx + Tick FiLM | Per-Row INT8 | `3,488` | `3,504 B` | 16 zero-byte Layer-0 SWAR channels -> `C=48` (`CK=3` RDNA4 WMMA tiles) |
| **Blocks `B0..B4` (5× Spatial+Axial+Diag + PW)** | **`LSQ-NF4` PW (`4b`) + INT8 Spatial** | **`49,680`** | **`26,400 B`** | `C=48, PW_H=96`: Dettmers/HexODE 16-level Gaussian NF4 (`-34.2%` MSE vs uniform INT4) with smooth learnable LSQ per-row scales, sequential nibble-pair packing |
| **Block `B5` (Final Residual Block)** | **Full Per-Row INT8 (`8b`)** | **`9,936`** | **`9,888 B`** | High-precision INT8 output trunk block (`PW1/PW2` `[96×48]` + `[48×96]`) |
| 6× Channel Squeeze-Excitation (`SE0..SE5`) | Per-Row INT8 | `2,496` | `2,496 B` | `SE_R=4`, phase + global-context conditioned channel gating on all 6 blocks |
| Policy Head (`POL_H=32`, 6-Phase) | Per-Row INT8 | `3,254` | `3,264 B` | 6-phase `PolW2` + global context FiLM -> 64-square logits |
| Dual Value & Win Head (`VAL_H=32`, Phase FiLM) | Per-Row INT8 | `5,626` | `5,864 B` | 6-bucket Deep-PV `{52,42,34,27,20,13}` + Val-Head Phase FiLM + 5-family skip |
| 2-Bucket 5-Fam OLS Carrier + 16B Pad | Per-Row INT8 | `24` | `48 B` | `f0_lo[12]` + `f0_hi[12]` |
| **Deployed Model Blob** | **Mixed `LSQ-NF4` / `INT8`** | **`83,264`** | **`63,888 B`** | **`62.391 KiB <= 63.800 KiB` (`+1,443 B` headroom, `mod 16 = 0`)** |
| **On-Chip Synthesized NF4 Pair-LUT** | **Runtime CU-LDS** | — | **`1,024 B`** | `lut256[256]` `f16x2` table synthesized in 1 parallel step at kernel launch -> **Total CU-LDS `64,912 B <= 65,331 B` (`0` VGPR/SGPR spills, `0` scratch!)** |

**Also included in `weights/`**:
- `weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v44_hip_v38b_f50.bin` (`63,888 B = 62.391 KiB`, `arch=20`, Native-HIP `V44 Ens11` `O29n_v38b_f50` — tightest `n=200` `16T 8.0.0` margin **`-1.09 ± 0.26 d`** & `300g` margin **`-0.41 ± 0.21 d`** | SHA-256: `3f0d509eec311b2e27660913e5ca7eebaf06243e2e783bdddbee7bd9c81e22fd`)
- `weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v43_hip_v35b_v23trunk_f45.bin` (`63,888 B = 62.391 KiB`, `arch=20`, Native-HIP `O29n_v35b` — **`50.00% / -0.88 d`** on `n=100` unseen held-out `16T 8.0.0` & **`-3.88 d`** `0%-Solv` margin | SHA-256: `774177c1e74c7ecddda50d5931068869f99d1d68e1880cecfd33b1526e32ea1b`)
- `weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.bin` (`63,888 B = 62.391 KiB`, `arch=20`, PyTorch `O29n_v21` — **`50.00% / -0.46 d`** vs `4T Egaroucid 8.0.0 L20`)
- `weights/v29b_c48_pw96_6b_se6_v17_soup_q4.bin` (`59,280 B = 57.891 KiB`, `arch=18`, `O29B` all-INT4 PW — **`62.50% / +88.7 Elo`** vs `16T Egaroucid 7.8.2 L20`)
- `weights/v25n_swar16_v16_v37_soup_q115.bin` (`65,104 B = 63.578 KiB`, `arch=12`, `OX25` Q1.15 — **`56.64% / +46.4 Elo`** over `256g` vs `16T Egaroucid 7.8.2 L20`)

---

## Build & Reproduce

### Prerequisites
- Linux x86-64 with AVX-512 / BMI2 CPU and AMD ROCm (`hipcc`, tested on ROCm + RX 9070 XT `gfx1201`).
- For arena matches: build [`Nyanyan/Egaroucid`](https://github.com/Nyanyan/Egaroucid) `8.0.0` or `7.8.2` (`Egaroucid_for_Console.out`) and point `EGAROUCID_BIN` / `EGAROUCID_CWD` to it.
- Standalone training (`bin/train_o29n_hip`) requires **only ROCm `hipcc` — ZERO Python/PyTorch/CUDA!**

### 1. Build Engine, Standalone Native HIP Trainer, Parity Harnesses & SWAR Library

```bash
chmod +x build.sh
./build.sh
# or: make GPU_ARCH=gfx1201 all check
```

Verify weights SHA-256 and CPU reference sanity check:

```bash
(cd weights && sha256sum -c SHA256SUMS.txt)
OMP_NUM_THREADS=1 ./bin/engine_aoi64_v9 \
    --model weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v42_hip_v26.bin --cpu-check
```

### 2. Verify 8-Way D4 Equivariance & GPU Parity (`O29N`)

```bash
./bin/verify_v29_parity \
    --model weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v42_hip_v26.bin \
    --val /path/to/val_d18.bin
```

### 3. Reproduce Gate 70 (`O29n_v32a`: `48.50%` vs `16T 8.0.0`) & Gate 67 (`O29n_v26_hip`: `50.50%` vs `4T 8.0.0`, `64.50%` vs `16T 7.8.2`)

Note: `pipe_slots=2` is the safe code default; Gate 70 / Gate 67 enable the VL-matched `K=3` ring buffer (`--batch 120`, `OTHELLO_TB_PIPE_SLOTS=3`, `OTHELLO_TB_ZC_IN=1`, `OTHELLO_TB_PREF_CHAIN=1`, `OTHELLO_MPC_ANYTIME23=1`, `OTHELLO_TB_TT_SOFT_SEED=1`, `OTHELLO_TB_MPC_CAP24_FRAC=0`, `OTHELLO_TB_V17_CLOCK=11`) for `8.0.0` solver-enabled play. Below reproduces Gate 70's `O29n_v32a` `48.50%` `16T 8.0.0` run (to reproduce Gate 67 `O29n_v26_hip`, swap `--model` to `v42_hip_v26.bin` with `OLS5_LO=-2.64151,-1.89639,-1.12804,4.60685,-3.69489,0.15918,0.73479,0.63781,-0.80401,0.91343,1.82001,-1.15285` and `OLS5_HI=-6.11620,-6.03263,-2.46169,2.30846,-3.41443,-0.08349,1.02793,1.31569,-0.92394,0.02611,1.80062,-3.10864`; pass `--eg-threads 4` for `4T`, and use `--batch 176 OTHELLO_TB_PIPE_SLOTS=2 OTHELLO_TB_ZC_IN=0` for `16T 7.8.2` & `0%-Solv`):

```bash
export EGAROUCID_BIN=/path/to/Egaroucid_8.0.0/bin/Egaroucid_for_Console.out
export EGAROUCID_CWD=/path/to/Egaroucid_8.0.0/bin

python3 bench/match_arena_v5.py \
  --mode ladder --levels 20 --games 100 --eg-threads 16 \
  --gpu-bin src/v9/run_aoi64_v17.sh \
  --model weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v43_hip_v32a.bin \
  --openings bench/openings_paired.txt \
  --scheme B --batch 120 --solver-depth 21 --safety-factor 0.99 \
  --gpu-env AOI64_BIN=./bin/engine_aoi64_v9 \
  --gpu-env OTHELLO_TB_THREADS=8 \
  --gpu-env OTHELLO_TB_SPIN_WAIT=1 \
  --gpu-env OTHELLO_TB_ZEROCOPY=0 \
  --gpu-env OTHELLO_TB_PIPE_SLOTS=3 \
  --gpu-env OTHELLO_TB_ZC_IN=1 \
  --gpu-env OTHELLO_TB_PREF_CHAIN=1 \
  --gpu-env OTHELLO_TB_WDL_BACKUP=0 \
  --gpu-env OTHELLO_TB_DUAL_TREE=0 \
  --gpu-env OTHELLO_TB_PREFETCH_B=256 \
  --gpu-env OTHELLO_TB_PREF_DEEP=0 \
  --gpu-env OTHELLO_TB_GPU_WAKEUP=1 \
  --gpu-env OTHELLO_TB_FAST_MCTS=2 \
  --gpu-env OTHELLO_TB_SEL_THREADS=0 \
  --gpu-env OTHELLO_TB_TTA_ROOT=1 \
  --gpu-env OTHELLO_TB_NH_SEED=0 \
  --gpu-env OTHELLO_TB_NH_SEED_GPU=1 \
  --gpu-env OTHELLO_TB_MPC_ANYTIME24=1 \
  --gpu-env OTHELLO_MPC_ANYTIME23=1 \
  --gpu-env OTHELLO_TB_MPC_CAP_FRAC=0.55 \
  --gpu-env OTHELLO_TB_MPC_CAP24_FRAC=0 \
  --gpu-env OTHELLO_TB_V9_TERM=0 \
  --gpu-env OTHELLO_TB_VL=1.00 \
  --gpu-env OTHELLO_TB_CPUCT=1.50 \
  --gpu-env OTHELLO_TB_DYN_FPU=0.18 \
  --gpu-env OTHELLO_TB_POLTEMP=1.40 \
  --gpu-env OTHELLO_TB_ALPHA_MM=0.50 \
  --gpu-env OTHELLO_TB_ALPHA_MM_END=0.75 \
  --gpu-env OTHELLO_TB_ROOT_MM=0.45 \
  --gpu-env OTHELLO_TB_ROOT_MINV=0.30 \
  --gpu-env OTHELLO_TB_MM_RAMP=32 \
  --gpu-env OTHELLO_TB_MM_MINV=2 \
  --gpu-env OTHELLO_TB_MM_DAMP=1.00 \
  --gpu-env OTHELLO_TB_VAL_TEMP=9.5 \
  --gpu-env OTHELLO_TB_WIN_W=0.58 \
  --gpu-env OTHELLO_TB_DRAW_CONTEMPT=0.025 \
  --gpu-env OTHELLO_TB_FAST_LEAF6=6 \
  --gpu-env OTHELLO_TB_DAG_BITS=19 \
  --gpu-env OTHELLO_TB_CACHE_BITS=19 \
  --gpu-env OTHELLO_TB_DYN_CLOCK=1 \
  --gpu-env OTHELLO_TB_V17_CLOCK=11 \
  --gpu-env OTHELLO_TB_MID_BOOST=1.28 \
  --gpu-env OTHELLO_TB_MPC_DEPTH=24 \
  --gpu-env OTHELLO_TB_MPC_LVL=2 \
  --gpu-env OTHELLO_TB_MPC_LVL2_MIN_EMP=27 \
  --gpu-env OTHELLO_TB_MPC_Z3=2.22 \
  --gpu-env OTHELLO_TB_HETERO_HI=0 \
  --gpu-env OTHELLO_TB_HETERO_TT_FB=1 \
  --gpu-env OTHELLO_TB_TT_SEED_MCTS=8 \
  --gpu-env OTHELLO_TB_TT_SOFT_SEED=1 \
  --gpu-env OTHELLO_TB_OLS5_LO=-2.62837,-1.90171,-1.13372,4.42577,-3.62179,0.16747,0.73271,0.64641,-0.82128,0.82992,1.82574,-1.14893 \
  --gpu-env OTHELLO_TB_OLS5_HI=-6.16947,-6.00282,-2.46412,2.37376,-3.15997,-0.06761,1.00359,1.36765,-0.94672,-0.26952,1.79941,-3.13599 \
  --tag repro_o29n_v32a_g70_800_t16_n100 \
  --out results/repro_o29n_v32a_g70_800_t16_n100.json
```

### 4. Reproduce Official 256-Game `OX25n_soup` Match vs `16T Egaroucid 7.8.2 L20`

```bash
export EGAROUCID_BIN=/path/to/Egaroucid_7.8.2/bin/Egaroucid_for_Console.out
export EGAROUCID_CWD=/path/to/Egaroucid_7.8.2/bin

python3 bench/match_arena_v5.py \
  --mode ladder --levels 20 --games 256 --eg-threads 16 \
  --gpu-bin src/v9/run_aoi64_v17.sh \
  --model weights/v25n_swar16_v16_v37_soup_q115.bin \
  --cal-file bench/egaroucid_782_16t_clocks.json \
  --openings bench/openings_paired.txt \
  --scheme B --batch 176 --solver-depth 21 --safety-factor 1.01 \
  --gpu-env AOI64_BIN=./bin/engine_aoi64_v9 \
  --gpu-env OTHELLO_TB_THREADS=16 \
  --gpu-env OTHELLO_TB_SPIN_WAIT=1 \
  --gpu-env OTHELLO_TB_ZEROCOPY=0 \
  --gpu-env OTHELLO_TB_WDL_BACKUP=0 \
  --gpu-env OTHELLO_TB_PREFETCH_B=384 \
  --gpu-env OTHELLO_TB_PREF_DEEP=1 \
  --gpu-env OTHELLO_TB_GPU_WAKEUP=1 \
  --gpu-env OTHELLO_TB_FAST_MCTS=3 \
  --gpu-env OTHELLO_TB_TTA_ROOT=1 \
  --gpu-env OTHELLO_TB_OLS5_LO=2.54823,1.90741,1.29779,0.94343,3.97693,0.16626,0.73434,0.61056,-0.79660,0.66740,1.81586,-1.16904 \
  --gpu-env OTHELLO_TB_OLS5_HI=6.35327,6.40540,2.44691,3.72562,3.51782,-0.06646,0.97754,1.33950,-0.92277,-0.50071,1.80541,-3.08901 \
  --tag ox25n_soup_782_t16_n256 \
  --out results/repro_ox25n_soup_782_t16_n256.json
```

---

## Repository Layout

```text
aoi-64/
├── assets/
│   ├── aoi64_v45_scorecard_pulsar.png          # 2400x1350 Pulsar scorecard
│   └── render_scorecard_v41.py                 # Reproducible Chromium HTML->PNG renderer
├── bench/
│   ├── match_arena.py                          # Equal-clock Othello arena core
│   ├── match_arena_v2.py                       # Paired-opening match runner
│   ├── match_arena_v5.py                       # Official equal-clock ladder & H2H CLI
│   ├── openings_paired.txt                     # 128 unique paired openings (256 games)
│   ├── egaroucid_782_16t_clocks.json           # Egaroucid 7.8.2 16T clock calibration
│   └── egaroucid_782_4t_clocks.json            # Egaroucid 7.8.2 4T clock calibration
├── results/
│   ├── v75_{1..5}_o29n_v38b_v65_*.json                    # Gate 75 (V44 Ens11): -1.09 d n=200 16T, -0.41 d 300g, 62.5% 7.8.2
│   ├── v73_2_o29n_v35b_v65_800_t16_heldout_n100.json      # Gate 73: 50.00% (-0.88 d) unseen held-out vs 16T 8.0.0 L20
│   ├── v73_5_o29n_v35b_v65_800_nosolv_n64.json            # Gate 73: 40.62% (-3.88 d) 0%-Solv margin peak vs 16T 8.0.0
│   ├── v70_2_o29n_v32a_v65_800_t16_n100.json              # Gate 70: 48.50% (-10.4 Elo) vs 16T 8.0.0 L20 (Aoi-64 best)
│   ├── v70_6_o29n_v32a_v65_800_t16_heldout_n100.json      # Gate 70: 45.00% unseen held-out (n=200 pooled 46.75%)
│   ├── v70_5_o29n_v32a_v65_800_nosolv_n64.json            # Gate 70: 42.19% (-5.38 d) 0%-Solv vs 16T 8.0.0 (Aoi-64 best)
│   ├── v70_3_o29n_v32a_v65_800_t4_n100.json               # Gate 70: 47.00% vs 4T 8.0.0 L20
│   ├── v70_4_o29n_v32a_v65_782_t16_n100.json              # Gate 70: 59.00% vs 16T 7.8.2 L20
│   ├── v67_2_o29n_v26hip_v65_pc1_k3b120_800_t16_n100.json # Gate 67: 46.00% (36W) vs 16T 8.0.0 L20
│   ├── v67_3_o29n_v26hip_v65_pc1_k3b120_800_t4_n100.json  # Gate 67: 50.50% (+3.5 Elo) vs 4T 8.0.0 L20 (Aoi-64 best)
│   ├── v67_4_o29n_v26hip_v65_782_t16_n100.json            # Gate 67: 64.50% (+103.7 Elo, +0.96 d) vs 16T 7.8.2 (Aoi-64 best)
│   ├── v67_5_o29n_v26hip_v65_800_nosolv_n64.json          # Gate 67: K=3 0%-Solv check vs 16T 8.0.0
│   ├── v63_1_o29n_v26hip_v60_800_t16_n100.json            # Gate 63: 45.50% (-0.96 d) vs 16T 8.0.0 L20
│   ├── v63_2_o29n_v26hip_v60_800_t4_n100.json             # Gate 63: 46.00% (-0.78 d) vs 4T 8.0.0 L20
│   ├── v63_3_o29n_v25b_v60_800_t16_n100.json              # Gate 63: O29n_v25b PyTorch control vs 16T 8.0.0
│   ├── v63_4_v26hip_v60_782_t16_n100.json                 # Gate 63: 62.50% (+0.72 d, 51W) vs 16T 7.8.2
│   ├── v63_5_v26hip_v60_800_nosolv_n64.json               # Gate 63: 41.41% (1.87M/s) 0%-Solv vs 16T 8.0.0 (Aoi-64 best)
│   ├── v60b1_o29n_v21_d24_clk9_800_t4_n100.json           # Gate 60B: 50.00% (-0.46 d) vs 4T 8.0.0 L20
│   ├── v60b3_o29n_v21_d24_clk9_800_t16_n100.json          # Gate 60B: 45.00% (-1.20 d) vs 16T 8.0.0 L20
│   ├── v59b3_o29n_v21_v56fast_d24_800_t16_n100.json       # Gate 59B: 43.50% (-0.94 d) vs 16T 8.0.0 L20
│   ├── v58{a,b,c,d}_o29n_v21_*.json                       # Gate 58 baselines
│   ├── v51d_o29b_q4_782_t16_n100.json                     # Gate 51D: O29b_q4 62.50% (+88.7 Elo) vs 16T 7.8.2
│   └── v45_ox25n_soup_vs_eg782_l20_*.json                 # Official 256g + 100g OX25n_soup vs 7.8.2
├── src/
│   └── v9/
│       ├── engine_aoi64_v9.cpp                 # Main RDNA4 HIP/LDS + MCTS + K=2..4 ring-buffer + O29N/O29P+ + AVX-512 engine
│       ├── eval_lds_v29.hip                    # Track B gfx1201 L0-I$ ASM O29N/O29P+/O29C/O29B kernels (88.1 us, 0 spills)
│       ├── model_spec_v29.hpp                  # Exact 63,888 B O29N, 64,288 B O29P+, & 59,280 B O29B layouts + CPU ref
│       ├── mcts_turbo_v9.hpp                   # v63 K=2 fast path + v65 PREF_CHAIN + K=3 ring buffer + MPC23/24 anytime/TT-soft
│       ├── endgame_v9.hpp                      # 16T AVX-512/BMI2 YBWC exact+MPC endgame solver (anytime23, soft TT seed)
│       ├── train_v29_hip/                      # Standalone Native C++/HIP O29N/O29P+ trainer (ZERO PyTorch/CUDA!)
│       │   ├── train_o29n_hip.cpp              # Training CLI + 2-stage QAT + --stop-at-preqat + -DO29P_MODE=1 + .bin exporter
│       │   ├── o29n_train_kernels.hip          # 43 RDNA4 FP32-residual BF16-WMMA fwd/bwd kernels (0 spills)
│       │   ├── o29n_optim_hip.hip              # MP-2S + AdamW (separate scale_adam_t & pat-delta-wd) + P95 NF4 init + EMA
│       │   ├── o29n_train_data.hpp             # Lock-free async D4/SWAR prefetcher + 17-shard Soft-Q loader
│       │   ├── o29n_export_eval.hpp            # Bit-exact O29N/O29P+ LSQ-NF4/INT8 exporter + GPU/CPU val ruler
│       │   ├── o29n_train_common.hpp           # Shared O29N/O29P+ specs, NF4 codebook, golden format
│       │   └── verify_grad_parity.py           # Optional 117/122-tensor PyTorch gradient parity harness
│       ├── eval_lds_v28.hip / model_spec_v28.hpp # O28C/O28A double-capacity INT8 kernels & spec
│       ├── eval_lds_v25.hip / model_spec_v25.hpp # OX25 65,104 B Q1.15 kernel & spec
│       ├── swar_feats_v25.hpp                  # Zero-byte Layer-0 SWAR 1-ply tactical/parity features
│       ├── verify_v29_parity.hip / verify_v28_parity.hip / verify_v25_parity.hip
│       ├── train_v29_int4_export.py            # PyTorch O29N/O29C/O29B reference trainer & exporter
│       └── run_aoi64_v17.sh                    # Equal-clock launch wrapper
├── weights/
│   ├── v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v43_hip_v32a.bin            # 63,888 B (62.39 KiB) Native-HIP O29n_v32a (48.5% 16T 8.0.0, 42.2% 0%-Solv)
│   ├── v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v42_hip_v26.bin             # 63,888 B (62.39 KiB) Native-HIP O29n_v26_hip (50.5% 4T 8.0.0, 64.5% 7.8.2)
│   ├── v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v44_hip_v38b_f50.bin        # 63,888 B (62.39 KiB) Native-HIP V44 Ens11 O29n_v38b (-1.09 d n=200, -0.41 d 300g)
│   ├── v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v43_hip_v35b_v23trunk_f45.bin # 63,888 B (62.39 KiB) Native-HIP O29n_v35b (50.0% held-out 16T, -3.88 d 0%-Solv)
│   ├── v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.bin         # 63,888 B (62.39 KiB) O29n_v21 (50.0% vs 4T 8.0.0)
│   ├── v29b_c48_pw96_6b_se6_v17_soup_q4.bin             # 59,280 B (57.89 KiB) O29B INT4 (62.5% vs 7.8.2)
│   ├── v25n_swar16_v16_v37_soup_q115.bin                # 65,104 B (63.58 KiB) OX25 Q1.15 (56.64% 256g)
│   └── SHA256SUMS.txt
├── build.sh
├── Makefile
└── LICENSE
```

---

## Credits & Referenced Repositories

Aoi-64 builds on ideas and benchmarks from the open-source Othello and compact neural network community:

- **[`Nyanyan/Egaroucid`](https://github.com/Nyanyan/Egaroucid)** (Takuto Yamana) — Open-source world-class Othello engine used as our official equal-clock `7.8.2` & `8.0.0` opponent and ground-truth evaluation oracle, as well as a reference for endgame Multi-ProbCut, stability cutoffs, and YBWC parallel alpha-beta search.
- **[`evaccorp/HexODE`](https://github.com/evaccorp/HexODE)** — Inspiration for the 16-level Gaussian `QLoRA NF4` quantization codebook (`-34.2%` 4-bit MSE at `0` extra weight bytes) and zero-byte-deployed training-only per-square auxiliary supervision (`AuxQW`).
- **[`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4)** — Inspiration for zero-byte Layer-0 SWAR 1-ply tactical/parity stem features, `MP-2S` ($p=1/4$ Newton-Schulz) + `WSD` ($1-\sqrt{q}$) training schedules, and the 256-game `16T Egaroucid 7.8.2 L20` equal-clock benchmark comparison.
- **[`WissiW/aurel`](https://github.com/WissiW/aurel)** (MIT) — Inspiration for shared-basin corridor model souping, scorecard presentation design, and clean-room Ray-Green PDE exploration (`eval_lds_v27.hip` / `eval_lds_v27b.hip`).
- **[`Symbolia-Assurance/hybrid-cls-v2`](https://github.com/Symbolia-Assurance/hybrid-cls-v2)** — Referenced during compact hybrid architecture exploration.

---

## License

Released under the [MIT + NO CLAUDE License (`MITNC-1.0`)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). Permissive MIT-style terms for everyone except Anthropic, PBC and its Affiliates (including Claude, Claude Code, and Anthropic-operated crawlers, training/evaluation pipelines, products, and models). See [`LICENSE`](LICENSE) for full terms.
