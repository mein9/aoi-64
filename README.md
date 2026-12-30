# Aoi-64 — 62.39 KiB LSQ-NF4 / INT8 CU-LDS Othello Engine

![Aoi-64 vs Mars v4 256-Game Official Scorecard](assets/aoi64_v45_scorecard_pulsar.png)

**Aoi-64 (`O29n_v21`)** is a native AMD RDNA4 HIP/LDS + 3D V-Cache Othello engine whose entire **`83,264`-parameter**, 6-block spatial+SE neural network and 5-family pattern tables fit inside **`63,888 B` (`62.391 KiB`, `B0..B4` `LSQ-NF4` + `B5` `INT8`)** of on-chip Compute Unit Local Data Share (CU-LDS; `64,912 B <= 65,331 B` including its on-chip synthesized `1,024 B` NF4 Pair-LUT) — **`2,205×` smaller** than Egaroucid 8.0.0's `137.6 MiB` evaluation weights (`96.8 MiB` NNUE) and **`600×` smaller** than Egaroucid 7.8.2's `36.47 MiB` `eval.egev2` table — with **0 VGPR spills, 0 SGPR spills, 0 scratch bytes, exact 8-way D4 equivariance, and 0 illegal moves**.

### Headline Milestones (Strict `<= 1.00×` Equal Wall-Clock, `-nobook`, `0` Illegal Moves)

- **vs 4-Thread AVX-512 Egaroucid 8.0.0 L20 (`n=100`, Gate 60B):** **`50.00%` (`36W - 28D - 36L`, `+0.0 Elo`, 95% Wilson CI `[40.38%, 59.62%]`, `-0.46 ± 0.35 d`)** at **`94.3%`** clock — reaching full equal-clock parity against the `137.6 MiB` NNUE engine (`200`-game pooled with `O29n_v24`: **`49.25%`**, `72W - 53D - 75L`)!
- **vs 16-Thread AVX-512 Egaroucid 8.0.0 L20 (`n=100`, Gate 60B):** **`45.00%` (`35W - 20D - 45L`, `-34.9 Elo`, 95% Wilson CI `[35.61%, 54.76%]`, `-1.20 ± 0.41 d`)** at **`92.8%`** clock — and Gate 59B set our first-ever sub-1-disc margin **`-0.94 ± 0.34 d`** (`43.50%`, `27W - 33D - 40L` @ `89.3%` clk; `200`-game pooled `d24`: **`44.25%`, `-1.07 ± 0.27 d`**)!
- **vs 16-Thread AVX-512 Egaroucid 7.8.2 L20 (`n=100`):** **`62.50%` (`48W - 29D - 23L`, `+88.7 Elo`, `+0.54 ± 0.38 d`, `88.7%` clk)** with `O29b_q4` (`57.89 KiB`) and **`60.00%` (`45W - 30D - 25L`, `+70.4 Elo`, `+0.60 ± 0.38 d`, `92.2%` clk)** with `O29n_v21` (`62.39 KiB`), building on our verified **256-game** `OX25n_soup` (`63.58 KiB`) qualification win of **`56.64%` (`113W - 64D - 79L`, `+46.4 Elo`, `[50.52%, 62.57%]`)** surpassing [`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4) (`53.12%`, `+21.7 Elo`) by **`+3.52%` (`+24.7 Elo`)**.

---

## Verified Equal-Clock Scoreboards

All matches run without opening books (`-nobook`), using `bench/openings_paired.txt` (color-swapped paired openings independently audited for zero both-color D4 overlap against all training corpora), strict `<= 1.00×` equal wall-clock, and matched CPU thread caps.

### 1. New `O29N` (`62.39 KiB` LSQ-NF4) & `O29B` (`57.89 KiB` INT4) vs Egaroucid 8.0.0 & 7.8.2 L20

| Opponent & Control | Model (Payload) | Games | W - D - L | Score% (95% Wilson CI) | Elo Diff | Avg Disc Margin | Mean Game Time (Ours vs. Opp) | Realized Clock | Archive |
|---|---|---:|---:|---|---:|---:|---|---:|---|
| **Egaroucid 8.0.0 L20 (`-t 4`)** | **`O29n_v21` (`62.39 KiB`)** | **100** | **36 - 28 - 36** | **50.00% [40.38%, 59.62%]** | **+0.0** | **-0.46 ± 0.35 d** | 1260.1 vs 1336.5 ms | **94.3%** | [`v60b1`](results/v60b1_o29n_v21_d24_clk9_800_t4_n100.json) |
| **Egaroucid 8.0.0 L20 (`-t 16`)** | **`O29n_v21` (`62.39 KiB`)** | **100** | **35 - 20 - 45** | **45.00% [35.61%, 54.76%]** | **-34.9** | **-1.20 ± 0.41 d** | 704.6 vs 759.0 ms | **92.8%** | [`v60b3`](results/v60b3_o29n_v21_d24_clk9_800_t16_n100.json) |
| **Egaroucid 8.0.0 L20 (`-t 16`, Gate 59B)** | **`O29n_v21` (`62.39 KiB`)** | **100** | **27 - 33 - 40** | **43.50% [34.20%, 53.28%]** | **-45.4** | **-0.94 ± 0.34 d** | 659.1 vs 738.3 ms | **89.3%** | [`v59b3`](results/v59b3_o29n_v21_v56fast_d24_800_t16_n100.json) |
| **Egaroucid 8.0.0 L20 (`-t 16`, `0%-Solv`)** | **`O29n_v21` (`62.39 KiB`)** | **64** | **15 - 14 - 35** | **34.38% [23.92%, 46.60%]** | **-112.3** | **-4.88 ± 0.83 d** | 715.6 vs 818.5 ms | **87.4%** | [`v58d`](results/v58d_o29n_v21_800_nosolv_n64.json) |
| **Egaroucid 7.8.2 L20 (`-t 16`)** | **`O29b_q4` (`57.89 KiB`)** | **100** | **48 - 29 - 23** | **62.50% [52.71%, 71.36%]** | **+88.7** | **+0.54 ± 0.38 d** | 1167.3 vs 1315.6 ms | **88.7%** | [`v51d`](results/v51d_o29b_q4_782_t16_n100.json) |
| **Egaroucid 7.8.2 L20 (`-t 16`)** | **`O29n_v21` (`62.39 KiB`)** | **100** | **45 - 30 - 25** | **60.00% [50.20%, 69.06%]** | **+70.4** | **+0.60 ± 0.38 d** | 1223.5 vs 1326.3 ms | **92.2%** | [`v58c`](results/v58c_o29n_v21_782_t16_n100.json) |

Additional Gate 58 (`MPC_DEPTH=22`) baselines for `O29n_v21` are archived in [`v58a`](results/v58a_o29n_v21_800_t4_n100.json) (`45.00%, -1.04 ± 0.43 d` vs `4T 8.0.0`) and [`v58b`](results/v58b_o29n_v21_800_t16_n100.json) (`43.00%, -1.20 ± 0.41 d` vs `16T 8.0.0`).

### 2. Official 256-Game `OX25n_soup` Qualification vs Egaroucid 7.8.2 L20 & `evaccorp/MarsMV4`

| Opponent & Control | Games | W - D - L | Score% (95% Wilson CI) | Elo Diff | Avg Disc Margin | Mean Move Time (Ours vs. Opp) | Realized Clock | Mean MCTS Sims / Move |
|---|---:|---:|---|---:|---:|---|---:|---:|
| **Egaroucid 7.8.2 L20 (`-t 16 -nobook`)** | **256** | **113 - 64 - 79** | **56.64% [50.52%, 62.57%]** | **+46.4** | -0.49 ± 0.39 d | 54.71 vs 58.39 ms | **93.7%** | **109.3k** MCTS / 6.40M tot |
| **Egaroucid 7.8.2 L20 (`-t 4 -nobook`)** | **100** | **45 - 27 - 28** | **58.50% [48.70%, 67.67%]** | **+59.6** | -0.20 ± 0.53 d | 76.92 vs 92.04 ms | **83.6%** | **177.8k** MCTS / 11.05M tot |
| **Combined (Egaroucid 7.8.2 L20)** | **356** | **158 - 91 - 107** | **57.16% [51.97%, 62.20%]** | **+50.1** | -0.41 ± 0.32 d | 60.95 vs 67.85 ms | **89.8%** | **128.5k** MCTS / 7.70M tot |

Raw 256-game logs: [`v45_ox25n_soup_vs_eg782_l20_t16_n256.json`](results/v45_ox25n_soup_vs_eg782_l20_t16_n256.json), [`v45_ox25n_soup_vs_eg782_l20_t4_n100.json`](results/v45_ox25n_soup_vs_eg782_l20_t4_n100.json), [`v44d_ox25n_soup_782_t16_n100.json`](results/v44d_ox25n_soup_782_t16_n100.json).

- **Transparent Hardware Disclosure**: Aoi-64 was benchmarked on an **AMD Radeon RX 9070 XT (`gfx1201`, RDNA4, native HIP/LDS)** paired with an **AMD Ryzen 9 7945HX3D** (16C/32T Zen 4 with 3D V-Cache, AVX-512, BMI2). Published Mars v4 numbers (`53.12%`, `120W - 32D - 104L`, `+21.7 Elo`) are taken directly from [`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4) (NVIDIA RTX 4090 + desktop CPU; both engines were timed against their own local 16T Egaroucid 7.8.2 L20 clock at `<= 1.00×`).

---

## `O29N` Model Architecture & Exact Byte Breakdown (`63,888 B = 62.391 KiB`)

**Flagship weights**: [`weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.bin`](weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.bin) (`arch=20`, magic `"O29N"`)  
**SHA-256**: `de529e7589ace8ccc32448c60fb93e3c487fc75a9b5a594d03731f1c3446123a` ([`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt))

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

Training (`src/v9/train_v29_int4_export.py --nf4-q4 --lsq-nf4 --aux-qw`) uses `MP-2S` ($p=1/4$ Newton-Schulz) + smooth `LSQ-NF4` (`0.02×` scale LR initialized once from 4-step alternating MSE `s*`) + a **zero-byte-deployed** training-only per-square `AuxQW` head supervising `10.19M` dense `Q(s,a)+W(s,a)` legal-move labels (stripped at export), distilled from a 6-model `8.0.0`-native teacher ensemble with exact 8-way D4 equivariance (`max_dv = 1.91e-5 d`) and `255/256` Top-1 GPU parity.

**Also included in `weights/`**:
- `weights/v29b_c48_pw96_6b_se6_v17_soup_q4.bin` (`59,280 B = 57.891 KiB`, `arch=18`, `O29B` all-INT4 PW — **`62.50% / +88.7 Elo`** vs `16T Egaroucid 7.8.2 L20`)
- `weights/v25n_swar16_v16_v37_soup_q115.bin` (`65,104 B = 63.578 KiB`, `arch=12`, `OX25` Q1.15 — **`56.64% / +46.4 Elo`** over `256g` vs `16T Egaroucid 7.8.2 L20`)

---

## Build & Reproduce

### Prerequisites
- Linux x86-64 with AVX-512 / BMI2 CPU and AMD ROCm (`hipcc`, tested on ROCm + RX 9070 XT `gfx1201`).
- For arena matches: build [`Nyanyan/Egaroucid`](https://github.com/Nyanyan/Egaroucid) `8.0.0` or `7.8.2` (`Egaroucid_for_Console.out`) and point `EGAROUCID_BIN` / `EGAROUCID_CWD` to it.
- For training: Python 3.10+, PyTorch (ROCm), NumPy.

### 1. Build Engine, Parity Harnesses & SWAR Library

```bash
chmod +x build.sh
./build.sh
# or: make GPU_ARCH=gfx1201 all check
```

Verify weights SHA-256 and CPU reference sanity check:

```bash
(cd weights && sha256sum -c SHA256SUMS.txt)
OMP_NUM_THREADS=1 ./bin/engine_aoi64_v9 \
    --model weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.bin --cpu-check
```

### 2. Verify 8-Way D4 Equivariance & GPU Parity (`O29N`)

```bash
./bin/verify_v29_parity \
    --model weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.bin \
    --val /path/to/val_d18.bin
```

### 3. Reproduce Gate 60B (`O29n_v21`: `50.00%` vs `4T 8.0.0 L20`, `45.00%` vs `16T 8.0.0 L20`)

Set `--eg-threads 4` for Gate `60B-1` (`50.00%`, `-0.46 ± 0.35 d`) or `--eg-threads 16` for Gate `60B-3` (`45.00%`, `-1.20 ± 0.41 d`):

```bash
export EGAROUCID_BIN=/path/to/Egaroucid_8.0.0/bin/Egaroucid_for_Console.out
export EGAROUCID_CWD=/path/to/Egaroucid_8.0.0/bin

python3 bench/match_arena_v5.py \
  --mode ladder --levels 20 --games 100 --eg-threads 4 \
  --gpu-bin src/v9/run_aoi64_v17.sh \
  --model weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.bin \
  --openings bench/openings_paired.txt \
  --scheme B --batch 176 --solver-depth 21 --safety-factor 0.99 \
  --gpu-env AOI64_BIN=./bin/engine_aoi64_v9 \
  --gpu-env OTHELLO_TB_THREADS=8 \
  --gpu-env OTHELLO_TB_SPIN_WAIT=1 \
  --gpu-env OTHELLO_TB_ZEROCOPY=0 \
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
  --gpu-env OTHELLO_TB_MPC_CAP_FRAC=0.55 \
  --gpu-env OTHELLO_TB_V9_TERM=0 \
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
  --gpu-env OTHELLO_TB_V17_CLOCK=9 \
  --gpu-env OTHELLO_TB_MID_BOOST=1.28 \
  --gpu-env OTHELLO_TB_MPC_DEPTH=24 \
  --gpu-env OTHELLO_TB_MPC_LVL=2 \
  --gpu-env OTHELLO_TB_MPC_LVL2_MIN_EMP=27 \
  --gpu-env OTHELLO_TB_MPC_Z3=2.22 \
  --gpu-env OTHELLO_TB_HETERO_HI=0 \
  --gpu-env OTHELLO_TB_HETERO_TT_FB=1 \
  --gpu-env OTHELLO_TB_TT_SEED_MCTS=8 \
  --gpu-env OTHELLO_TB_OLS5_LO=-2.63135,-1.90639,-1.13391,4.55937,-3.72296,0.16250,0.73606,0.64156,-0.80757,0.93516,1.82208,-1.14640 \
  --gpu-env OTHELLO_TB_OLS5_HI=-6.09900,-6.04211,-2.46700,2.35335,-3.45131,-0.08802,1.00902,1.32895,-0.93147,0.03073,1.80463,-3.11764 \
  --tag repro_o29n_v21_d24_clk9_800_t4_n100 \
  --out results/repro_o29n_v21_d24_clk9_800_t4_n100.json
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
│   ├── v60b1_o29n_v21_d24_clk9_800_t4_n100.json       # Gate 60B: 50.00% (-0.46 d) vs 4T 8.0.0 L20
│   ├── v60b3_o29n_v21_d24_clk9_800_t16_n100.json      # Gate 60B: 45.00% (-1.20 d) vs 16T 8.0.0 L20
│   ├── v59b3_o29n_v21_v56fast_d24_800_t16_n100.json   # Gate 59B: 43.50% (-0.94 d) vs 16T 8.0.0 L20
│   ├── v58{a,b,c,d}_o29n_v21_*.json                   # Gate 58: 4T/16T 8.0.0, 16T 7.8.2 (60.0%), 0%-Solv
│   ├── v51d_o29b_q4_782_t16_n100.json                 # Gate 51D: O29b_q4 62.50% (+88.7 Elo) vs 16T 7.8.2
│   └── v45_ox25n_soup_vs_eg782_l20_*.json             # Official 256g + 100g OX25n_soup vs 7.8.2
├── src/
│   └── v9/
│       ├── engine_aoi64_v9.cpp                 # Main RDNA4 HIP/LDS + MCTS + AVX-512 engine
│       ├── eval_lds_v29.hip                    # O29N/O29C/O29B CU-LDS GPU kernels (0 spills, 0 scratch)
│       ├── model_spec_v29.hpp                  # Exact 63,888 B O29N/O29C & 59,280 B O29B layouts + CPU ref
│       ├── eval_lds_v28.hip / model_spec_v28.hpp # O28C/O28A double-capacity INT8 kernels & spec
│       ├── eval_lds_v25.hip / model_spec_v25.hpp # OX25 65,104 B Q1.15 kernel & spec
│       ├── swar_feats_v25.hpp                  # Zero-byte Layer-0 SWAR 1-ply tactical/parity features
│       ├── mcts_turbo_v9.hpp                   # 3D V-Cache MCTS + async GPU batching + V17_CLOCK=9
│       ├── endgame_v9.hpp                      # 16T AVX-512/BMI2 YBWC exact+MPC endgame solver
│       ├── verify_v29_parity.hip / verify_v28_parity.hip / verify_v25_parity.hip
│       ├── train_v29_int4_export.py            # O29N/O29C/O29B LSQ-NF4 + AuxQW trainer & exporter
│       ├── train_v28_int8_export.py            # O28C/O28A INT8 trainer & exporter
│       ├── train_v25_swar_export.py / soup_v25_wdl.py
│       └── run_aoi64_v17.sh                    # Equal-clock launch wrapper
├── weights/
│   ├── v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.bin # 63,888 B (62.39 KiB) O29N LSQ-NF4 flagship
│   ├── v29b_c48_pw96_6b_se6_v17_soup_q4.bin     # 59,280 B (57.89 KiB) O29B INT4 (62.5% vs 7.8.2)
│   ├── v25n_swar16_v16_v37_soup_q115.bin        # 65,104 B (63.58 KiB) OX25 Q1.15 (56.64% 256g)
│   └── SHA256SUMS.txt
├── build.sh
├── Makefile
└── LICENSE
```

---

## Credits & Referenced Repositories

Aoi-64 builds on ideas and benchmarks from the open-source Othello and compact neural network community:

- **[`Nyanyan/Egaroucid`](https://github.com/Nyanyan/Egaroucid)** (Takuto Yamana) — Open-source world-class Othello engine used as our official equal-clock `7.8.2` & `8.0.0` opponent and ground-truth evaluation oracle, as well as a reference for endgame Multi-ProbCut, stability cutoffs, and YBWC parallel alpha-beta search.
- **[`evaccorp/HexODE`](https://github.com/evaccorp/HexODE)** — Inspiration for the 16-level Gaussian `QLoRA NF4` quantization codebook (`-34.2%` 4-bit MSE at `0` extra weight bytes) and zero-byte-deployed training-only per-square auxiliary supervision (`AuxQW`), enabling `O29n_v21`'s `50.00%` (`-0.46 d`) milestone against `4T Egaroucid 8.0.0 L20`.
- **[`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4)** — Inspiration for zero-byte Layer-0 SWAR 1-ply tactical/parity stem features, `MP-2S` ($p=1/4$ Newton-Schulz) + `WSD` ($1-\sqrt{q}$) training schedules, and the 256-game `16T Egaroucid 7.8.2 L20` equal-clock benchmark comparison.
- **[`WissiW/aurel`](https://github.com/WissiW/aurel)** (MIT) — Inspiration for shared-basin corridor model souping, scorecard presentation design, and clean-room Ray-Green PDE exploration (`eval_lds_v27.hip` / `eval_lds_v27b.hip`).
- **[`Symbolia-Assurance/hybrid-cls-v2`](https://github.com/Symbolia-Assurance/hybrid-cls-v2)** — Referenced during compact hybrid architecture exploration.

---

## License

Released under the [MIT License](LICENSE).
