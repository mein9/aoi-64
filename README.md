# Aoi-64 — 63.58 KiB Q1.15 CU-LDS Othello Engine

![Aoi-64 vs Mars v4 256-Game Official Scorecard](assets/aoi64_v45_scorecard_pulsar.png)

**Aoi-64 (`OX25n_soup`)** is a native AMD RDNA4 HIP/LDS + 3D V-Cache Othello engine whose entire quantized neural network and pattern tables fit inside **`65,104 B` (`63.578 KiB`, `Q1.15`)** of on-chip Compute Unit Local Data Share (CU-LDS) — **`588×` smaller** than Egaroucid 7.8.2's `36.47 MiB` `eval.egev2` table — with **0 VGPR spills, 0 SGPR spills, 0 scratch bytes, exact 8-way D4 equivariance, and 0 illegal moves**.

Over an official **256-game** color-swapped (`128` paired openings), no-book, strictly `<= 1.00×` equal-wall-clock qualification match against 16-thread AVX-512 **Egaroucid 7.8.2 Level 20**, Aoi-64 scores **`56.64%` (`113W - 64D - 79L`, `+46.4 Elo`, 95% Wilson CI `[50.52%, 62.57%]`)** at `93.7%` of Egaroucid's clock — surpassing the published 256-game record of [`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4) (`53.12%`, `120W - 32D - 104L`, `+21.7 Elo`) by **`+3.52%` (`+24.7 Elo`, `+18` net wins / `25` fewer losses)**.

---

## Official 256-Game Qualification Scoreboard

All matches run without opening books (`-nobook`), using `bench/openings_paired.txt` (`128` unique paired openings = `256` color-swapped games, independently audited for zero both-color D4 overlap against training corpora), strict `<= 1.00×` equal wall-clock, and matched 16-thread AVX-512 endgame solvers.

| Opponent & Control | Games | W - D - L | Score% (95% Wilson CI) | Elo Diff | Avg Disc Margin | Mean Move Time (Ours vs. Opp) | Realized Clock | Mean MCTS Sims / Move |
|---|---:|---:|---|---:|---:|---|---:|---:|
| **Egaroucid 7.8.2 L20 (`-t 16 -nobook`)** | **256** | **113 - 64 - 79** | **56.64% [50.52%, 62.57%]** | **+46.4** | -0.49 ± 0.39 d | 54.71 vs 58.39 ms | **93.7%** | **109.3k** MCTS / 6.40M tot |
| **Egaroucid 7.8.2 L20 (`-t 4 -nobook`)** | **100** | **45 - 27 - 28** | **58.50% [48.70%, 67.67%]** | **+59.6** | -0.20 ± 0.53 d | 76.92 vs 92.04 ms | **83.6%** | **177.8k** MCTS / 11.05M tot |
| **Combined (Egaroucid 7.8.2 L20)** | **356** | **158 - 91 - 107** | **57.16% [51.97%, 62.20%]** | **+50.1** | -0.41 ± 0.32 d | 60.95 vs 67.85 ms | **89.8%** | **128.5k** MCTS / 7.70M tot |

Raw JSON match logs are archived in [`results/v45_ox25n_soup_vs_eg782_l20_t16_n256.json`](results/v45_ox25n_soup_vs_eg782_l20_t16_n256.json), [`results/v45_ox25n_soup_vs_eg782_l20_t4_n100.json`](results/v45_ox25n_soup_vs_eg782_l20_t4_n100.json), and [`results/v44d_ox25n_soup_782_t16_n100.json`](results/v44d_ox25n_soup_782_t16_n100.json).

### 256-Game Comparison vs `evaccorp/MarsMV4` & Hardware Disclosure

| Metric (`n=256` vs 16T Egaroucid 7.8.2 L20) | Mars v4 *(published README)* | Aoi-64 `OX25n_soup` *(Gate 45)* | Delta |
|---|---|---|---|
| **Score% [95% Wilson CI]** | `53.12%` | **`56.64% [50.52%, 62.57%]`** | **`+3.52%`** |
| **W - D - L (Net Wins)** | `120 - 32 - 104` (`+16`) | **`113 - 64 - 79` (`+34`)** | **`+18` net wins (`-25` losses)** |
| **Implied Elo** | `+21.7` | **`+46.4`** | **`+24.7 Elo`** |
| **Realized Clock** | `94.8%` (`32.21 vs 33.98 ms`) | **`93.7%`** (`54.71 vs 58.39 ms`) | `-1.1%` relative clock |
| **Live `open_47+` MCTS Rate** | `918K sims/s` | **`1.62M sims/s` (`-t 16`) / `1.67M sims/s` (`-t 4`)** | **`1.76× – 1.82×`** |
| **Raw GPU Eval (`B=256 / B=512`)** | `948K bd/s` | **`2.49M / 3.10M evals/s`** *(warm peak `4.09M / 4.75M`)* | **`2.63× – 4.3×`** |
| **On-Chip Weight Footprint** | `63.80 KiB` Q1.15 (`31.90 KiB` INT8) | **`63.58 KiB` Q1.15 (`65,104 B`)** | `-0.22 KiB` |

- **Transparent Hardware Disclosure**: Aoi-64 was benchmarked on an **AMD Radeon RX 9070 XT (`gfx1201`, RDNA4, native HIP/LDS)** paired with an **AMD Ryzen 9 7945HX3D** (16C/32T Zen 4 with 3D V-Cache, AVX-512, BMI2). Published Mars v4 numbers are taken directly from the [`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4) README (NVIDIA RTX 4090 + desktop CPU, where Egaroucid 7.8.2 averaged `33.98 ms/move` vs `58.39 ms/move` on our 7945HX3D — both engines were timed against their own local 16T Egaroucid 7.8.2 L20 clock at `<= 1.00×`).
- **Honest Note on Egaroucid 8.0.0 (`137.6 MiB` eval + `96.8 MiB` NNUE)**: Against the newer Egaroucid 8.0.0 (`2,216×` larger weights), the same `63.58 KiB` `OX25n_soup` scores **`35.00%`** (`-2.28 ± 0.49 d`, `94.9%` clk, `n=100`) vs 16T L20, **`39.00%`** (`-1.72 ± 0.45 d`, `91.2%` clk, `n=100`) vs 4T L20, and **`33.59%`** (`-7.66 ± 1.27 d`, `87.5%` clk, `n=64`) with 0% endgame solver.

---

## Model Architecture & Exact Byte Breakdown (`65,104 B`)

**Champion weights**: [`weights/v25n_swar16_v16_v37_soup_q115.bin`](weights/v25n_swar16_v16_v37_soup_q115.bin)  
**SHA-256**: `ea63ebf382ae24626b14a736ed8aa41a6043e5814b602dfece8c365f574497e2` ([`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt))

`OX25` (`arch=12`, defined in [`src/v9/model_spec_v25.hpp`](src/v9/model_spec_v25.hpp) and executed in [`src/v9/eval_lds_v25.hip`](src/v9/eval_lds_v25.hip)) packs `73` Q1.15 tensors into **`65,104 B` (`32,552` `int16` entries, 16-byte aligned)** loaded once per workgroup into RDNA4 CU-LDS with **`0` VGPR/SGPR spills, `0` scratch bytes, exact 8-way D4 equivariance (`max_dv = 9.54e-6 d`), and `256/256` Top-1 GPU parity (`max_dv = 0.0274 d`)**.

| Component | Exact `int16` Count | Bytes | Details |
|---|---:|---:|---|
| Header + Per-Tensor FP16 Scales | `104` | `208 B` | Magic `"OX25"`, version `25`, `73/80` FP16 scales |
| 5-Family 22-Instance D4 Pattern LUTs | `8,760` | `17,520 B` | `pat_c24[3280]`, `pat_edge[1640]`, `pat_row2[1640]`, `pat_d8[1640]`, `pat_d7[560]` |
| SWAR 1-Ply Stem + Quadrant Gains + Global Ctx | `1,184` | `2,368 B` | 16 zero-byte Layer-0 SWAR 1-ply tactical/parity channels (`src/v9/swar_feats_v25.hpp`) + 2 C24 LUT gains -> `C=32` |
| 4-Untied Axial+Diagonal Trunk + 2 SE + RMSNorm | `15,648` | `31,296 B` | 4 untied `C=32, PW_H=48` axial+diagonal blocks (`14,016`), tick RMS/FiLM/mid-pos (`1,024`), 2 SE (`576`), final RMS (`32`) |
| Policy Head (`POL_H=32`) | `2,244` | `4,488 B` | 4-bucket phase FiLM + global-context FiLM -> 64-square logits |
| Dual Value & Win-Logit Head (`VAL_H=32`) | `4,586` | `9,172 B` | 6-bucket Deep-PV `{52,42,34,27,20,13}` + 5-family skip connection |
| 2-Bucket 5-Fam OLS Carrier + 16B Pad | `26` | `52 B` | `f0_lo[12]` + `f0_hi[12]` (`48 B`) + `2` `int16` pad (`4 B`) |
| **Total (`Q1.15`, 100% CU-LDS Resident)** | **`32,552`** | **`65,104 B`** | **`63.578 KiB <= 63.800 KiB`** |

Training (`src/v9/train_v25_swar_export.py` + `src/v9/soup_v25_wdl.py`) uses `MP-2S` ($p=1/4$ Newton-Schulz spectral preconditioning) / AdamW cosine distillation from a clean `4×` `1.24M`-parameter un-memorized teacher ensemble over `1.38M` zero-leak `>= L18/L20/Exact-20` positions (`730K` dense Soft-Q), followed by Late-QAT and shared-basin corridor parameter souping (`OX25n_soup`).

---

## Build & Reproduce

### Prerequisites
- Linux x86-64 with AVX-512 / BMI2 CPU and AMD ROCm (`hipcc`, tested on ROCm + RX 9070 XT `gfx1201`).
- For arena matches: build [`Nyanyan/Egaroucid`](https://github.com/Nyanyan/Egaroucid) `7.8.2` (`Egaroucid_for_Console.out`) and point `EGAROUCID_BIN` to it.
- For training / souping: Python 3.10+, PyTorch (ROCm), NumPy.

### 1. Build Engine, Parity Harness & SWAR Library

```bash
chmod +x build.sh
./build.sh
# or: make GPU_ARCH=gfx1201 all check
```

Verify weights SHA-256 and CPU reference sanity check:

```bash
(cd weights && sha256sum -c SHA256SUMS.txt)
OMP_NUM_THREADS=1 ./bin/engine_aoi64_v9 \
    --model weights/v25n_swar16_v16_v37_soup_q115.bin --cpu-check
```

### 2. Verify 8-Way D4 Equivariance & GPU Parity (`256/256`)

```bash
./bin/verify_v25_parity weights/v25n_swar16_v16_v37_soup_q115.bin /path/to/val_d18.bin
```

### 3. Reproduce Official 256-Game Match vs 16T Egaroucid 7.8.2 L20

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

### 4. Corridor Model Souping (`src/v9/soup_v25_wdl.py`)

```bash
python3 src/v9/soup_v25_wdl.py \
  --ckpts ckpt_a.pt ckpt_b.pt ckpt_c.pt \
  --grid-search --grid-step 0.10 --select-metric comp \
  --corpus /path/to/train.v6train \
  --out-bin weights/custom_soup_q115.bin
```

---

## Repository Layout

```text
aoi-64/
├── assets/
│   ├── aoi64_v45_scorecard_pulsar.png   # 2400x1350 official Pulsar scorecard
│   └── render_scorecard_v41.py          # Reproducible Chromium HTML->PNG renderer
├── bench/
│   ├── match_arena.py                   # Equal-clock Othello arena core
│   ├── match_arena_v2.py                # Paired-opening match runner
│   ├── match_arena_v5.py                # Official equal-clock ladder & H2H CLI
│   ├── openings_paired.txt              # 128 unique paired openings (256 games)
│   ├── egaroucid_782_16t_clocks.json    # Egaroucid 7.8.2 16T clock calibration
│   └── egaroucid_782_4t_clocks.json     # Egaroucid 7.8.2 4T clock calibration
├── results/
│   ├── v45_ox25n_soup_vs_eg782_l20_t16_n256.json
│   ├── v45_ox25n_soup_vs_eg782_l20_t4_n100.json
│   └── v44d_ox25n_soup_782_t16_n100.json
├── src/
│   └── v9/
│       ├── engine_aoi64_v9.cpp          # Main RDNA4 HIP/LDS + MCTS + AVX-512 engine
│       ├── eval_lds_v25.hip             # OX25 CU-LDS GPU kernel (0 spills, 0 scratch)
│       ├── model_spec_v25.hpp           # Exact 65,104 B Q1.15 layout & CPU reference
│       ├── swar_feats_v25.hpp           # Zero-byte Layer-0 SWAR 1-ply tactical/parity features
│       ├── mcts_turbo_v9.hpp            # 3D V-Cache MCTS + async GPU batching
│       ├── endgame_v9.hpp               # 16T AVX-512/BMI2 YBWC exact+MPC endgame solver
│       ├── verify_v25_parity.hip        # 8-way D4 + 256-board GPU parity & latency verifier
│       ├── train_v25_swar_export.py     # OX25 PyTorch trainer + Q1.15 exporter
│       ├── soup_v25_wdl.py              # Shared-basin corridor model souper + OLS5 refit
│       └── run_aoi64_v17.sh             # Equal-clock launch wrapper
├── weights/
│   ├── v25n_swar16_v16_v37_soup_q115.bin # 65,104 B (63.58 KiB) Q1.15 champion
│   └── SHA256SUMS.txt
├── build.sh
├── Makefile
└── LICENSE
```

---

## Credits & Referenced Repositories

Aoi-64 builds on ideas and benchmarks from the open-source Othello and compact neural network community:

- **[`Nyanyan/Egaroucid`](https://github.com/Nyanyan/Egaroucid)** (Takuto Yamana) — Open-source world-class Othello engine used as our official equal-clock `7.8.2` opponent and `8.0.0` ground-truth evaluation oracle, as well as a reference for endgame Multi-ProbCut, stability cutoffs, and YBWC parallel alpha-beta search.
- **[`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4)** — Inspiration for zero-byte Layer-0 SWAR 1-ply tactical/parity stem features, `MP-2S` ($p=1/4$ Newton-Schulz) + `WSD` ($1-\sqrt{q}$) training schedules, and the 256-game `16T Egaroucid 7.8.2 L20` equal-clock benchmark comparison.
- **[`WissiW/aurel`](https://github.com/WissiW/aurel)** (MIT) — Inspiration for shared-basin corridor model souping, scorecard presentation design, and clean-room Ray-Green PDE exploration (`eval_lds_v27.hip` / `eval_lds_v27b.hip`).
- **[`Symbolia-Assurance/hybrid-cls-v2`](https://github.com/Symbolia-Assurance/hybrid-cls-v2)** — Referenced during compact hybrid architecture exploration.

---

## License

Released under the [MIT License](LICENSE).
