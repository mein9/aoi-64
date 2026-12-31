#!/usr/bin/env bash
set -euo pipefail

GPU_ARCH="${GPU_ARCH:-gfx1201}"
HIPCC="${HIPCC:-hipcc}"
CXX="${CXX:-g++}"

mkdir -p bin

echo "[1/5] Building bin/engine_aoi64_v9 (RDNA4 ${GPU_ARCH} HIP/LDS + AVX-512/BMI2)..."
"${HIPCC}" -O3 -std=c++20 --offload-arch="${GPU_ARCH}" -march=native -mbmi2 -fopenmp \
    -Isrc/v9 -x hip src/v9/engine_aoi64_v9.cpp -o bin/engine_aoi64_v9

echo "[2/5] Building bin/train_o29n_hip (Standalone Native C++/HIP O29N Trainer, ZERO PyTorch)..."
"${HIPCC}" -O3 -std=c++20 --offload-arch="${GPU_ARCH}" -march=native -mbmi2 -pthread \
    -Isrc/v9 -Isrc/v9/train_v29_hip -x hip src/v9/train_v29_hip/train_o29n_hip.cpp -o bin/train_o29n_hip

echo "[3/5] Building bin/verify_v29_parity (O29N/O29C/O29B 8-way D4 + GPU parity)..."
"${HIPCC}" -O3 -std=c++20 --offload-arch="${GPU_ARCH}" -march=native -mbmi2 \
    -Isrc/v9 src/v9/verify_v29_parity.hip -o bin/verify_v29_parity

echo "[4/5] Building bin/verify_v25_parity (OX25 Q1.15 parity)..."
"${HIPCC}" -O3 -std=c++20 --offload-arch="${GPU_ARCH}" -march=native -mbmi2 \
    -Isrc/v9 src/v9/verify_v25_parity.hip -o bin/verify_v25_parity

echo "[5/5] Building bin/libswar_feats_v25.so (SWAR 1-ply feature extractor for training)..."
printf '#include "swar_feats_v25.hpp"\n' | \
    "${CXX}" -O3 -std=c++20 -march=native -mbmi2 -fopenmp -fPIC -shared -Isrc/v9 -x c++ - \
    -o bin/libswar_feats_v25.so

echo "Build complete. Running --cpu-check on O29n_v26_hip (62.39 KiB), O29n_v21, and OX25n_soup (63.58 KiB)..."
OMP_NUM_THREADS=1 ./bin/engine_aoi64_v9 --model weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v42_hip_v26.bin --cpu-check
OMP_NUM_THREADS=1 ./bin/engine_aoi64_v9 --model weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.bin --cpu-check
OMP_NUM_THREADS=1 ./bin/engine_aoi64_v9 --model weights/v25n_swar16_v16_v37_soup_q115.bin --cpu-check
