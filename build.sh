#!/usr/bin/env bash
set -euo pipefail

GPU_ARCH="${GPU_ARCH:-gfx1201}"
HIPCC="${HIPCC:-hipcc}"
CXX="${CXX:-g++}"

mkdir -p bin

echo "[1/3] Building bin/engine_aoi64_v9 (RDNA4 ${GPU_ARCH} HIP/LDS + AVX-512/BMI2)..."
"${HIPCC}" -O3 -std=c++20 --offload-arch="${GPU_ARCH}" -march=native -mbmi2 -fopenmp \
    -Isrc/v9 -x hip src/v9/engine_aoi64_v9.cpp -o bin/engine_aoi64_v9

echo "[2/3] Building bin/verify_v25_parity..."
"${HIPCC}" -O3 -std=c++20 --offload-arch="${GPU_ARCH}" -march=native -mbmi2 \
    -Isrc/v9 src/v9/verify_v25_parity.hip -o bin/verify_v25_parity

echo "[3/3] Building bin/libswar_feats_v25.so (SWAR 1-ply feature extractor for training/soup)..."
printf '#include "swar_feats_v25.hpp"\n' | \
    "${CXX}" -O3 -std=c++20 -march=native -mbmi2 -fopenmp -fPIC -shared -Isrc/v9 -x c++ - \
    -o bin/libswar_feats_v25.so

echo "Build complete. Running --cpu-check on weights/v25n_swar16_v16_v37_soup_q115.bin..."
OMP_NUM_THREADS=1 ./bin/engine_aoi64_v9 --model weights/v25n_swar16_v16_v37_soup_q115.bin --cpu-check
