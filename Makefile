HIPCC      ?= hipcc
CXX        ?= g++
GPU_ARCH   ?= gfx1201
HIP_FLAGS  := -O3 -std=c++20 --offload-arch=$(GPU_ARCH) -march=native -mbmi2 -Isrc/v9

.PHONY: all engine trainer parity parity-v29 swar-lib check clean

all: engine trainer parity-v29 parity swar-lib

bin:
	@mkdir -p bin

engine: bin
	$(HIPCC) $(HIP_FLAGS) -fopenmp -x hip src/v9/engine_aoi64_v9.cpp -o bin/engine_aoi64_v9

trainer: bin
	$(HIPCC) $(HIP_FLAGS) -pthread -Isrc/v9/train_v29_hip -x hip src/v9/train_v29_hip/train_o29n_hip.cpp -o bin/train_o29n_hip

parity-v29: bin
	$(HIPCC) $(HIP_FLAGS) src/v9/verify_v29_parity.hip -o bin/verify_v29_parity

parity: bin
	$(HIPCC) $(HIP_FLAGS) src/v9/verify_v25_parity.hip -o bin/verify_v25_parity

swar-lib: bin
	$(CXX) -O3 -std=c++20 -march=native -mbmi2 -fopenmp -fPIC -shared -Isrc/v9 -x c++ - \
	  -o bin/libswar_feats_v25.so <<< '#include "swar_feats_v25.hpp"'

check: engine
	OMP_NUM_THREADS=1 ./bin/engine_aoi64_v9 --model weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v42_hip_v26.bin --cpu-check
	OMP_NUM_THREADS=1 ./bin/engine_aoi64_v9 --model weights/v29n_c48_pw96_6b_se6_b5q8_lsqnf4_v21.bin --cpu-check
	OMP_NUM_THREADS=1 ./bin/engine_aoi64_v9 --model weights/v25n_swar16_v16_v37_soup_q115.bin --cpu-check

clean:
	rm -rf bin
