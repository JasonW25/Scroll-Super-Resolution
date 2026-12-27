NVCC ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CXX  ?= g++

# Detect CUDA >= 12.8 for Blackwell sm_120a (MXFP8 block-scaled Tensor Cores)
CUDA_VER := $(shell $(NVCC) --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $$2}')
CUDA_MAJ := $(word 1,$(subst ., ,$(CUDA_VER)))
CUDA_MIN := $(word 2,$(subst ., ,$(CUDA_VER)))
HAS_SM120A := $(shell [ "$(CUDA_MAJ)" -gt 12 ] 2>/dev/null || { [ "$(CUDA_MAJ)" -eq 12 ] && [ "$(CUDA_MIN)" -ge 8 ]; } 2>/dev/null && echo 1 || echo 0)

GENCODE ?= -gencode arch=compute_80,code=sm_80 \
           -gencode arch=compute_86,code=sm_86 \
           -gencode arch=compute_89,code=sm_89
ifeq ($(HAS_SM120A),1)
GENCODE += -gencode arch=compute_120a,code=sm_120a
SM120_DEF := -DUFSM_HAS_SM120A=1
else
SM120_DEF := -DUFSM_HAS_SM120A=0
endif

NVFLAGS := -O3 -std=c++17 $(GENCODE) $(SM120_DEF) -Xcompiler -fPIC,-O3,-Wall -use_fast_math
TARGET  := upscaler/libufsm_upscaler.so
TARGET_AUTODOG := upscaler/libufsm_upscaler_autodog.so

all: $(TARGET) $(TARGET_AUTODOG)

$(TARGET): csrc/ufsm_upscaler.cu
	$(NVCC) $(NVFLAGS) -shared $< -o $@

autodog: $(TARGET_AUTODOG)

$(TARGET_AUTODOG): csrc/ufsm_upscaler_autodog.cu
	$(NVCC) $(NVFLAGS) -shared $< -o $@

clean:
	rm -f $(TARGET) $(TARGET_AUTODOG)

.PHONY: all autodog clean
