# CUDA_HOME supplies headers only. Use the NVIDIA driver's libcuda.so.
CXX ?= c++
CXXFLAGS ?= -O3
CPPFLAGS += -I$(CUDA_HOME)/include
ifdef JSON_INCLUDE
CPPFLAGS += -I$(JSON_INCLUDE)
endif
LDLIBS += -lcuda

# Keep portable builds by default. Set ARCH_FLAGS=-march=native for a local build.
ARCH_FLAGS ?=
SO_FLAGS = -fvisibility=hidden -fvisibility-inlines-hidden -fno-plt
# Probe the selected compiler, including aliases and compiler wrappers.
SO_FLAGS += $(shell $(CXX) -Werror -fno-semantic-interposition -x c++ -fsyntax-only /dev/null \
            >/dev/null 2>&1 && echo -fno-semantic-interposition)

all: libgemlite_ptx.so

libgemlite_ptx.so: gemlite_ptx.cpp gemlite_ptx.h autotune.h exports.map
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Wall -Wextra $(SO_FLAGS) $(ARCH_FLAGS) -Wl,--version-script=exports.map -fPIC -shared $< $(LDFLAGS) $(LDLIBS) -o $@

benchmarks: helper/bench_nvfp4 helper/bench_lookup
bench_nvfp4 bench_lookup: %: helper/%

helper/bench_nvfp4 helper/bench_lookup: helper/%: helper/%.cpp gemlite_ptx.h libgemlite_ptx.so
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Wall -Wextra -I. $< $(LDFLAGS) -L. -Wl,-rpath,'$$ORIGIN/..' -lgemlite_ptx $(LDLIBS) -o $@

.PHONY: all benchmarks bench_nvfp4 bench_lookup
# Build against the active Python environment. The standalone targets above
# deliberately do not import torch or require the CUDA runtime.
PYTHON ?= python
TORCH_ROOT = $(shell $(PYTHON) -c 'import torch; print(torch.__path__[0])')
TORCH_ABI = $(shell $(PYTHON) -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')

torch: libgemlite_ptx_torch.so
libgemlite_ptx_torch.so: torch_bridge.cpp handles.h gemlite_ptx.h libgemlite_ptx.so exports.map
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH_FLAGS) $(SO_FLAGS) -std=c++20 -fPIC -shared -Wl,--version-script=exports.map \
	  -D_GLIBCXX_USE_CXX11_ABI=$(TORCH_ABI) -I$(TORCH_ROOT)/include $< $(LDFLAGS) \
	  -L. -Wl,-rpath,'$$ORIGIN' -lgemlite_ptx -L$(TORCH_ROOT)/lib -ltorch_cpu -lc10_cuda -lc10 -lcuda -o $@

.PHONY: torch
