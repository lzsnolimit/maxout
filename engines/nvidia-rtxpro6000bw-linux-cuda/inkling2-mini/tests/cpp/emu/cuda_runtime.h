// Host emulation of the CUDA names that the kernel headers use. Only for the host test
// tests/cpp/test_fast_kernels_emu.cpp: its include path has this directory, so `#include <cuda_runtime.h>` in
// the kernel headers finds this file. This is not the CUDA header.
#pragma once
#include "../cuda_emu.hpp"
