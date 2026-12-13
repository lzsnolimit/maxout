# Engine for one NVIDIA RTX PRO 6000 Blackwell (sm_120a), Linux, Inkling 2 Mini at the official precision.
# Stage 1: the reference path (mx_ref) with its host library and tests.
# Stage 2: the first fast kernels of the product path behind switches (docs/PRODUCT_PATH.md), the kernel
# benchmark mx_bench_kernels, and the host code of the KV pool.
#
# Build (one command, from this directory):
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build && ctest --test-dir build --output-on-failure
# Host-only build (no CUDA toolkit; builds the host library and the host tests):
#   cmake -S . -B build-host -DMX_BUILD_CUDA=OFF && cmake --build build-host && ctest --test-dir build-host --output-on-failure
cmake_minimum_required(VERSION 3.24)
option(MX_BUILD_CUDA "Build the CUDA engine and the mx_ref tool" ON)
# The architecture is given with -gencode below: with CUDA 13.0, -arch=sm_120a assembles for sm_120 only
# (hardware README, section 2).
set(CMAKE_CUDA_ARCHITECTURES OFF CACHE STRING "not used; see MX_CUDA_GENCODE")
set(MX_CUDA_GENCODE "arch=compute_120a,code=sm_120a" CACHE STRING "value of the nvcc -gencode option")
project(mx_rtxpro6000bw_inkling2_mini LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

# Host library: checkpoint reader. No device code.
add_library(mx_host STATIC src/format/safetensors.cpp)
target_include_directories(mx_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(mx_host PRIVATE -Wall -Wextra -Wpedantic)

if (MX_BUILD_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    # Exact arithmetic: no fast math, and no automatic fused multiply-add (the kernels write fmaf where one is used).
    add_library(mx_ref_engine STATIC src/engine/ref_engine.cu)
    target_compile_options(mx_ref_engine PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(mx_ref_engine PUBLIC mx_host CUDA::cudart Threads::Threads)

    add_executable(mx_ref tools/mx_ref.cpp)
    target_compile_options(mx_ref PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(mx_ref PRIVATE mx_ref_engine)

    # Kernel benchmark: each fast kernel against its reference kernel on synthetic inputs (no checkpoint).
    # The file holds kernel launches, so it is compiled as CUDA with the flags of the engine.
    set_source_files_properties(tools/mx_bench_kernels.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(mx_bench_kernels tools/mx_bench_kernels.cpp)
    target_compile_options(mx_bench_kernels PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(mx_bench_kernels PRIVATE mx_host CUDA::cudart Threads::Threads)
endif()

enable_testing()

# Parts with their own rule files.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/spec.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/server.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/s1.cmake OPTIONAL)   # S1 hook (prefill)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/p1.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/p2.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/q1.cmake OPTIONAL)   # Q1 hook
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/n1.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/a3.cmake OPTIONAL)   # A3 hook
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/d1.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/d3.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/d4.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/d5.cmake OPTIONAL)   # D5 hook
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/d6.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/n7.cmake OPTIONAL)   # N7 hook
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/n8.cmake OPTIONAL)   # N8 hook
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/attn_v3.cmake OPTIONAL)   # A3v3 hook
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/x1.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/e2.cmake OPTIONAL)   # E2 hook
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/g1.cmake OPTIONAL)   # G1 hook
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/g2.cmake OPTIONAL)   # G2 hook

foreach (t numeric safetensors kv_ring io config expert_plan kv_pool fast_plan)
    add_executable(test_${t} tests/cpp/test_${t}.cpp)
    target_compile_options(test_${t} PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(test_${t} PRIVATE mx_host)
    add_test(NAME ${t} COMMAND test_${t} ${CMAKE_CURRENT_BINARY_DIR})
endforeach()

# The GEMM kernels (reference and fast) on the host with a CUDA emulation: index maps, staging, decode, tiles.
# The emulation directory holds a cuda_runtime.h for this test only. No -Wpedantic: the test turns the one PTX
# statement of the kernel headers into a call with two macros that have the names of keywords.
add_executable(test_fast_kernels_emu tests/cpp/test_fast_kernels_emu.cpp)
target_include_directories(test_fast_kernels_emu BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/emu)
target_compile_options(test_fast_kernels_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas)
target_link_libraries(test_fast_kernels_emu PRIVATE mx_host Threads::Threads)
add_test(NAME fast_kernels_emu COMMAND test_fast_kernels_emu)

# The .npz file that test_io writes must load in numpy (skipped when python3 or numpy is absent).
find_package(Python3 COMPONENTS Interpreter)
if (Python3_FOUND)
    add_test(NAME npz_numpy_load
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/check_npz.py ${CMAKE_CURRENT_BINARY_DIR}/test_io_out.npz)
    set_tests_properties(npz_numpy_load PROPERTIES DEPENDS io SKIP_RETURN_CODE 77)
endif()
