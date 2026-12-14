cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_ARCHITECTURES "89" CACHE STRING "Target CUDA architecture (Ada RTX 4060 Ti sm_89)")
project(qwen4_4060ti LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

# Line coverage of the tests: host code without optimization and with debug information.
# Device code is not changed. Not for a release build.
option(QWEN4_COVERAGE "Build host code for line coverage of the tests" OFF)
set(QWEN4_MSVC_OPT /O2)
set(QWEN4_NVCC_OPT -O3)
if (QWEN4_COVERAGE AND MSVC)
    set(QWEN4_MSVC_OPT /Od /Ob0)
    set(QWEN4_NVCC_OPT -Xcompiler=/Od,/Ob0,/Z7)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Od$<SEMICOLON>/Ob0$<SEMICOLON>/Z7>)
    add_link_options(/DEBUG /INCREMENTAL:NO /OPT:NOREF /OPT:NOICF)
endif()

add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../common" "${CMAKE_BINARY_DIR}/maxout_common")

add_library(qwen4_cuda_core STATIC
    src/core/qwen4_config.cpp
    src/tokenizer/qwen4_tokenizer.cpp
    src/format/ple_nvme_reader.cpp
    src/format/exl3_loader.cpp
)
target_link_libraries(qwen4_cuda_core PUBLIC maxout_common CUDA::cudart)
target_include_directories(qwen4_cuda_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(qwen4_cuda_core PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:${QWEN4_MSVC_OPT} /W4 /wd4819>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Wall -Wextra>
)

add_library(qwen4_cuda_runtime STATIC
    src/cache/qwen4_kv_pool.cpp
    src/engine/cuda_graph.cpp
    src/engine/qwen4_cuda_runner.cpp
    kernels/exl3_gemv_gemm.cu
    kernels/qwen4_ops.cu
)
target_include_directories(qwen4_cuda_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
)
target_link_libraries(qwen4_cuda_runtime PUBLIC
    qwen4_cuda_core
    CUDA::cudart
    CUDA::cublas
)
if (WIN32)
    target_link_libraries(qwen4_cuda_runtime PUBLIC psapi)
endif()
target_compile_options(qwen4_cuda_runtime PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${QWEN4_NVCC_OPT} -lineinfo $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/wd4819>>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:${QWEN4_MSVC_OPT} /W4 /wd4819>
)

add_executable(test_exl3_dq_parity tests/test_exl3_dq_parity.cu)
target_link_libraries(test_exl3_dq_parity PRIVATE qwen4_cuda_runtime)

add_executable(qwen4_cuda_bench tools/qwen4_cuda_bench.cpp)
target_link_libraries(qwen4_cuda_bench PRIVATE qwen4_cuda_runtime)

add_executable(qwen4_cuda_server tools/qwen4_cuda_server.cpp)
target_link_libraries(qwen4_cuda_server PRIVATE qwen4_cuda_runtime)
if (WIN32)
    target_link_libraries(qwen4_cuda_server PRIVATE ws2_32)
endif()

# CPU-only unit test of the serving policy of the HTTP server (no GPU, no model files).
add_executable(test_serving_policy tests/test_serving_policy.cpp)
# CPU-only unit test of the launch split rules of the prefill path (src/engine/prefill_split.hpp).
add_executable(test_prefill_split tests/test_prefill_split.cpp)
enable_testing()
add_test(NAME serving_policy COMMAND test_serving_policy)
add_test(NAME prefill_split COMMAND test_prefill_split)

# CPU-only unit test of the NG8 PLE row reader (src/format/ple_nvme_reader.cpp) on a small synthetic file.
add_executable(test_ple_reader tests/test_ple_reader.cpp)
target_link_libraries(test_ple_reader PRIVATE qwen4_cuda_core)
add_test(NAME ple_reader COMMAND test_ple_reader)

# Model-free GPU unit tests of the kernel launchers (synthetic weights, small VRAM). The environment switches
# QWEN4_KPROF and QWEN4_MOE_GU_NG are read one time for each process, so each value has its own test process.
add_executable(test_ops_synthetic tests/test_ops_synthetic.cu)
target_link_libraries(test_ops_synthetic PRIVATE qwen4_cuda_runtime)
add_test(NAME ops_synthetic COMMAND test_ops_synthetic)
add_test(NAME ops_synthetic_kprof COMMAND test_ops_synthetic)
add_test(NAME ops_synthetic_moe_groups_1 COMMAND test_ops_synthetic moe)
add_test(NAME ops_synthetic_moe_groups_2 COMMAND test_ops_synthetic moe)
add_test(NAME ops_synthetic_moe_groups_other COMMAND test_ops_synthetic moe)
set_tests_properties(ops_synthetic_kprof PROPERTIES ENVIRONMENT "QWEN4_KPROF=1")
set_tests_properties(ops_synthetic_moe_groups_1 PROPERTIES ENVIRONMENT "QWEN4_MOE_GU_NG=1")
set_tests_properties(ops_synthetic_moe_groups_2 PROPERTIES ENVIRONMENT "QWEN4_MOE_GU_NG=2")
set_tests_properties(ops_synthetic_moe_groups_other PROPERTIES ENVIRONMENT "QWEN4_MOE_GU_NG=3")
# The GPU tests share one device: no two of them at the same time.
set_tests_properties(ops_synthetic ops_synthetic_kprof ops_synthetic_moe_groups_1 ops_synthetic_moe_groups_2
    ops_synthetic_moe_groups_other PROPERTIES LABELS "gpu" TIMEOUT 600 RUN_SERIAL TRUE)

# ---- Tiny-model GPU tests: synthetic tiny model (tests/tiny_model.hpp), runner and server smoke tests ----
# Needs a CUDA device and about 0.6 GiB of VRAM; no model files (the test writes them to the temp directory).
add_executable(test_tiny_runner tests/test_tiny_runner.cpp)
target_link_libraries(test_tiny_runner PRIVATE qwen4_cuda_runtime)
target_compile_options(test_tiny_runner PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/W4 /wd4819>)
add_test(NAME tiny_runner COMMAND test_tiny_runner)
set_tests_properties(tiny_runner PROPERTIES LABELS "gpu" TIMEOUT 600 RUN_SERIAL TRUE)
# The server as a child process on the tiny model: start, status, chat requests, 4 requests at a time, clean stop.
add_executable(test_tiny_server tests/test_tiny_server.cpp)
target_compile_options(test_tiny_server PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/W4 /wd4819>)
if (WIN32)
    target_link_libraries(test_tiny_server PRIVATE ws2_32)
endif()
add_dependencies(test_tiny_server qwen4_cuda_server)
add_test(NAME tiny_server COMMAND test_tiny_server $<TARGET_FILE:qwen4_cuda_server>)
set_tests_properties(tiny_server PROPERTIES LABELS "gpu" TIMEOUT 600 RUN_SERIAL TRUE)
# ---- end of the tiny-model GPU tests ----

# ---- Tiny-model GPU tests, part 2: bench self-tests, reference switches and error paths of the runner ----
# Each test writes the tiny model to the temp directory and removes it. About 0.65 GiB of VRAM for each process.
# The bench as a child process: one test for each mode (tests/test_tiny_bench.cpp has the checks of each mode).
add_executable(test_tiny_bench tests/test_tiny_bench.cpp)
target_compile_options(test_tiny_bench PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/W4 /wd4819>)
add_dependencies(test_tiny_bench qwen4_cuda_bench)
foreach(mode default fill_mtp prefill_paths prefill_paths_wide suite four_way fork_sweep long_ctx node_floor errors)
    add_test(NAME tiny_bench_${mode} COMMAND test_tiny_bench $<TARGET_FILE:qwen4_cuda_bench> ${mode})
    set_tests_properties(tiny_bench_${mode} PROPERTIES LABELS "gpu" TIMEOUT 600 RUN_SERIAL TRUE)
endforeach()
# The runner with each reference switch against the default path; error paths; indexer variants (one process each).
add_executable(test_tiny_switches tests/test_tiny_switches.cpp)
target_link_libraries(test_tiny_switches PRIVATE qwen4_cuda_runtime)
target_compile_options(test_tiny_switches PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/W4 /wd4819>)
add_test(NAME tiny_switches COMMAND test_tiny_switches switches)
add_test(NAME tiny_runner_errors COMMAND test_tiny_switches errors)
add_test(NAME tiny_switches_idx COMMAND test_tiny_switches idx)
add_test(NAME tiny_runner_auto_kv COMMAND test_tiny_switches auto_kv)
set_tests_properties(tiny_switches tiny_runner_errors tiny_switches_idx tiny_runner_auto_kv
    PROPERTIES LABELS "gpu" TIMEOUT 600 RUN_SERIAL TRUE)
# ---- end of the tiny-model GPU tests, part 2 ----

# ---- Server scheduler tests on the tiny model: more scenarios of tests/test_tiny_server.cpp ----
# policy: one request script on three servers (new serving policy, old serving policy, slot park).
# decode: sampling, thinking budget, client disconnect, server without MTP, SSD prefix cache, eviction.
# One server process at a time (about 0.65 GiB of VRAM); the temp directory needs about 0.5 GiB.
add_test(NAME tiny_server_policy COMMAND test_tiny_server $<TARGET_FILE:qwen4_cuda_server> policy)
add_test(NAME tiny_server_decode COMMAND test_tiny_server $<TARGET_FILE:qwen4_cuda_server> decode)
set_tests_properties(tiny_server_policy tiny_server_decode PROPERTIES LABELS "gpu" TIMEOUT 900 RUN_SERIAL TRUE)
# ---- end of the server scheduler tests ----
