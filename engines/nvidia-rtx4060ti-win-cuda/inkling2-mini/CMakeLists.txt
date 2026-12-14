cmake_minimum_required(VERSION 3.24)
# Dual sweet-spot GPU build: RTX 4060 Ti 16G (Ada sm_89) + RTX 5060 Ti 16G (Blackwell sm_120a)
set(CMAKE_CUDA_ARCHITECTURES "89;120a" CACHE STRING "CUDA architectures (Ada sm_89 + Blackwell sm_120a)")
project(ink4060 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(INK4060_STATIC_RUNTIME "Statically link MSVC CRT (/MT) and cudart_static for portable zero-CUDA-Toolkit Release" OFF)
if (INK4060_STATIC_RUNTIME AND MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

find_package(CUDAToolkit REQUIRED)

# Line coverage of the tests: host code without optimization and with debug information.
# Device code is not changed. Not for a release build.
option(INK4060_COVERAGE "Build host code for line coverage of the tests" OFF)
set(INK4060_MSVC_OPT /O2)
set(INK4060_NVCC_OPT -O3)
if (INK4060_COVERAGE AND MSVC)
    set(INK4060_MSVC_OPT /Od /Ob0)
    set(INK4060_NVCC_OPT -Xcompiler=/Od,/Ob0,/Z7)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Od$<SEMICOLON>/Ob0$<SEMICOLON>/Z7>)
    add_link_options(/DEBUG /INCREMENTAL:NO /OPT:NOREF /OPT:NOICF)
endif()

set(INK4060_CUDART_LIB CUDA::cudart)
if (INK4060_STATIC_RUNTIME)
    set(INK4060_CUDART_LIB CUDA::cudart_static)
endif()

# Core C++20 engine library (config, sampling, dynamic KV pool, 3-tier prefix/SSD cache, .ik4060 loader, BPE tokenizer, vision CPU, protocol/log utils)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../common" "${CMAKE_BINARY_DIR}/maxout_common")

add_library(ink4060_core STATIC
    src/core/config.cpp
    src/cache/kv_pool.cpp
    src/cache/ssd_cache.cpp
    src/cache/prefix_cache.cpp
    src/engine/vision_cpu.cpp
    src/format/ik4060_loader.cpp
    src/server/protocol_utils.cpp
    src/server/request_log.cpp
    src/server/stream_socket.cpp
    src/tokenizer/bpe_tokenizer.cpp
)
target_link_libraries(ink4060_core PUBLIC maxout_common)
target_include_directories(ink4060_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if (WIN32)
    target_link_libraries(ink4060_core PUBLIC windowscodecs ole32 ws2_32)
endif()
target_compile_options(ink4060_core PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:${INK4060_MSVC_OPT} /W4 /wd4819>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Wall -Wextra>
)

# CUDA backend, dual sm_89 + sm_120a kernels (exact IEEE-754 math: NO --use_fast_math),
# WDDM CUDA Graph + L2 persistence, full 48-visit ModelRunner, DSpark Block-8 drafter,
# and OpenAI+Anthropic HTTP/SSE server with embedded Management Web UI
add_library(ink4060_cuda STATIC
    src/cache/cuda_backend.cu
    kernels/ink4060_kernels.cu
    kernels/ink4060_phase4_kernels.cu
    kernels/ink4060_dspark_kernels.cu
    kernels/ink4060_kdense_kernels.cu
    kernels/ink4060_vision_kernels.cu
    src/engine/gpu_warmup.cu
    src/engine/cuda_graph.cpp
    src/engine/model_runner.cpp
    src/engine/dspark.cpp
    src/engine/vision.cpp
    src/server/http_server.cpp
)
target_include_directories(ink4060_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
)
target_link_libraries(ink4060_cuda PUBLIC ink4060_core ${INK4060_CUDART_LIB})
if (WIN32)
    target_link_libraries(ink4060_cuda PUBLIC ws2_32 shell32 dxgi)
endif()
target_compile_options(ink4060_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${INK4060_NVCC_OPT} -lineinfo $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/wd4819>>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:${INK4060_MSVC_OPT} /W4 /wd4819>
)
if (INK4060_STATIC_RUNTIME AND MSVC)
    target_compile_options(ink4060_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/MT>
    )
endif()

# Step 0: Hardware probe (GDDR6 BW, 32 MB L2 pinning, WDDM CUDA Graph)
add_executable(ink4060_probe kernels/probe_sm89.cu)
set_target_properties(ink4060_probe PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
target_compile_options(ink4060_probe PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${INK4060_NVCC_OPT} -lineinfo $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/wd4819>>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:${INK4060_MSVC_OPT} /wd4819>
)
target_link_libraries(ink4060_probe PRIVATE ${INK4060_CUDART_LIB})

# Step 1a: Core + Priority-B cache unit tests & host baseline
add_executable(ink4060_test_core_cache tests/test_core_cache.cpp)
target_link_libraries(ink4060_test_core_cache PRIVATE ink4060_core)

# Step 1a2: Prefix-cache eviction unit tests, random state-machine driver (--trace) and CPU benchmark (--bench)
add_executable(ink4060_test_prefix_evict tests/test_prefix_evict.cpp)
target_link_libraries(ink4060_test_prefix_evict PRIVATE ink4060_core)

# Step 1a3: Scheduler-stall unit tests (async SSD restore of a cache hit, per-stream output queue) and the
# admission benchmark (--bench); CPU only
add_executable(ink4060_test_sched_stall tests/test_sched_stall.cpp)
target_link_libraries(ink4060_test_sched_stall PRIVATE ink4060_core)

# Step 1a5: host-side path of a cold prefill: reserved SSD writes, deferred SSD write-through of the prefix
# cache, eviction host switches, host-time counters (src/core/host_times.hpp); CPU only; --bench
add_executable(ink4060_test_host_path tests/test_host_path.cpp)
target_link_libraries(ink4060_test_host_path PRIVATE ink4060_core)

# Step 1a4: pairing rules of the batched MoE prefill (INK4060_MOE_PF_BATCH); CPU only, header only
add_executable(ink4060_test_prefill_pairing tests/test_prefill_pairing.cpp)
target_include_directories(ink4060_test_prefill_pairing PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Step 1a4b: interleave policy of prefill chunks and decode rounds (src/server/sched_policy.hpp); CPU only, header only
add_executable(ink4060_test_sched_policy tests/test_sched_policy.cpp)
target_include_directories(ink4060_test_sched_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Step 1a5: deeper speculation policy (INK4060_SPEC_DEPTH): row allocator, acceptance estimator, histogram, scratch
# sizes; CPU only, header only. --replay: offline replay of the allocator on recorded acceptance sequences.
add_executable(ink4060_test_draft_policy tests/test_draft_policy.cpp)
target_include_directories(ink4060_test_draft_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})

# Step 1b: Real CUDA VRAM <-> Pinned Host RAM parking/promotion test & PCIe baseline
add_executable(ink4060_test_cuda_cache tests/test_cuda_cache_sm89.cu)
target_link_libraries(ink4060_test_cuda_cache PRIVATE ink4060_cuda)

# Step 1c: INK4060_TURN_FAST (turn-start host paths): switch, writer thread, pinned stage buffer of the drafter
# checkpoint against the block-by-block copies, and the checkpoint code that the drafter calls (dspark_ckpt_glue.hpp);
# about 10 MiB of VRAM
add_executable(ink4060_test_turn_fast tests/test_turn_fast.cu)
target_link_libraries(ink4060_test_turn_fast PRIVATE ink4060_cuda)

# Step 2: Native C++20 multithreaded streaming IK4060-12G quantizer
add_executable(ink4060_quantize tools/quantize_ik4060.cpp)
target_link_libraries(ink4060_quantize PRIVATE ink4060_core)

# Step 2b: Real .ik4060 container integrity & slab layout verifier
add_executable(ink4060_test_inspect tests/test_inspect_ik4060.cpp)
target_link_libraries(ink4060_test_inspect PRIVATE ink4060_core)

# Step 3: Kernel contract verification & microbenchmark suite
add_executable(ink4060_test_kernels tests/test_kernels_sm89.cu)
target_link_libraries(ink4060_test_kernels PRIVATE ink4060_cuda)

# Step 3b: Bit-identity of the fast global k3v3 decode / verify attention kernels against the reference kernels
add_executable(ink4060_test_attn_fast tests/test_attn_global_fast.cu)
target_link_libraries(ink4060_test_attn_fast PRIVATE ink4060_cuda)

# Step 3c: Bit-identity of the decode-round fast paths (perf/decfix) against the reference launches
add_executable(ink4060_test_decfix tests/test_decfix_round.cu)
target_link_libraries(ink4060_test_decfix PRIVATE ink4060_cuda)

# Step 3c2: Row class of launches with 1..15 rows (INK4060_ROWCLASS16): per-row bits against the 16-row launch
add_executable(ink4060_test_rowclass tests/test_rowclass.cu)
target_link_libraries(ink4060_test_rowclass PRIVATE ink4060_cuda)

add_executable(ink4060_test_kmoe tests/test_kmoe.cu)
target_link_libraries(ink4060_test_kmoe PRIVATE ink4060_cuda)

# Step 3c3: FP32 row-tile GEMV of Q6 launches with 1..8 rows (INK4060_KDENSE): bits against the old GEMV kernels
add_executable(ink4060_test_kdense tests/test_kdense.cu)
target_link_libraries(ink4060_test_kdense PRIVATE ink4060_cuda)

add_executable(ink4060_test_dspark tests/test_dspark_kernels.cu)
target_link_libraries(ink4060_test_dspark PRIVATE ink4060_cuda)
# Step 3d: Bit-identity of the small-kernel fast paths (perf/node-d10) against the reference launches
add_executable(ink4060_test_d10 tests/test_d10_chain.cu)
target_link_libraries(ink4060_test_d10 PRIVATE ink4060_cuda)

# Step 3e: Rows of a fused verify launch of 17..32 rows against launches of 16 rows (perf/node-speck)
add_executable(ink4060_test_speck tests/test_speck_rows.cu)
target_link_libraries(ink4060_test_speck PRIVATE ink4060_cuda)

# Step 4a: Native C++20 BPE Tokenizer & Chat Template verification suite
add_executable(ink4060_test_gpu_warmup tests/test_gpu_warmup.cu)
target_link_libraries(ink4060_test_gpu_warmup PRIVATE ink4060_cuda)

add_executable(ink4060_test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(ink4060_test_tokenizer PRIVATE ink4060_core)

# Step 4b: Miniature full-topology 48-visit CPU-vs-GPU E2E parity + Graph/L2/Priority-B proof
add_executable(ink4060_test_e2e_mini tests/test_e2e_mini.cu)
target_link_libraries(ink4060_test_e2e_mini PRIVATE ink4060_cuda)

# Step 4b2: DSparkDrafter on the miniature model (draft rules against plain greedy decode, prefix checkpoints)
add_executable(ink4060_test_drafter_mini tests/test_drafter_mini.cu)
target_link_libraries(ink4060_test_drafter_mini PRIVATE ink4060_cuda)

# Step 4c: Standalone full-model CLI inference, Phase 4 & DSpark benchmark runner
add_executable(ink4060_cli tools/ink4060_cli.cpp)
target_link_libraries(ink4060_cli PRIVATE ink4060_cuda)

# Step 5: Native C++20 OpenAI + Anthropic HTTP/SSE server + Management Web UI
add_executable(ink4060_server tools/ink4060_server.cpp)
target_link_libraries(ink4060_server PRIVATE ink4060_cuda)

# Step 5b: HTTP/UTF-8/Chunked/Top-P/Auto-VRAM-Budget unit test suite
add_executable(ink4060_test_server_http tests/test_server_http.cpp)
target_link_libraries(ink4060_test_server_http PRIVATE ink4060_cuda)

# Step 5c: Pure C++20 Vision CPU / Protocols / Parser / Sampling / RequestLogStore / Config unit test suite
add_executable(ink4060_test_protocols tests/test_request_log_and_protocols.cpp)
target_link_libraries(ink4060_test_protocols PRIVATE ink4060_core)

# CTest registration (all self-contained unit tests run on a fresh git clone with ZERO external model/ref files)
enable_testing()
add_test(NAME core_cache COMMAND ink4060_test_core_cache)
add_test(NAME prefix_evict COMMAND ink4060_test_prefix_evict)
add_test(NAME sched_stall COMMAND ink4060_test_sched_stall)
add_test(NAME prefill_pairing COMMAND ink4060_test_prefill_pairing)
add_test(NAME sched_policy COMMAND ink4060_test_sched_policy)
add_test(NAME draft_policy COMMAND ink4060_test_draft_policy)
add_test(NAME draft_policy_replay COMMAND ink4060_test_draft_policy --replay ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/spec_solo_seq.txt)
add_test(NAME draft_policy_replay_http COMMAND ink4060_test_draft_policy --replay-http ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/spec_http_seq.txt)
add_test(NAME host_path COMMAND ink4060_test_host_path)
add_test(NAME tokenizer COMMAND ink4060_test_tokenizer)
add_test(NAME protocols_and_logs COMMAND ink4060_test_protocols)
add_test(NAME server_http COMMAND ink4060_test_server_http)
add_test(NAME cuda_cache COMMAND ink4060_test_cuda_cache)
add_test(NAME turn_fast COMMAND ink4060_test_turn_fast)
add_test(NAME kernels_sm89 COMMAND ink4060_test_kernels)
add_test(NAME attn_global_fast COMMAND ink4060_test_attn_fast)
add_test(NAME decfix_round COMMAND ink4060_test_decfix)
add_test(NAME rowclass COMMAND ink4060_test_rowclass)
add_test(NAME kmoe COMMAND ink4060_test_kmoe)

add_test(NAME kdense COMMAND ink4060_test_kdense)
add_test(NAME kdense_unembed_full COMMAND ink4060_test_kdense --unembed-full)
add_test(NAME dspark_kernels COMMAND ink4060_test_dspark)
add_test(NAME d10_chain COMMAND ink4060_test_d10)
add_test(NAME speck_rows COMMAND ink4060_test_speck)
add_test(NAME e2e_mini COMMAND ink4060_test_e2e_mini)
add_test(NAME drafter_mini COMMAND ink4060_test_drafter_mini)
add_test(NAME gpu_warmup COMMAND ink4060_test_gpu_warmup)

# M8-W5: self pair prefill (INK4060_PF_SELF) in the scheduler loop on the miniature model, and the failure paths of
# the self pair in the runner; GPU, small VRAM
add_executable(ink4060_test_pf_self_sched tests/test_pf_self_sched.cu)
target_link_libraries(ink4060_test_pf_self_sched PRIVATE ink4060_cuda)
add_test(NAME pf_self_sched COMMAND ink4060_test_pf_self_sched)
