# Node D3: attention of a decode round at long context (kernels/decode_attn_long.cuh,
# src/engine/round_attn_long.hpp and .cuh). Notes and numbers: docs/idea-log-D3.md.
#
# The main CMakeLists.txt needs one line, after the include of cmake/n1.cmake (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/d3.cmake OPTIONAL)
# The device code has no library of its own: src/engine/ref_engine.cu includes src/engine/round_attn_long.cuh
# (hook blocks with the mark "D3 hook").
set(MX_D3_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The kernels on the host with the CUDA emulation, against the present round kernel, and the host rules of
# src/engine/round_attn_long.hpp. No -Wpedantic (two macros with keyword names, as in test_fast_kernels_emu).
# -fno-strict-aliasing: a kernel loads 8 BF16 values with one 16-byte load. -ffp-contract=off: a fused
# multiply-add only where fmaf is written (as -fmad=false on the device).
add_executable(test_round_attn_long_emu ${MX_D3_ROOT}/tests/cpp/test_round_attn_long_emu.cpp)
target_include_directories(test_round_attn_long_emu BEFORE PRIVATE ${MX_D3_ROOT}/tests/cpp/emu)
target_compile_options(test_round_attn_long_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
target_link_libraries(test_round_attn_long_emu PRIVATE mx_host Threads::Threads)
add_test(NAME round_attn_long_emu COMMAND test_round_attn_long_emu)

if (MX_BUILD_CUDA)
    # Card test and isolated benchmark against the present round kernel, on synthetic inputs (no checkpoint):
    # bit compare and time per launch. The file holds kernel launches, so it is compiled as CUDA with the flags
    # of the engine.
    set_source_files_properties(${MX_D3_ROOT}/tests/cpp/test_round_attn_long_card.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(test_round_attn_long_card ${MX_D3_ROOT}/tests/cpp/test_round_attn_long_card.cpp)
    target_compile_options(test_round_attn_long_card PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(test_round_attn_long_card PRIVATE mx_host CUDA::cudart Threads::Threads)
endif()
