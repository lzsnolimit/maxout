# Node D1: kernels of a decode round (kernels/decode_fused.cuh, src/engine/round_fused.hpp and .cuh).
# Notes and numbers: docs/idea-log-D1.md.
#
# The main CMakeLists.txt needs one line, after the include of cmake/n1.cmake (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/d1.cmake)
# The device code has no library of its own: src/engine/ref_engine.cu includes src/engine/round_fused.cuh
# (hook blocks with the mark "D1 hook").
set(MX_D1_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The kernels on the host with the CUDA emulation, against the reference kernels that they replace, and
# the host rules of src/engine/round_fused.hpp. No -Wpedantic (two macros with keyword names, as in
# test_fast_kernels_emu). -fno-strict-aliasing: the kernels load 2 BF16 values with one 4-byte load.
# -ffp-contract=off: a fused multiply-add only where fmaf is written (as -fmad=false on the device).
add_executable(test_round_fused_emu ${MX_D1_ROOT}/tests/cpp/test_round_fused_emu.cpp)
target_include_directories(test_round_fused_emu BEFORE PRIVATE ${MX_D1_ROOT}/tests/cpp/emu)
target_compile_options(test_round_fused_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
target_link_libraries(test_round_fused_emu PRIVATE mx_host Threads::Threads)
add_test(NAME round_fused_emu COMMAND test_round_fused_emu)

if (MX_BUILD_CUDA)
    # Card test and isolated benchmark of the kernels against the kernels of the present round path, on
    # synthetic inputs (no checkpoint): bit compare and time per launch sequence. The file holds kernel launches,
    # so it is compiled as CUDA with the flags of the engine.
    set_source_files_properties(${MX_D1_ROOT}/tests/cpp/test_round_fused_card.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(test_round_fused_card ${MX_D1_ROOT}/tests/cpp/test_round_fused_card.cpp)
    target_compile_options(test_round_fused_card PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    # The per-thread default stream: only on this stream the launches of the bench can be recorded as a graph.
    target_compile_definitions(test_round_fused_card PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)
    target_link_libraries(test_round_fused_card PRIVATE mx_host CUDA::cudart Threads::Threads)
endif()
