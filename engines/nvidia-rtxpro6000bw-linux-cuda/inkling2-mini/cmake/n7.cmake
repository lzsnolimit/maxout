# Node N7: far-key attention kernels of version 2 of the attention numerics for prefill chunks at a long context
# (kernels/fast_nodes_attn4.cuh, kernels/fast_nodes_attn4n.cuh, src/engine/fast_nodes_attn4.hpp and .cuh).
# Notes and numbers: docs/idea-log-N7.md.
#
# The main CMakeLists.txt needs one line, after enable_testing() (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/n7.cmake OPTIONAL)   # N7 hook
# The device code has no target of its own: src/engine/fast_nodes.cuh includes src/engine/fast_nodes_attn4.cuh
# (hook blocks with the mark "N7 hook").
set(MX_N7_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The kernels on the host with the CUDA emulation, against the reference kernel mxk::k_attn_v2, and the host rules
# of src/engine/fast_nodes_attn4.hpp. No -Wpedantic (two macros with keyword names, as in test_fast_kernels_emu).
# -fno-strict-aliasing: the kernels load BF16 values with 4-byte and 16-byte loads. -ffp-contract=off: a fused
# multiply-add only where fmaf is written (as -fmad=false on the device).
add_executable(test_fast_attn4_emu ${MX_N7_ROOT}/tests/cpp/test_fast_attn4_emu.cpp)
target_include_directories(test_fast_attn4_emu BEFORE PRIVATE ${MX_N7_ROOT}/tests/cpp/emu)
target_compile_options(test_fast_attn4_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
target_link_libraries(test_fast_attn4_emu PRIVATE mx_host Threads::Threads)
add_test(NAME fast_attn4_emu COMMAND test_fast_attn4_emu)

if (MX_BUILD_CUDA)
    # Card test and isolated benchmark of the six launches against mxk::k_attn_v2 (bits) and mxn::k_fast_attn3r
    # (bits and time), on synthetic inputs (no checkpoint). The file holds kernel launches, so it is compiled as
    # CUDA with the flags of the engine.
    set_source_files_properties(${MX_N7_ROOT}/tests/cpp/test_fast_attn4_card.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(test_fast_attn4_card ${MX_N7_ROOT}/tests/cpp/test_fast_attn4_card.cpp)
    target_compile_options(test_fast_attn4_card PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(test_fast_attn4_card PRIVATE mx_host CUDA::cudart Threads::Threads)
endif()
