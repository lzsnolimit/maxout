# Node N8: attention kernel of the local layers of a prefill chunk for version 2 of the attention numerics
# (kernels/fast_nodes_attn5.cuh, src/engine/fast_nodes_attn5.hpp and .cuh). Notes and numbers: docs/idea-log-N8.md.
#
# The main CMakeLists.txt needs one line, after enable_testing() (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/n8.cmake OPTIONAL)   # N8 hook
# The device code has no target of its own: src/engine/fast_nodes.cuh includes src/engine/fast_nodes_attn5.cuh
# (hook blocks with the mark "N8 hook").
set(MX_N8_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The kernel on the host with the CUDA emulation, against the reference kernel mxk::k_attn_v2, and the host rules
# of src/engine/fast_nodes_attn5.hpp. No -Wpedantic (two macros with keyword names, as in test_fast_kernels_emu).
# -fno-strict-aliasing: the kernels load BF16 values with 4-byte and 16-byte loads. -ffp-contract=off: a fused
# multiply-add only where fmaf is written (as -fmad=false on the device).
add_executable(test_fast_attn5_emu ${MX_N8_ROOT}/tests/cpp/test_fast_attn5_emu.cpp)
target_include_directories(test_fast_attn5_emu BEFORE PRIVATE ${MX_N8_ROOT}/tests/cpp/emu)
target_compile_options(test_fast_attn5_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
target_link_libraries(test_fast_attn5_emu PRIVATE mx_host Threads::Threads)
add_test(NAME fast_attn5_emu COMMAND test_fast_attn5_emu)

if (MX_BUILD_CUDA)
    # Card test and isolated benchmark of the kernel against mxk::k_attn_v2 (bits) and mxn::k_fast_attn3r (bits
    # and time), on synthetic inputs (no checkpoint). The file holds kernel launches, so it is compiled as CUDA
    # with the flags of the engine.
    set_source_files_properties(${MX_N8_ROOT}/tests/cpp/test_fast_attn5_card.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(test_fast_attn5_card ${MX_N8_ROOT}/tests/cpp/test_fast_attn5_card.cpp)
    target_compile_options(test_fast_attn5_card PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(test_fast_attn5_card PRIVATE mx_host CUDA::cudart Threads::Threads)
    # In-situ timing of the prefill of one long prompt with MX_N8 off / on / off (a host program on the engine library).
    add_executable(mx_n8_insitu ${MX_N8_ROOT}/tools/mx_n8_insitu.cpp)
    target_compile_options(mx_n8_insitu PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(mx_n8_insitu PRIVATE mx_ref_engine)
endif()
