# Node D5: attention of a decode round and of a verify round with version 2 of the attention numerics
# (kernels/decode_attn_v2.cuh, src/engine/round_attn_v2.hpp and .cuh). Notes and numbers: docs/idea-log-D5.md.
#
# The main CMakeLists.txt needs one line, after the include of cmake/d4.cmake (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/d5.cmake OPTIONAL)   # D5 hook
# The device code has no library of its own: src/engine/ref_engine.cu includes src/engine/round_attn_v2.cuh
# (hook blocks with the mark "D5 hook" in ref_engine.cu, batch_engine.hpp, batch_engine.cuh and tools/mx_decode.cpp).
set(MX_D5_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The kernels on the host with the CUDA emulation, against mxk::k_attn_v2, and the host rules of
# src/engine/round_attn_v2.hpp. Flags: as cmake/d4.cmake.
add_executable(test_round_attn_v2_emu ${MX_D5_ROOT}/tests/cpp/test_round_attn_v2_emu.cpp)
target_include_directories(test_round_attn_v2_emu BEFORE PRIVATE ${MX_D5_ROOT}/tests/cpp/emu)
target_compile_options(test_round_attn_v2_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
target_link_libraries(test_round_attn_v2_emu PRIVATE mx_host Threads::Threads)
add_test(NAME round_attn_v2_emu COMMAND test_round_attn_v2_emu)

if (MX_BUILD_CUDA)
    # Card test and isolated benchmark against mxk::k_attn_v2, on synthetic inputs (no checkpoint).
    set_source_files_properties(${MX_D5_ROOT}/tests/cpp/test_round_attn_v2_card.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(test_round_attn_v2_card ${MX_D5_ROOT}/tests/cpp/test_round_attn_v2_card.cpp)
    target_compile_options(test_round_attn_v2_card PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(test_round_attn_v2_card PRIVATE mx_host CUDA::cudart Threads::Threads)
endif()
