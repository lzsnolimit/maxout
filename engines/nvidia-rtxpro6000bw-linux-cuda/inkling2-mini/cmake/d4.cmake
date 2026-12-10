# Node D4: attention of a verify round at long context (kernels/decode_attn_spec.cuh,
# src/engine/round_attn_spec.hpp and .cuh). Notes and numbers: docs/idea-log-D4.md.
#
# The main CMakeLists.txt needs one line, after the include of cmake/d3.cmake (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/d4.cmake OPTIONAL)
# The device code has no library of its own: src/engine/ref_engine.cu includes src/engine/round_attn_spec.cuh
# (hook blocks with the mark "D4 hook").
set(MX_D4_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The kernels on the host with the CUDA emulation, against the present verify kernel, and the host rules of
# src/engine/round_attn_spec.hpp. Flags: as cmake/d3.cmake.
add_executable(test_round_attn_spec_emu ${MX_D4_ROOT}/tests/cpp/test_round_attn_spec_emu.cpp)
target_include_directories(test_round_attn_spec_emu BEFORE PRIVATE ${MX_D4_ROOT}/tests/cpp/emu)
target_compile_options(test_round_attn_spec_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
target_link_libraries(test_round_attn_spec_emu PRIVATE mx_host Threads::Threads)
add_test(NAME round_attn_spec_emu COMMAND test_round_attn_spec_emu)

if (MX_BUILD_CUDA)
    # Card test and isolated benchmark against the present verify kernels, on synthetic inputs (no checkpoint).
    set_source_files_properties(${MX_D4_ROOT}/tests/cpp/test_round_attn_spec_card.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(test_round_attn_spec_card ${MX_D4_ROOT}/tests/cpp/test_round_attn_spec_card.cpp)
    target_compile_options(test_round_attn_spec_card PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(test_round_attn_spec_card PRIVATE mx_host CUDA::cudart Threads::Threads)
endif()
