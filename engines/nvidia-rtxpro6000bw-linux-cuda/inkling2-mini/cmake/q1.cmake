# Node Q1: the attention projections of one layer application of a prefill chunk in one launch of the stacked
# dense GEMM (kernels/fast_gemm_stack.cuh, src/engine/attn_proj_stack.hpp, .cuh and _hooks.cuh).
# Notes and numbers: docs/idea-log-Q1.md.
#
# The main CMakeLists.txt needs one line, after enable_testing() (the line needs the target mx_host and, with
# MX_BUILD_CUDA, mx_ref_engine; it is after the include of cmake/p2.cmake):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/q1.cmake OPTIONAL)   # Q1 hook
# The device code has no library of its own: src/engine/ref_engine.cu includes src/engine/attn_proj_stack.cuh and
# src/engine/attn_proj_stack_hooks.cuh (hook lines with the mark "Q1 hook").
set(MX_Q1_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The stacked kernel on the host with the CUDA emulation, against the present dense kernel and the reference
# kernel, and the host rules of src/engine/attn_proj_stack.hpp. No -Wpedantic (two macros with keyword names, as
# in test_fast_kernels_emu). -fno-strict-aliasing: the kernel headers load BF16 values with wider loads.
add_executable(test_attn_proj_stack_emu ${MX_Q1_ROOT}/tests/cpp/test_attn_proj_stack_emu.cpp)
target_include_directories(test_attn_proj_stack_emu BEFORE PRIVATE ${MX_Q1_ROOT}/tests/cpp/emu)
target_compile_options(test_attn_proj_stack_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing)
target_link_libraries(test_attn_proj_stack_emu PRIVATE mx_host Threads::Threads)
add_test(NAME attn_proj_stack_emu COMMAND test_attn_proj_stack_emu)

if (MX_BUILD_CUDA)
    # Card test and isolated benchmark: the stacked launch against the reference kernel (bits) and against the
    # present launches (bits and time), on synthetic inputs (no checkpoint). The file holds kernel launches, so it
    # is compiled as CUDA with the flags of the engine.
    set_source_files_properties(${MX_Q1_ROOT}/tests/cpp/test_attn_proj_stack_card.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(test_attn_proj_stack_card ${MX_Q1_ROOT}/tests/cpp/test_attn_proj_stack_card.cpp)
    target_compile_options(test_attn_proj_stack_card PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(test_attn_proj_stack_card PRIVATE mx_host CUDA::cudart Threads::Threads)

    # In-situ measurement tool: prefill of one long prompt with node Q1 off, on, off in one process (chunk times,
    # compare of the logits and of the hidden states).
    add_executable(mx_q1_prefill ${MX_Q1_ROOT}/tools/mx_q1_prefill.cpp)
    target_compile_options(mx_q1_prefill PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(mx_q1_prefill PRIVATE mx_ref_engine)
endif()
