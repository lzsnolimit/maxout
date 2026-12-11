# Node A3 (attention definition 3): definition 3 of the attention numerics, the one-pass attention of the rival
# engine (kernels/attn_v3.cuh: reference kernels; kernels/fast_attn_v3.cuh: far-key kernel of a prefill chunk;
# src/engine/attn_v3.hpp and .cuh). Notes and numbers: docs/idea-log-A3.md. (cmake/a3.cmake is another node: the
# speculative rounds behind the server.)
#
# The main CMakeLists.txt needs one line, after enable_testing() (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/attn_v3.cmake OPTIONAL)   # A3v3 hook
# The device code has no target of its own: src/engine/ref_engine.cu includes src/engine/attn_v3.cuh (hook blocks
# with the mark "A3v3 hook").
set(MX_AV3_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The kernels on the host with the CUDA emulation, against a scalar model of the definition, and the host rules of
# src/engine/attn_v3.hpp. No -Wpedantic (two macros with keyword names, as in test_fast_kernels_emu).
# -fno-strict-aliasing: the kernels load BF16 values with 4-byte and 16-byte loads. -ffp-contract=off: a fused
# multiply-add only where fmaf is written (as -fmad=false on the device).
add_executable(test_attn_v3_emu ${MX_AV3_ROOT}/tests/cpp/test_attn_v3_emu.cpp)
target_include_directories(test_attn_v3_emu BEFORE PRIVATE ${MX_AV3_ROOT}/tests/cpp/emu)
target_compile_options(test_attn_v3_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
target_link_libraries(test_attn_v3_emu PRIVATE mx_host Threads::Threads)
add_test(NAME attn_v3_emu COMMAND test_attn_v3_emu)

if (MX_BUILD_CUDA)
    # Card test and isolated benchmark: the far kernel with the reference kernel against the reference kernel
    # (bits), and the far kernel against the three far sweeps of version 2 (time), on synthetic inputs (no
    # checkpoint). The file holds kernel launches, so it is compiled as CUDA with the flags of the engine.
    set_source_files_properties(${MX_AV3_ROOT}/tests/cpp/test_attn_v3_card.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(test_attn_v3_card ${MX_AV3_ROOT}/tests/cpp/test_attn_v3_card.cpp)
    target_compile_options(test_attn_v3_card PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(test_attn_v3_card PRIVATE mx_host CUDA::cudart Threads::Threads)
endif()

# The option --attn-def of mx_server at the command line (the value 3 is valid; 2 and 3 need the device engine).
# Skipped when python3 with pytest is absent (the same rule as the server_e2e test of cmake/server.cmake).
if (TARGET mx_server)
    find_package(Python3 COMPONENTS Interpreter)
    set(_mx_av3_pytest 1)
    if (Python3_FOUND)
        execute_process(COMMAND ${Python3_EXECUTABLE} -c "import pytest" RESULT_VARIABLE _mx_av3_pytest OUTPUT_QUIET ERROR_QUIET)
    endif()
    if (_mx_av3_pytest EQUAL 0)
        add_test(NAME attn_def_option
                 COMMAND ${CMAKE_COMMAND} -E env MX_SERVER_BIN=$<TARGET_FILE:mx_server>
                         ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${MX_AV3_ROOT}/tests/test_attn_def_option.py)
    endif()
endif()
