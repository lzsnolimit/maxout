# Speculation: host logic (src/spec/), the device reference path of the draft model (src/engine/draft_ref.cu)
# and the tool mx_spec. Design: docs/DRAFT_MODEL.md.
#
# The main CMakeLists.txt needs one line, after enable_testing() (the line needs the targets mx_host and, with
# MX_BUILD_CUDA, mx_ref_engine, and the variable MX_CUDA_GENCODE):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/spec.cmake)
set(MX_SPEC_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# Host tests (no device code).
foreach (t accept rollback round draft_math)
    add_executable(test_spec_${t} ${MX_SPEC_ROOT}/tests/cpp/test_spec_${t}.cpp)
    target_compile_options(test_spec_${t} PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(test_spec_${t} PRIVATE mx_host)
    add_test(NAME spec_${t} COMMAND test_spec_${t})
endforeach()

# S1 hook: the device sampling rules of speculative rounds (src/spec/sample_dev.hpp, src/spec/sample_keys.hpp) on
# the host: filters against the plain rule, the accept rule, Monte Carlo exactness (docs/DECODE_PATH.md section 7).
add_executable(test_spec_sample ${MX_SPEC_ROOT}/tests/cpp/test_spec_sample.cpp)
target_compile_options(test_spec_sample PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(test_spec_sample PRIVATE mx_host)
add_test(NAME spec_sample COMMAND test_spec_sample)

# The kernels of the draft model on the host, with the CUDA emulation of tests/cpp/cuda_emu.hpp (a file of the
# product path work; the test is built only when it is present). No -Wpedantic: the test turns the one PTX
# statement of kernels/ref_kernels.cuh into a call with two macros.
if (EXISTS ${MX_SPEC_ROOT}/tests/cpp/emu/cuda_runtime.h)
    add_executable(test_spec_draft_emu ${MX_SPEC_ROOT}/tests/cpp/test_spec_draft_emu.cpp)
    target_include_directories(test_spec_draft_emu BEFORE PRIVATE ${MX_SPEC_ROOT}/tests/cpp/emu)
    target_compile_options(test_spec_draft_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas)
    target_link_libraries(test_spec_draft_emu PRIVATE mx_host Threads::Threads)
    add_test(NAME spec_draft_emu COMMAND test_spec_draft_emu)
    # The kernels of the batched draft step (node D2) against the reference kernels of one stream.
    add_executable(test_spec_draft_batch_emu ${MX_SPEC_ROOT}/tests/cpp/test_spec_draft_batch_emu.cpp)
    target_include_directories(test_spec_draft_batch_emu BEFORE PRIVATE ${MX_SPEC_ROOT}/tests/cpp/emu)
    target_compile_options(test_spec_draft_batch_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing)
    target_link_libraries(test_spec_draft_batch_emu PRIVATE mx_host Threads::Threads)
    add_test(NAME spec_draft_batch_emu COMMAND test_spec_draft_batch_emu)
    # S1 hook: the kernels of kernels/spec_sample.cuh in the emulation against the host form of the same programs.
    add_executable(test_spec_sample_emu ${MX_SPEC_ROOT}/tests/cpp/test_spec_sample_emu.cpp)
    target_include_directories(test_spec_sample_emu BEFORE PRIVATE ${MX_SPEC_ROOT}/tests/cpp/emu)
    target_compile_options(test_spec_sample_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas)
    target_link_libraries(test_spec_sample_emu PRIVATE mx_host Threads::Threads)
    add_test(NAME spec_sample_emu COMMAND test_spec_sample_emu)
endif()

if (MX_BUILD_CUDA)
    # Same flags as mx_ref_engine: exact arithmetic, no automatic fused multiply-add.
    # -Wno-unused-function: draft_ref.cu includes kernels/ref_kernels.cuh with internal linkage and uses a part of
    # its kernels only.
    add_library(mx_draft_ref STATIC ${MX_SPEC_ROOT}/src/engine/draft_ref.cu)
    target_compile_options(mx_draft_ref PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra,-Wno-unused-function)
    target_link_libraries(mx_draft_ref PUBLIC mx_host CUDA::cudart Threads::Threads)

    add_executable(mx_spec ${MX_SPEC_ROOT}/tools/mx_spec.cpp)
    target_compile_options(mx_spec PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(mx_spec PRIVATE mx_draft_ref mx_ref_engine)
endif()
