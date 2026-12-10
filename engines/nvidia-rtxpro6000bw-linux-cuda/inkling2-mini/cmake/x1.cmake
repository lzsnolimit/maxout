# Node X1: native path of the expert GEMMs (kernels/native_nvfp4.cuh, src/engine/native_path.hpp and .cuh).
# Notes and numbers: docs/idea-log-X1.md. Numeric definition: docs/NATIVE_PATH.md.
#
# The main CMakeLists.txt needs one line, after the include of cmake/d4.cmake (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/x1.cmake OPTIONAL)
# The native kernels need -gencode arch=compute_120a,code=sm_120a (the block-scaled FP4 instruction). This is the
# value of MX_CUDA_GENCODE of the main file, so the other targets stay as they are. A build with another value
# of MX_CUDA_GENCODE cannot assemble the native kernels.
set(MX_X1_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# Host tests. -ffp-contract=off: no fused multiply-add (as -fmad=false on the device); the quantisation rule
# is defined without one.
add_executable(test_native_path ${MX_X1_ROOT}/tests/cpp/test_native_path.cpp)
target_compile_options(test_native_path PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_link_libraries(test_native_path PRIVATE mx_host)
add_test(NAME native_path COMMAND test_native_path)

add_executable(test_native_emu ${MX_X1_ROOT}/tests/cpp/test_native_emu.cpp)
target_include_directories(test_native_emu BEFORE PRIVATE ${MX_X1_ROOT}/tests/cpp/emu)
target_compile_options(test_native_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
target_link_libraries(test_native_emu PRIVATE mx_host Threads::Threads)
add_test(NAME native_emu COMMAND test_native_emu)

if (MX_BUILD_CUDA)
    # Isolated benchmark and card check of the native kernels against the BF16 kernels (no checkpoint).
    set_source_files_properties(${MX_X1_ROOT}/tools/mx_bench_native.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(mx_bench_native ${MX_X1_ROOT}/tools/mx_bench_native.cpp)
    target_compile_options(mx_bench_native PRIVATE -gencode arch=compute_120a,code=sm_120a -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(mx_bench_native PRIVATE mx_host CUDA::cudart Threads::Threads)
endif()
