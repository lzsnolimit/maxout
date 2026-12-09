# Node P2: fast node kernels of the product path (the prefill chunk outside the GEMM kernels).
# Design and numbers: docs/idea-log-P2.md. Card checks: tools/card_stage3.sh.
#
# The main CMakeLists.txt needs one line, after enable_testing() (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/p2.cmake)
# The device code has no target of its own: src/engine/ref_engine.cu includes src/engine/fast_nodes.cuh.
set(MX_P2_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The fast node kernels and their reference kernels on the host with the CUDA emulation (tests/cpp/cuda_emu.hpp),
# and the host rules of src/engine/fast_nodes.hpp. No -Wpedantic (two macros with keyword names, as in
# test_fast_kernels_emu). -fno-strict-aliasing: the kernels load 4 BF16 values with one 8-byte load.
add_executable(test_fast_nodes_emu ${MX_P2_ROOT}/tests/cpp/test_fast_nodes_emu.cpp)
target_include_directories(test_fast_nodes_emu BEFORE PRIVATE ${MX_P2_ROOT}/tests/cpp/emu)
target_compile_options(test_fast_nodes_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing)
target_link_libraries(test_fast_nodes_emu PRIVATE mx_host Threads::Threads)
add_test(NAME fast_nodes_emu COMMAND test_fast_nodes_emu)
