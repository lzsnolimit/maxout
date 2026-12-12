# Node G1: the row plan of the experts of a decode round or a verify round on the device, and the round as one
# launch graph (kernels/g1_route.cuh, src/engine/g1_plan.hpp, src/engine/g1_path.cuh, src/engine/g1_hooks.cuh).
# Notes and numbers: docs/idea-log-G1.md.
#
# The main CMakeLists.txt needs one line, after enable_testing() (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/g1.cmake OPTIONAL)   # G1 hook
# The device code has no target of its own: src/engine/ref_engine.cu includes src/engine/g1_path.cuh and
# src/engine/g1_hooks.cuh (hook blocks with the mark "G1 hook"). The card check is the tool mx_decode_pt with
# --bench --spec --g1-aba (cmake/n1.cmake).
set(MX_G1_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The host rules.
add_executable(test_g1_plan ${MX_G1_ROOT}/tests/cpp/test_g1_plan.cpp)
target_compile_options(test_g1_plan PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(test_g1_plan PRIVATE mx_host)
add_test(NAME g1_plan COMMAND test_g1_plan)

# The plan kernel and the expert kernels with the fixed grid on the host with the CUDA emulation, against the
# present path and the reference kernels. No -Wpedantic (two macros with keyword names, as in
# test_fast_kernels_emu). -fno-strict-aliasing: the kernel headers load bytes with 4-byte and 16-byte loads.
add_executable(test_g1_emu ${MX_G1_ROOT}/tests/cpp/test_g1_emu.cpp)
target_include_directories(test_g1_emu BEFORE PRIVATE ${MX_G1_ROOT}/tests/cpp/emu)
target_compile_options(test_g1_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing)
target_link_libraries(test_g1_emu PRIVATE mx_host Threads::Threads)
add_test(NAME g1_emu COMMAND test_g1_emu)
