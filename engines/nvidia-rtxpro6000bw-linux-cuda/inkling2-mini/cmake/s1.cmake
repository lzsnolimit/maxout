# Prefill node S1: the attention key scratch with the rows of a round, and prefill chunks of MX_S1_CHUNK rows while
# no stream decodes (src/engine/s1_prefill.hpp, hook blocks with the mark "S1 hook" in src/engine/batch_engine.cuh,
# src/engine/ref_engine.cu, src/sched/scheduler.*, src/server/api.cpp and tools/mx_server.cpp).
# Notes and numbers: docs/idea-log-S1.md.
#
# The main CMakeLists.txt needs one line, after the include of cmake/server.cmake (the line needs the targets
# mx_host and mx_periph and, with MX_BUILD_CUDA, mx_ref_engine):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/s1.cmake OPTIONAL)   # S1 hook (prefill)
set(MX_S1_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The host rules of the node: switches, the plan of the scratch rows and of the larger chunk, the counter line, and
# the chunk rule of the scheduler with the fake engine.
add_executable(test_s1_prefill ${MX_S1_ROOT}/tests/cpp/test_s1_prefill.cpp)
target_compile_options(test_s1_prefill PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(test_s1_prefill PRIVATE mx_host mx_periph)
add_test(NAME s1_prefill COMMAND test_s1_prefill)

if (MX_BUILD_CUDA)
    # In-situ measurement tool: the prefill of one long prompt with each chunk size of a list in one process.
    add_executable(mx_s1_prefill ${MX_S1_ROOT}/tools/mx_s1_prefill.cpp)
    target_compile_options(mx_s1_prefill PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(mx_s1_prefill PRIVATE mx_ref_engine)
endif()
