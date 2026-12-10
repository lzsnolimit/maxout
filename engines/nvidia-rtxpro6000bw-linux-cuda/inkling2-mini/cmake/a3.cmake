# Worker A3: speculative decode rounds behind the HTTP server (src/sched/real_engine_spec.hpp and .cpp).
#
# The main CMakeLists.txt needs one line, after the include of cmake/n1.cmake (the line needs the targets
# mx_periph, mx_server and, with MX_BUILD_CUDA, mx_real_engine and mx_draft_ref):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/a3.cmake OPTIONAL)
set(MX_A3_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# Host test: the round logic (SpecRounds) with a fake core that gives several tokens per round, alone and
# behind the scheduler.
add_executable(test_sched_spec ${MX_A3_ROOT}/tests/cpp/test_sched_spec.cpp)
target_compile_options(test_sched_spec PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(test_sched_spec PRIVATE mx_periph)
add_test(NAME sched_spec COMMAND test_sched_spec)

# The settings of tools/protocol/run_own_cells_draft.sh (dry run; no server, no card).
add_test(NAME protocol_own_cells_draft COMMAND bash ${MX_A3_ROOT}/tools/protocol/run_own_cells_draft_test.sh)

if (MX_BUILD_CUDA)
    # mx_server --real-engine --draft: the adapter with the batched draft model.
    add_library(mx_real_engine_spec STATIC ${MX_A3_ROOT}/src/sched/real_engine_spec.cpp)
    target_compile_options(mx_real_engine_spec PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(mx_real_engine_spec PUBLIC mx_real_engine mx_draft_ref)
    target_link_libraries(mx_server PRIVATE mx_real_engine_spec)
    target_compile_definitions(mx_server PRIVATE MX_HAVE_SPEC_ENGINE=1)
endif()
