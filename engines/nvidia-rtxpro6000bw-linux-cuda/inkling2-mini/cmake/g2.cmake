# Node G2: launch graphs for verify rounds with short runs and for the draft step (src/spec/g2_graphs.hpp; hooks
# in src/spec/draft_batch.cuh and src/engine/batch_engine.cuh). Notes and numbers: docs/idea-log-G2.md.
#
# The main CMakeLists.txt needs one line, after the include of cmake/e2.cmake (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/g2.cmake OPTIONAL)
# The device code has no library of its own: src/spec/draft_batch.cuh includes src/spec/g2_graphs.hpp.
set(MX_G2_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The host rules: switches, the padding plan of a verify round (with a model of a round in which a row reads the
# earlier rows of its run), the graph cache of the draft step, the counter line.
add_executable(test_g2_graphs ${MX_G2_ROOT}/tests/cpp/test_g2_graphs.cpp)
target_compile_options(test_g2_graphs PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(test_g2_graphs PRIVATE mx_host)
add_test(NAME g2_graphs COMMAND test_g2_graphs)
