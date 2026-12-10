# Periphery of the engine: tokenizer, chat template, HTTP service, scheduler (host code only), mx_server and
# their tests. Included by CMakeLists.txt after enable_testing():
#   include(cmake/server.cmake)
# Host only: it builds with -DMX_BUILD_CUDA=OFF too.
#
# MX_TOKENIZER_JSON: path of the official tokenizer.json (thinkingmachines/Inkling-2-Mini, commit fcd43a42).
# When it is empty or the file is absent, the tests that compare token ids with the reference skip (code 77);
# the template text tests and all other tests still run.
set(MX_TOKENIZER_JSON "" CACHE FILEPATH "official tokenizer.json for the token-id tests (optional)")

set(_mx_root ${CMAKE_CURRENT_LIST_DIR}/..)
find_package(Threads REQUIRED)

add_library(mx_periph STATIC
    ${_mx_root}/src/tokenizer/bpe_tokenizer.cpp
    ${_mx_root}/src/tokenizer/chat_template.cpp
    ${_mx_root}/src/server/protocol.cpp
    ${_mx_root}/src/server/http.cpp
    ${_mx_root}/src/server/api.cpp
    ${_mx_root}/src/sched/scheduler.cpp)
target_include_directories(mx_periph PUBLIC ${_mx_root}/src ${_mx_root})
target_compile_features(mx_periph PUBLIC cxx_std_20)
target_compile_options(mx_periph PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(mx_periph PUBLIC Threads::Threads)

add_executable(mx_server ${_mx_root}/tools/mx_server.cpp)
target_compile_options(mx_server PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(mx_server PRIVATE mx_periph)

set(_mx_data ${_mx_root}/tests/data)
foreach (t tok_bpe tok_template tok_output srv_protocol srv_sse sched_rules)
    add_executable(test_${t} ${_mx_root}/tests/cpp/test_${t}.cpp)
    target_compile_options(test_${t} PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(test_${t} PRIVATE mx_periph)
endforeach()
add_test(NAME tok_bpe COMMAND test_tok_bpe ${_mx_data} "${MX_TOKENIZER_JSON}")
add_test(NAME tok_template COMMAND test_tok_template ${_mx_data} "${MX_TOKENIZER_JSON}")
add_test(NAME tok_output COMMAND test_tok_output ${_mx_data})
add_test(NAME srv_protocol COMMAND test_srv_protocol ${_mx_data})
add_test(NAME srv_sse COMMAND test_srv_sse ${_mx_data})
add_test(NAME sched_rules COMMAND test_sched_rules)
set_tests_properties(tok_bpe tok_template PROPERTIES SKIP_RETURN_CODE 77)

# End-to-end: mx_server --fake-engine on an ephemeral loopback port, driven by baselines/bench_http.py at
# 1, 4, 8 and 16 streams (tests/test_server_e2e.py). Skipped when python3 or pytest is absent.
find_package(Python3 COMPONENTS Interpreter)
set(_mx_pytest 1)
if (Python3_FOUND)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import pytest" RESULT_VARIABLE _mx_pytest OUTPUT_QUIET ERROR_QUIET)
endif()
if (NOT _mx_pytest EQUAL 0)
    message(STATUS "server_e2e test not added: python3 with pytest not found")
else()
    add_test(NAME server_e2e
             COMMAND ${CMAKE_COMMAND} -E env MX_SERVER_BIN=$<TARGET_FILE:mx_server> MX_TOKENIZER_JSON=${MX_TOKENIZER_JSON}
                     ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_mx_root}/tests/test_server_e2e.py)
    set_tests_properties(server_e2e PROPERTIES TIMEOUT 900)
    # The cell runner and the text check of this engine (tools/protocol/run_own_cells.sh, own_text_check.py) with
    # the fake engine. The runner test skips where flock or timeout is absent (macOS).
    add_test(NAME protocol_own_tools
             COMMAND ${CMAKE_COMMAND} -E env MX_SERVER_BIN=$<TARGET_FILE:mx_server> MX_TOKENIZER_JSON=${MX_TOKENIZER_JSON}
                     ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_mx_root}/tests/test_protocol_own_cells.py
                     ${_mx_root}/tests/test_protocol_own_text.py)
    set_tests_properties(protocol_own_tools PROPERTIES TIMEOUT 900)
endif()
