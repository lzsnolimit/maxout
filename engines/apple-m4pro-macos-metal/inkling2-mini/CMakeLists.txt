cmake_minimum_required(VERSION 3.24)
project(inkling2_m4pro_metal LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if (NOT APPLE)
    message(FATAL_ERROR "apple-m4pro-macos-metal/inkling2-mini is dedicated to macOS Apple Silicon (Metal).")
endif()

# Core C++20 engine library
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../common" "${CMAKE_BINARY_DIR}/maxout_common")

add_library(ink4060_core STATIC
    src/core/config.cpp
    src/cache/kv_pool.cpp
    src/cache/ssd_cache.cpp
    src/cache/prefix_cache.cpp
    src/engine/vision_cpu.cpp
    src/format/ik4060_loader.cpp
    src/server/protocol_utils.cpp
    src/server/request_log.cpp
    src/tokenizer/bpe_tokenizer.cpp
)
target_link_libraries(ink4060_core PUBLIC maxout_common)
target_include_directories(ink4060_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(ink4060_core PUBLIC INK4060_BACKEND_METAL=1)
target_link_libraries(ink4060_core PUBLIC
    "-framework ImageIO"
    "-framework CoreGraphics"
    "-framework CoreFoundation"
)
target_compile_options(ink4060_core PRIVATE -O3 -Wall -Wextra)

# Metal compute backend + orchestration + HTTP/SSE server
add_library(ink4060_engine STATIC
    src/engine/model_runner.cpp
    src/engine/dspark.cpp
    src/engine/vision.cpp
    src/server/http_server.cpp
    src/cache/metal_backend.mm
    src/engine/metal_ops.mm
)
target_include_directories(ink4060_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
)
target_link_libraries(ink4060_engine PUBLIC
    ink4060_core
    "-framework Metal"
    "-framework Foundation"
)
target_compile_definitions(ink4060_engine PUBLIC
    INK4060_BACKEND_METAL=1
    INK4060_METALLIB_PATH="${CMAKE_BINARY_DIR}/ink4060.metallib"
)
target_compile_options(ink4060_engine PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -Wall -Wextra -fobjc-arc>
)

# Compile Metal 3.2 shaders AOT -> ink4060.metallib (strict IEEE-754: -fno-fast-math)
file(GLOB INK4060_METAL_SHADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/*.metal")
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/metal_air")
set(INK4060_METAL_AIRS "")
foreach(MSRC ${INK4060_METAL_SHADERS})
    get_filename_component(MNAME ${MSRC} NAME_WE)
    set(MAIR "${CMAKE_BINARY_DIR}/metal_air/${MNAME}.air")
    add_custom_command(
        OUTPUT "${MAIR}"
        COMMAND xcrun -sdk macosx metal -std=metal3.2 -O2 -fno-fast-math
                -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal"
                -c "${MSRC}" -o "${MAIR}"
        DEPENDS "${MSRC}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/ink4060_common.h"
        COMMENT "Compiling Metal shader ${MNAME}.metal -> ${MNAME}.air"
        VERBATIM
    )
    list(APPEND INK4060_METAL_AIRS "${MAIR}")
endforeach()
set(INK4060_METALLIB "${CMAKE_BINARY_DIR}/ink4060.metallib")
add_custom_command(
    OUTPUT "${INK4060_METALLIB}"
    COMMAND xcrun -sdk macosx metallib ${INK4060_METAL_AIRS} -o "${INK4060_METALLIB}"
    DEPENDS ${INK4060_METAL_AIRS}
    COMMENT "Linking Metal library ink4060.metallib"
    VERBATIM
)
add_custom_target(ink4060_metallib ALL DEPENDS "${INK4060_METALLIB}")
add_dependencies(ink4060_engine ink4060_metallib)

# Executables
add_executable(ink4060_cli tools/ink4060_cli.cpp)
target_link_libraries(ink4060_cli PRIVATE ink4060_engine)

add_executable(ink4060_server tools/ink4060_server.cpp)
target_link_libraries(ink4060_server PRIVATE ink4060_engine)

# Unit tests
enable_testing()
add_executable(ink4060_test_core_cache tests/test_core_cache.cpp)
target_link_libraries(ink4060_test_core_cache PRIVATE ink4060_core)
add_test(NAME core_cache COMMAND ink4060_test_core_cache)

add_executable(ink4060_test_inspect tests/test_inspect_ik4060.cpp)
target_link_libraries(ink4060_test_inspect PRIVATE ink4060_core)

add_executable(ink4060_test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(ink4060_test_tokenizer PRIVATE ink4060_core)
add_test(NAME tokenizer COMMAND ink4060_test_tokenizer)

add_executable(ink4060_test_server_http tests/test_server_http.cpp)
target_link_libraries(ink4060_test_server_http PRIVATE ink4060_engine)
add_test(NAME server_http COMMAND ink4060_test_server_http)

add_executable(ink4060_test_protocols tests/test_request_log_and_protocols.cpp)
target_link_libraries(ink4060_test_protocols PRIVATE ink4060_core)
add_test(NAME protocols COMMAND ink4060_test_protocols)
