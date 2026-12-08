cmake_minimum_required(VERSION 3.24)
project(qwen4_metal LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if (NOT APPLE)
    message(FATAL_ERROR "qwen4-metal is native to macOS Apple Silicon (Metal).")
endif()

# Compile Metal shaders -> qwen4.metallib
set(QWEN4_METAL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/qwen4_quant_gemm.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/qwen4_hc_ple.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/qwen4_gdn.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/qwen4_qsa.metal
)
set(QWEN4_METAL_COMMON ${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/qwen4_common.h)
set(QWEN4_AIR_FILES "")
foreach(msrc ${QWEN4_METAL_SOURCES})
    get_filename_component(mname ${msrc} NAME_WE)
    set(mair "${CMAKE_CURRENT_BINARY_DIR}/${mname}.air")
    add_custom_command(
        OUTPUT ${mair}
        COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -ffast-math
                -I ${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal
                -c ${msrc} -o ${mair}
        DEPENDS ${msrc} ${QWEN4_METAL_COMMON}
        COMMENT "Compiling Metal shader ${mname}.metal"
        VERBATIM
    )
    list(APPEND QWEN4_AIR_FILES ${mair})
endforeach()

# Metal 4.0 MPP matmul2d shaders (linked cleanly into qwen4.metallib alongside Metal 3.1)
set(QWEN4_M4_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/qwen4_m4_mpp.metal")
set(QWEN4_M4_AIR "${CMAKE_CURRENT_BINARY_DIR}/qwen4_m4_mpp.air")
add_custom_command(
    OUTPUT ${QWEN4_M4_AIR}
    COMMAND xcrun -sdk macosx metal -std=metal4.0 -O3 -ffast-math
            -I ${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal
            -c ${QWEN4_M4_SRC} -o ${QWEN4_M4_AIR}
    DEPENDS ${QWEN4_M4_SRC}
    COMMENT "Compiling Metal 4.0 MPP shader qwen4_m4_mpp.metal"
    VERBATIM
)
list(APPEND QWEN4_AIR_FILES ${QWEN4_M4_AIR})

set(QWEN4_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/qwen4.metallib")
add_custom_command(
    OUTPUT ${QWEN4_METALLIB}
    COMMAND xcrun -sdk macosx metallib ${QWEN4_AIR_FILES} -o ${QWEN4_METALLIB}
    DEPENDS ${QWEN4_AIR_FILES}
    COMMENT "Linking qwen4.metallib"
    VERBATIM
)
add_custom_target(qwen4_metallib ALL DEPENDS ${QWEN4_METALLIB})

# Core C++20 library (config, sampling, tokenizer, safetensors loader)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../common" "${CMAKE_BINARY_DIR}/pinpoint_common")

add_library(qwen4_core STATIC
    src/core/qwen4_config.cpp
    src/format/mlx_safetensors_loader.cpp
    src/tokenizer/qwen4_tokenizer.cpp
)
target_link_libraries(qwen4_core PUBLIC pinpoint_common)
target_include_directories(qwen4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(qwen4_core PRIVATE -O3 -Wall -Wextra)

# Metal runtime + kernels + Qwen4 runner
add_library(qwen4_engine STATIC
    src/cache/metal_backend.mm
    src/cache/qwen4_kv_pool.cpp
    src/engine/qwen4_metal_ops.mm
    src/engine/qwen4_runner.cpp
)
add_dependencies(qwen4_engine qwen4_metallib)
target_include_directories(qwen4_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_definitions(qwen4_engine PRIVATE
    QWEN4_METALLIB_PATH="${QWEN4_METALLIB}"
)
target_compile_options(qwen4_engine PRIVATE
    -O3 -Wall -Wextra
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)
target_link_libraries(qwen4_engine PUBLIC
    qwen4_core
    "-framework Foundation"
    "-framework Metal"
)

# CLI tool (bringup, parity check, speed & quality A/B bench)
add_executable(qwen4_cli tools/qwen4_cli.cpp)
target_link_libraries(qwen4_cli PRIVATE qwen4_engine)
target_compile_options(qwen4_cli PRIVATE -O3 -Wall -Wextra)

# Native HTTP/SSE inference server (OpenAI + Anthropic, 500K BF16 paged pool, CoW prefix cache)
add_executable(qwen4_server tools/qwen4_server.cpp)
target_link_libraries(qwen4_server PRIVATE qwen4_engine)
target_compile_options(qwen4_server PRIVATE -O3 -Wall -Wextra)

# Unit & kernel verification tests
enable_testing()
add_executable(test_qwen4_kernels tests/test_qwen4_kernels.cpp)
target_link_libraries(test_qwen4_kernels PRIVATE qwen4_engine)
target_compile_options(test_qwen4_kernels PRIVATE -O3 -Wall -Wextra)
add_test(NAME test_qwen4_kernels COMMAND test_qwen4_kernels)
