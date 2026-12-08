cmake_minimum_required(VERSION 3.24)
project(maxout_quant_ik4060 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Canonical CPU-only .ik4060 container quantizer (shared by Inkling-2-Mini CUDA and Metal engines)
set(INKLING_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../engines/apple-m4pro-macos-metal/inkling2-mini/src")

add_executable(ink4060_quantize
    quantize_ik4060.cpp
    "${INKLING_SRC}/core/config.cpp"
)
target_include_directories(ink4060_quantize PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../common"
    "${INKLING_SRC}"
)
target_compile_options(ink4060_quantize PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4 /wd4819>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Wall -Wextra>
)
