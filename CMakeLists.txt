cmake_minimum_required(VERSION 3.24)

# Select compute backend: CUDA (Windows/Linux NVIDIA), METAL (macOS Apple Silicon), or STUB (host-only bringup/tests)
if (APPLE)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/metal_ops.mm")
        set(_INK4060_DEFAULT_BACKEND "METAL")
    else()
        set(_INK4060_DEFAULT_BACKEND "STUB")
    endif()
else()
    set(_INK4060_DEFAULT_BACKEND "CUDA")
endif()
set(INK4060_BACKEND "${_INK4060_DEFAULT_BACKEND}" CACHE STRING "Compute backend: CUDA, METAL, or STUB")
set_property(CACHE INK4060_BACKEND PROPERTY STRINGS CUDA METAL STUB)
string(TOUPPER "${INK4060_BACKEND}" INK4060_BACKEND)

if (INK4060_BACKEND STREQUAL "CUDA")
    # Dual sweet-spot GPU build: RTX 4060 Ti 16G (Ada sm_89) + RTX 5060 Ti 16G (Blackwell sm_120a)
    set(CMAKE_CUDA_ARCHITECTURES "89;120a" CACHE STRING "CUDA architectures (Ada sm_89 + Blackwell sm_120a)")
    project(ink4060 LANGUAGES CXX CUDA)
elseif (INK4060_BACKEND STREQUAL "METAL")
    project(ink4060 LANGUAGES CXX OBJCXX)
elseif (INK4060_BACKEND STREQUAL "STUB")
    project(ink4060 LANGUAGES CXX)
else()
    message(FATAL_ERROR "Unsupported INK4060_BACKEND='${INK4060_BACKEND}'. Expected CUDA, METAL, or STUB.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (INK4060_BACKEND STREQUAL "CUDA")
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
elseif (INK4060_BACKEND STREQUAL "METAL")
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
endif()

option(INK4060_STATIC_RUNTIME "Statically link MSVC CRT (/MT) and cudart_static for portable zero-CUDA-Toolkit Release" OFF)
if (INK4060_STATIC_RUNTIME AND MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

if (INK4060_BACKEND STREQUAL "CUDA")
    find_package(CUDAToolkit REQUIRED)
    set(INK4060_CUDART_LIB CUDA::cudart)
    if (INK4060_STATIC_RUNTIME)
        set(INK4060_CUDART_LIB CUDA::cudart_static)
    endif()
endif()

# Core C++20 engine library (config, sampling, dynamic KV pool, 3-tier prefix/SSD cache,
# .ik4060 loader, BPE tokenizer, vision CPU, protocol/log utils) -- 100% backend-agnostic
add_library(ink4060_core STATIC
    src/core/config.cpp
    src/core/sampling.cpp
    src/cache/kv_pool.cpp
    src/cache/ssd_cache.cpp
    src/cache/prefix_cache.cpp
    src/engine/vision_cpu.cpp
    src/format/ik4060_loader.cpp
    src/server/protocol_utils.cpp
    src/server/request_log.cpp
    src/tokenizer/bpe_tokenizer.cpp
)
target_include_directories(ink4060_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if (WIN32)
    target_link_libraries(ink4060_core PUBLIC windowscodecs ole32)
elseif (APPLE)
    target_link_libraries(ink4060_core PUBLIC
        "-framework ImageIO"
        "-framework CoreGraphics"
        "-framework CoreFoundation"
    )
endif()
target_compile_options(ink4060_core PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4 /wd4819>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Wall -Wextra>
)

# Portable orchestration + HTTP/SSE server + selected compute backend
set(INK4060_ENGINE_SOURCES
    src/engine/model_runner.cpp
    src/engine/dspark.cpp
    src/engine/vision.cpp
    src/server/http_server.cpp
)

if (INK4060_BACKEND STREQUAL "CUDA")
    list(APPEND INK4060_ENGINE_SOURCES
        src/cache/cuda_backend.cu
        src/engine/cuda_graph.cpp
        src/engine/cuda_ops.cu
        kernels/ink4060_kernels.cu
        kernels/ink4060_phase4_kernels.cu
        kernels/ink4060_dspark_kernels.cu
        kernels/ink4060_vision_kernels.cu
    )
elseif (INK4060_BACKEND STREQUAL "METAL")
    list(APPEND INK4060_ENGINE_SOURCES
        src/cache/metal_backend.mm
        src/engine/metal_ops.mm
    )
elseif (INK4060_BACKEND STREQUAL "STUB")
    list(APPEND INK4060_ENGINE_SOURCES
        src/engine/stub_ops.cpp
    )
endif()

add_library(ink4060_engine STATIC ${INK4060_ENGINE_SOURCES})
add_library(ink4060_cuda ALIAS ink4060_engine)

target_include_directories(ink4060_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
)
target_link_libraries(ink4060_engine PUBLIC ink4060_core)

if (WIN32)
    target_link_libraries(ink4060_engine PUBLIC ws2_32 shell32)
endif()

if (INK4060_BACKEND STREQUAL "CUDA")
    target_compile_definitions(ink4060_core PUBLIC
        INK4060_BACKEND_METAL=1
    )
    target_compile_definitions(ink4060_engine PUBLIC INK4060_BACKEND_CUDA=1)
    target_link_libraries(ink4060_engine PUBLIC ${INK4060_CUDART_LIB})
    target_compile_options(ink4060_engine PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/wd4819>>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2 /W4 /wd4819>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3 -Wall -Wextra>
    )
    if (INK4060_STATIC_RUNTIME AND MSVC)
        target_compile_options(ink4060_engine PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/MT>
        )
    endif()
elseif (INK4060_BACKEND STREQUAL "METAL")
    if (NOT APPLE)
        message(FATAL_ERROR "INK4060_BACKEND=METAL is only supported on macOS / Apple Silicon.")
    endif()
    target_compile_definitions(ink4060_core PUBLIC
        INK4060_BACKEND_METAL=1
    )
    target_compile_definitions(ink4060_engine PUBLIC
        INK4060_BACKEND_METAL=1
        INK4060_METALLIB_PATH="${CMAKE_BINARY_DIR}/ink4060.metallib"
    )
    target_link_libraries(ink4060_engine PUBLIC
        "-framework Metal"
        "-framework Foundation"
    )
    target_compile_options(ink4060_engine PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
        $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -Wall -Wextra -fobjc-arc>
    )

    # Compile all kernels/metal/*.metal AOT into ${CMAKE_BINARY_DIR}/ink4060.metallib (strict IEEE-754: -fno-fast-math)
    file(GLOB INK4060_METAL_SHADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/*.metal")
    if (INK4060_METAL_SHADERS)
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
                DEPENDS "${MSRC}"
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
    endif()
elseif (INK4060_BACKEND STREQUAL "STUB")
    target_compile_definitions(ink4060_core PUBLIC
        INK4060_BACKEND_METAL=1
    )
    target_compile_definitions(ink4060_engine PUBLIC INK4060_BACKEND_STUB=1)
    target_compile_options(ink4060_engine PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4 /wd4819>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Wall -Wextra>
    )
endif()

# Step 1a: Core + Priority-B cache unit tests & host baseline
add_executable(ink4060_test_core_cache tests/test_core_cache.cpp)
target_link_libraries(ink4060_test_core_cache PRIVATE ink4060_core)

# Step 2: Native C++20 multithreaded streaming IK4060-12G quantizer
add_executable(ink4060_quantize tools/quantize_ik4060.cpp)
target_link_libraries(ink4060_quantize PRIVATE ink4060_core)

# Step 2b: Real .ik4060 container integrity & slab layout verifier
add_executable(ink4060_test_inspect tests/test_inspect_ik4060.cpp)
target_link_libraries(ink4060_test_inspect PRIVATE ink4060_core)

# Step 4a: Native C++20 BPE Tokenizer & Chat Template verification suite
add_executable(ink4060_test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(ink4060_test_tokenizer PRIVATE ink4060_core)

# Step 4c: Standalone full-model CLI inference, Phase 4 & DSpark benchmark runner
add_executable(ink4060_cli tools/ink4060_cli.cpp)
target_link_libraries(ink4060_cli PRIVATE ink4060_engine)

# Step 5: Native C++20 OpenAI + Anthropic HTTP/SSE server + Management Web UI
add_executable(ink4060_server tools/ink4060_server.cpp)
target_link_libraries(ink4060_server PRIVATE ink4060_engine)

# Step 5b: HTTP/UTF-8/Chunked/Top-P/Auto-VRAM-Budget unit test suite
add_executable(ink4060_test_server_http tests/test_server_http.cpp)
target_link_libraries(ink4060_test_server_http PRIVATE ink4060_engine)

# Step 5c: Pure C++20 Vision CPU / Protocols / Parser / Sampling / RequestLogStore / Config unit test suite
add_executable(ink4060_test_protocols tests/test_request_log_and_protocols.cpp)
target_link_libraries(ink4060_test_protocols PRIVATE ink4060_core)

if (INK4060_BACKEND STREQUAL "CUDA")
    # Step 0: Hardware probe (GDDR6 BW, 32 MB L2 pinning, WDDM CUDA Graph)
    add_executable(ink4060_probe kernels/probe_sm89.cu)
    set_target_properties(ink4060_probe PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    target_compile_options(ink4060_probe PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/wd4819>>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2 /W4 /wd4819>
    )
    target_link_libraries(ink4060_probe PRIVATE ${INK4060_CUDART_LIB})

    # Step 1b: Real CUDA VRAM <-> Pinned Host RAM parking/promotion test & PCIe baseline
    add_executable(ink4060_test_cuda_cache tests/test_cuda_cache_sm89.cu)
    target_link_libraries(ink4060_test_cuda_cache PRIVATE ink4060_engine)

    # Step 3: Kernel contract verification & microbenchmark suite
    add_executable(ink4060_test_kernels tests/test_kernels_sm89.cu)
    target_link_libraries(ink4060_test_kernels PRIVATE ink4060_engine)

    # Step 4b: Miniature full-topology 48-visit CPU-vs-GPU E2E parity + Graph/L2/Priority-B proof
    add_executable(ink4060_test_e2e_mini tests/test_e2e_mini.cu)
    target_link_libraries(ink4060_test_e2e_mini PRIVATE ink4060_engine)
endif()

# CTest registration (all self-contained unit tests run on a fresh git clone with ZERO external model/ref files)
enable_testing()
add_test(NAME core_cache COMMAND ink4060_test_core_cache)
add_test(NAME tokenizer COMMAND ink4060_test_tokenizer)
add_test(NAME protocols_and_logs COMMAND ink4060_test_protocols)
add_test(NAME server_http COMMAND ink4060_test_server_http)

if (INK4060_BACKEND STREQUAL "CUDA")
    add_test(NAME cuda_cache COMMAND ink4060_test_cuda_cache)
    add_test(NAME kernels_sm89 COMMAND ink4060_test_kernels)
    add_test(NAME e2e_mini COMMAND ink4060_test_e2e_mini)
endif()

if (INK4060_BACKEND STREQUAL "METAL" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/metal/CMakeLists.txt")
    add_subdirectory(tests/metal)
endif()
