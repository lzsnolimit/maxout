# Node N1: the multi-stream engine core (stream slots, KV pool on the device, decode rounds), the tool
# mx_decode, the scheduler adapter for mx_server and their tests. Design: docs/DECODE_PATH.md.
# Card checks: tools/card_decode.sh.
#
# The main CMakeLists.txt needs one line, after the include of cmake/server.cmake (the line needs the targets
# mx_host, mx_periph, mx_server and, with MX_BUILD_CUDA, mx_ref_engine):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/n1.cmake)
# The device code has no target of its own: src/engine/ref_engine.cu includes src/engine/batch_engine.cuh.
set(MX_N1_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# Host tests: the layout of the stream state and the memory plan.
add_executable(test_stream_layout ${MX_N1_ROOT}/tests/cpp/test_stream_layout.cpp)
target_compile_options(test_stream_layout PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(test_stream_layout PRIVATE mx_host)
add_test(NAME stream_layout COMMAND test_stream_layout)

# The round kernels on the host with the CUDA emulation, against the reference kernels of one stream.
# No -Wpedantic (two macros with keyword names, as in test_fast_kernels_emu). -fno-strict-aliasing: a kernel
# loads 8 BF16 values with one 16-byte load.
add_executable(test_decode_round_emu ${MX_N1_ROOT}/tests/cpp/test_decode_round_emu.cpp)
target_include_directories(test_decode_round_emu BEFORE PRIVATE ${MX_N1_ROOT}/tests/cpp/emu)
target_compile_options(test_decode_round_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing)
target_link_libraries(test_decode_round_emu PRIVATE mx_host Threads::Threads)
add_test(NAME decode_round_emu COMMAND test_decode_round_emu)

# The kernels of a speculative verify round and its commit (node D2) against plain rounds, in the emulation.
add_executable(test_decode_spec_emu ${MX_N1_ROOT}/tests/cpp/test_decode_spec_emu.cpp)
target_include_directories(test_decode_spec_emu BEFORE PRIVATE ${MX_N1_ROOT}/tests/cpp/emu)
target_compile_options(test_decode_spec_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing)
target_link_libraries(test_decode_spec_emu PRIVATE mx_host Threads::Threads)
add_test(NAME decode_spec_emu COMMAND test_decode_spec_emu)

# C1 hook: checkpoint and rewind of a slot (src/engine/batch_ckpt.cuh): the pool arithmetic and the engine
# statements with a core that has host memory.
add_executable(test_stream_ckpt ${MX_N1_ROOT}/tests/cpp/test_stream_ckpt.cpp)
target_compile_options(test_stream_ckpt PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(test_stream_ckpt PRIVATE mx_host)
add_test(NAME stream_ckpt COMMAND test_stream_ckpt)

if (MX_BUILD_CUDA)
    # The engine source again, with the per-thread default stream: only on this stream the launches of a decode
    # round can be recorded as graphs (docs/DECODE_PATH.md, idea L1). mx_ref, mx_spec and mx_ref_engine do not change.
    add_library(mx_n1_engine STATIC ${MX_N1_ROOT}/src/engine/ref_engine.cu)
    target_compile_options(mx_n1_engine PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_compile_definitions(mx_n1_engine PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM MX_N1_PT_STREAM=1)
    target_link_libraries(mx_n1_engine PUBLIC mx_host CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})

    # mx_decode: the tool on the engine library of mx_ref (legacy default stream; --ref-single is the reference).
    # mx_decode_pt: the same tool on mx_n1_engine (launch graphs).
    add_executable(mx_decode ${MX_N1_ROOT}/tools/mx_decode.cpp)
    target_compile_options(mx_decode PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(mx_decode PRIVATE mx_ref_engine mx_draft_ref ${CMAKE_DL_LIBS})   # mx_draft_ref: --spec (node D2; cmake/spec.cmake)
    add_executable(mx_decode_pt ${MX_N1_ROOT}/tools/mx_decode.cpp)
    target_compile_options(mx_decode_pt PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(mx_decode_pt PRIVATE mx_n1_engine mx_draft_ref)

    # mx_server --real-engine: the scheduler interfaces on the multi-stream engine core.
    add_library(mx_real_engine STATIC ${MX_N1_ROOT}/src/sched/real_engine.cpp)
    target_compile_options(mx_real_engine PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(mx_real_engine PUBLIC mx_n1_engine mx_periph)
    target_link_libraries(mx_server PRIVATE mx_real_engine)
    target_compile_definitions(mx_server PRIVATE MX_HAVE_REAL_ENGINE=1)
endif()
