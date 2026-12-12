# Node E2: the NVFP4 expert GEMM of a prefill chunk with the decode in registers by byte permutes
# (kernels/fast_gemm_rowsp.cuh, src/engine/e2_plan.hpp, src/engine/e2_path.cuh). Notes and numbers: docs/idea-log-E2.md.
# Node H1b (kernels/fast_gemm_rowsq.cuh, the forms with row tiles of 128 rows) uses the same files and targets:
# docs/idea-log-H1b.md.
#
# The main CMakeLists.txt needs one line, after enable_testing() (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/e2.cmake OPTIONAL)   # E2 hook
# The device code has no target of its own: src/engine/fast_path.cuh includes src/engine/e2_path.cuh (hook blocks
# with the mark "E2 hook").
set(MX_E2_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The kernels on the host with the CUDA emulation, against the present kernel k_nvr and the reference kernels, and
# the host rules of src/engine/e2_plan.hpp. No -Wpedantic (two macros with keyword names, as in
# test_fast_kernels_emu). -fno-strict-aliasing: the kernel headers load bytes with 4-byte and 16-byte loads.
add_executable(test_e2_emu ${MX_E2_ROOT}/tests/cpp/test_e2_emu.cpp)
target_include_directories(test_e2_emu BEFORE PRIVATE ${MX_E2_ROOT}/tests/cpp/emu)
target_compile_options(test_e2_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing)
target_link_libraries(test_e2_emu PRIVATE mx_host Threads::Threads)
add_test(NAME e2_emu COMMAND test_e2_emu)

if (MX_BUILD_CUDA)
    # Card test and isolated benchmark: FastPath::expert with node E2 on against the present kernel (bits and
    # time) and against the reference kernels (bits), on synthetic inputs with the shapes of a prefill chunk (no
    # checkpoint). The file holds kernel launches, so it is compiled as CUDA with the flags of the engine.
    set_source_files_properties(${MX_E2_ROOT}/tests/cpp/test_e2_card.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(test_e2_card ${MX_E2_ROOT}/tests/cpp/test_e2_card.cpp)
    target_compile_options(test_e2_card PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(test_e2_card PRIVATE mx_host CUDA::cudart Threads::Threads)
endif()
