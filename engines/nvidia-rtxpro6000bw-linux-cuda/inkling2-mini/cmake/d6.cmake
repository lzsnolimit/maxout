# Node D6: block attention of the batched draft step at long context (kernels/draft_batch_long.cuh,
# src/spec/draft_batch_long.cuh). Notes and numbers: docs/idea-log-D6.md.
#
# The main CMakeLists.txt needs one line, after the include of cmake/d4.cmake (the line needs the target mx_host):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/d6.cmake OPTIONAL)
# The device code has no library of its own: src/spec/draft_batch.cuh includes src/spec/draft_batch_long.cuh.
set(MX_D6_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

# The kernels on the host with the CUDA emulation, against the present kernel of the draft step, and the host
# rules of src/spec/draft_batch_long.cuh. Flags: as cmake/d3.cmake.
add_executable(test_draft_long_emu ${MX_D6_ROOT}/tests/cpp/test_draft_long_emu.cpp)
target_include_directories(test_draft_long_emu BEFORE PRIVATE ${MX_D6_ROOT}/tests/cpp/emu)
target_compile_options(test_draft_long_emu PRIVATE -Wall -Wextra -Wno-unknown-pragmas -fno-strict-aliasing -ffp-contract=off)
target_link_libraries(test_draft_long_emu PRIVATE mx_host Threads::Threads)
add_test(NAME draft_long_emu COMMAND test_draft_long_emu)

if (MX_BUILD_CUDA)
    # Card test and isolated benchmark against the present kernels, on synthetic inputs (no checkpoint).
    set_source_files_properties(${MX_D6_ROOT}/tests/cpp/test_draft_long_card.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(test_draft_long_card ${MX_D6_ROOT}/tests/cpp/test_draft_long_card.cpp)
    target_compile_options(test_draft_long_card PRIVATE -gencode ${MX_CUDA_GENCODE} -fmad=false -Xcompiler=-Wall,-Wextra)
    target_link_libraries(test_draft_long_card PRIVATE mx_host CUDA::cudart Threads::Threads)
endif()
