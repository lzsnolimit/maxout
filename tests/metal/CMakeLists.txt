# Metal backend kernel parity and microbenchmark suite (auto-included when INK4060_BACKEND=METAL)
add_executable(ink4060_test_kernels_metal test_kernels_metal.cpp)
target_link_libraries(ink4060_test_kernels_metal PRIVATE ink4060_engine)
target_compile_options(ink4060_test_kernels_metal PRIVATE -O3 -Wall -Wextra)

add_test(NAME metal_kernels COMMAND ink4060_test_kernels_metal)
