cmake_minimum_required(VERSION 3.24)

if (TARGET maxout_common)
    return()
endif()

add_library(maxout_common STATIC
    ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
)
target_include_directories(maxout_common PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}
)
target_compile_features(maxout_common PUBLIC cxx_std_20)
target_compile_options(maxout_common PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4 /wd4819>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Wall -Wextra>
)
