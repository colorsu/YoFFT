cmake_minimum_required(VERSION 3.14)
project(YoFFT VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(GTEST_DISABLE_PTHREADS ON CACHE BOOL "Disable pthreads for GoogleTest" FORCE)
add_subdirectory(third_party/googletest)

set(KISSFFT_DATATYPE "float" CACHE STRING "" FORCE)
set(KISSFFT_TEST OFF CACHE BOOL "" FORCE)
set(KISSFFT_TOOLS OFF CACHE BOOL "" FORCE)
set(KISSFFT_PKGCONFIG OFF CACHE BOOL "" FORCE)
set(KISSFFT_STATIC ON CACHE BOOL "" FORCE)
add_subdirectory(third_party/kissfft)

add_library(yofft_lib
    src/fft.c
    src/fft.h
)

target_include_directories(yofft_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# Enable testing


add_executable(yofft_tests
    tests/main.cpp
    tests/test_fft.cpp
)

target_link_libraries(yofft_tests
    PRIVATE
    yofft_lib
    kissfft
    GTest::gtest
    GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(yofft_tests)

add_custom_target(run_tests
    COMMAND yofft_tests
    DEPENDS yofft_tests
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running unit tests..."
)
