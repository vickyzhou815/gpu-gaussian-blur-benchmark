cmake_minimum_required(VERSION 3.18)
project(GaussianBlurBenchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

# Adjust to match the GPU you're building for:
#   Colab T4        -> 75
#   AWS g4dn.xlarge  -> 75 (also a T4)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(CUDAToolkit REQUIRED)

# OpenCV is optional: only used for loading/saving real images.
# The CPU/GPU comparison logic does not depend on it.
find_package(OpenCV QUIET)

add_library(gaussian_blur
    src/cpu_reference.cpp
    src/cuda_kernels.cu
)

target_include_directories(gaussian_blur PUBLIC include)
target_link_libraries(gaussian_blur PUBLIC CUDA::cudart)

set_target_properties(gaussian_blur PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

if(OpenCV_FOUND)
    message(STATUS "OpenCV found - enabling real image I/O")
    target_link_libraries(gaussian_blur PUBLIC ${OpenCV_LIBS})
    target_include_directories(gaussian_blur PUBLIC ${OpenCV_INCLUDE_DIRS})
    target_compile_definitions(gaussian_blur PUBLIC HAVE_OPENCV)
else()
    message(STATUS "OpenCV not found - falling back to synthetic/PGM images only")
endif()

add_executable(benchmark
    src/main.cpp
    src/benchmark.cpp
)
target_link_libraries(benchmark PRIVATE gaussian_blur)

enable_testing()
