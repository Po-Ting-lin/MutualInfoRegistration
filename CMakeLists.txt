cmake_minimum_required(VERSION 3.18)

# Set CUDA Architectures (Must be before project()!)
set(CMAKE_CUDA_ARCHITECTURES "86")

project(MutualInfoRegistration LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Find OpenCV
find_package(OpenCV REQUIRED)

# Find OpenMP
find_package(OpenMP REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Helper to find source files (or list them explicitly)
set(SOURCES 
    main.cpp
    MutualInfoSortBasedRegistration.cu
    MutualInfoSortBasedRegistration.h
    MutualInfoHistBasedRegistration.cu
    MutualInfoHistBasedRegistration.h
    MutualInfoHist2BasedRegistration.cu
    MutualInfoHist2BasedRegistration.h
)

add_executable(MutualInfoRegistration ${SOURCES})

# Enable Relocatable Device Code (Separable Compilation)
set_target_properties(${PROJECT_NAME} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CXX_STANDARD 17
)

# Compile Options: -G (device debug), -g (host debug)
target_compile_options(${PROJECT_NAME} PRIVATE
    $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G -g>
    $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CXX>>:-g>
)

# Include directories
target_include_directories(MutualInfoRegistration PRIVATE ".")
target_include_directories(MutualInfoRegistration PRIVATE 
    ${OpenCV_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIRS}
)

target_link_libraries(MutualInfoRegistration PRIVATE cufft ${OpenCV_LIBS})