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

# Registration methods, shared by all executables
add_library(RegistrationMethods STATIC
    MutualInfoSortBasedRegistration.cu
    MutualInfoSortBasedRegistration.h
    MutualInfoHistBasedRegistration.cu
    MutualInfoHistBasedRegistration.h
    MutualInfoHist2BasedRegistration.cu
    MutualInfoHist2BasedRegistration.h
    NormalizedGradientFieldFFTRegistration.cu
    NormalizedGradientFieldFFTRegistration.h
    CrossMutualInformationFFTRegistration.cu
    CrossMutualInformationFFTRegistration.h
    CorrelationRatioRegistration.cu
    CorrelationRatioRegistration.h
)

add_executable(MutualInfoRegistration main.cpp)
add_executable(CompareMethods compareMethods.cpp)
add_executable(FuseScoreMaps fuseScoreMaps.cpp)

# Enable Relocatable Device Code (Separable Compilation)
set_target_properties(RegistrationMethods PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CXX_STANDARD 17
)

# Compile Options: -G (device debug), -g (host debug)
foreach(target RegistrationMethods MutualInfoRegistration CompareMethods FuseScoreMaps)
    target_compile_options(${target} PRIVATE
        $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G -g>
        $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CXX>>:-g>
    )
endforeach()

# Include directories
target_include_directories(RegistrationMethods PUBLIC
    "."
    ${OpenCV_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(RegistrationMethods PUBLIC CUDA::cudart CUDA::cufft ${OpenCV_LIBS})
target_link_libraries(MutualInfoRegistration PRIVATE RegistrationMethods)
target_link_libraries(CompareMethods PRIVATE RegistrationMethods)
target_link_libraries(FuseScoreMaps PRIVATE RegistrationMethods)
