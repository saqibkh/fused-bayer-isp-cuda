cmake_minimum_required(VERSION 3.18)

project(fused-bayer-isp-cuda VERSION 0.1.0 LANGUAGES CXX CUDA)

add_library(fused_bayer_isp_cuda STATIC
    src/malvar_naive.cu
)

target_include_directories(fused_bayer_isp_cuda
    PUBLIC include
)

target_compile_features(fused_bayer_isp_cuda
    PUBLIC cxx_std_17 cuda_std_17
)

add_executable(
    demo
    src/main.cu
)

target_link_libraries(demo
    PRIVATE fused_bayer_isp_cuda
)
target_compile_features(demo PRIVATE cxx_std_17 cuda_std_17)
