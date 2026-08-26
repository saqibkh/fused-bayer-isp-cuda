cmake_minimum_required(VERSION 3.18)

project(fused-bayer-isp-cuda VERSION 0.1.0 LANGUAGES CXX CUDA)

set(
    FUSED_BAYER_ISP_CUDA_ARCHITECTURES
    "87"
    CACHE STRING
    "CUDA architectures for fused Bayer ISP kernels"
)

add_library(fused_bayer_isp_cuda STATIC
    src/malvar_naive.cu
    src/fused_quad_packed.cu
)

target_include_directories(fused_bayer_isp_cuda
    PUBLIC include
)

target_compile_features(fused_bayer_isp_cuda
    PUBLIC cxx_std_17 cuda_std_17
)

set_target_properties(fused_bayer_isp_cuda PROPERTIES
    CUDA_ARCHITECTURES "${FUSED_BAYER_ISP_CUDA_ARCHITECTURES}"
)

add_executable(
    demo
    src/main.cu
)

target_link_libraries(demo
    PRIVATE fused_bayer_isp_cuda
)
target_compile_features(demo PRIVATE cxx_std_17 cuda_std_17)

include(CTest)

if(BUILD_TESTING)
    add_executable(
        test_malvar_exact
        tests/test_malvar_exact.cu
    )

    target_link_libraries(test_malvar_exact
        PRIVATE fused_bayer_isp_cuda
    )

    target_compile_features(test_malvar_exact
        PRIVATE cxx_std_17 cuda_std_17
    )

    add_test(NAME malvar_exact COMMAND test_malvar_exact)

    add_executable(
        test_fused_quad_packed
        tests/test_fused_quad_packed.cu
    )

    target_link_libraries(test_fused_quad_packed
        PRIVATE fused_bayer_isp_cuda
    )

    target_compile_features(test_fused_quad_packed
        PRIVATE cxx_std_17 cuda_std_17
    )

    add_test(NAME fused_quad_packed_exact COMMAND test_fused_quad_packed)
endif()
