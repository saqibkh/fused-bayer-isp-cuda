#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace fused_bayer_isp {

enum class BayerPattern {
    RGGB,
    GRBG,
    GBRG,
    BGGR
};

struct Bgr16Pixel {
    uint16_t b;
    uint16_t g;
    uint16_t r;
};

static_assert(sizeof(Bgr16Pixel) == 6, "Bgr16Pixel must be packed BGR16");

cudaError_t malvar_naive(
    const float* input,
    std::size_t input_stride_bytes,
    Bgr16Pixel* output,
    std::size_t output_stride_bytes,
    int width,
    int height,
    int crop_x,
    int crop_y,
    BayerPattern pattern,
    uint16_t clip,
    cudaStream_t stream
);

}  // namespace fused_bayer_isp
