#include "fused_bayer_isp/malvar.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fused_bayer_isp {
namespace {

enum class SiteColor {
    Red,
    GreenOnRedRow,
    GreenOnBlueRow,
    Blue
};

__device__ uint16_t quantize(float value, uint16_t clip) {
    value = fminf(fmaxf(value, 0.0F), static_cast<float>(clip));
    return static_cast<uint16_t>(__float2uint_rn(value));
}

__device__ int reflect_101_coordinate(int coordinate, int length) {
    if (length <= 1) {
        return 0;
    }

    while (coordinate < 0 || coordinate >= length) {
        coordinate = coordinate < 0
            ? -coordinate
            : 2 * length - coordinate - 2;
    }
    return coordinate;
}

__device__ float read_bayer(
    const float* input,
    std::size_t stride_bytes,
    int width,
    int height,
    int x,
    int y
) {
    x = reflect_101_coordinate(x, width);
    y = reflect_101_coordinate(y, height);

    const auto* row = reinterpret_cast<const float*>(
        reinterpret_cast<const char*>(input) +
        static_cast<std::size_t>(y) * stride_bytes
    );

    return row[x];
}

__device__ SiteColor site_color(
    BayerPattern pattern,
    int x,
    int y
) {
    const bool odd_x = (x & 1) != 0;
    const bool odd_y = (y & 1) != 0;

    switch (pattern) {
    case BayerPattern::RGGB:
        if (!odd_y) {
            return odd_x ? SiteColor::GreenOnRedRow : SiteColor::Red;
        }
        return odd_x ? SiteColor::Blue : SiteColor::GreenOnBlueRow;

    case BayerPattern::GRBG:
        if (!odd_y) {
            return odd_x ? SiteColor::Red : SiteColor::GreenOnRedRow;
        }
        return odd_x ? SiteColor::GreenOnBlueRow : SiteColor::Blue;

    case BayerPattern::GBRG:
        if (!odd_y) {
            return odd_x ? SiteColor::Blue : SiteColor::GreenOnBlueRow;
        }
        return odd_x ? SiteColor::GreenOnRedRow : SiteColor::Red;

    case BayerPattern::BGGR:
        if (!odd_y) {
            return odd_x ? SiteColor::GreenOnBlueRow : SiteColor::Blue;
        }
        return odd_x ? SiteColor::Red : SiteColor::GreenOnRedRow;
    }

    return SiteColor::Red;
}

__global__ void malvar_naive_kernel(
    const float* input,
    std::size_t input_stride_bytes,
    Bgr16Pixel* output,
    std::size_t output_stride_bytes,
    int width,
    int height,
    int crop_x,
    int crop_y,
    BayerPattern pattern,
    uint16_t clip
) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

    if (x >= width || y >= height) {
        return;
    }

    auto* output_row = reinterpret_cast<Bgr16Pixel*>(
        reinterpret_cast<char*>(output) +
        static_cast<std::size_t>(y) * output_stride_bytes
    );

    const float c = read_bayer(input, input_stride_bytes, width, height, x, y);

    const float n2 = read_bayer(
        input, input_stride_bytes, width, height, x, y - 2
    );
    const float s2 = read_bayer(
        input, input_stride_bytes, width, height, x, y + 2
    );
    const float w2 = read_bayer(
        input, input_stride_bytes, width, height, x - 2, y
    );
    const float e2 = read_bayer(
        input, input_stride_bytes, width, height, x + 2, y
    );

    const float n = read_bayer(
        input, input_stride_bytes, width, height, x, y - 1
    );
    const float s = read_bayer(
        input, input_stride_bytes, width, height, x, y + 1
    );
    const float w = read_bayer(
        input, input_stride_bytes, width, height, x - 1, y
    );
    const float e = read_bayer(
        input, input_stride_bytes, width, height, x + 1, y
    );

    const float nw = read_bayer(
        input, input_stride_bytes, width, height, x - 1, y - 1
    );
    const float ne = read_bayer(
        input, input_stride_bytes, width, height, x + 1, y - 1
    );
    const float sw = read_bayer(
        input, input_stride_bytes, width, height, x - 1, y + 1
    );
    const float se = read_bayer(
        input, input_stride_bytes, width, height, x + 1, y + 1
    );

    float red = 0.0F;
    float green = 0.0F;
    float blue = 0.0F;

    const SiteColor site = site_color(
        pattern,
        x + crop_x,
        y + crop_y
    );

    // Malvar equations independently expressed from the public MIT-licensed
    // cruxopen/openISP model/cfa.py formula set pinned by this project.
    if (site == SiteColor::Red || site == SiteColor::Blue) {
        const float interpolated_green =
            (
                4.0F * c - n2 - s2 - w2 - e2 +
                2.0F * (n + s + w + e)
            ) / 8.0F;

        const float opposite_color =
            (
                6.0F * c - 1.5F * (n2 + s2 + w2 + e2) +
                2.0F * (nw + ne + sw + se)
            ) / 8.0F;

        if (site == SiteColor::Red) {
            red = c;
            green = interpolated_green;
            blue = opposite_color;
        } else {
            red = opposite_color;
            green = interpolated_green;
            blue = c;
        }
    } else {
        const float horizontal_color =
            (
                5.0F * c - w2 - e2 - nw - ne - sw - se +
                0.5F * (n2 + s2) + 4.0F * (w + e)
            ) / 8.0F;

        const float vertical_color =
            (
                5.0F * c - n2 - s2 - nw - ne - sw - se +
                0.5F * (w2 + e2) + 4.0F * (n + s)
            ) / 8.0F;

        green = c;
        if (site == SiteColor::GreenOnRedRow) {
            red = horizontal_color;
            blue = vertical_color;
        } else {
            red = vertical_color;
            blue = horizontal_color;
        }
    }

    output_row[x] = Bgr16Pixel{
        quantize(blue, clip),
        quantize(green, clip),
        quantize(red, clip)
    };
}

}  // namespace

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
) {
    if (input == nullptr || output == nullptr || width <= 0 || height <= 0 ||
        crop_x < 0 || crop_y < 0 ||
        input_stride_bytes < static_cast<std::size_t>(width) * sizeof(float) ||
        output_stride_bytes <
            static_cast<std::size_t>(width) * sizeof(Bgr16Pixel)) {
        return cudaErrorInvalidValue;
    }

    constexpr dim3 block(16, 16);
    const dim3 grid(
        (static_cast<unsigned int>(width) + block.x - 1U) / block.x,
        (static_cast<unsigned int>(height) + block.y - 1U) / block.y
    );

    malvar_naive_kernel<<<grid, block, 0, stream>>>(
        input,
        input_stride_bytes,
        output,
        output_stride_bytes,
        width,
        height,
        crop_x,
        crop_y,
        pattern,
        clip
    );
    return cudaGetLastError();
}

}  // namespace fused_bayer_isp
