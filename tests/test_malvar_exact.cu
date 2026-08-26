#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fused_bayer_isp/malvar.hpp"

namespace {

using fused_bayer_isp::BayerPattern;
using fused_bayer_isp::Bgr16Pixel;

enum class SiteColor {
    Red,
    GreenOnRedRow,
    GreenOnBlueRow,
    Blue
};

void require_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status)
        );
    }
}

int reflect_101_coordinate(int coordinate, int length) {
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

float read_bayer(
    const std::byte* input,
    std::size_t stride_bytes,
    int width,
    int height,
    int x,
    int y
) {
    x = reflect_101_coordinate(x, width);
    y = reflect_101_coordinate(y, height);

    const auto* row = reinterpret_cast<const float*>(
        input + static_cast<std::size_t>(y) * stride_bytes
    );
    return row[x];
}

SiteColor site_color(BayerPattern pattern, int x, int y) {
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

uint16_t quantize(float value, uint16_t clip) {
    if (!std::isfinite(value) || value <= 0.0F) {
        return 0;
    }
    if (value >= static_cast<float>(clip)) {
        return clip;
    }

    const float lower_float = std::floor(value);
    const auto lower = static_cast<uint32_t>(lower_float);
    const float fraction = value - lower_float;
    if (fraction > 0.5F ||
        (fraction == 0.5F && (lower & 1U) != 0U)) {
        return static_cast<uint16_t>(lower + 1U);
    }
    return static_cast<uint16_t>(lower);
}

Bgr16Pixel cpu_malvar_pixel(
    const std::byte* input,
    std::size_t stride_bytes,
    int width,
    int height,
    int x,
    int y,
    int crop_x,
    int crop_y,
    BayerPattern pattern,
    uint16_t clip
) {
    const float c = read_bayer(input, stride_bytes, width, height, x, y);
    const float n2 = read_bayer(input, stride_bytes, width, height, x, y - 2);
    const float s2 = read_bayer(input, stride_bytes, width, height, x, y + 2);
    const float w2 = read_bayer(input, stride_bytes, width, height, x - 2, y);
    const float e2 = read_bayer(input, stride_bytes, width, height, x + 2, y);
    const float n = read_bayer(input, stride_bytes, width, height, x, y - 1);
    const float s = read_bayer(input, stride_bytes, width, height, x, y + 1);
    const float w = read_bayer(input, stride_bytes, width, height, x - 1, y);
    const float e = read_bayer(input, stride_bytes, width, height, x + 1, y);
    const float nw = read_bayer(input, stride_bytes, width, height, x - 1, y - 1);
    const float ne = read_bayer(input, stride_bytes, width, height, x + 1, y - 1);
    const float sw = read_bayer(input, stride_bytes, width, height, x - 1, y + 1);
    const float se = read_bayer(input, stride_bytes, width, height, x + 1, y + 1);

    float red = 0.0F;
    float green = 0.0F;
    float blue = 0.0F;
    const SiteColor site = site_color(pattern, x + crop_x, y + crop_y);

    if (site == SiteColor::Red || site == SiteColor::Blue) {
        const float interpolated_green =
            (4.0F * c - n2 - s2 - w2 - e2 +
             2.0F * (n + s + w + e)) /
            8.0F;
        const float opposite_color =
            (6.0F * c - 1.5F * (n2 + s2 + w2 + e2) +
             2.0F * (nw + ne + sw + se)) /
            8.0F;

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
            (5.0F * c - w2 - e2 - nw - ne - sw - se +
             0.5F * (n2 + s2) + 4.0F * (w + e)) /
            8.0F;
        const float vertical_color =
            (5.0F * c - n2 - s2 - nw - ne - sw - se +
             0.5F * (w2 + e2) + 4.0F * (n + s)) /
            8.0F;

        green = c;
        if (site == SiteColor::GreenOnRedRow) {
            red = horizontal_color;
            blue = vertical_color;
        } else {
            red = vertical_color;
            blue = horizontal_color;
        }
    }

    return Bgr16Pixel{
        quantize(blue, clip),
        quantize(green, clip),
        quantize(red, clip)
    };
}

const char* pattern_name(BayerPattern pattern) {
    switch (pattern) {
    case BayerPattern::RGGB: return "RGGB";
    case BayerPattern::GRBG: return "GRBG";
    case BayerPattern::GBRG: return "GBRG";
    case BayerPattern::BGGR: return "BGGR";
    }
    return "unknown";
}

void run_case(
    BayerPattern pattern,
    int crop_x,
    int crop_y,
    int width,
    int height,
    bool padded
) {
    constexpr uint16_t clip = 1023;
    const std::size_t input_stride =
        static_cast<std::size_t>(width + (padded ? 3 : 0)) * sizeof(float);
    const std::size_t output_stride =
        static_cast<std::size_t>(width) * sizeof(Bgr16Pixel) +
        (padded ? 10U : 0U);

    std::vector<std::byte> input(
        input_stride * static_cast<std::size_t>(height),
        std::byte{0x5A}
    );
    std::vector<std::byte> actual(
        output_stride * static_cast<std::size_t>(height),
        std::byte{0xA5}
    );

    for (int y = 0; y < height; ++y) {
        auto* row = reinterpret_cast<float*>(
            input.data() + static_cast<std::size_t>(y) * input_stride
        );
        for (int x = 0; x < width; ++x) {
            row[x] = static_cast<float>(
                (x * 37 + y * 53 + x * y * 11 + 17) & clip
            ) + static_cast<float>((x + 3 * y) % 5) * 0.125F;
        }
    }

    float* device_input = nullptr;
    Bgr16Pixel* device_output = nullptr;
    require_cuda(
        cudaMalloc(reinterpret_cast<void**>(&device_input), input.size()),
        "cudaMalloc input"
    );
    require_cuda(
        cudaMalloc(reinterpret_cast<void**>(&device_output), actual.size()),
        "cudaMalloc output"
    );
    require_cuda(
        cudaMemcpy(
            device_input,
            input.data(),
            input.size(),
            cudaMemcpyHostToDevice
        ),
        "upload input"
    );
    require_cuda(cudaMemset(device_output, 0xA5, actual.size()), "fill output");
    require_cuda(
        fused_bayer_isp::malvar_naive(
            device_input,
            input_stride,
            device_output,
            output_stride,
            width,
            height,
            crop_x,
            crop_y,
            pattern,
            clip,
            nullptr
        ),
        "launch malvar_naive"
    );
    require_cuda(cudaDeviceSynchronize(), "synchronize malvar_naive");
    require_cuda(
        cudaMemcpy(
            actual.data(),
            device_output,
            actual.size(),
            cudaMemcpyDeviceToHost
        ),
        "download output"
    );
    cudaFree(device_output);
    cudaFree(device_input);

    for (int y = 0; y < height; ++y) {
        const auto* actual_row = reinterpret_cast<const Bgr16Pixel*>(
            actual.data() + static_cast<std::size_t>(y) * output_stride
        );
        for (int x = 0; x < width; ++x) {
            const Bgr16Pixel expected = cpu_malvar_pixel(
                input.data(),
                input_stride,
                width,
                height,
                x,
                y,
                crop_x,
                crop_y,
                pattern,
                clip
            );
            const Bgr16Pixel observed = actual_row[x];
            if (std::memcmp(&expected, &observed, sizeof(Bgr16Pixel)) != 0) {
                throw std::runtime_error(
                    std::string(pattern_name(pattern)) + " crop=" +
                    std::to_string(crop_x) + "," + std::to_string(crop_y) +
                    " size=" + std::to_string(width) + "x" +
                    std::to_string(height) + " mismatch at " +
                    std::to_string(x) + "," + std::to_string(y) +
                    " expected BGR=" + std::to_string(expected.b) + "," +
                    std::to_string(expected.g) + "," +
                    std::to_string(expected.r) + " actual BGR=" +
                    std::to_string(observed.b) + "," +
                    std::to_string(observed.g) + "," +
                    std::to_string(observed.r)
                );
            }
        }

        const std::size_t pixel_bytes =
            static_cast<std::size_t>(width) * sizeof(Bgr16Pixel);
        for (std::size_t byte = pixel_bytes; byte < output_stride; ++byte) {
            if (actual[static_cast<std::size_t>(y) * output_stride + byte] !=
                std::byte{0xA5}) {
                throw std::runtime_error("output row padding was overwritten");
            }
        }
    }
}

}  // namespace

int main() {
    try {
        constexpr std::array<BayerPattern, 4> patterns = {
            BayerPattern::RGGB,
            BayerPattern::GRBG,
            BayerPattern::GBRG,
            BayerPattern::BGGR
        };
        constexpr std::array<std::array<int, 2>, 4> crops = {
            std::array<int, 2>{0, 0},
            std::array<int, 2>{1, 0},
            std::array<int, 2>{0, 1},
            std::array<int, 2>{1, 1}
        };
        constexpr std::array<std::array<int, 2>, 5> sizes = {
            std::array<int, 2>{1, 1},
            std::array<int, 2>{2, 2},
            std::array<int, 2>{3, 3},
            std::array<int, 2>{7, 5},
            std::array<int, 2>{19, 13}
        };

        std::size_t case_count = 0;
        for (const BayerPattern pattern : patterns) {
            for (const auto& crop : crops) {
                for (const auto& size : sizes) {
                    run_case(
                        pattern,
                        crop[0],
                        crop[1],
                        size[0],
                        size[1],
                        (case_count & 1U) != 0U
                    );
                    ++case_count;
                }
            }
        }

        std::cout << "Malvar exactness passed: " << case_count
                  << " cases, four patterns, four crop parities, "
                     "tiny/odd sizes and tight/padded strides\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Malvar exactness failed: " << error.what() << '\n';
        return 1;
    }
}
