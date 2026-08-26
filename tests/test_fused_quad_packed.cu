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

#include "fused_bayer_isp/fused_pipeline.hpp"
#include "fused_bayer_isp/malvar.hpp"

namespace {

using fused_bayer_isp::BayerPattern;
using fused_bayer_isp::Bgr16Pixel;
using fused_bayer_isp::CcmMode;
using fused_bayer_isp::FusedPipelineConfig;
using fused_bayer_isp::RawAlignment;
using fused_bayer_isp::RawBitDepth;

struct RawCase {
    const char* name;
    RawBitDepth depth;
    RawAlignment alignment;
    int shift;
    uint16_t mask;
};

constexpr std::array<RawCase, 5> raw_cases = {{
    {"raw10_msb", RawBitDepth::Raw10, RawAlignment::MsbAligned, 6, 0x03FF},
    {"raw10_lsb", RawBitDepth::Raw10, RawAlignment::LsbAligned, 0, 0x03FF},
    {"raw12_msb", RawBitDepth::Raw12, RawAlignment::MsbAligned, 4, 0x0FFF},
    {"raw12_lsb", RawBitDepth::Raw12, RawAlignment::LsbAligned, 0, 0x0FFF},
    {"raw16", RawBitDepth::Raw16, RawAlignment::LsbAligned, 0, 0xFFFF}
}};

void require_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status)
        );
    }
}

int color_at(BayerPattern pattern, int x, int y) {
    constexpr int patterns[4][4] = {
        {0, 1, 1, 2},
        {1, 0, 2, 1},
        {1, 2, 0, 1},
        {2, 1, 1, 0}
    };
    return patterns[static_cast<int>(pattern)][((y & 1) << 1) | (x & 1)];
}

uint16_t decode_host(
    const std::vector<std::byte>& raw,
    std::size_t stride,
    int x,
    int y,
    const RawCase& raw_case
) {
    uint16_t container = 0;
    std::memcpy(
        &container,
        raw.data() + static_cast<std::size_t>(y) * stride +
            static_cast<std::size_t>(x) * sizeof(uint16_t),
        sizeof(container)
    );
    return static_cast<uint16_t>((container >> raw_case.shift) & raw_case.mask);
}

int rounded_divide(int64_t value, int divisor) {
    return value >= 0
        ? static_cast<int>((value + divisor / 2) / divisor)
        : -static_cast<int>((-value + divisor / 2) / divisor);
}

uint16_t clamp_u16(int value) {
    return static_cast<uint16_t>(
        value < 0 ? 0 : (value > 65535 ? 65535 : value)
    );
}

uint16_t clamp_ccm_float(float value) {
    if (value <= 0.0F) return 0;
    if (value >= 65535.0F) return 65535;
    return static_cast<uint16_t>(value + 0.5F);
}

template <typename Integer>
uint16_t clamp_ccm_q12(Integer value) {
    if (value <= 0) return 0;
    const Integer rounded = (value + static_cast<Integer>(2048)) >> 12;
    return static_cast<uint16_t>(rounded < 65535 ? rounded : 65535);
}

void apply_chroma(
    std::vector<Bgr16Pixel>& pixels,
    int width,
    int height,
    const FusedPipelineConfig& config
) {
    if (!config.chroma_enabled) return;
    for (int base_y = 0; base_y + 1 < height; base_y += 2) {
        for (int base_x = 0; base_x + 1 < width; base_x += 2) {
            const std::size_t indices[4] = {
                static_cast<std::size_t>(base_y) * width + base_x,
                static_cast<std::size_t>(base_y) * width + base_x + 1,
                static_cast<std::size_t>(base_y + 1) * width + base_x,
                static_cast<std::size_t>(base_y + 1) * width + base_x + 1
            };
            int luma[4];
            int cb[4];
            int cr[4];
            int64_t luma_sum = 0;
            int64_t cb_sum = 0;
            int64_t cr_sum = 0;
            for (int index = 0; index < 4; ++index) {
                const Bgr16Pixel pixel = pixels[indices[index]];
                luma[index] = (
                    29 * static_cast<int>(pixel.b) +
                    150 * static_cast<int>(pixel.g) +
                    77 * static_cast<int>(pixel.r) + 128
                ) >> 8;
                cb[index] = static_cast<int>(pixel.b) - pixel.g;
                cr[index] = static_cast<int>(pixel.r) - pixel.g;
                luma_sum += luma[index];
                cb_sum += cb[index];
                cr_sum += cr[index];
            }
            const int average_luma = rounded_divide(luma_sum, 4);
            const int average_cb = rounded_divide(cb_sum, 4);
            const int average_cr = rounded_divide(cr_sum, 4);
            for (int index = 0; index < 4; ++index) {
                if (std::abs(luma[index] - average_luma) >
                    config.chroma_luma_threshold) {
                    continue;
                }
                const int filtered_cb = cb[index] + rounded_divide(
                    static_cast<int64_t>(average_cb - cb[index]) *
                        config.chroma_strength_q8,
                    256
                );
                const int filtered_cr = cr[index] + rounded_divide(
                    static_cast<int64_t>(average_cr - cr[index]) *
                        config.chroma_strength_q8,
                    256
                );
                Bgr16Pixel& pixel = pixels[indices[index]];
                pixel.b = clamp_u16(static_cast<int>(pixel.g) + filtered_cb);
                pixel.r = clamp_u16(static_cast<int>(pixel.g) + filtered_cr);
            }
        }
    }
}

void apply_ccm(
    std::vector<Bgr16Pixel>& pixels,
    const FusedPipelineConfig& config
) {
    if (config.ccm.mode == CcmMode::Disabled) return;
    for (Bgr16Pixel& pixel : pixels) {
        const int32_t blue = pixel.b;
        const int32_t green = pixel.g;
        const int32_t red = pixel.r;
        uint16_t output[3]{};
        for (int row = 0; row < 3; ++row) {
            if (config.ccm.mode == CcmMode::Float3x3) {
                float value = config.ccm.float_matrix[
                    static_cast<std::size_t>(row * 3)
                ] * static_cast<float>(red);
                value = std::fma(
                    config.ccm.float_matrix[
                        static_cast<std::size_t>(row * 3 + 1)
                    ],
                    static_cast<float>(green),
                    value
                );
                value = std::fma(
                    config.ccm.float_matrix[
                        static_cast<std::size_t>(row * 3 + 2)
                    ],
                    static_cast<float>(blue),
                    value
                );
                output[row] = clamp_ccm_float(value);
            } else if (config.ccm.mode == CcmMode::Q12Int32) {
                const int32_t value =
                    config.ccm.q12_matrix[
                        static_cast<std::size_t>(row * 3)
                    ] * red +
                    config.ccm.q12_matrix[
                        static_cast<std::size_t>(row * 3 + 1)
                    ] * green +
                    config.ccm.q12_matrix[
                        static_cast<std::size_t>(row * 3 + 2)
                    ] * blue;
                output[row] = clamp_ccm_q12(value);
            } else {
                const int64_t value =
                    static_cast<int64_t>(config.ccm.q12_matrix[
                        static_cast<std::size_t>(row * 3)
                    ]) * red +
                    static_cast<int64_t>(config.ccm.q12_matrix[
                        static_cast<std::size_t>(row * 3 + 1)
                    ]) * green +
                    static_cast<int64_t>(config.ccm.q12_matrix[
                        static_cast<std::size_t>(row * 3 + 2)
                    ]) * blue;
                output[row] = clamp_ccm_q12(value);
            }
        }
        pixel = Bgr16Pixel{output[2], output[1], output[0]};
    }
}

std::vector<float> make_calibrated(
    const std::vector<std::byte>& raw,
    std::size_t raw_stride,
    const std::vector<float>& lsc,
    int sensor_width,
    int output_width,
    int output_height,
    const RawCase& raw_case,
    const FusedPipelineConfig& config
) {
    std::vector<float> calibrated(
        static_cast<std::size_t>(output_width) * output_height
    );
    for (int y = 0; y < output_height; ++y) {
        for (int x = 0; x < output_width; ++x) {
            const int source_x = config.crop_x + x;
            const int source_y = config.crop_y + y;
            uint16_t decoded = decode_host(
                raw, raw_stride, source_x, source_y, raw_case
            );
            if (config.bad_pixel_enabled &&
                x >= 2 && x < output_width - 2 &&
                y >= 2 && y < output_height - 2) {
                const uint16_t a = decode_host(
                    raw, raw_stride, source_x - 2, source_y, raw_case
                );
                const uint16_t b = decode_host(
                    raw, raw_stride, source_x + 2, source_y, raw_case
                );
                const uint16_t c = decode_host(
                    raw, raw_stride, source_x, source_y - 2, raw_case
                );
                const uint16_t d = decode_host(
                    raw, raw_stride, source_x, source_y + 2, raw_case
                );
                const float value = static_cast<float>(decoded);
                const float threshold = config.bad_pixel_threshold;
                if ((value > a + threshold && value > b + threshold &&
                     value > c + threshold && value > d + threshold) ||
                    (value + threshold < a && value + threshold < b &&
                     value + threshold < c && value + threshold < d)) {
                    decoded = static_cast<uint16_t>(
                        (static_cast<uint32_t>(a) + b + c + d + 2U) >> 2
                    );
                }
            }

            float value = static_cast<float>(decoded) - config.black_level;
            if (value < 0.0F) value = 0.0F;
            if (config.lsc_enabled) {
                value *= lsc[
                    static_cast<std::size_t>(source_y) * sensor_width + source_x
                ];
            }
            if (config.white_balance_enabled) {
                value *= config.white_balance_rgb[
                    static_cast<std::size_t>(color_at(
                        config.sensor_pattern, source_x, source_y
                    ))
                ];
            }
            calibrated[static_cast<std::size_t>(y) * output_width + x] = value;
        }
    }
    return calibrated;
}

struct DeviceBuffers {
    std::byte* raw = nullptr;
    float* lsc = nullptr;
    float* calibrated = nullptr;
    std::byte* expected_base = nullptr;
    std::byte* actual_base = nullptr;

    ~DeviceBuffers() {
        cudaFree(actual_base);
        cudaFree(expected_base);
        cudaFree(calibrated);
        cudaFree(lsc);
        cudaFree(raw);
    }
};

void run_case(
    BayerPattern pattern,
    const RawCase& raw_case,
    int crop_x,
    int crop_y,
    int output_width,
    int output_height,
    CcmMode ccm_mode,
    bool all_stages,
    bool two_byte_output,
    bool force_chroma_int64 = false
) {
    const int sensor_width = output_width + crop_x + 3;
    const int sensor_height = output_height + crop_y + 3;
    const std::size_t raw_stride =
        static_cast<std::size_t>(sensor_width) * sizeof(uint16_t) + 6U;
    std::vector<std::byte> raw(
        raw_stride * static_cast<std::size_t>(sensor_height),
        std::byte{0x5A}
    );
    for (int y = 0; y < sensor_height; ++y) {
        for (int x = 0; x < sensor_width; ++x) {
            uint16_t decoded = static_cast<uint16_t>(
                (x * 83 + y * 149 + x * y * 11 + 17) & raw_case.mask
            );
            if ((x == crop_x + 6 && y == crop_y + 6) ||
                (x == crop_x + 11 && y == crop_y + 9)) {
                decoded = raw_case.mask;
            }
            const uint16_t encoded = static_cast<uint16_t>(
                decoded << raw_case.shift
            );
            std::memcpy(
                raw.data() + static_cast<std::size_t>(y) * raw_stride +
                    static_cast<std::size_t>(x) * sizeof(uint16_t),
                &encoded,
                sizeof(encoded)
            );
        }
    }

    std::vector<float> lsc(
        static_cast<std::size_t>(sensor_width) * sensor_height
    );
    for (int y = 0; y < sensor_height; ++y) {
        for (int x = 0; x < sensor_width; ++x) {
            lsc[static_cast<std::size_t>(y) * sensor_width + x] =
                0.75F + static_cast<float>((x * 3 + y * 5) % 17) * 0.03125F;
        }
    }

    FusedPipelineConfig config;
    config.sensor_pattern = pattern;
    config.bit_depth = raw_case.depth;
    config.alignment = raw_case.alignment;
    config.crop_x = crop_x;
    config.crop_y = crop_y;
    if (all_stages) {
        config.bad_pixel_enabled = true;
        config.bad_pixel_threshold = 73.0F;
        config.black_level = 37.25F;
        config.lsc_enabled = true;
        config.white_balance_enabled = true;
        config.white_balance_rgb = {1.1875F, 0.8125F, 1.0625F};
        config.chroma_enabled = true;
        config.chroma_strength_q8 = force_chroma_int64 ? 32768 : 96;
        config.chroma_luma_threshold = 113;
        config.ccm.mode = ccm_mode;
        config.ccm.float_matrix = {
            1.125F, -0.0625F, -0.0625F,
            -0.125F, 1.25F, -0.125F,
            -0.0625F, -0.0625F, 1.125F
        };
        config.ccm.q12_matrix = {
            4608, -256, -256,
            -512, 5120, -512,
            -256, -256, 4608
        };
    }

    std::vector<float> calibrated = make_calibrated(
        raw,
        raw_stride,
        lsc,
        sensor_width,
        output_width,
        output_height,
        raw_case,
        config
    );

    const std::size_t calibrated_bytes = calibrated.size() * sizeof(float);
    const std::size_t lsc_bytes = lsc.size() * sizeof(float);
    const std::size_t output_stride =
        static_cast<std::size_t>(output_width) * sizeof(Bgr16Pixel) + 10U;
    const std::size_t output_bytes =
        output_stride * static_cast<std::size_t>(output_height);
    const std::size_t output_offset = two_byte_output ? 2U : 0U;

    DeviceBuffers device;
    require_cuda(
        cudaMalloc(reinterpret_cast<void**>(&device.raw), raw.size()),
        "allocate RAW"
    );
    require_cuda(
        cudaMalloc(reinterpret_cast<void**>(&device.lsc), lsc_bytes),
        "allocate LSC"
    );
    require_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device.calibrated), calibrated_bytes
        ),
        "allocate calibrated"
    );
    require_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device.expected_base),
            output_offset + output_bytes
        ),
        "allocate expected"
    );
    require_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device.actual_base),
            output_offset + output_bytes
        ),
        "allocate actual"
    );
    require_cuda(
        cudaMemcpy(device.raw, raw.data(), raw.size(), cudaMemcpyHostToDevice),
        "upload RAW"
    );
    require_cuda(
        cudaMemcpy(device.lsc, lsc.data(), lsc_bytes, cudaMemcpyHostToDevice),
        "upload LSC"
    );
    require_cuda(
        cudaMemcpy(
            device.calibrated,
            calibrated.data(),
            calibrated_bytes,
            cudaMemcpyHostToDevice
        ),
        "upload calibrated"
    );
    require_cuda(
        cudaMemset(device.expected_base, 0xA5, output_offset + output_bytes),
        "fill expected"
    );
    require_cuda(
        cudaMemset(device.actual_base, 0xA5, output_offset + output_bytes),
        "fill actual"
    );

    auto* expected_output = reinterpret_cast<Bgr16Pixel*>(
        device.expected_base + output_offset
    );
    auto* actual_output = reinterpret_cast<Bgr16Pixel*>(
        device.actual_base + output_offset
    );
    require_cuda(
        fused_bayer_isp::malvar_naive(
            device.calibrated,
            static_cast<std::size_t>(output_width) * sizeof(float),
            expected_output,
            output_stride,
            output_width,
            output_height,
            crop_x,
            crop_y,
            pattern,
            raw_case.mask,
            nullptr
        ),
        "launch staged Malvar"
    );
    require_cuda(cudaDeviceSynchronize(), "synchronize staged Malvar");

    std::vector<std::byte> expected_bytes(output_bytes);
    require_cuda(
        cudaMemcpy(
            expected_bytes.data(),
            device.expected_base + output_offset,
            output_bytes,
            cudaMemcpyDeviceToHost
        ),
        "download staged Malvar"
    );
    std::vector<Bgr16Pixel> expected(
        static_cast<std::size_t>(output_width) * output_height
    );
    for (int y = 0; y < output_height; ++y) {
        std::memcpy(
            expected.data() + static_cast<std::size_t>(y) * output_width,
            expected_bytes.data() + static_cast<std::size_t>(y) * output_stride,
            static_cast<std::size_t>(output_width) * sizeof(Bgr16Pixel)
        );
    }
    apply_chroma(expected, output_width, output_height, config);
    apply_ccm(expected, config);

    require_cuda(
        fused_bayer_isp::fused_quad_packed(
            fused_bayer_isp::Raw16DeviceView{
                device.raw,
                sensor_width,
                sensor_height,
                raw_stride
            },
            fused_bayer_isp::F32DeviceView{
                device.lsc,
                sensor_width,
                sensor_height,
                static_cast<std::size_t>(sensor_width) * sizeof(float)
            },
            fused_bayer_isp::Bgr16DeviceView{
                actual_output,
                output_width,
                output_height,
                output_stride
            },
            config,
            nullptr
        ),
        "launch fused_quad_packed"
    );
    require_cuda(cudaDeviceSynchronize(), "synchronize fused_quad_packed");

    std::vector<std::byte> actual_bytes(output_bytes);
    require_cuda(
        cudaMemcpy(
            actual_bytes.data(),
            device.actual_base + output_offset,
            output_bytes,
            cudaMemcpyDeviceToHost
        ),
        "download fused output"
    );
    for (int y = 0; y < output_height; ++y) {
        const auto* actual_row = reinterpret_cast<const Bgr16Pixel*>(
            actual_bytes.data() + static_cast<std::size_t>(y) * output_stride
        );
        for (int x = 0; x < output_width; ++x) {
            const Bgr16Pixel wanted =
                expected[static_cast<std::size_t>(y) * output_width + x];
            const Bgr16Pixel observed = actual_row[x];
            if (std::memcmp(&wanted, &observed, sizeof(Bgr16Pixel)) != 0) {
                throw std::runtime_error(
                    std::string(raw_case.name) + " crop=" +
                    std::to_string(crop_x) + "," + std::to_string(crop_y) +
                    " size=" + std::to_string(output_width) + "x" +
                    std::to_string(output_height) + " mismatch at " +
                    std::to_string(x) + "," + std::to_string(y) +
                    " expected=" + std::to_string(wanted.b) + "," +
                    std::to_string(wanted.g) + "," +
                    std::to_string(wanted.r) + " actual=" +
                    std::to_string(observed.b) + "," +
                    std::to_string(observed.g) + "," +
                    std::to_string(observed.r)
                );
            }
        }
        const std::size_t pixel_bytes =
            static_cast<std::size_t>(output_width) * sizeof(Bgr16Pixel);
        for (std::size_t byte = pixel_bytes; byte < output_stride; ++byte) {
            if (actual_bytes[
                    static_cast<std::size_t>(y) * output_stride + byte
                ] != std::byte{0xA5}) {
                throw std::runtime_error("fused output padding was overwritten");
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
        constexpr std::array<std::array<int, 2>, 4> sizes = {
            std::array<int, 2>{1, 1},
            std::array<int, 2>{2, 2},
            std::array<int, 2>{3, 3},
            std::array<int, 2>{97, 65}
        };

        std::size_t cases = 0;
        for (const BayerPattern pattern : patterns) {
            for (const RawCase& raw_case : raw_cases) {
                for (const auto& crop : crops) {
                    for (const auto& size : sizes) {
                        run_case(
                            pattern,
                            raw_case,
                            crop[0],
                            crop[1],
                            size[0],
                            size[1],
                            CcmMode::Disabled,
                            false,
                            (cases & 1U) != 0U
                        );
                        ++cases;
                    }
                }
            }
        }

        constexpr std::array<CcmMode, 3> ccm_modes = {
            CcmMode::Float3x3,
            CcmMode::Q12Int32,
            CcmMode::Q12Int64
        };
        for (const BayerPattern pattern : patterns) {
            for (const auto& crop : crops) {
                for (const CcmMode ccm_mode : ccm_modes) {
                    run_case(
                        pattern,
                        raw_cases[0],
                        crop[0],
                        crop[1],
                        97,
                        65,
                        ccm_mode,
                        true,
                        (cases & 1U) != 0U
                    );
                    ++cases;
                }
            }
        }

        run_case(
            BayerPattern::GRBG,
            raw_cases[0],
            0,
            0,
            97,
            65,
            CcmMode::Float3x3,
            true,
            false,
            true
        );
        ++cases;

        run_case(
            BayerPattern::GRBG,
            raw_cases[0],
            0,
            0,
            1600,
            900,
            CcmMode::Float3x3,
            true,
            false
        );
        ++cases;

        std::cout << "final StageMask/packed exactness passed: " << cases
                  << " cases, RAW10/12/16, MSB/LSB, patterns, crops, "
                     "borders/interior, packed fallback and all stages\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "fused_quad_packed exactness failed: "
                  << error.what() << '\n';
        return 1;
    }
}
