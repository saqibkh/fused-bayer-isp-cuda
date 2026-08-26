#include "fused_bayer_isp/fused_pipeline.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace fused_bayer_isp {
namespace {

// Ported from the authorized camera-pipeline fused_quad_packed candidate and
// adapted to the standalone, sensor-independent API in fused_pipeline.hpp.

constexpr int kRed = 0;
constexpr int kGreen = 1;
constexpr int kBlue = 2;

struct FusedParams {
    int crop_x;
    int crop_y;
    int output_width;
    int output_height;
    int decode_shift;
    uint16_t decode_mask;
    uint16_t clip;
    float black_level;
    int use_bad_pixel;
    float bad_pixel_threshold;
    int use_lsc;
    int use_white_balance;
    float white_balance_2x2[4];
    int use_chroma_denoise;
    int chroma_strength_q8;
    int chroma_luma_threshold;
    int chroma_int32_safe;
    int ccm_mode;
    float ccm_float[9];
    int32_t ccm_q12[9];
};

enum FusedStage : unsigned int {
    kStageBadPixel = 1U << 0,
    kStageLsc = 1U << 1,
    kStageWhiteBalance = 1U << 2,
    kStageChroma = 1U << 3,
    kStageCcmFloat = 1U << 4
};

constexpr unsigned int kDynamicStages = 0U;
constexpr unsigned int kProductionStages =
    kStageBadPixel | kStageLsc | kStageWhiteBalance |
    kStageChroma | kStageCcmFloat;

template <int Pattern>
__device__ __forceinline__ int color_at(int x, int y) {
    constexpr int patterns[4][4] = {
        {kRed, kGreen, kGreen, kBlue},
        {kGreen, kRed, kBlue, kGreen},
        {kGreen, kBlue, kRed, kGreen},
        {kBlue, kGreen, kGreen, kRed}
    };
    return patterns[Pattern][((y & 1) << 1) | (x & 1)];
}

__device__ __forceinline__ int reflect_101(int coordinate, int length) {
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

__device__ __forceinline__ uint16_t quantize(float value, uint16_t clip) {
    if (!(value > 0.0F)) {
        return 0;
    }
    if (value >= static_cast<float>(clip)) {
        return clip;
    }
    return static_cast<uint16_t>(__float2uint_rn(value));
}

template <int Pattern>
__device__ __forceinline__ Bgr16Pixel interpolate(
    float c,
    float n,
    float s,
    float w,
    float e,
    float n2,
    float s2,
    float w2,
    float e2,
    float nw,
    float ne,
    float sw,
    float se,
    int x,
    int y,
    uint16_t clip
) {
    const float axial2 = n2 + s2 + w2 + e2;
    const float diagonal = nw + ne + sw + se;
    const float green_at_color =
        (4.0F * c - axial2 + 2.0F * (n + s + w + e)) * 0.125F;
    const float opposite_at_color =
        (6.0F * c - 1.5F * axial2 + 2.0F * diagonal) * 0.125F;
    const float horizontal_at_green =
        (5.0F * c - w2 - e2 - diagonal +
         0.5F * (n2 + s2) + 4.0F * (w + e)) *
        0.125F;
    const float vertical_at_green =
        (5.0F * c - n2 - s2 - diagonal +
         0.5F * (w2 + e2) + 4.0F * (n + s)) *
        0.125F;

    float red = 0.0F;
    float green = 0.0F;
    float blue = 0.0F;
    const int center_color = color_at<Pattern>(x, y);
    if (center_color == kRed) {
        red = c;
        green = green_at_color;
        blue = opposite_at_color;
    } else if (center_color == kBlue) {
        red = opposite_at_color;
        green = green_at_color;
        blue = c;
    } else {
        green = c;
        if (color_at<Pattern>(x + 1, y) == kRed) {
            red = horizontal_at_green;
            blue = vertical_at_green;
        } else {
            red = vertical_at_green;
            blue = horizontal_at_green;
        }
    }

    return Bgr16Pixel{
        quantize(blue, clip),
        quantize(green, clip),
        quantize(red, clip)
    };
}

__device__ __forceinline__ void store_pixel(
    Bgr16DeviceView output,
    int x,
    int y,
    Bgr16Pixel value
) {
    auto* row = reinterpret_cast<Bgr16Pixel*>(
        reinterpret_cast<std::byte*>(output.data) +
        static_cast<std::size_t>(y) * output.stride_bytes
    );
    row[x] = value;
}

__device__ __forceinline__ uint16_t decode_at(
    Raw16DeviceView input,
    int x,
    int y,
    const FusedParams& parameters
) {
    const auto* row = reinterpret_cast<const uint16_t*>(
        input.data + static_cast<std::size_t>(y) * input.stride_bytes
    );
    return static_cast<uint16_t>(
        (row[x] >> parameters.decode_shift) & parameters.decode_mask
    );
}

template <unsigned int Stages = kDynamicStages>
__device__ __forceinline__ float calibrate_f32_at(
    Raw16DeviceView input,
    F32DeviceView lsc_gain,
    int output_x,
    int output_y,
    const FusedParams& parameters
) {
    const int source_x = parameters.crop_x + output_x;
    const int source_y = parameters.crop_y + output_y;
    uint16_t decoded = decode_at(input, source_x, source_y, parameters);

    if (((Stages & kStageBadPixel) != 0U ||
         (Stages == kDynamicStages && parameters.use_bad_pixel != 0)) &&
        output_x >= 2 && output_x < parameters.output_width - 2 &&
        output_y >= 2 && output_y < parameters.output_height - 2) {
        const uint16_t a = decode_at(input, source_x - 2, source_y, parameters);
        const uint16_t b = decode_at(input, source_x + 2, source_y, parameters);
        const uint16_t c = decode_at(input, source_x, source_y - 2, parameters);
        const uint16_t d = decode_at(input, source_x, source_y + 2, parameters);
        const float value = static_cast<float>(decoded);
        const float threshold = parameters.bad_pixel_threshold;
        if ((value > a + threshold && value > b + threshold &&
             value > c + threshold && value > d + threshold) ||
            (value + threshold < a && value + threshold < b &&
             value + threshold < c && value + threshold < d)) {
            decoded = static_cast<uint16_t>(
                (static_cast<uint32_t>(a) + b + c + d + 2U) >> 2
            );
        }
    }

    float value = static_cast<float>(decoded) - parameters.black_level;
    if (value < 0.0F) {
        value = 0.0F;
    }
    if constexpr ((Stages & kStageLsc) != 0U) {
        const auto* gain_row = reinterpret_cast<const float*>(
            reinterpret_cast<const std::byte*>(lsc_gain.data) +
            static_cast<std::size_t>(source_y) * lsc_gain.stride_bytes
        );
        value *= gain_row[source_x];
    } else if constexpr (Stages == kDynamicStages) {
        if (parameters.use_lsc != 0) {
            const auto* gain_row = reinterpret_cast<const float*>(
                reinterpret_cast<const std::byte*>(lsc_gain.data) +
                static_cast<std::size_t>(source_y) * lsc_gain.stride_bytes
            );
            value *= gain_row[source_x];
        }
    }
    if constexpr ((Stages & kStageWhiteBalance) != 0U) {
        const int wb_index = ((output_y & 1) << 1) | (output_x & 1);
        value *= parameters.white_balance_2x2[wb_index];
    } else if constexpr (Stages == kDynamicStages) {
        if (parameters.use_white_balance != 0) {
            const int wb_index = ((output_y & 1) << 1) | (output_x & 1);
            value *= parameters.white_balance_2x2[wb_index];
        }
    }
    return value;
}

__device__ __forceinline__ int rounded_divide(int64_t value, int divisor) {
    return value >= 0
        ? static_cast<int>((value + divisor / 2) / divisor)
        : -static_cast<int>((-value + divisor / 2) / divisor);
}

__device__ __forceinline__ int bgr_luma(Bgr16Pixel pixel) {
    return (
        29 * static_cast<int>(pixel.b) +
        150 * static_cast<int>(pixel.g) +
        77 * static_cast<int>(pixel.r) + 128
    ) >> 8;
}

__device__ __forceinline__ uint16_t clamp_u16(int value) {
    return static_cast<uint16_t>(
        value < 0 ? 0 : (value > 65535 ? 65535 : value)
    );
}

__device__ __forceinline__ uint16_t clamp_ccm_float(float value) {
    if (value <= 0.0F) {
        return 0;
    }
    if (value >= 65535.0F) {
        return 65535;
    }
    return static_cast<uint16_t>(value + 0.5F);
}

template <typename Integer>
__device__ __forceinline__ uint16_t clamp_ccm_q12(Integer value) {
    if (value <= 0) {
        return 0;
    }
    const Integer rounded = (value + static_cast<Integer>(2048)) >> 12;
    return static_cast<uint16_t>(rounded < 65535 ? rounded : 65535);
}

__device__ __forceinline__ Bgr16Pixel apply_float_ccm_exact(
    Bgr16Pixel source,
    const FusedParams& parameters
) {
    const float blue = source.b;
    const float green = source.g;
    const float red = source.r;

    float corrected_red = __fmul_rn(parameters.ccm_float[0], red);
    corrected_red = __fmaf_rn(
        parameters.ccm_float[1], green, corrected_red
    );
    corrected_red = __fmaf_rn(
        parameters.ccm_float[2], blue, corrected_red
    );

    float corrected_green = __fmul_rn(parameters.ccm_float[3], red);
    corrected_green = __fmaf_rn(
        parameters.ccm_float[4], green, corrected_green
    );
    corrected_green = __fmaf_rn(
        parameters.ccm_float[5], blue, corrected_green
    );

    float corrected_blue = __fmul_rn(parameters.ccm_float[6], red);
    corrected_blue = __fmaf_rn(
        parameters.ccm_float[7], green, corrected_blue
    );
    corrected_blue = __fmaf_rn(
        parameters.ccm_float[8], blue, corrected_blue
    );

    return Bgr16Pixel{
        clamp_ccm_float(corrected_blue),
        clamp_ccm_float(corrected_green),
        clamp_ccm_float(corrected_red)
    };
}

template <unsigned int Stages>
__device__ __forceinline__ Bgr16Pixel apply_ccm(
    Bgr16Pixel source,
    const FusedParams& parameters
) {
    if constexpr (Stages == kProductionStages) {
        return apply_float_ccm_exact(source, parameters);
    }
    if (parameters.ccm_mode == static_cast<int>(CcmMode::Disabled)) {
        return source;
    }
    if (parameters.ccm_mode == static_cast<int>(CcmMode::Float3x3)) {
        return apply_float_ccm_exact(source, parameters);
    }

    if (parameters.ccm_mode == static_cast<int>(CcmMode::Q12Int32)) {
        const int32_t blue = source.b;
        const int32_t green = source.g;
        const int32_t red = source.r;
        const int32_t corrected_red =
            parameters.ccm_q12[0] * red +
            parameters.ccm_q12[1] * green +
            parameters.ccm_q12[2] * blue;
        const int32_t corrected_green =
            parameters.ccm_q12[3] * red +
            parameters.ccm_q12[4] * green +
            parameters.ccm_q12[5] * blue;
        const int32_t corrected_blue =
            parameters.ccm_q12[6] * red +
            parameters.ccm_q12[7] * green +
            parameters.ccm_q12[8] * blue;
        return Bgr16Pixel{
            clamp_ccm_q12(corrected_blue),
            clamp_ccm_q12(corrected_green),
            clamp_ccm_q12(corrected_red)
        };
    }

    const int64_t blue = source.b;
    const int64_t green = source.g;
    const int64_t red = source.r;
    const int64_t corrected_red =
        static_cast<int64_t>(parameters.ccm_q12[0]) * red +
        static_cast<int64_t>(parameters.ccm_q12[1]) * green +
        static_cast<int64_t>(parameters.ccm_q12[2]) * blue;
    const int64_t corrected_green =
        static_cast<int64_t>(parameters.ccm_q12[3]) * red +
        static_cast<int64_t>(parameters.ccm_q12[4]) * green +
        static_cast<int64_t>(parameters.ccm_q12[5]) * blue;
    const int64_t corrected_blue =
        static_cast<int64_t>(parameters.ccm_q12[6]) * red +
        static_cast<int64_t>(parameters.ccm_q12[7]) * green +
        static_cast<int64_t>(parameters.ccm_q12[8]) * blue;
    return Bgr16Pixel{
        clamp_ccm_q12(corrected_blue),
        clamp_ccm_q12(corrected_green),
        clamp_ccm_q12(corrected_red)
    };
}

template <typename Accumulator>
__device__ __forceinline__ void denoise_quad_accumulator(
    Bgr16Pixel (&pixels)[4],
    const FusedParams& parameters
) {
    int lumas[4];
    int cb[4];
    int cr[4];
    Accumulator luma_sum = 0;
    Accumulator cb_sum = 0;
    Accumulator cr_sum = 0;
#pragma unroll
    for (int index = 0; index < 4; ++index) {
        lumas[index] = bgr_luma(pixels[index]);
        cb[index] = static_cast<int>(pixels[index].b) - pixels[index].g;
        cr[index] = static_cast<int>(pixels[index].r) - pixels[index].g;
        luma_sum += lumas[index];
        cb_sum += cb[index];
        cr_sum += cr[index];
    }

    const int average_luma = rounded_divide(luma_sum, 4);
    const int average_cb = rounded_divide(cb_sum, 4);
    const int average_cr = rounded_divide(cr_sum, 4);
#pragma unroll
    for (int index = 0; index < 4; ++index) {
        if (abs(lumas[index] - average_luma) >
            parameters.chroma_luma_threshold) {
            continue;
        }
        const int filtered_cb = cb[index] + rounded_divide(
            static_cast<Accumulator>(average_cb - cb[index]) *
                parameters.chroma_strength_q8,
            256
        );
        const int filtered_cr = cr[index] + rounded_divide(
            static_cast<Accumulator>(average_cr - cr[index]) *
                parameters.chroma_strength_q8,
            256
        );
        pixels[index].b = clamp_u16(
            static_cast<int>(pixels[index].g) + filtered_cb
        );
        pixels[index].r = clamp_u16(
            static_cast<int>(pixels[index].g) + filtered_cr
        );
    }
}

template <unsigned int Stages>
__device__ __forceinline__ void denoise_quad(
    Bgr16Pixel (&pixels)[4],
    const FusedParams& parameters
) {
    if constexpr (Stages == kProductionStages) {
        denoise_quad_accumulator<int32_t>(pixels, parameters);
        return;
    }
    if (parameters.use_chroma_denoise == 0) {
        return;
    }
    if (parameters.chroma_int32_safe != 0) {
        denoise_quad_accumulator<int32_t>(pixels, parameters);
    } else {
        denoise_quad_accumulator<int64_t>(pixels, parameters);
    }
}

__device__ __forceinline__ void store_pair_packed(
    Bgr16DeviceView output,
    int x,
    int y,
    Bgr16Pixel first,
    Bgr16Pixel second
) {
    auto* address = reinterpret_cast<std::byte*>(output.data) +
        static_cast<std::size_t>(y) * output.stride_bytes +
        static_cast<std::size_t>(x) * sizeof(Bgr16Pixel);
    if ((reinterpret_cast<uintptr_t>(address) & 3U) != 0U) {
        store_pixel(output, x, y, first);
        store_pixel(output, x + 1, y, second);
        return;
    }

    auto* words = reinterpret_cast<uint32_t*>(address);
    words[0] = static_cast<uint32_t>(first.b) |
        (static_cast<uint32_t>(first.g) << 16);
    words[1] = static_cast<uint32_t>(first.r) |
        (static_cast<uint32_t>(second.b) << 16);
    words[2] = static_cast<uint32_t>(second.g) |
        (static_cast<uint32_t>(second.r) << 16);
}

template <int Pattern, unsigned int Stages = kDynamicStages>
__global__ void fused_quad_packed_kernel(
    Raw16DeviceView input,
    F32DeviceView lsc_gain,
    Bgr16DeviceView output,
    FusedParams parameters
) {
    constexpr int threads_x = 16;
    constexpr int threads_y = 8;
    constexpr int output_tile_width = threads_x * 2;
    constexpr int output_tile_height = threads_y * 2;
    constexpr int raw_halo = 4;
    constexpr int calibrated_halo = 2;
    constexpr int raw_width = output_tile_width + 2 * raw_halo;
    constexpr int raw_height = output_tile_height + 2 * raw_halo;
    constexpr int calibrated_width =
        output_tile_width + 2 * calibrated_halo;
    constexpr int calibrated_height =
        output_tile_height + 2 * calibrated_halo;

    __shared__ uint16_t raw_tile[raw_height][raw_width];
    __shared__ float lsc_tile[calibrated_height][calibrated_width];
    __shared__ float calibrated_tile[calibrated_height][calibrated_width];

    const int block_x = static_cast<int>(blockIdx.x) * output_tile_width;
    const int block_y = static_cast<int>(blockIdx.y) * output_tile_height;
    const int linear_thread =
        static_cast<int>(threadIdx.y) * threads_x +
        static_cast<int>(threadIdx.x);
    constexpr int thread_count = threads_x * threads_y;

    const bool interior =
        block_x >= raw_halo && block_y >= raw_halo &&
        block_x + output_tile_width + raw_halo - 1 <
            parameters.output_width &&
        block_y + output_tile_height + raw_halo - 1 <
            parameters.output_height;

    if (interior) {
        constexpr int raw_pairs_per_row = raw_width / 2;
        constexpr int raw_pairs = raw_pairs_per_row * raw_height;
        for (int pair = linear_thread; pair < raw_pairs;
             pair += thread_count) {
            const int tile_y = pair / raw_pairs_per_row;
            const int tile_x = (pair % raw_pairs_per_row) * 2;
            const int source_x =
                parameters.crop_x + block_x + tile_x - raw_halo;
            const int source_y =
                parameters.crop_y + block_y + tile_y - raw_halo;
            const auto* source_row = reinterpret_cast<const uint16_t*>(
                input.data +
                static_cast<std::size_t>(source_y) * input.stride_bytes
            );
            raw_tile[tile_y][tile_x] = static_cast<uint16_t>(
                (source_row[source_x] >> parameters.decode_shift) &
                parameters.decode_mask
            );
            raw_tile[tile_y][tile_x + 1] = static_cast<uint16_t>(
                (source_row[source_x + 1] >> parameters.decode_shift) &
                parameters.decode_mask
            );
        }

        if constexpr ((Stages & kStageLsc) != 0U) {
            constexpr int lsc_elements =
                calibrated_width * calibrated_height;
            for (int index = linear_thread; index < lsc_elements;
                 index += thread_count) {
                const int tile_x = index % calibrated_width;
                const int tile_y = index / calibrated_width;
                const int source_x = parameters.crop_x + block_x +
                    tile_x - calibrated_halo;
                const int source_y = parameters.crop_y + block_y +
                    tile_y - calibrated_halo;
                const auto* source_row = reinterpret_cast<const float*>(
                    reinterpret_cast<const std::byte*>(lsc_gain.data) +
                    static_cast<std::size_t>(source_y) * lsc_gain.stride_bytes
                );
                lsc_tile[tile_y][tile_x] = source_row[source_x];
            }
        } else if constexpr (Stages == kDynamicStages) {
            if (parameters.use_lsc != 0) {
                constexpr int lsc_elements =
                    calibrated_width * calibrated_height;
                for (int index = linear_thread; index < lsc_elements;
                     index += thread_count) {
                    const int tile_x = index % calibrated_width;
                    const int tile_y = index / calibrated_width;
                    const int source_x = parameters.crop_x + block_x +
                        tile_x - calibrated_halo;
                    const int source_y = parameters.crop_y + block_y +
                        tile_y - calibrated_halo;
                    const auto* source_row = reinterpret_cast<const float*>(
                        reinterpret_cast<const std::byte*>(lsc_gain.data) +
                        static_cast<std::size_t>(source_y) *
                            lsc_gain.stride_bytes
                    );
                    lsc_tile[tile_y][tile_x] = source_row[source_x];
                }
            }
        }
        __syncthreads();

        constexpr int calibrated_elements =
            calibrated_width * calibrated_height;
        for (int index = linear_thread; index < calibrated_elements;
             index += thread_count) {
            const int tile_x = index % calibrated_width;
            const int tile_y = index / calibrated_width;
            const int raw_x = tile_x + raw_halo - calibrated_halo;
            const int raw_y = tile_y + raw_halo - calibrated_halo;
            uint16_t decoded = raw_tile[raw_y][raw_x];
            const int x = block_x + tile_x - calibrated_halo;
            const int y = block_y + tile_y - calibrated_halo;

            if (((Stages & kStageBadPixel) != 0U ||
                 (Stages == kDynamicStages &&
                  parameters.use_bad_pixel != 0)) &&
                x >= 2 && x < parameters.output_width - 2 &&
                y >= 2 && y < parameters.output_height - 2) {
                const uint16_t a = raw_tile[raw_y][raw_x - 2];
                const uint16_t b = raw_tile[raw_y][raw_x + 2];
                const uint16_t c = raw_tile[raw_y - 2][raw_x];
                const uint16_t d = raw_tile[raw_y + 2][raw_x];
                const float value = static_cast<float>(decoded);
                const float threshold = parameters.bad_pixel_threshold;
                if ((value > a + threshold && value > b + threshold &&
                     value > c + threshold && value > d + threshold) ||
                    (value + threshold < a && value + threshold < b &&
                     value + threshold < c && value + threshold < d)) {
                    decoded = static_cast<uint16_t>(
                        (static_cast<uint32_t>(a) + b + c + d + 2U) >> 2
                    );
                }
            }

            float value = static_cast<float>(decoded) - parameters.black_level;
            if (value < 0.0F) {
                value = 0.0F;
            }
            if constexpr ((Stages & kStageLsc) != 0U) {
                value *= lsc_tile[tile_y][tile_x];
            } else if constexpr (Stages == kDynamicStages) {
                if (parameters.use_lsc != 0) {
                    value *= lsc_tile[tile_y][tile_x];
                }
            }
            if constexpr ((Stages & kStageWhiteBalance) != 0U) {
                const int wb_index = ((y & 1) << 1) | (x & 1);
                value *= parameters.white_balance_2x2[wb_index];
            } else if constexpr (Stages == kDynamicStages) {
                if (parameters.use_white_balance != 0) {
                    const int wb_index = ((y & 1) << 1) | (x & 1);
                    value *= parameters.white_balance_2x2[wb_index];
                }
            }
            calibrated_tile[tile_y][tile_x] = value;
        }
    } else {
        constexpr int calibrated_elements =
            calibrated_width * calibrated_height;
        for (int index = linear_thread; index < calibrated_elements;
             index += thread_count) {
            const int tile_x = index % calibrated_width;
            const int tile_y = index / calibrated_width;
            const int x = reflect_101(
                block_x + tile_x - calibrated_halo,
                parameters.output_width
            );
            const int y = reflect_101(
                block_y + tile_y - calibrated_halo,
                parameters.output_height
            );
            calibrated_tile[tile_y][tile_x] = calibrate_f32_at<Stages>(
                input, lsc_gain, x, y, parameters
            );
        }
    }
    __syncthreads();

    const int base_x = block_x + static_cast<int>(threadIdx.x) * 2;
    const int base_y = block_y + static_cast<int>(threadIdx.y) * 2;
    Bgr16Pixel pixels[4]{};
    bool valid[4]{};
#pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const int index = dy * 2 + dx;
            const int x = base_x + dx;
            const int y = base_y + dy;
            valid[index] = x < parameters.output_width &&
                y < parameters.output_height;
            if (!valid[index]) {
                continue;
            }

            const int tile_x =
                static_cast<int>(threadIdx.x) * 2 + dx + calibrated_halo;
            const int tile_y =
                static_cast<int>(threadIdx.y) * 2 + dy + calibrated_halo;
            pixels[index] = interpolate<Pattern>(
                calibrated_tile[tile_y][tile_x],
                calibrated_tile[tile_y - 1][tile_x],
                calibrated_tile[tile_y + 1][tile_x],
                calibrated_tile[tile_y][tile_x - 1],
                calibrated_tile[tile_y][tile_x + 1],
                calibrated_tile[tile_y - 2][tile_x],
                calibrated_tile[tile_y + 2][tile_x],
                calibrated_tile[tile_y][tile_x - 2],
                calibrated_tile[tile_y][tile_x + 2],
                calibrated_tile[tile_y - 1][tile_x - 1],
                calibrated_tile[tile_y - 1][tile_x + 1],
                calibrated_tile[tile_y + 1][tile_x - 1],
                calibrated_tile[tile_y + 1][tile_x + 1],
                x,
                y,
                parameters.clip
            );
        }
    }

    if (valid[0] && valid[1] && valid[2] && valid[3]) {
        denoise_quad<Stages>(pixels, parameters);
    }
#pragma unroll
    for (int index = 0; index < 4; ++index) {
        if (valid[index]) {
            pixels[index] = apply_ccm<Stages>(pixels[index], parameters);
        }
    }

    if (valid[0] && valid[1]) {
        store_pair_packed(output, base_x, base_y, pixels[0], pixels[1]);
    } else if (valid[0]) {
        store_pixel(output, base_x, base_y, pixels[0]);
    }
    if (valid[2] && valid[3]) {
        store_pair_packed(output, base_x, base_y + 1, pixels[2], pixels[3]);
    } else if (valid[2]) {
        store_pixel(output, base_x, base_y + 1, pixels[2]);
    }
}

int host_color_at(BayerPattern pattern, int x, int y) {
    constexpr int patterns[4][4] = {
        {kRed, kGreen, kGreen, kBlue},
        {kGreen, kRed, kBlue, kGreen},
        {kGreen, kBlue, kRed, kGreen},
        {kBlue, kGreen, kGreen, kRed}
    };
    return patterns[static_cast<int>(pattern)][((y & 1) << 1) | (x & 1)];
}

BayerPattern shifted_pattern(BayerPattern sensor_pattern, int crop_x, int crop_y) {
    const int colors[4] = {
        host_color_at(sensor_pattern, crop_x, crop_y),
        host_color_at(sensor_pattern, crop_x + 1, crop_y),
        host_color_at(sensor_pattern, crop_x, crop_y + 1),
        host_color_at(sensor_pattern, crop_x + 1, crop_y + 1)
    };
    if (colors[0] == kRed) return BayerPattern::RGGB;
    if (colors[0] == kBlue) return BayerPattern::BGGR;
    return colors[1] == kRed ? BayerPattern::GRBG : BayerPattern::GBRG;
}

bool float_identity(const std::array<float, 9>& matrix) {
    constexpr std::array<float, 9> identity = {
        1.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 1.0F
    };
    return matrix == identity;
}

bool q12_identity(const std::array<int32_t, 9>& matrix) {
    constexpr std::array<int32_t, 9> identity = {
        4096, 0, 0,
        0, 4096, 0,
        0, 0, 4096
    };
    return matrix == identity;
}

bool q12_int32_safe(const std::array<int32_t, 9>& matrix) {
    for (int row = 0; row < 3; ++row) {
        int64_t bound = 0;
        for (int column = 0; column < 3; ++column) {
            const int64_t coefficient = matrix[static_cast<std::size_t>(
                row * 3 + column
            )];
            bound += (coefficient < 0 ? -coefficient : coefficient) * 65535;
        }
        if (bound > std::numeric_limits<int32_t>::max()) {
            return false;
        }
    }
    return true;
}

template <int Pattern, unsigned int Stages = kDynamicStages>
cudaError_t launch(
    Raw16DeviceView input,
    F32DeviceView lsc_gain,
    Bgr16DeviceView output,
    const FusedParams& parameters,
    cudaStream_t stream
) {
    constexpr dim3 threads(16, 8);
    const dim3 blocks(
        static_cast<unsigned int>((output.width + 31) / 32),
        static_cast<unsigned int>((output.height + 15) / 16)
    );
    fused_quad_packed_kernel<Pattern, Stages><<<blocks, threads, 0, stream>>>(
        input, lsc_gain, output, parameters
    );
    return cudaGetLastError();
}

}  // namespace

cudaError_t fused_quad_packed(
    Raw16DeviceView input,
    F32DeviceView lsc_gain,
    Bgr16DeviceView output,
    const FusedPipelineConfig& config,
    cudaStream_t stream
) {
    if (input.data == nullptr || output.data == nullptr ||
        input.width <= 0 || input.height <= 0 ||
        output.width <= 0 || output.height <= 0 ||
        input.stride_bytes < static_cast<std::size_t>(input.width) * 2U ||
        output.stride_bytes <
            static_cast<std::size_t>(output.width) * sizeof(Bgr16Pixel) ||
        config.crop_x < 0 || config.crop_y < 0 ||
        static_cast<int64_t>(config.crop_x) + output.width > input.width ||
        static_cast<int64_t>(config.crop_y) + output.height > input.height ||
        !std::isfinite(config.black_level) || config.black_level < 0.0F ||
        !std::isfinite(config.bad_pixel_threshold) ||
        config.bad_pixel_threshold < 0.0F ||
        config.chroma_strength_q8 < 0 ||
        config.chroma_luma_threshold < 0) {
        return cudaErrorInvalidValue;
    }
    if (config.lsc_enabled &&
        (lsc_gain.data == nullptr || lsc_gain.width != input.width ||
         lsc_gain.height != input.height ||
         lsc_gain.stride_bytes <
             static_cast<std::size_t>(input.width) * sizeof(float))) {
        return cudaErrorInvalidValue;
    }
    for (float gain : config.white_balance_rgb) {
        if (!std::isfinite(gain) || gain <= 0.0F) {
            return cudaErrorInvalidValue;
        }
    }
    if (config.ccm.mode == CcmMode::Float3x3) {
        for (float coefficient : config.ccm.float_matrix) {
            if (!std::isfinite(coefficient)) {
                return cudaErrorInvalidValue;
            }
        }
    }
    if (config.ccm.mode == CcmMode::Q12Int32 &&
        !q12_int32_safe(config.ccm.q12_matrix)) {
        return cudaErrorInvalidValue;
    }

    FusedParams parameters{};
    parameters.crop_x = config.crop_x;
    parameters.crop_y = config.crop_y;
    parameters.output_width = output.width;
    parameters.output_height = output.height;
    switch (config.bit_depth) {
    case RawBitDepth::Raw10:
        parameters.decode_mask = 0x03FF;
        parameters.decode_shift =
            config.alignment == RawAlignment::MsbAligned ? 6 : 0;
        break;
    case RawBitDepth::Raw12:
        parameters.decode_mask = 0x0FFF;
        parameters.decode_shift =
            config.alignment == RawAlignment::MsbAligned ? 4 : 0;
        break;
    case RawBitDepth::Raw16:
        parameters.decode_mask = 0xFFFF;
        parameters.decode_shift = 0;
        break;
    }
    parameters.clip = parameters.decode_mask;
    parameters.black_level = config.black_level;
    parameters.use_bad_pixel = config.bad_pixel_enabled ? 1 : 0;
    parameters.bad_pixel_threshold = config.bad_pixel_threshold;
    parameters.use_lsc = config.lsc_enabled ? 1 : 0;
    parameters.use_white_balance = config.white_balance_enabled ? 1 : 0;
    parameters.use_chroma_denoise = config.chroma_enabled ? 1 : 0;
    parameters.chroma_strength_q8 = config.chroma_strength_q8;
    parameters.chroma_luma_threshold = config.chroma_luma_threshold;
    parameters.chroma_int32_safe =
        config.chroma_strength_q8 <= 256 &&
        config.chroma_luma_threshold <= 65535 ? 1 : 0;

    const BayerPattern output_pattern = shifted_pattern(
        config.sensor_pattern, config.crop_x, config.crop_y
    );
    for (int index = 0; index < 4; ++index) {
        const int color = host_color_at(
            output_pattern, index & 1, (index >> 1) & 1
        );
        parameters.white_balance_2x2[index] =
            config.white_balance_rgb[static_cast<std::size_t>(color)];
    }

    CcmMode ccm_mode = config.ccm.mode;
    if ((ccm_mode == CcmMode::Float3x3 &&
         float_identity(config.ccm.float_matrix)) ||
        ((ccm_mode == CcmMode::Q12Int32 ||
          ccm_mode == CcmMode::Q12Int64) &&
         q12_identity(config.ccm.q12_matrix))) {
        ccm_mode = CcmMode::Disabled;
    }
    parameters.ccm_mode = static_cast<int>(ccm_mode);
    for (int index = 0; index < 9; ++index) {
        parameters.ccm_float[index] =
            config.ccm.float_matrix[static_cast<std::size_t>(index)];
        parameters.ccm_q12[index] =
            config.ccm.q12_matrix[static_cast<std::size_t>(index)];
    }

    const bool production_stages =
        config.bad_pixel_enabled && config.lsc_enabled &&
        config.white_balance_enabled && config.chroma_enabled &&
        parameters.chroma_int32_safe != 0 &&
        ccm_mode == CcmMode::Float3x3;

    switch (output_pattern) {
    case BayerPattern::RGGB:
        return production_stages
            ? launch<0, kProductionStages>(
                input, lsc_gain, output, parameters, stream
            )
            : launch<0>(input, lsc_gain, output, parameters, stream);
    case BayerPattern::GRBG:
        return production_stages
            ? launch<1, kProductionStages>(
                input, lsc_gain, output, parameters, stream
            )
            : launch<1>(input, lsc_gain, output, parameters, stream);
    case BayerPattern::GBRG:
        return production_stages
            ? launch<2, kProductionStages>(
                input, lsc_gain, output, parameters, stream
            )
            : launch<2>(input, lsc_gain, output, parameters, stream);
    case BayerPattern::BGGR:
        return production_stages
            ? launch<3, kProductionStages>(
                input, lsc_gain, output, parameters, stream
            )
            : launch<3>(input, lsc_gain, output, parameters, stream);
    }
    return cudaErrorInvalidValue;
}

}  // namespace fused_bayer_isp
