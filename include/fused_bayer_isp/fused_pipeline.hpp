#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fused_bayer_isp/malvar.hpp"

namespace fused_bayer_isp {

enum class RawBitDepth {
    Raw10,
    Raw12,
    Raw16
};

enum class RawAlignment {
    LsbAligned,
    MsbAligned
};

enum class CcmMode {
    Disabled,
    Float3x3,
    Q12Int32,
    Q12Int64
};

struct Raw16DeviceView {
    const std::byte* data = nullptr;
    int width = 0;
    int height = 0;
    std::size_t stride_bytes = 0;
};

struct F32DeviceView {
    const float* data = nullptr;
    int width = 0;
    int height = 0;
    std::size_t stride_bytes = 0;
};

struct Bgr16DeviceView {
    Bgr16Pixel* data = nullptr;
    int width = 0;
    int height = 0;
    std::size_t stride_bytes = 0;
};

struct CcmConfig {
    CcmMode mode = CcmMode::Disabled;
    std::array<float, 9> float_matrix = {
        1.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 1.0F
    };
    std::array<int32_t, 9> q12_matrix = {
        4096, 0, 0,
        0, 4096, 0,
        0, 0, 4096
    };
};

struct FusedPipelineConfig {
    BayerPattern sensor_pattern = BayerPattern::RGGB;
    RawBitDepth bit_depth = RawBitDepth::Raw16;
    RawAlignment alignment = RawAlignment::LsbAligned;
    int crop_x = 0;
    int crop_y = 0;

    bool bad_pixel_enabled = false;
    float bad_pixel_threshold = 0.0F;
    float black_level = 0.0F;

    bool lsc_enabled = false;
    bool white_balance_enabled = false;
    std::array<float, 3> white_balance_rgb = {1.0F, 1.0F, 1.0F};

    bool chroma_enabled = false;
    int chroma_strength_q8 = 0;
    int chroma_luma_threshold = 0;

    CcmConfig ccm{};
};

// Final 16x8-thread / 32x16-output fused quad candidate. A fully enabled
// BPC+LSC+WB+chroma+float-CCM configuration selects the compile-time StageMask
// specialization; other valid configurations use the exact dynamic fallback.
// The call is asynchronous with respect to the stream and returns launch status.
cudaError_t fused_quad_packed(
    Raw16DeviceView input,
    F32DeviceView lsc_gain,
    Bgr16DeviceView output,
    const FusedPipelineConfig& config,
    cudaStream_t stream
);

}  // namespace fused_bayer_isp
