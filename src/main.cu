#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

#include "fused_bayer_isp/malvar.hpp"

namespace {

bool check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return true;
    }

    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    return false;
}

}  // namespace

int main() {
    constexpr int width = 5;
    constexpr int height = 5;
    constexpr float input_value = 100.0F;

    std::vector<float> host_input(
        static_cast<std::size_t>(width) * height,
        input_value
    );
    std::vector<fused_bayer_isp::Bgr16Pixel> host_output(
        static_cast<std::size_t>(width) * height
    );

    float* device_input = nullptr;
    fused_bayer_isp::Bgr16Pixel* device_output = nullptr;

    const std::size_t input_bytes = host_input.size() * sizeof(float);
    const std::size_t output_bytes =
        host_output.size() * sizeof(fused_bayer_isp::Bgr16Pixel);

    if (!check_cuda(
            cudaMalloc(reinterpret_cast<void**>(&device_input), input_bytes),
            "cudaMalloc input"
        ) ||
        !check_cuda(
            cudaMalloc(reinterpret_cast<void**>(&device_output), output_bytes),
            "cudaMalloc output"
        ) ||
        !check_cuda(
            cudaMemcpy(
                device_input,
                host_input.data(),
                input_bytes,
                cudaMemcpyHostToDevice
            ),
            "upload input"
        ) ||
        !check_cuda(
            fused_bayer_isp::malvar_naive(
                device_input,
                static_cast<std::size_t>(width) * sizeof(float),
                device_output,
                static_cast<std::size_t>(width) *
                    sizeof(fused_bayer_isp::Bgr16Pixel),
                width,
                height,
                0,
                0,
                fused_bayer_isp::BayerPattern::RGGB,
                1023,
                nullptr
            ),
            "launch malvar_naive"
        ) ||
        !check_cuda(cudaDeviceSynchronize(), "synchronize malvar_naive") ||
        !check_cuda(
            cudaMemcpy(
                host_output.data(),
                device_output,
                output_bytes,
                cudaMemcpyDeviceToHost
            ),
            "download output"
        )) {
        cudaFree(device_output);
        cudaFree(device_input);
        return 1;
    }

    for (const auto& pixel : host_output) {
        if (pixel.b != 100 || pixel.g != 100 || pixel.r != 100) {
            std::cerr << "constant-field check failed\n";
            cudaFree(device_output);
            cudaFree(device_input);
            return 1;
        }
    }

    cudaFree(device_output);
    cudaFree(device_input);

    const auto& center = host_output[
        static_cast<std::size_t>(height / 2) * width + width / 2
    ];
    std::cout << "Malvar constant-field check passed; center BGR = "
              << center.b << ", " << center.g << ", " << center.r << '\n';
    return 0;
}
