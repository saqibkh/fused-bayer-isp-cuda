# fused-bayer-isp-cuda

CUDA Bayer ISP library containing a readable one-pixel Malvar baseline and an
SM87-oriented final fused quad/packed candidate.

## Pipelines

`malvar_naive` consumes calibrated F32 Bayer and emits packed BGR16 using one
CUDA thread per output pixel.

`fused_quad_packed` performs:

```text
RAW10/12/16 decode
→ optional bad-pixel correction
→ fractional black-level subtraction and low clamp
→ optional lens-shading gain
→ optional Bayer white balance
→ Malvar demosaic
→ BGR16 quantization
→ optional 2x2 chroma filtering
→ optional float or Q12 CCM
→ packed BGR16 output
```

The fused candidate uses 16x8 threads to produce a 32x16 output tile. Each
thread computes one 2x2 Bayer quad. Interior blocks stage a four-pixel RAW halo
and a two-pixel calibrated F32 halo in shared memory. Aligned horizontal pixel
pairs use three 32-bit stores; other addresses use exact scalar stores.

When BPC, LSC, white balance, chroma filtering, and float CCM are all enabled,
the public entry point automatically selects the final compile-time StageMask
specialization. Other supported configurations select an exact dynamic fallback.

All configuration is sensor-independent. The repository contains no camera
calibration, real RAW data, device tree, driver, or vendor-confidential data.

## Build and test

The default CUDA target is SM87 and can be overridden at configure time:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUSED_BAYER_ISP_CUDA_ARCHITECTURES=87
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The exactness tests cover the one-pixel reference and the fused candidate over
RAW formats, Bayer patterns, crop parity, tiny/border/interior dimensions,
padded strides, 2-byte/4-byte output alignment, optional stages, and CCM modes.

Historical ABBA latency distributions, SASS/NCU counters, the selection
rationale, and a machine-readable aggregate are preserved in
`experiments/final_stage_mask/`. They exclude camera-specific inputs and are
clearly separated from validation rerun in this standalone repository.

## Provenance

This repository was extracted from my `camera-pipeline` project. I moved the
CUDA Bayer ISP implementation into this standalone repository and adapted it to
use a sensor-independent public API without carrying over camera calibration,
real RAW data, drivers, or vendor-confidential material.

The Malvar formula attribution is recorded in `THIRD_PARTY_NOTICES.md`. This
repository is released under the MIT License.
