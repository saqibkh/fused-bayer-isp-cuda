# Final StageMask experiment results

This directory preserves the sensor-independent results that led to selecting
the final `sass_stage_mask` implementation. The measurements were made in the
source optimization worktree at commit
`f201056c91436f65be72618fd4054e71a1bda645` on 2026-08-25. Camera files, real
RAW input, calibration values, and application code are intentionally not
redistributed here.

The implementation in this repository was adapted to a standalone API. The
historical latency comparison therefore documents the selection decision; it
is not a fresh benchmark of this repository. The standalone exactness and
PTXAS checks below were rerun after the port.

## Test platform

- NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super
- SM87, four active GPU TPCs
- CUDA 12.6, driver 540.4.0
- MAXN_SUPER power mode
- locked run: GPU 1,020 MHz, EMC 3,199 MHz, CPU 1,728 MHz
- unlocked run: normal DVFS

## Pipeline and protocol

The measured full-ISP order was:

```text
RAW decode -> BPC -> fractional BLC -> LSC -> Bayer WB -> Malvar
-> BGR16 quantization -> 2x2 chroma denoise -> float CCM
```

The final comparison used a 1600x900 frame at a 120 FPS pace, 30 warmups per
block, three ABBA repeats, and 1,080 samples for both candidate and paired
reference in each clock state. CUDA-event and synchronized host wall-clock
distributions were recorded. The retention gate required at least 3% CUDA-event
full-ISP p95 improvement over `fused_quad_packed`.

## Final ABBA result

### Unlocked clocks

| Timer | Variant | avg ms | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---:|---:|---:|---:|---:|
| CUDA event | `fused_quad_packed` | 1.949655 | 1.948384 | 1.960706 | 1.964775 | 1.967424 |
| CUDA event | `sass_stage_mask` | 1.876234 | 1.874992 | 1.886370 | 1.891222 | 1.895680 |
| Wall clock | `fused_quad_packed` | 1.966704 | 1.964554 | 1.985472 | 1.992203 | 1.998988 |
| Wall clock | `sass_stage_mask` | 1.893311 | 1.891336 | 1.911500 | 1.918692 | 1.928649 |

CUDA-event p95 improved 3.79%; p99 improved 3.74%.

### Locked GPU/EMC clocks

| Timer | Variant | avg ms | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---:|---:|---:|---:|---:|
| CUDA event | `fused_quad_packed` | 0.595956 | 0.595184 | 0.601922 | 0.603951 | 0.618528 |
| CUDA event | `sass_stage_mask` | 0.574272 | 0.573344 | 0.580354 | 0.582292 | 0.615456 |
| Wall clock | `fused_quad_packed` | 0.604852 | 0.603254 | 0.615705 | 0.621495 | 0.665880 |
| Wall clock | `sass_stage_mask` | 0.583145 | 0.581462 | 0.594556 | 0.598660 | 0.626520 |

CUDA-event p95 improved 3.58%; p99 improved 3.59%.

## Earlier fused-quad selection

Before StageMask specialization, `fused_quad_packed` was selected from five
quad layouts against the older `fused_calibration + chroma + CCM` chain.
Each point used 480 candidate and 480 paired-reference samples in ABBA order.

| Clock state | candidate p50/p95/p99 ms | reference p95/p99 ms | p95/p99 gain |
|---|---:|---:|---:|
| unlocked | 2.019 / 2.030 / 2.036 | 4.291 / 4.297 | 52.69% / 52.62% |
| locked | 0.613 / 0.614 / 0.616 | 1.397 / 1.399 | 56.03% / 56.01% |

These larger gains include removal of intermediate calibrated-F32 traffic and
fusion of stages, while the final 3.6-3.8% comparison isolates the additional
StageMask/int32 optimization against `fused_quad_packed`.

## SASS and Nsight Compute

| Metric | `fused_quad_packed` | `sass_stage_mask` |
|---|---:|---:|
| static instructions | 1,912 | 1,400 |
| `IMAD` | 197 | 108 |
| `IADD3` | 118 | 81 |
| `IMAD.IADD` | 77 | 47 |
| `IMAD.WIDE.U32` | 62 | 18 |
| `BRA` | 45 | 33 |
| NCU dynamic instructions | 16,327,139 | 15,362,458 |
| achieved occupancy | 97.69% | 81.45% |
| L1 hit rate | 52.71% | 53.66% |
| L2 hit rate | 69.53% | 68.74% |

Static instruction count fell 26.8%. The retained source kernel used 47
registers/thread, 7,680 bytes shared memory, and zero spill loads/stores. The
lower instruction and dependency cost outweighed the occupancy reduction.

## Standalone-port validation

The port in this repository currently passes 370 byte-exact cases covering all
four Bayer patterns, five RAW encodings, four crop parities, tiny/border/interior
images, a 1600x900 interior case, packed-store alignment fallback, optional
stages, float/Q12 CCM, and forced int64 chroma fallback.

An SM87 PTXAS verbose build reports:

- final StageMask specialization: 47 registers/thread, 7,680 bytes shared,
  zero spill loads/stores;
- exact dynamic fallback: 46 registers/thread, 7,680 bytes shared, zero spill
  loads/stores.

The aggregate values are also available in `summary.json` for scripts and
plots. Raw camera input and camera-specific experiment artifacts are excluded.
