# AR vs block diffusion (analytical estimate), R calls per block, no K/V pass

Llama-3.1-8B shape (`hidden=4096`, `layers=32`, `heads=32`, `kv_heads=8`, `intermediate=14336`, `vocab=128256`) on `a100_80GB_1gpu.yaml`.
Workload: batch 1, prompt 512, decode 256. Decode cost is trapezoid-integrated from the first and last sample, same as stock RAPID.
**R calls per block, no K/V pass** (`--no-kv-pass`, `skip_kv_pass: true`): each block is `R = 4` refinement calls and no further call, which assumes the last refinement call already produced the block's keys and values. The default study adds one call per block to save them.
The calls column is `blocks × R`. The `b=1`, `R=1` row is the check against autoregressive decode.
Time-to-first-token for block diffusion is prefill plus the first block's `R` rounds. Primary pair is `b=8`, `R=4`.

These are roofline estimates, not paper-validated latencies.

Max peak is the prefill for this batch-1 workload and does not move with `b`.
Decode-phase peak is the KV cache plus a block of activations; it is the memory column below.

| mode | b | R | K/V pass | HBM scale | model calls | position-passes | GEMM FLOPs | prefill s | decode s | total s | TTFT s | tok/s | decode peak GiB |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| autoregressive | 1 | 1 | – | 1.00 | 256 | 256 | 3.928e+12 | 0.0366 | 3.1003 | 3.1368 | 0.0487 | 82.57 | 15.051 |
| block_diffusion | 1 | 1 | no | 1.00 | 256 | 256 | 3.928e+12 | 0.0366 | 3.1003 | 3.1368 | 0.0487 | 82.57 | 15.051 |
| block_diffusion | 1 | 4 | no | 1.00 | 1024 | 1024 | 1.571e+13 | 0.0366 | 12.4010 | 12.4376 | 0.0850 | 20.64 | 15.051 |
| block_diffusion | 2 | 4 | no | 1.00 | 512 | 1024 | 1.571e+13 | 0.0366 | 6.2047 | 6.2412 | 0.0850 | 41.26 | 15.051 |
| block_diffusion | 4 | 4 | no | 1.00 | 256 | 1024 | 1.571e+13 | 0.0366 | 3.1065 | 3.1431 | 0.0851 | 82.41 | 15.052 |
| block_diffusion | 8 | 4 | no | 1.00 | 128 | 1024 | 1.571e+13 | 0.0366 | 1.5574 | 1.5940 | 0.0852 | 164.38 | 15.053 |
| block_diffusion | 16 | 4 | no | 1.00 | 64 | 1024 | 1.571e+13 | 0.0366 | 0.7828 | 0.8194 | 0.0854 | 327.01 | 15.055 |
| block_diffusion | 32 | 4 | no | 1.00 | 32 | 1024 | 1.571e+13 | 0.0366 | 0.4302 | 0.4668 | 0.0900 | 595.06 | 15.058 |
| block_diffusion | 64 | 4 | no | 1.00 | 16 | 1024 | 1.572e+13 | 0.0366 | 0.2187 | 0.2553 | 0.0909 | 1170.38 | 15.066 |
| block_diffusion | 8 | 1 | no | 1.00 | 32 | 256 | 3.928e+12 | 0.0366 | 0.3893 | 0.4259 | 0.0487 | 657.51 | 15.053 |
| block_diffusion | 8 | 2 | no | 1.00 | 64 | 512 | 7.857e+12 | 0.0366 | 0.7787 | 0.8153 | 0.0609 | 328.76 | 15.053 |
| block_diffusion | 8 | 8 | no | 1.00 | 256 | 2048 | 3.143e+13 | 0.0366 | 3.1148 | 3.1514 | 0.1338 | 82.19 | 15.053 |
| autoregressive | 1 | 1 | – | 0.50 | 256 | 256 | 3.928e+12 | 0.0480 | 4.9143 | 4.9623 | 0.0672 | 52.09 | 15.051 |
| block_diffusion | 8 | 4 | no | 0.50 | 128 | 1024 | 1.571e+13 | 0.0480 | 2.4717 | 2.5197 | 0.1252 | 103.57 | 15.053 |
| autoregressive | 1 | 1 | – | 2.00 | 256 | 256 | 3.928e+12 | 0.0351 | 2.1933 | 2.2284 | 0.0437 | 116.72 | 15.051 |
| block_diffusion | 8 | 4 | no | 2.00 | 128 | 1024 | 1.571e+13 | 0.0351 | 1.1003 | 1.1354 | 0.0695 | 232.67 | 15.053 |
| autoregressive | 1 | 1 | – | 4.00 | 256 | 256 | 3.928e+12 | 0.0345 | 1.7936 | 1.8281 | 0.0415 | 142.73 | 15.051 |
| block_diffusion | 8 | 4 | no | 4.00 | 128 | 1024 | 1.571e+13 | 0.0345 | 0.8989 | 0.9333 | 0.0625 | 284.80 | 15.053 |

Plots: `b_sweep.png`, `r_sweep.png`, `hbm_sweep.png`.
