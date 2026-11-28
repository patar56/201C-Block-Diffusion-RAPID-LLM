# AR vs block diffusion (analytical estimate)

Llama-3.1-8B shape (`hidden=4096`, `layers=32`, `heads=32`, `kv_heads=8`, `intermediate=14336`, `vocab=128256`) on `a100_80GB_1gpu.yaml`.
Workload: batch 1, prompt 512, decode 256. Decode cost is trapezoid-integrated from the first and last sample, same as stock RAPID.
A block is `R` refinement calls and one more call that saves its keys and values, so the calls column is `blocks × (R + 1)`. The `b=1`, `R=1` row marked `no` runs without that call and is the check against autoregressive decode.
Time-to-first-token for block diffusion is prefill plus the first block's `R` rounds; the K/V call comes after the tokens. Primary pair is `b=8`, `R=4`.

These are roofline estimates, not paper-validated latencies.

Max peak is the prefill for this batch-1 workload and does not move with `b`.
Decode-phase peak is the KV cache plus a block of activations; it is the memory column below.

| mode | b | R | K/V pass | HBM scale | model calls | position-passes | GEMM FLOPs | prefill s | decode s | total s | TTFT s | tok/s | decode peak GiB |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| autoregressive | 1 | 1 | – | 1.00 | 256 | 256 | 3.928e+12 | 0.0366 | 3.1003 | 3.1368 | 0.0487 | 82.57 | 15.051 |
| block_diffusion | 1 | 1 | no | 1.00 | 256 | 256 | 3.928e+12 | 0.0366 | 3.1003 | 3.1368 | 0.0487 | 82.57 | 15.051 |
| block_diffusion | 1 | 4 | yes | 1.00 | 1280 | 1280 | 1.964e+13 | 0.0366 | 15.5013 | 15.5379 | 0.0850 | 16.51 | 15.051 |
| block_diffusion | 2 | 4 | yes | 1.00 | 640 | 1280 | 1.964e+13 | 0.0366 | 7.7558 | 7.7924 | 0.0850 | 33.01 | 15.051 |
| block_diffusion | 4 | 4 | yes | 1.00 | 320 | 1280 | 1.964e+13 | 0.0366 | 3.8831 | 3.9197 | 0.0851 | 65.93 | 15.052 |
| block_diffusion | 8 | 4 | yes | 1.00 | 160 | 1280 | 1.964e+13 | 0.0366 | 1.9467 | 1.9833 | 0.0852 | 131.50 | 15.053 |
| block_diffusion | 16 | 4 | yes | 1.00 | 80 | 1280 | 1.964e+13 | 0.0366 | 0.9786 | 1.0151 | 0.0854 | 261.61 | 15.055 |
| block_diffusion | 32 | 4 | yes | 1.00 | 40 | 1280 | 1.964e+13 | 0.0366 | 0.5378 | 0.5743 | 0.0900 | 476.05 | 15.058 |
| block_diffusion | 64 | 4 | yes | 1.00 | 20 | 1280 | 1.965e+13 | 0.0366 | 0.2734 | 0.3100 | 0.0909 | 936.30 | 15.066 |
| block_diffusion | 8 | 1 | yes | 1.00 | 64 | 512 | 7.857e+12 | 0.0366 | 0.7787 | 0.8153 | 0.0487 | 328.76 | 15.053 |
| block_diffusion | 8 | 2 | yes | 1.00 | 96 | 768 | 1.178e+13 | 0.0366 | 1.1680 | 1.2046 | 0.0609 | 219.17 | 15.053 |
| block_diffusion | 8 | 8 | yes | 1.00 | 288 | 2304 | 3.535e+13 | 0.0366 | 3.5041 | 3.5407 | 0.1338 | 73.06 | 15.053 |
| autoregressive | 1 | 1 | – | 0.50 | 256 | 256 | 3.928e+12 | 0.0480 | 4.9143 | 4.9623 | 0.0672 | 52.09 | 15.051 |
| block_diffusion | 8 | 4 | yes | 0.50 | 160 | 1280 | 1.964e+13 | 0.0480 | 3.0896 | 3.1376 | 0.1252 | 82.86 | 15.053 |
| autoregressive | 1 | 1 | – | 2.00 | 256 | 256 | 3.928e+12 | 0.0351 | 2.1933 | 2.2284 | 0.0437 | 116.72 | 15.051 |
| block_diffusion | 8 | 4 | yes | 2.00 | 160 | 1280 | 1.964e+13 | 0.0351 | 1.3753 | 1.4104 | 0.0695 | 186.14 | 15.053 |
| autoregressive | 1 | 1 | – | 4.00 | 256 | 256 | 3.928e+12 | 0.0345 | 1.7936 | 1.8281 | 0.0415 | 142.73 | 15.051 |
| block_diffusion | 8 | 4 | yes | 4.00 | 160 | 1280 | 1.964e+13 | 0.0345 | 1.1236 | 1.1581 | 0.0625 | 227.84 | 15.053 |

Plots: `b_sweep.png`, `r_sweep.png`, `hbm_sweep.png`.
