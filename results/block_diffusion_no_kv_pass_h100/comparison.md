# AR vs block diffusion (analytical estimate), R calls per block, no K/V pass

Llama-3.1-8B shape (`hidden=4096`, `layers=32`, `heads=32`, `kv_heads=8`, `intermediate=14336`, `vocab=128256`) on `H100_SXM5_80GB.yaml`.
Workload: batch 1, prompt 512, decode 256. Decode cost is trapezoid-integrated from the first and last sample, same as stock RAPID.
**R calls per block, no K/V pass** (`--no-kv-pass`, `skip_kv_pass: true`): each block is `R = 4` refinement calls and no further call, which assumes the last refinement call already produced the block's keys and values. The default study adds one call per block to save them.
The calls column is `blocks × R`. The `b=1`, `R=1` row is the check against autoregressive decode.
Time-to-first-token for block diffusion is prefill plus the first block's `R` rounds. Primary pair is `b=8`, `R=4`.

These are roofline estimates, not paper-validated latencies.

Max peak is the prefill for this batch-1 workload and does not move with `b`.
Decode-phase peak is the KV cache plus a block of activations; it is the memory column below.

| mode | b | R | K/V pass | HBM scale | model calls | position-passes | GEMM FLOPs | prefill s | decode s | total s | TTFT s | tok/s | decode peak GiB |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| autoregressive | 1 | 1 | – | 1.00 | 256 | 256 | 3.928e+12 | 0.0193 | 2.3617 | 2.3810 | 0.0285 | 108.40 | 15.051 |
| block_diffusion | 1 | 1 | no | 1.00 | 256 | 256 | 3.928e+12 | 0.0193 | 2.3617 | 2.3810 | 0.0285 | 108.40 | 15.051 |
| block_diffusion | 1 | 4 | no | 1.00 | 1024 | 1024 | 1.571e+13 | 0.0193 | 9.4466 | 9.4659 | 0.0562 | 27.10 | 15.051 |
| block_diffusion | 2 | 4 | no | 1.00 | 512 | 1024 | 1.571e+13 | 0.0193 | 4.7258 | 4.7451 | 0.0562 | 54.17 | 15.051 |
| block_diffusion | 4 | 4 | no | 1.00 | 256 | 1024 | 1.571e+13 | 0.0193 | 2.3653 | 2.3846 | 0.0562 | 108.23 | 15.052 |
| block_diffusion | 8 | 4 | no | 1.00 | 128 | 1024 | 1.571e+13 | 0.0193 | 1.1851 | 1.2044 | 0.0563 | 216.01 | 15.053 |
| block_diffusion | 16 | 4 | no | 1.00 | 64 | 1024 | 1.571e+13 | 0.0193 | 0.5950 | 0.6143 | 0.0564 | 430.23 | 15.055 |
| block_diffusion | 32 | 4 | no | 1.00 | 32 | 1024 | 1.571e+13 | 0.0193 | 0.3256 | 0.3449 | 0.0597 | 786.34 | 15.058 |
| block_diffusion | 64 | 4 | no | 1.00 | 16 | 1024 | 1.572e+13 | 0.0193 | 0.1649 | 0.1842 | 0.0603 | 1552.44 | 15.066 |
| block_diffusion | 8 | 1 | no | 1.00 | 32 | 256 | 3.928e+12 | 0.0193 | 0.2963 | 0.3156 | 0.0285 | 864.04 | 15.053 |
| block_diffusion | 8 | 2 | no | 1.00 | 64 | 512 | 7.857e+12 | 0.0193 | 0.5926 | 0.6119 | 0.0378 | 432.02 | 15.053 |
| block_diffusion | 8 | 8 | no | 1.00 | 256 | 2048 | 3.143e+13 | 0.0193 | 2.3703 | 2.3896 | 0.0933 | 108.00 | 15.053 |
| autoregressive | 1 | 1 | – | 0.50 | 256 | 256 | 3.928e+12 | 0.0266 | 3.4371 | 3.4637 | 0.0401 | 74.48 | 15.051 |
| block_diffusion | 8 | 4 | no | 0.50 | 128 | 1024 | 1.571e+13 | 0.0266 | 1.7271 | 1.7538 | 0.0806 | 148.22 | 15.053 |
| autoregressive | 1 | 1 | – | 2.00 | 256 | 256 | 3.928e+12 | 0.0182 | 1.8240 | 1.8422 | 0.0254 | 140.35 | 15.051 |
| block_diffusion | 8 | 4 | no | 2.00 | 128 | 1024 | 1.571e+13 | 0.0182 | 0.9141 | 0.9324 | 0.0468 | 280.05 | 15.053 |
| autoregressive | 1 | 1 | – | 4.00 | 256 | 256 | 3.928e+12 | 0.0179 | 1.7245 | 1.7424 | 0.0246 | 148.45 | 15.051 |
| block_diffusion | 8 | 4 | no | 4.00 | 128 | 1024 | 1.571e+13 | 0.0179 | 0.8637 | 0.8815 | 0.0448 | 296.41 | 15.053 |

Plots: `b_sweep.png`, `r_sweep.png`, `hbm_sweep.png`.
