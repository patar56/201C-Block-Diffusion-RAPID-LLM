# AR vs block diffusion (analytical estimate)

Llama-3.1-8B shape (`hidden=4096`, `layers=32`, `heads=32`, `kv_heads=8`, `intermediate=14336`, `vocab=128256`) on `H100_SXM5_80GB.yaml`.
Workload: batch 1, prompt 512, decode 256. Decode cost is trapezoid-integrated from the first and last sample, same as stock RAPID.
A block is `R` refinement calls and one more call that saves its keys and values, so the calls column is `blocks × (R + 1)`. The `b=1`, `R=1` row marked `no` runs without that call and is the check against autoregressive decode.
Time-to-first-token for block diffusion is prefill plus the first block's `R` rounds; the K/V call comes after the tokens. Primary pair is `b=8`, `R=4`.

These are roofline estimates, not paper-validated latencies.

Max peak is the prefill for this batch-1 workload and does not move with `b`.
Decode-phase peak is the KV cache plus a block of activations; it is the memory column below.

| mode | b | R | K/V pass | HBM scale | model calls | position-passes | GEMM FLOPs | prefill s | decode s | total s | TTFT s | tok/s | decode peak GiB |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| autoregressive | 1 | 1 | – | 1.00 | 256 | 256 | 3.928e+12 | 0.0193 | 2.3617 | 2.3810 | 0.0285 | 108.40 | 15.051 |
| block_diffusion | 1 | 1 | no | 1.00 | 256 | 256 | 3.928e+12 | 0.0193 | 2.3617 | 2.3810 | 0.0285 | 108.40 | 15.051 |
| block_diffusion | 1 | 4 | yes | 1.00 | 1280 | 1280 | 1.964e+13 | 0.0193 | 11.8083 | 11.8276 | 0.0562 | 21.68 | 15.051 |
| block_diffusion | 2 | 4 | yes | 1.00 | 640 | 1280 | 1.964e+13 | 0.0193 | 5.9072 | 5.9265 | 0.0562 | 43.34 | 15.051 |
| block_diffusion | 4 | 4 | yes | 1.00 | 320 | 1280 | 1.964e+13 | 0.0193 | 2.9567 | 2.9760 | 0.0562 | 86.58 | 15.052 |
| block_diffusion | 8 | 4 | yes | 1.00 | 160 | 1280 | 1.964e+13 | 0.0193 | 1.4814 | 1.5007 | 0.0563 | 172.81 | 15.053 |
| block_diffusion | 16 | 4 | yes | 1.00 | 80 | 1280 | 1.964e+13 | 0.0193 | 0.7438 | 0.7631 | 0.0564 | 344.19 | 15.055 |
| block_diffusion | 32 | 4 | yes | 1.00 | 40 | 1280 | 1.964e+13 | 0.0193 | 0.4069 | 0.4262 | 0.0597 | 629.07 | 15.058 |
| block_diffusion | 64 | 4 | yes | 1.00 | 20 | 1280 | 1.965e+13 | 0.0193 | 0.2061 | 0.2254 | 0.0603 | 1241.95 | 15.066 |
| block_diffusion | 8 | 1 | yes | 1.00 | 64 | 512 | 7.857e+12 | 0.0193 | 0.5926 | 0.6119 | 0.0285 | 432.02 | 15.053 |
| block_diffusion | 8 | 2 | yes | 1.00 | 96 | 768 | 1.178e+13 | 0.0193 | 0.8889 | 0.9081 | 0.0378 | 288.01 | 15.053 |
| block_diffusion | 8 | 8 | yes | 1.00 | 288 | 2304 | 3.535e+13 | 0.0193 | 2.6666 | 2.6858 | 0.0933 | 96.00 | 15.053 |
| autoregressive | 1 | 1 | – | 0.50 | 256 | 256 | 3.928e+12 | 0.0266 | 3.4371 | 3.4637 | 0.0401 | 74.48 | 15.051 |
| block_diffusion | 8 | 4 | yes | 0.50 | 160 | 1280 | 1.964e+13 | 0.0266 | 2.1589 | 2.1856 | 0.0806 | 118.58 | 15.053 |
| autoregressive | 1 | 1 | – | 2.00 | 256 | 256 | 3.928e+12 | 0.0182 | 1.8240 | 1.8422 | 0.0254 | 140.35 | 15.051 |
| block_diffusion | 8 | 4 | yes | 2.00 | 160 | 1280 | 1.964e+13 | 0.0182 | 1.1427 | 1.1609 | 0.0468 | 224.04 | 15.053 |
| autoregressive | 1 | 1 | – | 4.00 | 256 | 256 | 3.928e+12 | 0.0179 | 1.7245 | 1.7424 | 0.0246 | 148.45 | 15.051 |
| block_diffusion | 8 | 4 | yes | 4.00 | 160 | 1280 | 1.964e+13 | 0.0179 | 1.0796 | 1.0975 | 0.0448 | 237.12 | 15.053 |

Plots: `b_sweep.png`, `r_sweep.png`, `hbm_sweep.png`.
