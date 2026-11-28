# Block size and round sweep from the class slides (analytical estimate), R calls per block, no K/V pass

`configs/model-config/course_project/Llama3.1-8B_inf.yaml` on `configs/hardware-config/course_project/a100_80GB_1gpu.yaml`, against normal decode (one token per call).
Prompt 2048, 8192 and 32768, output 128, batch 1, 8, 32 and 64 or the largest power of two that fits.
**R calls per block, no K/V pass** (`--no-kv-pass`, `skip_kv_pass: true`): a block is `R` refinement calls on all `b` positions and no further call, so a schedule makes `R / b` calls per token. This assumes the last refinement call already produced the block's keys and values. The default sweep adds one call per block to save them.
Normal decode runs first at each workload. A workload that does not fit gets no block-diffusion runs.
`b=1`, `R=1` without the K/V pass reproduced normal decode at all 9 workloads that fit (max relative error 0.000e+00, tolerance 1e-06).
\* `b=32` is past the point where the simulator prices decode attention with its extended GEMM roofline instead of its native one (`REPORT.md` section 7.5).

## Prompt 2048

Of the slide's batches, 1, 8, 32 and 64 fit in the GPU's memory.

Speedup in total time (prefill plus decode) over normal decode. Above 1 is faster.

| schedule | model calls | batch 1 | batch 8 | batch 32 | batch 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `b=4`, `R=2` | 64 | 1.85× | 1.45× | 1.18× | 1.08× |
| `b=8`, `R=2` | 32 | 3.22× | 1.87× | 1.28× | 1.16× |
| `b=8`, `R=4` | 64 | 1.84× | 1.42× | 1.07× | 0.99× |
| `b=16`, `R=2` | 16 | 5.11× | 2.15× | 1.35× | 1.20× |
| `b=16`, `R=4` | 32 | 3.19× | 1.76× | 1.17× | 1.05× |
| `b=16`, `R=8` | 64 | 1.83× | 1.30× | 0.92× | 0.85× |
| `b=32`, `R=2`* | 8 | 6.72× | 2.03× | 1.23× | 1.08× |
| `b=32`, `R=4`* | 16 | 4.56× | 1.61× | 1.00× | 0.88× |
| `b=32`, `R=8`* | 32 | 2.77× | 1.14× | 0.73× | 0.65× |

Speedup in decode time alone. The prompt's prefill is the same for both and is left out.

| schedule | batch 1 | batch 8 | batch 32 | batch 64 |
| --- | ---: | ---: | ---: | ---: |
| `b=4`, `R=2` | 1.99× | 1.95× | 1.69× | 1.38× |
| `b=8`, `R=2` | 3.97× | 3.77× | 2.45× | 1.94× |
| `b=8`, `R=4` | 1.98× | 1.88× | 1.22× | 0.97× |
| `b=16`, `R=2` | 7.85× | 6.29× | 3.26× | 2.44× |
| `b=16`, `R=4` | 3.93× | 3.15× | 1.63× | 1.22× |
| `b=16`, `R=8` | 1.96× | 1.57× | 0.82× | 0.61× |
| `b=32`, `R=2`* | 13.06× | 4.97× | 1.98× | 1.36× |
| `b=32`, `R=4`* | 6.53× | 2.49× | 0.99× | 0.68× |
| `b=32`, `R=8`* | 3.27× | 1.24× | 0.50× | 0.34× |

Latency: total time in seconds for the whole batch, with the time of prefill alone on the first row.

|  | batch 1 | batch 8 | batch 32 | batch 64 |
| --- | ---: | ---: | ---: | ---: |
| prefill | 0.1327 | 0.9980 | 3.9717 | 7.9380 |
| normal decode | 1.6953 | 2.7362 | 6.3123 | 11.0817 |
| `b=4`, `R=2` | 0.9170 | 1.8902 | 5.3547 | 10.2195 |
| `b=8`, `R=2` | 0.5268 | 1.4595 | 4.9271 | 9.5585 |
| `b=8`, `R=4` | 0.9208 | 1.9211 | 5.8825 | 11.1790 |
| `b=16`, `R=2` | 0.3317 | 1.2742 | 4.6893 | 9.2290 |
| `b=16`, `R=4` | 0.5307 | 1.5505 | 5.4069 | 10.5200 |
| `b=16`, `R=8` | 0.9286 | 2.1030 | 6.8422 | 13.1019 |
| `b=32`, `R=2`* | 0.2523 | 1.3475 | 5.1525 | 10.2473 |
| `b=32`, `R=4`* | 0.3719 | 1.6971 | 6.3334 | 12.5566 |
| `b=32`, `R=8`* | 0.6112 | 2.3962 | 8.6950 | 17.1751 |

Decode tokens per second, summed over the batch.

|  | batch 1 | batch 8 | batch 32 | batch 64 |
| --- | ---: | ---: | ---: | ---: |
| normal decode | 81.9 | 589.1 | 1750.0 | 2605.9 |
| `b=4`, `R=2` | 163.2 | 1147.6 | 2961.7 | 3590.6 |
| `b=8`, `R=2` | 324.8 | 2218.5 | 4287.1 | 5055.3 |
| `b=8`, `R=4` | 162.4 | 1109.3 | 2143.6 | 2527.7 |
| `b=16`, `R=2` | 643.3 | 3706.5 | 5707.8 | 6345.6 |
| `b=16`, `R=4` | 321.7 | 1853.2 | 2853.9 | 3172.8 |
| `b=16`, `R=8` | 160.8 | 926.6 | 1426.9 | 1586.4 |
| `b=32`, `R=2`* | 1070.2 | 2929.5 | 3468.7 | 3547.4 |
| `b=32`, `R=4`* | 535.1 | 1464.7 | 1734.4 | 1773.7 |
| `b=32`, `R=8`* | 267.5 | 732.4 | 867.2 | 886.9 |

Peak memory in GiB. The request peak is the larger of the prefill peak and the decode peak. The decode-phase peak is the one a wider block raises.

| batch | request peak, normal | request peak, block diffusion | decode peak, normal | decode peak, b=32 | b=32 minus normal, MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 15.696 | 15.696 | 15.223 | 15.230 | 8 |
| 8 | 20.871 | 20.871 | 17.084 | 17.143 | 61 |
| 32 | 38.613 | 38.613 | 23.465 | 23.702 | 243 |
| 64 | 62.270 | 62.270 | 31.972 | 32.446 | 485 |

Where normal decode catches up, on total time at the two decimals shown:

| schedule | calls per token | result |
| --- | --- | --- |
| `b=4`, `R=2` | 2/4 | ahead at every batch run (through 64); normal decode does not catch up |
| `b=8`, `R=2` | 2/8 | ahead at every batch run (through 64); normal decode does not catch up |
| `b=8`, `R=4` | 4/8 | ahead through batch 32; normal decode is ahead at batch 64 |
| `b=16`, `R=2` | 2/16 | ahead at every batch run (through 64); normal decode does not catch up |
| `b=16`, `R=4` | 4/16 | ahead at every batch run (through 64); normal decode does not catch up |
| `b=16`, `R=8` | 8/16 | ahead through batch 8; normal decode is ahead at batch 32 |
| `b=32`, `R=2`* | 2/32 | ahead at every batch run (through 64); normal decode does not catch up |
| `b=32`, `R=4`* | 4/32 | ahead through batch 8; normal decode ties it at batch 32 |
| `b=32`, `R=8`* | 8/32 | ahead through batch 8; normal decode is ahead at batch 32 |

Fastest schedule at each batch: batch 1: `b=32`, `R=2` at 6.72×; batch 8: `b=16`, `R=2` at 2.15×; batch 32: `b=16`, `R=2` at 1.35×; batch 64: `b=16`, `R=2` at 1.20×.

## Prompt 8192

Of the slide's batches, 1 and 8 fit in the GPU's memory. Batch 32 does not: normal decode alone peaks at 109.6 GiB. Batch 64 was not run for that reason. The largest power-of-two batch that fits is 16, and it is run in their place.

Speedup in total time (prefill plus decode) over normal decode. Above 1 is faster.

| schedule | model calls | batch 1 | batch 8 | batch 16 |
| --- | ---: | ---: | ---: | ---: |
| `b=4`, `R=2` | 64 | 1.54× | 1.16× | 1.10× |
| `b=8`, `R=2` | 32 | 2.11× | 1.26× | 1.16× |
| `b=8`, `R=4` | 64 | 1.53× | 1.14× | 1.08× |
| `b=16`, `R=2` | 16 | 2.59× | 1.31× | 1.19× |
| `b=16`, `R=4` | 32 | 2.08× | 1.23× | 1.12× |
| `b=16`, `R=8` | 64 | 1.50× | 1.09× | 1.01× |
| `b=32`, `R=2`* | 8 | 2.70× | 1.23× | 1.11× |
| `b=32`, `R=4`* | 16 | 2.24× | 1.09× | 0.99× |
| `b=32`, `R=8`* | 32 | 1.67× | 0.89× | 0.81× |

Speedup in decode time alone. The prompt's prefill is the same for both and is left out.

| schedule | batch 1 | batch 8 | batch 16 |
| --- | ---: | ---: | ---: |
| `b=4`, `R=2` | 1.98× | 1.88× | 1.82× |
| `b=8`, `R=2` | 3.90× | 3.48× | 3.04× |
| `b=8`, `R=4` | 1.95× | 1.74× | 1.52× |
| `b=16`, `R=2` | 7.60× | 5.60× | 4.27× |
| `b=16`, `R=4` | 3.80× | 2.80× | 2.14× |
| `b=16`, `R=8` | 1.90× | 1.40× | 1.07× |
| `b=32`, `R=2`* | 9.31× | 2.76× | 1.86× |
| `b=32`, `R=4`* | 4.65× | 1.38× | 0.93× |
| `b=32`, `R=8`* | 2.33× | 0.69× | 0.47× |

Latency: total time in seconds for the whole batch, with the time of prefill alone on the first row.

|  | batch 1 | batch 8 | batch 16 |
| --- | ---: | ---: | ---: |
| prefill | 0.6720 | 5.3248 | 10.6443 |
| normal decode | 2.2868 | 7.4801 | 13.4172 |
| `b=4`, `R=2` | 1.4880 | 6.4709 | 12.1677 |
| `b=8`, `R=2` | 1.0857 | 5.9435 | 11.5573 |
| `b=8`, `R=4` | 1.4994 | 6.5622 | 12.4704 |
| `b=16`, `R=2` | 0.8846 | 5.7099 | 11.2932 |
| `b=16`, `R=4` | 1.0972 | 6.0949 | 11.9422 |
| `b=16`, `R=8` | 1.5223 | 6.8650 | 13.2400 |
| `b=32`, `R=2`* | 0.8455 | 6.1053 | 12.1326 |
| `b=32`, `R=4`* | 1.0190 | 6.8857 | 13.6209 |
| `b=32`, `R=8`* | 1.3659 | 8.4466 | 16.5975 |

Decode tokens per second, summed over the batch.

|  | batch 1 | batch 8 | batch 16 |
| --- | ---: | ---: | ---: |
| normal decode | 79.3 | 475.1 | 738.6 |
| `b=4`, `R=2` | 156.9 | 893.5 | 1344.4 |
| `b=8`, `R=2` | 309.4 | 1655.2 | 2243.1 |
| `b=8`, `R=4` | 154.7 | 827.6 | 1121.5 |
| `b=16`, `R=2` | 602.2 | 2659.5 | 3156.0 |
| `b=16`, `R=4` | 301.1 | 1329.8 | 1578.0 |
| `b=16`, `R=8` | 150.5 | 664.9 | 789.0 |
| `b=32`, `R=2`* | 737.9 | 1312.1 | 1376.1 |
| `b=32`, `R=4`* | 368.9 | 656.0 | 688.0 |
| `b=32`, `R=8`* | 184.5 | 328.0 | 344.0 |

Peak memory in GiB. The request peak is the larger of the prefill peak and the decode peak. The decode-phase peak is the one a wider block raises.

| batch | request peak, normal | request peak, block diffusion | decode peak, normal | decode peak, b=32 | b=32 minus normal, MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 17.914 | 17.914 | 15.973 | 15.980 | 8 |
| 8 | 38.613 | 38.613 | 23.084 | 23.143 | 61 |
| 16 | 62.270 | 62.270 | 31.211 | 31.329 | 121 |

Where normal decode catches up, on total time at the two decimals shown:

| schedule | calls per token | result |
| --- | --- | --- |
| `b=4`, `R=2` | 2/4 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=8`, `R=2` | 2/8 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=8`, `R=4` | 4/8 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=16`, `R=2` | 2/16 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=16`, `R=4` | 4/16 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=16`, `R=8` | 8/16 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=32`, `R=2`* | 2/32 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=32`, `R=4`* | 4/32 | ahead through batch 8; normal decode is ahead at batch 16 |
| `b=32`, `R=8`* | 8/32 | ahead through batch 1; normal decode is ahead at batch 8 |

Fastest schedule at each batch: batch 1: `b=32`, `R=2` at 2.70×; batch 8: `b=16`, `R=2` at 1.31×; batch 16: `b=16`, `R=2` at 1.19×.

## Prompt 32768

Of the slide's batches, 1 fits in the GPU's memory. Batch 8 does not: normal decode alone peaks at 109.6 GiB. Batch 32 and 64 were not run for that reason. The largest power-of-two batch that fits is 4, and it is run in their place.

Speedup in total time (prefill plus decode) over normal decode. Above 1 is faster.

| schedule | model calls | batch 1 | batch 4 |
| --- | ---: | ---: | ---: |
| `b=4`, `R=2` | 64 | 1.14× | 1.05× |
| `b=8`, `R=2` | 32 | 1.23× | 1.08× |
| `b=8`, `R=4` | 64 | 1.13× | 1.05× |
| `b=16`, `R=2` | 16 | 1.28× | 1.10× |
| `b=16`, `R=4` | 32 | 1.22× | 1.08× |
| `b=16`, `R=8` | 64 | 1.12× | 1.03× |
| `b=32`, `R=2`* | 8 | 1.25× | 1.06× |
| `b=32`, `R=4`* | 16 | 1.17× | 1.00× |
| `b=32`, `R=8`* | 32 | 1.04× | 0.91× |

Speedup in decode time alone. The prompt's prefill is the same for both and is left out.

| schedule | batch 1 | batch 4 |
| --- | ---: | ---: |
| `b=4`, `R=2` | 1.93× | 1.83× |
| `b=8`, `R=2` | 3.70× | 3.29× |
| `b=8`, `R=4` | 1.85× | 1.64× |
| `b=16`, `R=2` | 6.83× | 5.46× |
| `b=16`, `R=4` | 3.41× | 2.73× |
| `b=16`, `R=8` | 1.71× | 1.36× |
| `b=32`, `R=2`* | 4.66× | 2.07× |
| `b=32`, `R=4`* | 2.33× | 1.04× |
| `b=32`, `R=8`* | 1.16× | 0.52× |

Latency: total time in seconds for the whole batch, with the time of prefill alone on the first row.

|  | batch 1 | batch 4 |
| --- | ---: | ---: |
| prefill | 5.3729 | 21.4695 |
| normal decode | 7.1960 | 24.1497 |
| `b=4`, `R=2` | 6.3157 | 22.9345 |
| `b=8`, `R=2` | 5.8651 | 22.2853 |
| `b=8`, `R=4` | 6.3573 | 23.1010 |
| `b=16`, `R=2` | 5.6398 | 21.9606 |
| `b=16`, `R=4` | 5.9068 | 22.4518 |
| `b=16`, `R=8` | 6.4406 | 23.4340 |
| `b=32`, `R=2`* | 5.7645 | 22.7628 |
| `b=32`, `R=4`* | 6.1562 | 24.0560 |
| `b=32`, `R=8`* | 6.9395 | 26.6425 |

Decode tokens per second, summed over the batch.

|  | batch 1 | batch 4 |
| --- | ---: | ---: |
| normal decode | 70.2 | 191.0 |
| `b=4`, `R=2` | 135.8 | 349.5 |
| `b=8`, `R=2` | 260.0 | 627.7 |
| `b=8`, `R=4` | 130.0 | 313.8 |
| `b=16`, `R=2` | 479.5 | 1042.5 |
| `b=16`, `R=4` | 239.7 | 521.3 |
| `b=16`, `R=8` | 119.9 | 260.6 |
| `b=32`, `R=2`* | 326.8 | 395.9 |
| `b=32`, `R=4`* | 163.4 | 198.0 |
| `b=32`, `R=8`* | 81.7 | 99.0 |

Peak memory in GiB. The request peak is the larger of the prefill peak and the decode peak. The decode-phase peak is the one a wider block raises.

| batch | request peak, normal | request peak, block diffusion | decode peak, normal | decode peak, b=32 | b=32 minus normal, MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26.785 | 26.785 | 18.973 | 18.980 | 8 |
| 4 | 62.270 | 62.270 | 31.020 | 31.050 | 30 |

Where normal decode catches up, on total time at the two decimals shown:

| schedule | calls per token | result |
| --- | --- | --- |
| `b=4`, `R=2` | 2/4 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=8`, `R=2` | 2/8 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=8`, `R=4` | 4/8 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=16`, `R=2` | 2/16 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=16`, `R=4` | 4/16 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=16`, `R=8` | 8/16 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=32`, `R=2`* | 2/32 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=32`, `R=4`* | 4/32 | ahead through batch 1; normal decode ties it at batch 4 |
| `b=32`, `R=8`* | 8/32 | ahead through batch 1; normal decode is ahead at batch 4 |

Fastest schedule at each batch: batch 1: `b=16`, `R=2` at 1.28×; batch 4: `b=16`, `R=2` at 1.10×.

Plots: `slides_sweep_latency.png`, `slides_sweep_tokens.png` and `slides_sweep_memory.png`. Every row, including the identity runs and the normal-decode runs that do not fit, is in `slides_sweep.csv`.
