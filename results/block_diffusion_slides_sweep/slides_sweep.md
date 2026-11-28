# Block size and round sweep from the class slides (analytical estimate)

`configs/model-config/course_project/Llama3.1-8B_inf.yaml` on `configs/hardware-config/course_project/a100_80GB_1gpu.yaml`, against normal decode (one token per call).
Prompt 2048, 8192 and 32768, output 128, batch 1, 8, 32 and 64 or the largest power of two that fits.
A block is `R` refinement calls on all `b` positions and one more call that saves the block's keys and values, `R + 1` calls, so a schedule makes `(R + 1) / b` calls per token.
Normal decode runs first at each workload. A workload that does not fit gets no block-diffusion runs.
`b=1`, `R=1` without the K/V pass reproduced normal decode at all 9 workloads that fit (max relative error 0.000e+00, tolerance 1e-06).
\* `b=32` is past the point where the simulator prices decode attention with its extended GEMM roofline instead of its native one (`REPORT.md` section 7.5).

## Prompt 2048

Of the slide's batches, 1, 8, 32 and 64 fit in the GPU's memory.

Speedup in total time (prefill plus decode) over normal decode. Above 1 is faster.

| schedule | model calls | batch 1 | batch 8 | batch 32 | batch 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `b=4`, `R=2` | 96 | 1.30× | 1.17× | 1.04× | 0.98× |
| `b=8`, `R=2` | 48 | 2.34× | 1.62× | 1.17× | 1.07× |
| `b=8`, `R=4` | 80 | 1.52× | 1.27× | 0.99× | 0.92× |
| `b=16`, `R=2` | 24 | 3.93× | 1.94× | 1.25× | 1.12× |
| `b=16`, `R=4` | 40 | 2.69× | 1.62× | 1.09× | 0.99× |
| `b=16`, `R=8` | 72 | 1.65× | 1.22× | 0.88× | 0.81× |
| `b=32`, `R=2`* | 12 | 5.43× | 1.80× | 1.10× | 0.97× |
| `b=32`, `R=4`* | 20 | 3.93× | 1.46× | 0.91× | 0.81× |
| `b=32`, `R=8`* | 36 | 2.53× | 1.06× | 0.68× | 0.60× |

Speedup in decode time alone. The prompt's prefill is the same for both and is left out.

| schedule | batch 1 | batch 8 | batch 32 | batch 64 |
| --- | ---: | ---: | ---: | ---: |
| `b=4`, `R=2` | 1.33× | 1.30× | 1.13× | 0.92× |
| `b=8`, `R=2` | 2.64× | 2.51× | 1.63× | 1.29× |
| `b=8`, `R=4` | 1.59× | 1.51× | 0.98× | 0.78× |
| `b=16`, `R=2` | 5.24× | 4.19× | 2.17× | 1.62× |
| `b=16`, `R=4` | 3.14× | 2.52× | 1.30× | 0.97× |
| `b=16`, `R=8` | 1.75× | 1.40× | 0.72× | 0.54× |
| `b=32`, `R=2`* | 8.71× | 3.32× | 1.32× | 0.91× |
| `b=32`, `R=4`* | 5.23× | 1.99× | 0.79× | 0.54× |
| `b=32`, `R=8`* | 2.90× | 1.11× | 0.44× | 0.30× |

Latency: total time in seconds for the whole batch, with the time of prefill alone on the first row.

|  | batch 1 | batch 8 | batch 32 | batch 64 |
| --- | ---: | ---: | ---: | ---: |
| prefill | 0.1327 | 0.9980 | 3.9717 | 7.9380 |
| normal decode | 1.6953 | 2.7362 | 6.3123 | 11.0817 |
| `b=4`, `R=2` | 1.3091 | 2.3364 | 6.0462 | 11.3602 |
| `b=8`, `R=2` | 0.7238 | 1.6903 | 5.4048 | 10.3687 |
| `b=8`, `R=4` | 1.1179 | 2.1519 | 6.3602 | 11.9892 |
| `b=16`, `R=2` | 0.4312 | 1.4124 | 5.0481 | 9.8745 |
| `b=16`, `R=4` | 0.6302 | 1.6886 | 5.7657 | 11.1655 |
| `b=16`, `R=8` | 1.0281 | 2.2412 | 7.2010 | 13.7474 |
| `b=32`, `R=2`* | 0.3121 | 1.5223 | 5.7429 | 11.4019 |
| `b=32`, `R=4`* | 0.4317 | 1.8718 | 6.9238 | 13.7112 |
| `b=32`, `R=8`* | 0.6710 | 2.5709 | 9.2854 | 18.3297 |

Decode tokens per second, summed over the batch.

|  | batch 1 | batch 8 | batch 32 | batch 64 |
| --- | ---: | ---: | ---: | ---: |
| normal decode | 81.9 | 589.1 | 1750.0 | 2605.9 |
| `b=4`, `R=2` | 108.8 | 765.1 | 1974.5 | 2393.8 |
| `b=8`, `R=2` | 216.6 | 1479.0 | 2858.1 | 3370.2 |
| `b=8`, `R=4` | 129.9 | 887.4 | 1714.9 | 2022.1 |
| `b=16`, `R=2` | 428.9 | 2471.0 | 3805.2 | 4230.4 |
| `b=16`, `R=4` | 257.3 | 1482.6 | 2283.1 | 2538.2 |
| `b=16`, `R=8` | 143.0 | 823.7 | 1268.4 | 1410.1 |
| `b=32`, `R=2`* | 713.5 | 1953.0 | 2312.5 | 2365.0 |
| `b=32`, `R=4`* | 428.1 | 1171.8 | 1387.5 | 1419.0 |
| `b=32`, `R=8`* | 237.8 | 651.0 | 770.8 | 788.3 |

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
| `b=4`, `R=2` | 3/4 | ahead through batch 32; normal decode is ahead at batch 64 |
| `b=8`, `R=2` | 3/8 | ahead at every batch run (through 64); normal decode does not catch up |
| `b=8`, `R=4` | 5/8 | ahead through batch 8; normal decode is ahead at batch 32 |
| `b=16`, `R=2` | 3/16 | ahead at every batch run (through 64); normal decode does not catch up |
| `b=16`, `R=4` | 5/16 | ahead through batch 32; normal decode is ahead at batch 64 |
| `b=16`, `R=8` | 9/16 | ahead through batch 8; normal decode is ahead at batch 32 |
| `b=32`, `R=2`* | 3/32 | ahead through batch 32; normal decode is ahead at batch 64 |
| `b=32`, `R=4`* | 5/32 | ahead through batch 8; normal decode is ahead at batch 32 |
| `b=32`, `R=8`* | 9/32 | ahead through batch 8; normal decode is ahead at batch 32 |

Fastest schedule at each batch: batch 1: `b=32`, `R=2` at 5.43×; batch 8: `b=16`, `R=2` at 1.94×; batch 32: `b=16`, `R=2` at 1.25×; batch 64: `b=16`, `R=2` at 1.12×.

## Prompt 8192

Of the slide's batches, 1 and 8 fit in the GPU's memory. Batch 32 does not: normal decode alone peaks at 109.6 GiB. Batch 64 was not run for that reason. The largest power-of-two batch that fits is 16, and it is run in their place.

Speedup in total time (prefill plus decode) over normal decode. Above 1 is faster.

| schedule | model calls | batch 1 | batch 8 | batch 16 |
| --- | ---: | ---: | ---: | ---: |
| `b=4`, `R=2` | 96 | 1.21× | 1.06× | 1.04× |
| `b=8`, `R=2` | 48 | 1.77× | 1.20× | 1.12× |
| `b=8`, `R=4` | 80 | 1.34× | 1.09× | 1.04× |
| `b=16`, `R=2` | 24 | 2.31× | 1.27× | 1.15× |
| `b=16`, `R=4` | 40 | 1.90× | 1.19× | 1.09× |
| `b=16`, `R=8` | 72 | 1.40× | 1.06× | 0.99× |
| `b=32`, `R=2`* | 12 | 2.45× | 1.15× | 1.04× |
| `b=32`, `R=4`* | 20 | 2.07× | 1.03× | 0.93× |
| `b=32`, `R=8`* | 36 | 1.57× | 0.85× | 0.77× |

Speedup in decode time alone. The prompt's prefill is the same for both and is left out.

| schedule | batch 1 | batch 8 | batch 16 |
| --- | ---: | ---: | ---: |
| `b=4`, `R=2` | 1.32× | 1.25× | 1.21× |
| `b=8`, `R=2` | 2.60× | 2.32× | 2.02× |
| `b=8`, `R=4` | 1.56× | 1.39× | 1.21× |
| `b=16`, `R=2` | 5.06× | 3.73× | 2.85× |
| `b=16`, `R=4` | 3.04× | 2.24× | 1.71× |
| `b=16`, `R=8` | 1.69× | 1.24× | 0.95× |
| `b=32`, `R=2`* | 6.21× | 1.84× | 1.24× |
| `b=32`, `R=4`* | 3.72× | 1.10× | 0.75× |
| `b=32`, `R=8`* | 2.07× | 0.61× | 0.41× |

Latency: total time in seconds for the whole batch, with the time of prefill alone on the first row.

|  | batch 1 | batch 8 | batch 16 |
| --- | ---: | ---: | ---: |
| prefill | 0.6720 | 5.3248 | 10.6443 |
| normal decode | 2.2868 | 7.4801 | 13.4172 |
| `b=4`, `R=2` | 1.8959 | 7.0439 | 12.9293 |
| `b=8`, `R=2` | 1.2926 | 6.2529 | 12.0139 |
| `b=8`, `R=4` | 1.7063 | 6.8715 | 12.9269 |
| `b=16`, `R=2` | 0.9909 | 5.9024 | 11.6177 |
| `b=16`, `R=4` | 1.2034 | 6.2874 | 12.2666 |
| `b=16`, `R=8` | 1.6286 | 7.0575 | 13.5645 |
| `b=32`, `R=2`* | 0.9322 | 6.4955 | 12.8767 |
| `b=32`, `R=4`* | 1.1057 | 7.2760 | 14.3650 |
| `b=32`, `R=8`* | 1.4526 | 8.8369 | 17.3416 |

Decode tokens per second, summed over the batch.

|  | batch 1 | batch 8 | batch 16 |
| --- | ---: | ---: | ---: |
| normal decode | 79.3 | 475.1 | 738.6 |
| `b=4`, `R=2` | 104.6 | 595.7 | 896.3 |
| `b=8`, `R=2` | 206.3 | 1103.4 | 1495.4 |
| `b=8`, `R=4` | 123.8 | 662.1 | 897.2 |
| `b=16`, `R=2` | 401.4 | 1773.0 | 2104.0 |
| `b=16`, `R=4` | 240.9 | 1063.8 | 1262.4 |
| `b=16`, `R=8` | 133.8 | 591.0 | 701.3 |
| `b=32`, `R=2`* | 491.9 | 874.7 | 917.4 |
| `b=32`, `R=4`* | 295.2 | 524.8 | 550.4 |
| `b=32`, `R=8`* | 164.0 | 291.6 | 305.8 |

Peak memory in GiB. The request peak is the larger of the prefill peak and the decode peak. The decode-phase peak is the one a wider block raises.

| batch | request peak, normal | request peak, block diffusion | decode peak, normal | decode peak, b=32 | b=32 minus normal, MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 17.914 | 17.914 | 15.973 | 15.980 | 8 |
| 8 | 38.613 | 38.613 | 23.084 | 23.143 | 61 |
| 16 | 62.270 | 62.270 | 31.211 | 31.329 | 121 |

Where normal decode catches up, on total time at the two decimals shown:

| schedule | calls per token | result |
| --- | --- | --- |
| `b=4`, `R=2` | 3/4 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=8`, `R=2` | 3/8 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=8`, `R=4` | 5/8 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=16`, `R=2` | 3/16 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=16`, `R=4` | 5/16 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=16`, `R=8` | 9/16 | ahead through batch 8; normal decode is ahead at batch 16 |
| `b=32`, `R=2`* | 3/32 | ahead at every batch run (through 16); normal decode does not catch up |
| `b=32`, `R=4`* | 5/32 | ahead through batch 8; normal decode is ahead at batch 16 |
| `b=32`, `R=8`* | 9/32 | ahead through batch 1; normal decode is ahead at batch 8 |

Fastest schedule at each batch: batch 1: `b=32`, `R=2` at 2.45×; batch 8: `b=16`, `R=2` at 1.27×; batch 16: `b=16`, `R=2` at 1.15×.

## Prompt 32768

Of the slide's batches, 1 fits in the GPU's memory. Batch 8 does not: normal decode alone peaks at 109.6 GiB. Batch 32 and 64 were not run for that reason. The largest power-of-two batch that fits is 4, and it is run in their place.

Speedup in total time (prefill plus decode) over normal decode. Above 1 is faster.

| schedule | model calls | batch 1 | batch 4 |
| --- | ---: | ---: | ---: |
| `b=4`, `R=2` | 96 | 1.06× | 1.02× |
| `b=8`, `R=2` | 48 | 1.18× | 1.06× |
| `b=8`, `R=4` | 80 | 1.09× | 1.03× |
| `b=16`, `R=2` | 24 | 1.25× | 1.09× |
| `b=16`, `R=4` | 40 | 1.19× | 1.06× |
| `b=16`, `R=8` | 72 | 1.09× | 1.02× |
| `b=32`, `R=2`* | 12 | 1.21× | 1.03× |
| `b=32`, `R=4`* | 20 | 1.13× | 0.98× |
| `b=32`, `R=8`* | 36 | 1.01× | 0.88× |

Speedup in decode time alone. The prompt's prefill is the same for both and is left out.

| schedule | batch 1 | batch 4 |
| --- | ---: | ---: |
| `b=4`, `R=2` | 1.29× | 1.22× |
| `b=8`, `R=2` | 2.47× | 2.19× |
| `b=8`, `R=4` | 1.48× | 1.31× |
| `b=16`, `R=2` | 4.55× | 3.64× |
| `b=16`, `R=4` | 2.73× | 2.18× |
| `b=16`, `R=8` | 1.52× | 1.21× |
| `b=32`, `R=2`* | 3.10× | 1.38× |
| `b=32`, `R=4`* | 1.86× | 0.83× |
| `b=32`, `R=8`* | 1.03× | 0.46× |

Latency: total time in seconds for the whole batch, with the time of prefill alone on the first row.

|  | batch 1 | batch 4 |
| --- | ---: | ---: |
| prefill | 5.3729 | 21.4695 |
| normal decode | 7.1960 | 24.1497 |
| `b=4`, `R=2` | 6.7871 | 23.6670 |
| `b=8`, `R=2` | 6.1112 | 22.6931 |
| `b=8`, `R=4` | 6.6035 | 23.5089 |
| `b=16`, `R=2` | 5.7733 | 22.2062 |
| `b=16`, `R=4` | 6.0402 | 22.6973 |
| `b=16`, `R=8` | 6.5741 | 23.6796 |
| `b=32`, `R=2`* | 5.9603 | 23.4094 |
| `b=32`, `R=4`* | 6.3520 | 24.7026 |
| `b=32`, `R=8`* | 7.1353 | 27.2891 |

Decode tokens per second, summed over the batch.

|  | batch 1 | batch 4 |
| --- | ---: | ---: |
| normal decode | 70.2 | 191.0 |
| `b=4`, `R=2` | 90.5 | 233.0 |
| `b=8`, `R=2` | 173.4 | 418.4 |
| `b=8`, `R=4` | 104.0 | 251.1 |
| `b=16`, `R=2` | 319.7 | 695.0 |
| `b=16`, `R=4` | 191.8 | 417.0 |
| `b=16`, `R=8` | 106.6 | 231.7 |
| `b=32`, `R=2`* | 217.9 | 263.9 |
| `b=32`, `R=4`* | 130.7 | 158.4 |
| `b=32`, `R=8`* | 72.6 | 88.0 |

Peak memory in GiB. The request peak is the larger of the prefill peak and the decode peak. The decode-phase peak is the one a wider block raises.

| batch | request peak, normal | request peak, block diffusion | decode peak, normal | decode peak, b=32 | b=32 minus normal, MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26.785 | 26.785 | 18.973 | 18.980 | 8 |
| 4 | 62.270 | 62.270 | 31.020 | 31.050 | 30 |

Where normal decode catches up, on total time at the two decimals shown:

| schedule | calls per token | result |
| --- | --- | --- |
| `b=4`, `R=2` | 3/4 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=8`, `R=2` | 3/8 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=8`, `R=4` | 5/8 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=16`, `R=2` | 3/16 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=16`, `R=4` | 5/16 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=16`, `R=8` | 9/16 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=32`, `R=2`* | 3/32 | ahead at every batch run (through 4); normal decode does not catch up |
| `b=32`, `R=4`* | 5/32 | ahead through batch 1; normal decode is ahead at batch 4 |
| `b=32`, `R=8`* | 9/32 | ahead through batch 1; normal decode is ahead at batch 4 |

Fastest schedule at each batch: batch 1: `b=16`, `R=2` at 1.25×; batch 4: `b=16`, `R=2` at 1.09×.

Plots: `slides_sweep_latency.png`, `slides_sweep_tokens.png` and `slides_sweep_memory.png`. Every row, including the identity runs and the normal-decode runs that do not fit, is in `slides_sweep.csv`.
