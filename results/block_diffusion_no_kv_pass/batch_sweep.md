# Batch sweep (analytical estimate), R calls per block, no K/V pass

Llama-3.1-8B shape on one analytical A100. Prompt 512, decode 256, `b=8`, `R=4` against autoregressive decode.
**R calls per block, no K/V pass** (`--no-kv-pass`, `skip_kv_pass: true`): each block is `R = 4` refinement calls and no further call, which assumes the last refinement call already produced the block's keys and values. The default study adds one call per block to save them.
Batch doubles from 1 until the first point whose peak memory exceeds 80 GiB. That point is kept and the ladder stops.
Last fitting batch where diffusion is ahead: 32 (1.21×). First batch where autoregressive decode is ahead: 64 (0.89×). First batch over 80 GiB: 512.
`b=1`, `R=1` without the K/V pass matches autoregressive calls, FLOPs, prefill, decode, total, TTFT, tokens/s, and both memory peaks on all 10 coordinates in this sweep (max relative error 0.000e+00, tolerance 1e-06).
Tokens/s are aggregate (`per-sequence rate × batch`). The ratio is the same per sequence.

| batch | AR tok/s | diffusion tok/s | ratio | AR decode s | diffusion decode s | AR total s | diffusion total s | peak GiB | fits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 82.57 | 164.38 | 1.99× | 3.1003 | 1.5574 | 3.1368 | 1.5940 | 15.142 | yes |
| 2 | 163.82 | 324.64 | 1.98× | 3.1255 | 1.5772 | 3.1898 | 1.6414 | 15.327 | yes |
| 4 | 322.43 | 633.40 | 1.96× | 3.1759 | 1.6167 | 3.2981 | 1.7388 | 15.696 | yes |
| 8 | 625.00 | 1207.74 | 1.93× | 3.2768 | 1.6957 | 3.5111 | 1.9300 | 16.436 | yes |
| 16 | 1177.50 | 1955.88 | 1.66× | 3.4786 | 2.0942 | 3.9392 | 2.5548 | 17.914 | yes |
| 32 | 2110.20 | 2544.58 | 1.21× | 3.8821 | 3.2194 | 4.7955 | 4.1328 | 20.871 | yes |
| 64 | 3494.02 | 3104.59 | 0.89× | 4.6892 | 5.2774 | 6.5100 | 7.0982 | 26.785 | yes |
| 128 | 4830.18 | 3485.67 | 0.72× | 6.7840 | 9.4008 | 10.4174 | 13.0342 | 38.613 | yes |
| 256 | 5634.95 | 3648.25 | 0.65× | 11.6303 | 17.9637 | 18.8917 | 25.2251 | 62.270 | yes |
| 512 | 6260.03 | 3784.68 | 0.60× | 20.9379 | 34.6322 | 35.4536 | 49.1479 | 109.582 | no |

Plot: `batch_sweep.png`. Full rows, including the `b=1`, `R=1` identity runs, are in `batch_sweep.csv`.
