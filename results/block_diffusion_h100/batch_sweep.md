# Batch sweep (analytical estimate)

Llama-3.1-8B shape on one analytical H100. Prompt 512, decode 256, `b=8`, `R=4` against autoregressive decode.
Each block is `R` refinement calls and one more call that saves its keys and values: `R + 1 = 5` calls per block.
Batch doubles from 1 until the first point whose peak memory exceeds 80 GiB. That point is kept and the ladder stops.
Last fitting batch where diffusion is ahead: 32 (1.23×). First batch where autoregressive decode is ahead: 64 (0.95×). First batch over 80 GiB: 512.
`b=1`, `R=1` without the K/V pass matches autoregressive calls, FLOPs, prefill, decode, total, TTFT, tokens/s, and both memory peaks on all 10 coordinates in this sweep (max relative error 0.000e+00, tolerance 1e-06).
Tokens/s are aggregate (`per-sequence rate × batch`). The ratio is the same per sequence.

| batch | AR tok/s | diffusion tok/s | ratio | AR decode s | diffusion decode s | AR total s | diffusion total s | peak GiB | fits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 108.40 | 172.81 | 1.59× | 2.3617 | 1.4814 | 2.3810 | 1.5007 | 15.142 | yes |
| 2 | 214.95 | 341.47 | 1.59× | 2.3819 | 1.4994 | 2.4123 | 1.5297 | 15.327 | yes |
| 4 | 422.70 | 666.95 | 1.58× | 2.4225 | 1.5354 | 2.4773 | 1.5902 | 15.696 | yes |
| 8 | 818.00 | 1274.21 | 1.56× | 2.5037 | 1.6073 | 2.6086 | 1.7122 | 16.436 | yes |
| 16 | 1536.39 | 2157.38 | 1.40× | 2.6660 | 1.8986 | 2.8700 | 2.1026 | 17.914 | yes |
| 32 | 2739.25 | 3368.96 | 1.23× | 2.9906 | 2.4316 | 3.3941 | 2.8351 | 20.871 | yes |
| 64 | 4501.31 | 4253.86 | 0.95× | 3.6398 | 3.8516 | 4.4421 | 4.6539 | 26.785 | yes |
| 128 | 6332.89 | 5155.69 | 0.81× | 5.1743 | 6.3557 | 6.7673 | 7.9488 | 38.613 | yes |
| 256 | 8027.72 | 5578.02 | 0.69× | 8.1637 | 11.7490 | 11.3367 | 14.9220 | 62.270 | yes |
| 512 | 8911.07 | 5772.25 | 0.65× | 14.7089 | 22.7072 | 21.0432 | 29.0416 | 109.582 | no |

Plot: `batch_sweep.png`. Full rows, including the `b=1`, `R=1` identity runs, are in `batch_sweep.csv`.
