# Batch sweep (analytical estimate), R calls per block, no K/V pass

Llama-3.1-8B shape on one analytical H100. Prompt 512, decode 256, `b=8`, `R=4` against autoregressive decode.
**R calls per block, no K/V pass** (`--no-kv-pass`, `skip_kv_pass: true`): each block is `R = 4` refinement calls and no further call, which assumes the last refinement call already produced the block's keys and values. The default study adds one call per block to save them.
Batch doubles from 1 until the first point whose peak memory exceeds 80 GiB. That point is kept and the ladder stops.
Last fitting batch where diffusion is ahead: 128 (1.02×). First batch where autoregressive decode is ahead: 256 (0.87×). First batch over 80 GiB: 512.
`b=1`, `R=1` without the K/V pass matches autoregressive calls, FLOPs, prefill, decode, total, TTFT, tokens/s, and both memory peaks on all 10 coordinates in this sweep (max relative error 0.000e+00, tolerance 1e-06).
Tokens/s are aggregate (`per-sequence rate × batch`). The ratio is the same per sequence.

| batch | AR tok/s | diffusion tok/s | ratio | AR decode s | diffusion decode s | AR total s | diffusion total s | peak GiB | fits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 108.40 | 216.01 | 1.99× | 2.3617 | 1.1851 | 2.3810 | 1.2044 | 15.142 | yes |
| 2 | 214.95 | 426.84 | 1.99× | 2.3819 | 1.1995 | 2.4123 | 1.2299 | 15.327 | yes |
| 4 | 422.70 | 833.68 | 1.97× | 2.4225 | 1.2283 | 2.4773 | 1.2831 | 15.696 | yes |
| 8 | 818.00 | 1592.76 | 1.95× | 2.5037 | 1.2858 | 2.6086 | 1.3907 | 16.436 | yes |
| 16 | 1536.39 | 2696.73 | 1.76× | 2.6660 | 1.5189 | 2.8700 | 1.7229 | 17.914 | yes |
| 32 | 2739.25 | 4211.20 | 1.54× | 2.9906 | 1.9453 | 3.3941 | 2.3487 | 20.871 | yes |
| 64 | 4501.31 | 5317.33 | 1.18× | 3.6398 | 3.0812 | 4.4421 | 3.8836 | 26.785 | yes |
| 128 | 6332.89 | 6444.61 | 1.02× | 5.1743 | 5.0846 | 6.7673 | 6.6776 | 38.613 | yes |
| 256 | 8027.72 | 6972.53 | 0.87× | 8.1637 | 9.3992 | 11.3367 | 12.5722 | 62.270 | yes |
| 512 | 8911.07 | 7215.32 | 0.81× | 14.7089 | 18.1658 | 21.0432 | 24.5001 | 109.582 | no |

Plot: `batch_sweep.png`. Full rows, including the `b=1`, `R=1` identity runs, are in `batch_sweep.csv`.
