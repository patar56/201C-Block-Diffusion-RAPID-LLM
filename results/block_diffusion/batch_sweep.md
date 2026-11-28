# Batch sweep (analytical estimate)

Llama-3.1-8B shape on one analytical A100. Prompt 512, decode 256, `b=8`, `R=4` against autoregressive decode.
Each block is `R` refinement calls and one more call that saves its keys and values: `R + 1 = 5` calls per block.
Batch doubles from 1 until the first point whose peak memory exceeds 80 GiB. That point is kept and the ladder stops.
Last fitting batch where diffusion is ahead: 16 (1.33×). First batch where autoregressive decode is ahead: 32 (0.96×). First batch over 80 GiB: 512.
`b=1`, `R=1` without the K/V pass matches autoregressive calls, FLOPs, prefill, decode, total, TTFT, tokens/s, and both memory peaks on all 10 coordinates in this sweep (max relative error 0.000e+00, tolerance 1e-06).
Tokens/s are aggregate (`per-sequence rate × batch`). The ratio is the same per sequence.

| batch | AR tok/s | diffusion tok/s | ratio | AR decode s | diffusion decode s | AR total s | diffusion total s | peak GiB | fits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 82.57 | 131.50 | 1.59× | 3.1003 | 1.9467 | 3.1368 | 1.9833 | 15.142 | yes |
| 2 | 163.82 | 259.71 | 1.59× | 3.1255 | 1.9714 | 3.1898 | 2.0357 | 15.327 | yes |
| 4 | 322.43 | 506.72 | 1.57× | 3.1759 | 2.0208 | 3.2981 | 2.1430 | 15.696 | yes |
| 8 | 625.00 | 966.20 | 1.55× | 3.2768 | 2.1197 | 3.5111 | 2.3540 | 16.436 | yes |
| 16 | 1177.50 | 1564.71 | 1.33× | 3.4786 | 2.6177 | 3.9392 | 3.0783 | 17.914 | yes |
| 32 | 2110.20 | 2035.66 | 0.96× | 3.8821 | 4.0242 | 4.7955 | 4.9376 | 20.871 | yes |
| 64 | 3494.02 | 2483.67 | 0.71× | 4.6892 | 6.5967 | 6.5100 | 8.4175 | 26.785 | yes |
| 128 | 4830.18 | 2788.53 | 0.58× | 6.7840 | 11.7510 | 10.4174 | 15.3844 | 38.613 | yes |
| 256 | 5634.95 | 2918.60 | 0.52× | 11.6303 | 22.4546 | 18.8917 | 29.7161 | 62.270 | yes |
| 512 | 6260.03 | 3027.75 | 0.48× | 20.9379 | 43.2903 | 35.4536 | 57.8060 | 109.582 | no |

Plot: `batch_sweep.png`. Full rows, including the `b=1`, `R=1` identity runs, are in `batch_sweep.csv`.
