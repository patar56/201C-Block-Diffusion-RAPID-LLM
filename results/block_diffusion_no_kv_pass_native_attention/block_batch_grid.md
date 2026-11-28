# Block size × batch grid (analytical estimate), R calls per block, no K/V pass

Llama-3.1-8B shape on one analytical A100. Prompt 512, decode 256, `R=4`, block sizes 8, 16, 32, 64 and 128 against normal (autoregressive) decode at each batch.
**R calls per block, no K/V pass** (`--no-kv-pass`, `skip_kv_pass: true`): each block is `R = 4` refinement calls and no further call, which assumes the last refinement call already produced the block's keys and values. The default study adds one call per block to save them.
Decode attention is priced on the native roofline (`--attention-model native`).
Each cell is the speedup in total time, prefill plus decode: normal-decode total over block-diffusion total at the same batch. Above 1× block diffusion is faster. The best block size in each row is in bold.
Block diffusion is ahead of normal decode in 24 of the 35 cells.
With the best block size it can still win at batch 1, 4, 16, 32 and 64. The largest batch with a win is 64 (`b=128`, 1.20×).
No block size in the grid is ahead at batch 128 and 256. The closest: `b=128` at batch 128 (0.97×) and `b=128` at batch 256 (0.88×).
`b=128` is the best block size at every batch.
Every cell fits in the 80 GiB HBM.
`b=1`, `R=1` without the K/V pass matches autoregressive calls, FLOPs, prefill, decode, total, TTFT, tokens/s, and both memory peaks on all 7 coordinates in this sweep (max relative error 0.000e+00, tolerance 1e-06).

| batch | b=8 | b=16 | b=32 | b=64 | b=128 | best b | best speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.97× | 3.83× | 7.26× | 13.17× | **19.95×** | 128 | 19.95× |
| 4 | 1.90× | 3.48× | 5.40× | 6.83× | **8.05×** | 128 | 8.05× |
| 16 | 1.54× | 1.99× | 2.40× | 2.68× | **2.79×** | 128 | 2.79× |
| 32 | 1.16× | 1.42× | 1.61× | 1.70× | **1.75×** | 128 | 1.75× |
| 64 | 0.92× | 1.06× | 1.13× | 1.19× | **1.20×** | 128 | 1.20× |
| 128 | 0.80× | 0.88× | 0.93× | 0.96× | **0.97×** | 128 | 0.97× |
| 256 | 0.75× | 0.82× | 0.85× | 0.88× | **0.88×** | 128 | 0.88× |

Plot: `block_batch_grid.png`. Full rows, including normal decode and the `b=1`, `R=1` identity run at each batch, are in `block_batch_grid.csv`.
