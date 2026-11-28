# Block size × batch grid (analytical estimate)

Llama-3.1-8B shape on one analytical A100. Prompt 512, decode 256, `R=4`, block sizes 8, 16, 32, 64 and 128 against normal (autoregressive) decode at each batch.
Each block is `R` refinement calls and one more call that saves its keys and values: `R + 1 = 5` calls per block.
Decode attention is priced on the native roofline (`--attention-model native`).
Each cell is the speedup in total time, prefill plus decode: normal-decode total over block-diffusion total at the same batch. Above 1× block diffusion is faster. The best block size in each row is in bold.
Block diffusion is ahead of normal decode in 21 of the 35 cells.
With the best block size it can still win at batch 1, 4, 16, 32 and 64. The largest batch with a win is 64 (`b=128`, 1.03×).
No block size in the grid is ahead at batch 128 and 256. The closest: `b=128` at batch 128 (0.83×) and `b=128` at batch 256 (0.76×).
`b=128` is the best block size at every batch.
Every cell fits in the 80 GiB HBM.
`b=1`, `R=1` without the K/V pass matches autoregressive calls, FLOPs, prefill, decode, total, TTFT, tokens/s, and both memory peaks on all 7 coordinates in this sweep (max relative error 0.000e+00, tolerance 1e-06).

| batch | b=8 | b=16 | b=32 | b=64 | b=128 | best b | best speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.58× | 3.09× | 5.91× | 10.87× | **16.74×** | 128 | 16.74× |
| 4 | 1.54× | 2.86× | 4.50× | 5.75× | **6.84×** | 128 | 6.84× |
| 16 | 1.28× | 1.67× | 2.03× | 2.29× | **2.38×** | 128 | 2.38× |
| 32 | 0.97× | 1.20× | 1.37× | 1.45× | **1.50×** | 128 | 1.50× |
| 64 | 0.77× | 0.90× | 0.97× | 1.02× | **1.03×** | 128 | 1.03× |
| 128 | 0.68× | 0.75× | 0.80× | 0.82× | **0.83×** | 128 | 0.83× |
| 256 | 0.64× | 0.70× | 0.73× | 0.75× | **0.76×** | 128 | 0.76× |

Plot: `block_batch_grid.png`. Full rows, including normal decode and the `b=1`, `R=1` identity run at each batch, are in `block_batch_grid.csv`.
