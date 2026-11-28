# Block size × batch grid (analytical estimate)

Llama-3.1-8B shape on one analytical A100. Prompt 512, decode 256, `R=4`, block sizes 8, 16, 32, 64 and 128 against normal (autoregressive) decode at each batch.
Each block is `R` refinement calls and one more call that saves its keys and values: `R + 1 = 5` calls per block.
Each cell is the speedup in total time, prefill plus decode: normal-decode total over block-diffusion total at the same batch. Above 1× block diffusion is faster. The best block size in each row is in bold.
Block diffusion is ahead of normal decode in 18 of the 35 cells.
With the best block size it can still win at batch 1, 4, 16 and 32. The largest batch with a win is 32 (`b=128`, 1.36×).
No block size in the grid is ahead at batch 64, 128 and 256. The closest: `b=128` at batch 64 (0.93×), `b=128` at batch 128 (0.75×) and `b=16` at batch 256 (0.70×).
The best block size depends on the batch: `b=128` at batch 1, 4, 16, 32, 64 and 128; `b=16` at batch 256.
At batch 16, 32, 64, 128 and 256 the speedup goes up and down as `b` grows, so a larger block is not always the faster one.
Columns `b=32`, `b=64` and `b=128` are past the point where the simulator prices decode attention with its extended GEMM roofline instead of its native one (128 query rows per KV-head slice; a token is 4 of them with 32 heads over 8 KV heads). `--attention-model native` prices the grid on the native roofline throughout.
Every cell fits in the 80 GiB HBM.
`b=1`, `R=1` without the K/V pass matches autoregressive calls, FLOPs, prefill, decode, total, TTFT, tokens/s, and both memory peaks on all 7 coordinates in this sweep (max relative error 0.000e+00, tolerance 1e-06).

| batch | b=8 | b=16 | b=32 | b=64 | b=128 | best b | best speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.58× | 3.09× | 5.46× | 10.12× | **15.86×** | 128 | 15.86× |
| 4 | 1.54× | 2.86× | 3.64× | 5.01× | **6.30×** | 128 | 6.30× |
| 16 | 1.28× | 1.67× | 1.50× | 1.91× | **2.17×** | 128 | 2.17× |
| 32 | 0.97× | 1.20× | 0.98× | 1.20× | **1.36×** | 128 | 1.36× |
| 64 | 0.77× | 0.90× | 0.68× | 0.84× | **0.93×** | 128 | 0.93× |
| 128 | 0.68× | 0.75× | 0.56× | 0.68× | **0.75×** | 128 | 0.75× |
| 256 | 0.64× | **0.70×** | 0.51× | 0.62× | 0.68× | 16 | 0.70× |

Plot: `block_batch_grid.png`. Full rows, including normal decode and the `b=1`, `R=1` identity run at each batch, are in `block_batch_grid.csv`.
