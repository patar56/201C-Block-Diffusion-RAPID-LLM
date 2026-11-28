# Block size × batch grid (analytical estimate), R calls per block, no K/V pass

Llama-3.1-8B shape on one analytical A100. Prompt 512, decode 256, `R=4`, block sizes 8, 16, 32, 64 and 128 against normal (autoregressive) decode at each batch.
**R calls per block, no K/V pass** (`--no-kv-pass`, `skip_kv_pass: true`): each block is `R = 4` refinement calls and no further call, which assumes the last refinement call already produced the block's keys and values. The default study adds one call per block to save them.
Each cell is the speedup in total time, prefill plus decode: normal-decode total over block-diffusion total at the same batch. Above 1× block diffusion is faster. The best block size in each row is in bold.
Block diffusion is ahead of normal decode in 22 of the 35 cells.
With the best block size it can still win at batch 1, 4, 16, 32 and 64. The largest batch with a win is 64 (`b=128`, 1.10×).
No block size in the grid is ahead at batch 128 and 256. The closest: `b=128` at batch 128 (0.88×) and `b=16` at batch 256 (0.82×).
The best block size depends on the batch: `b=128` at batch 1, 4, 16, 32, 64 and 128; `b=16` at batch 256.
At batch 16, 32, 64, 128 and 256 the speedup goes up and down as `b` grows, so a larger block is not always the faster one.
Columns `b=32`, `b=64` and `b=128` are past the point where the simulator prices decode attention with its extended GEMM roofline instead of its native one (128 query rows per KV-head slice; a token is 4 of them with 32 heads over 8 KV heads). `--attention-model native` prices the grid on the native roofline throughout.
Every cell fits in the 80 GiB HBM.
`b=1`, `R=1` without the K/V pass matches autoregressive calls, FLOPs, prefill, decode, total, TTFT, tokens/s, and both memory peaks on all 7 coordinates in this sweep (max relative error 0.000e+00, tolerance 1e-06).

| batch | b=8 | b=16 | b=32 | b=64 | b=128 | best b | best speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.97× | 3.83× | 6.72× | 12.29× | **18.95×** | 128 | 18.95× |
| 4 | 1.90× | 3.48× | 4.40× | 5.98× | **7.44×** | 128 | 7.44× |
| 16 | 1.54× | 1.99× | 1.79× | 2.26× | **2.55×** | 128 | 2.55× |
| 32 | 1.16× | 1.42× | 1.17× | 1.42× | **1.60×** | 128 | 1.60× |
| 64 | 0.92× | 1.06× | 0.82× | 0.99× | **1.10×** | 128 | 1.10× |
| 128 | 0.80× | 0.88× | 0.67× | 0.80× | **0.88×** | 128 | 0.88× |
| 256 | 0.75× | **0.82×** | 0.61× | 0.73× | 0.80× | 16 | 0.82× |

Plot: `block_batch_grid.png`. Full rows, including normal decode and the `b=1`, `R=1` identity run at each batch, are in `block_batch_grid.csv`.
