# Block diffusion on other models (analytical estimate)

`configs/hardware-config/course_project/a100_80GB_1gpu.yaml`, prompt 512, output 256, `b=8`, `R=4`, against normal decode at batch 1, 2, 4, 8, 16, 32, 64, 128 and 256.
Only the architecture is read from each model file. Speedup is normal total time over block-diffusion total time, prefill plus decode.
A block is `R` refinement calls and one more call that saves its keys and values: `R + 1 = 5` calls per block.
`b=1`, `R=1` without the K/V pass reproduced normal decode at all 54 model and batch points (max relative error 0.000e+00, tolerance 1e-06).

| model | architecture | layers | peak GiB at batch 1 | batch 1 | batch 16 | batch 64 | batch 256 | last batch ahead | first batch behind |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM3-4B | dense; MLA | 62 | 7.7 | 1.58× | 1.46× | 1.26× | 1.22× | 256 | none up to 256 |
| MiMo-7B | dense; GQA, 8 KV heads | 36 | 14.4 | 1.58× | 1.32× | 0.81× | 0.67× | 16 | 64 |
| Llama-3.1-8B | dense; GQA, 8 KV heads | 32 | 15.1 | 1.58× | 1.28× | 0.77× | 0.64× | 16 | 32 |
| Llama-2-13B | dense; MHA, 40 KV heads | 40 | 24.5 | 1.58× | 1.38× | 0.98× | 0.86× † | 32 | 64 |
| Qwen3-30B-A3B | MoE, 128 experts, top 8; GQA, 4 KV heads | 48 | 57.1 | 1.60× | 1.57× | 1.51× | 1.14× † | 256 | none up to 256 |
| Llama-3.1-70B | dense; GQA, 8 KV heads | 80 | 129.7 | 1.58× † | 1.25× † | 0.66× † | 0.50× † | 16 | 32 |

† peak memory exceeds the GPU at that batch. The time is still what the simulator prices.
Llama-3.1-70B does not fit on this GPU at any batch; it is here for its size only.

## One decode call at batch 64

Milliseconds per layer for a one-token call and for a call on a block of 8 tokens, at the middle of the output. Attention reads the KV cache. Everything else in the layer is projections, feed-forward and norms.

| model | attention, 1 token | attention, block | other, 1 token | other, block | ms per call, normal | ms per call, diffusion | diffusion ÷ normal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM3-4B | 0.887 | 0.988 | 0.174 | 0.332 | 66.0 | 82.2 | 1.25× |
| MiMo-7B | 0.229 | 0.308 | 0.286 | 0.796 | 19.2 | 40.7 | 2.12× |
| Llama-3.1-8B | 0.229 | 0.308 | 0.326 | 0.956 | 18.3 | 41.2 | 2.25× |
| Llama-2-13B | 0.956 | 1.055 | 0.419 | 1.202 | 55.2 | 90.5 | 1.64× |
| Qwen3-30B-A3B | 0.138 | 0.217 | 3.030 | 3.091 | 152.4 | 159.4 | 1.05× |
| Llama-3.1-70B | 0.240 | 0.398 | 0.929 | 3.089 | 94.6 | 280.2 | 2.96× |

Block diffusion makes `(R + 1) / b` = 5/8 of the calls, so it is ahead while its call costs less than 1.6 normal calls.

Plot: `model_study.png`. Every row, including the identity runs, is in `model_study.csv`; the per-layer split is in `call_breakdown.csv`.
