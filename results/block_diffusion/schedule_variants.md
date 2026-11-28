# Schedule variants (analytical estimate)

Llama-3.1-8B shape on one analytical A100. Prompt 512, decode 256, `b=8`, `R=4`: the block-diffusion schedule with and without its two optional switches, against normal (autoregressive) decode at each batch.
The baseline is the required setup: `R` rounds per block and one more full-width call that saves the block's keys and values (class slides, BD3-LM Algorithm 2). `skip_kv_pass` drops that call, which assumes the last round already produced them; its decode time is exactly `R / (R + 1)` of the baseline's. `masked_only` makes each round only as wide as the positions still masked, an idealised lower bound on the sampler's work; the K/V call stays the whole block.
Decode calls for 256 tokens, at every batch: baseline 160; no K/V pass 128 (32 fewer, one per block); masked only 160 (the same); masked only + no K/V pass 128 (32 fewer, one per block).
Total time over the baseline's, at batch 1 / 16 / 64: no K/V pass 0.80× / 0.83× / 0.84×; masked only 1.00× / 0.93× / 0.84×; masked only + no K/V pass 0.80× / 0.76× / 0.68×.
Baseline: ahead of normal decode at batch 1 and 16, behind at batch 64.
No K/V pass: ahead of normal decode at batch 1 and 16, behind at batch 64.
Masked only: ahead of normal decode at batch 1 and 16, behind at batch 64.
Masked only + no K/V pass: ahead of normal decode at batch 1, 16 and 64.
Every run fits in the 80 GiB HBM.
`b=1`, `R=1` without the K/V pass matches autoregressive calls, FLOPs, prefill, decode, total, TTFT, tokens/s, and both memory peaks on all 3 coordinates in this sweep (max relative error 0.000e+00, tolerance 1e-06).

Speedup is normal-decode total time over the variant's, prefill plus decode.

| batch | normal s | baseline calls | baseline s | baseline speedup | no K/V pass calls | no K/V pass s | no K/V pass speedup | masked only calls | masked only s | masked only speedup | masked only + no K/V pass calls | masked only + no K/V pass s | masked only + no K/V pass speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.1368 | 160 | 1.9833 | 1.58× | 128 | 1.5940 | 1.97× | 160 | 1.9802 | 1.58× | 128 | 1.5909 | 1.97× |
| 16 | 3.9392 | 160 | 3.0783 | 1.28× | 128 | 2.5548 | 1.54× | 160 | 2.8490 | 1.38× | 128 | 2.3254 | 1.69× |
| 64 | 6.5100 | 160 | 8.4175 | 0.77× | 128 | 7.0982 | 0.92× | 160 | 7.0782 | 0.92× | 128 | 5.7589 | 1.13× |

Seconds until the first token: prefill plus one call for normal decode, prefill plus the first block's `R` rounds for block diffusion. The K/V call comes after the tokens.

| batch | normal | baseline | no K/V pass | masked only | masked only + no K/V pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0487 | 0.0852 | 0.0852 | 0.0851 | 0.0851 |
| 16 | 0.4741 | 0.5253 | 0.5253 | 0.5182 | 0.5182 |
| 64 | 1.8386 | 1.9827 | 1.9827 | 1.9413 | 1.9413 |

Full rows, including the `b=1`, `R=1` identity run at each batch, are in `schedule_variants.csv`.
