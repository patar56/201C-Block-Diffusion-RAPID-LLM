# Published diffusion-LM timings against RAPID-LLM

These are analytical estimates. The published numbers are measurements from the cited paper.

## Speedup of a block-wise prefix KV cache (Fast-dLLM, LLaDA-8B, A100, batch 1)

Published (Fast-dLLM Table 1 (LLaDA-8B-Instruct, A100, batch 1), +Cache over the LLaDA baseline). Block 32, one token per step, so the step count equals the generation length:

| benchmark | prompt | gen 256 | gen 512 |
| --- | --- | ---: | ---: |
| HumanEval | 0-shot | 1.3× | 1.6× |
| MATH | 4-shot | 2.6× | 2.5× |
| MBPP | 3-shot | 2.8× | 2.3× |
| GSM8K | 5-shot | 3.2× | 3.3× |

Estimated here. Without the cache every step is a full forward over prompt + response. With it, each block is one full forward and 31 calls on the block and the rest of the response, reading the cached prefix:

| generation length | prompt 128 | prompt 256 | prompt 512 | prompt 1024 | prompt 2048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 | 1.59× | 2.03× | 2.69× | 3.89× | 6.07× |
| 512 | 1.64× | 1.94× | 2.42× | 3.36× | 4.85× |

Every cached call here is 32 or more positions wide, where RAPID-LLM prices decode attention on its extended roofline (`REPORT.md` section 7.5). The same estimate with decode attention kept on the native roofline (`decode_attention_model: native`):

| generation length | prompt 128 | prompt 256 | prompt 512 | prompt 1024 | prompt 2048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 | 1.67× | 2.14× | 2.86× | 4.21× | 6.74× |
| 512 | 1.71× | 2.03× | 2.55× | 3.58× | 5.30× |

The paper does not give prompt lengths. A 0-shot HumanEval prompt is on the order of 100 to 200 tokens and a 3- to 5-shot prompt on the order of 500 to 1,000.

## Seconds per step (Fast-dLLM Figure 1(c), GSM8K 8-shot, generation length 1024)

Published: 0.26 s without a cache, 0.14 s with the prefix cache, 0.09 s with the dual cache, at about 140 steps for the cached runs.

| prompt | full forward s | prefix cache, average step s | dual cache, average step s |
| ---: | ---: | ---: | ---: |
| 1024 | 0.133 | 0.065 | 0.042 |
| 1536 | 0.166 | 0.075 | 0.050 |
| 2048 | 0.205 | 0.085 | 0.059 |

The average step is over 140 steps, of which 32 are the full forward that starts a block.

LLaDA-8B is stood in for by the course Llama-3.1-8B file (same depth and width, 8 KV heads where LLaDA has 32).
