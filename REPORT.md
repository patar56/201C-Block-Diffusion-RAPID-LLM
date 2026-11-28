# Block Diffusion LLM on RAPID-LLM

ECE 201C Project 3. Patrick Argento and George Wilfert.

This report covers the problem, the model, the implementation, the required evaluation, the case studies, the comparison with published data, the checks, and how to reproduce every number. Per-study tables with every row are in `results/`.

## 1. Summary

A block diffusion LLM writes `b` tokens per block and refines each block over `R` model calls. The class slides add one more call per block that saves the block’s keys and values (the K/V pass); the written assignment does not mention it. Every result is given for both schedules, with the slides’ schedule as the main line. On Llama-3.1-8B, one A100 80 GB and a 512-token prompt, with `b=8`, `R=4`:

| | with the K/V pass (class slides) | without the K/V pass (`PROJECTS.md`) |
| --- | --- | --- |
| calls per block | `R + 1 = 5` | `R = 4` |
| model calls, against normal decode | 5/8 | 1/2 |
| speedup at batch 1 | 1.57–1.58× | 1.95–1.97× |
| speedup at batch 16 | 1.24–1.28× | 1.46–1.54× |
| speedup at batch 64 | 0.77–0.81× (takes 23–29% longer) | 0.92–0.93× (takes 7–9% longer) |
| break-even batch, A100 | between 16 and 32 | between 32 and 64 |
| break-even batch, H100 | between 32 and 64 | between 128 and 256 |
| FLOPs, against normal decode | 5× | 4× |

Peak memory is the same for normal decode and for both schedules. Section 7.11 has the full side-by-side table.

- **Why it wins.** It makes fewer calls, and at small batch a call on a block costs about the same as a call on one token, because both mostly read the 8B weights.
- **Why it stops winning.** Every token is processed `R + 1` times. As the batch grows a call becomes compute-bound, and 5/8 of the calls at more than 1.6 times the cost is a loss. Without the K/V pass it is half the calls at more than twice the cost.
- **What moves the break-even.** A larger block, fewer rounds, a GPU with more compute per byte of memory bandwidth, and a sampler that recomputes only still-masked tokens all move it out. More rounds and a longer prompt bring it in.
- **Model size does not set the break-even; what a call spends its time on does.** Three dense models from 7B to 70B fall behind together. An MLA model and a mixture-of-experts model stay ahead to batch 256.
- **The slides’ own sweep agrees.** Every schedule is ahead at batch 1, `b=16`, `R=2` is the best schedule at every larger batch, and the `R=8` schedules are behind by batch 32.
- **The K/V pass changes the numbers, not the picture.** It adds one call per block and nothing else, and it moves each break-even by about one doubling of the batch.
- **Against published data.** Normal decode at batch 1 is within 3–15% of measured Llama-2 speeds on an A100. With short prompts the simulator is 6–37% slower than measured servers at batch 16–64 and 51% slower at batch 256, so the real break-even batch is probably larger than our estimate.

These are analytical estimates from RAPID-LLM. They are not measured LLaDA or BD3-LM speeds.

## 2. Problem statement

A normal (autoregressive) LLM writes one token per model call. A block diffusion LLM writes its output in blocks of `b` tokens. Each block starts as `b` unknown positions and is refined over `R` model calls. Every call processes all `b` positions at once and reads the KV cache of all earlier text. When the block is done it joins the context and the next block starts.

So a decode call handles `b` tokens instead of one. The weights and the KV cache are read once per call, but the compute grows with `b`. The question is what that trade does to time and memory on real hardware.

The assignment (`PROJECTS.md`, Project 3) asks for two things:

1. **Model block diffusion in RAPID-LLM and compare it with normal decode.** Report total time, number of model calls and peak memory at: Llama-3.1-8B, batch 1, 16 and 64, prompt 512, output 128 and 256, `b=8`, `R=4`.
2. **Case studies of our own.** Change the hardware, the model, the batch size or the sequence lengths, and find where the feature helps, where it stops helping, and why.

The rules: inference only, one GPU, all settings in the model config, and the shared hardware configs are not edited.

The class slides for the project add three things that the written assignment does not repeat:

- **The schedule.** "Run R rounds per block, recomputing its K/V; then one more pass to save final K/V."
- **FLOPs.** "Report: Time, calls, FLOPs and peak memory."
- **Validation.** "Validate your model against some published data (papers, blogs, benchmarks,…)."

We follow the slides on all three. The slides are marked preliminary, so where they differ from `PROJECTS.md` both versions are reported.

## 3. Background

- **LLaDA** (Nie et al., arXiv:2502.09992) is a masked diffusion LM. One sampling step is a full forward over the prompt and the whole response. It has no KV cache, so its steps are repeated prefills of length `prompt + output`. That is a different cost model from the required evaluation. Section 8.2 prices it once, as the baseline of a published comparison.
- **Block Diffusion / BD3-LM** (Arriola et al., arXiv:2503.09573) is autoregressive across blocks and diffusion inside a block. Its Algorithm 2 samples a block conditioned on the cached keys and values of earlier blocks, then runs the model once more on the finished block to produce that block’s keys and values. This is the loop we cost.
- **The K/V pass in published code.** The BD3-LM authors’ sampler runs it (`store_kv=True` in `diffusion.py` of `kuleshov-group/bd3lms`) and does not count it in the step count it reports. The Fast-dLLM v2 code runs the same block-only pass.
- **The course framing.** The slides fix the inner loop at `R` refinement rounds on the whole block and one K/V pass, `R + 1` calls per block, with no learned or adaptive schedule. `PROJECTS.md` describes a block as "refined over R model calls".

BD3-LM’s statement that a block size of one matches autoregressive decode is about quality. Our `b=1`, `R=1` check is only a cost identity with RAPID-LLM’s one-token decode. Nothing in this report models output quality.

## 4. The model

### 4.1 What one call costs

Stock decode (`llm_util.autoregressive_decoder_gemm`) builds one forward whose query length is 1 and whose attention keys cover the whole context. Block diffusion changes the query length and nothing else about the graph:

| Operator | Normal decode (`b=1`) | One block-diffusion call |
| --- | --- | --- |
| QKV, output projection, FFN, LM head | `batch × 1` rows | `batch × b` rows (the live block only) |
| Attention score and output | 1 query, keys = context | `b` queries, keys = cached prefix + `b` |
| LayerNorm, residual | sequence 1 | sequence `b` |
| KV cache read | context grows by 1 each token | prefix reused; the block’s K/V are recomputed every call |
| KV cache write | 1 token after the step | `b` tokens after the block’s last call |

Attention stays on the decode GEMM path. The prefill FlashAttention kernel is not used for a block.

### 4.2 What a block and a whole output cost

- **A block costs exactly `R + 1` calls:** `R` refinement rounds and the K/V pass. All are on the whole block and share the same context, so this is a multiplication, not an interpolation.
- **Blocks are integrated with RAPID-LLM’s existing sampler:** the first and last block are priced and joined with a straight line (trapezoid rule), as RAPID-LLM already does for normal decode.
- **A shorter last block,** when `b` does not divide the output length, is priced on its own and added after the integration.
- **Model calls are counted, not timed:** `output` for normal decode and `ceil(output / b) × (R + 1)` for block diffusion. Prefill is one more call for both.
- **Time to first token** is prefill plus the first block’s `R` rounds. The tokens are final before the K/V pass, and no token is shown early inside a block.

Normal decode is the `b=1`, `R=1` case of the same loop with the K/V pass off. With the pass on, `b=1`, `R=1` is two calls per token and is not normal decode.

### 4.3 Memory

The reported peak is the larger of the prefill peak and the decode peak.

- **Normal decode peak:** activations for 1 position, KV cache for the full sequence.
- **Block diffusion decode peak:** activations for `min(b, output)` positions, KV cache for the full sequence.

Committed blocks stay in the KV cache, so the KV size at the end of generation is the same as for normal decode.

### 4.4 Position-passes and FLOPs

- **A position-pass** is one position in one call, the unit the slides use. The count is exact: the sum over all decode calls of batch × call width. Normal decode does `batch × output` of them and block diffusion `batch × output × (R + 1)`.
- **FLOPs** are the GEMM FLOPs of all decode calls for the whole batch: per layer, the simulator’s own counts for the QKV, attention, output-projection and feed-forward GEMMs, plus the LM head GEMM, which we add because the simulator records no FLOPs for it. Prefill is not included.
- **A sanity check.** Normal decode on Llama-3.1-8B is 1.53e10 FLOPs per token, about twice its matrix weights. Block diffusion at `b=8`, `R=4` is 5.00× that, the same ratio as the position-passes.
- **A caveat.** On a mixture-of-experts model the FLOPs follow the simulator’s pricing, which runs every expert on every call. That is not a count of routed tokens, and we do not quote FLOPs for that model.

### 4.5 Optional switches

Three `project_param` settings, all off by default.

- **`skip_kv_pass`** drops the K/V pass: a block is `R` calls, as `PROJECTS.md` reads. It assumes the last refinement call already produced the block’s final keys and values. Decode time is exactly `R / (R + 1)` of the default, and prefill, time to first token and memory do not change. The study scripts take `--no-kv-pass`, which sets it on every block-diffusion run.
- **`masked_only`** models a sampler that does no work for a position once it is revealed, under a linear unmasking schedule. Round `r` of `R` on a block of `q` tokens is `ceil(q × (R − r + 1) / R)` positions wide and the K/V pass stays the whole block, so `b=8`, `R=4` runs calls of 8, 6, 4, 2 and 8 positions. This is an idealised lower bound. The default is the upper bound, and a real sampler lands between the two.
- **`decode_attention_model: native`** is a sensitivity check on the simulator, not a schedule setting. See section 7.5.

### 4.6 What is left out

- Output quality, perplexity, and which `(b, R)` matches normal decode.
- Adaptive or confidence-based remasking, and any schedule not fixed in advance.
- Full-sequence LLaDA (no KV cache) as a schedule of its own.
- A cheaper dedicated kernel for the K/V pass (no LM head, no sampling).
- FlashAttention for wide blocks.
- A causal mask inside the block, which would drop a small triangle of work.
- Classifier-free guidance, which would be an extra forward per step.
- More than one GPU, training, and the other course projects.

## 5. Implementation

The code is the `course` branch of `gkarfakis19/Rapid-LLM` with the project added. The project is the diff against that branch.

| File | What changed |
| --- | --- |
| `block_diffusion.py` (new) | `DecodeSchedule`: reads the settings, and answers how many calls a block takes, how wide each is, and how many calls and position-passes the whole output takes. |
| `llm_util.py` | The course helper H2, `query_tokens`, is filled in. Every literal 1 in the decode GEMM shapes became `query_tokens`. |
| `simulate_inference_graph.py` | The decode loop runs over blocks instead of tokens, with the shorter last block priced on its own. Each step also carries its FLOPs. |
| `inference_timing.py` | Per-call output length, decode memory peak for a block, model calls, position-passes, FLOPs, time to first token, and the attention-pricing switch. |
| `run_perf.py` | The results file reports the schedule, the model-call count, the position-passes and the FLOPs. |

All settings go in the model YAML’s `project_param` block (course helper H1). The hardware files are not edited. A missing block means stock normal decode.

```yaml
project_param:
  decode_mode: block_diffusion   # or autoregressive (the default)
  block_size: 8                  # b
  diffusion_rounds: 4            # R
  skip_kv_pass: false            # optional: true drops the K/V pass, R calls per block
  masked_only: false             # optional: later rounds only as wide as the masked positions
  decode_attention_model: extended   # optional: or native, see section 7.5
```

`configs/model-config/course_project/Llama3.1-8B_inf_block_diffusion.yaml` is the course Llama file with this block and one required workload. With no `project_param` block every number is unchanged from the course branch: the stock Llama config gives prefill 0.0661s, decode 12.4618s and total 12.5279s, the figures in the course `README.md`.

## 6. Required evaluation

`configs/model-config/course_project/Llama3.1-8B_inf.yaml` on `configs/hardware-config/course_project/a100_80GB_1gpu.yaml`, prompt 512, `b=8`, `R=4`. A model call is one decode forward pass of the whole model. Total time is prefill plus decode for the whole batch. Speedup is normal total time over diffusion total time; below 1 means block diffusion is slower. Peak memory is per GPU.

With the K/V pass (4 refinement calls and the K/V pass, 5 calls per block):

| batch | output | calls, normal | calls, diffusion | total s, normal | total s, diffusion | speedup | peak GiB, both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 128 | 80 | 1.5862 | 1.0094 | 1.57× | 15.142 |
| 1 | 256 | 256 | 160 | 3.1368 | 1.9833 | 1.58× | 15.142 |
| 16 | 128 | 128 | 80 | 2.1912 | 1.7613 | 1.24× | 17.914 |
| 16 | 256 | 256 | 160 | 3.9392 | 3.0783 | 1.28× | 17.914 |
| 64 | 128 | 128 | 80 | 4.1307 | 5.0865 | 0.81× | 26.785 |
| 64 | 256 | 256 | 160 | 6.5100 | 8.4175 | 0.77× | 26.785 |

Without the K/V pass (`skip_kv_pass: true`, 4 calls per block). Normal decode and peak memory are as above:

| batch | output | calls, diffusion | total s, diffusion | speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 64 | 0.8149 | 1.95× |
| 1 | 256 | 128 | 1.5940 | 1.97× |
| 16 | 128 | 64 | 1.5012 | 1.46× |
| 16 | 256 | 128 | 2.5548 | 1.54× |
| 64 | 128 | 64 | 4.4334 | 0.93× |
| 64 | 256 | 128 | 7.0982 | 0.92× |

Position-passes and FLOPs, decode only, for the whole batch:

| batch | output | position-passes, normal | position-passes, with the pass | position-passes, without | FLOPs ×10¹², normal | FLOPs ×10¹², with the pass | FLOPs ×10¹², without |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 128 | 640 | 512 | 1.96 | 9.80 | 7.84 |
| 1 | 256 | 256 | 1280 | 1024 | 3.93 | 19.64 | 15.71 |
| 16 | 128 | 2048 | 10240 | 8192 | 31.36 | 156.79 | 125.43 |
| 16 | 256 | 4096 | 20480 | 16384 | 62.85 | 314.26 | 251.41 |
| 64 | 128 | 8192 | 40960 | 32768 | 125.43 | 627.16 | 501.73 |
| 64 | 256 | 16384 | 81920 | 65536 | 251.41 | 1257.06 | 1005.65 |

![Required evaluation: total time at each batch and output length, with and without the K/V pass](results/block_diffusion/required_eval.png)

- **Model calls fall to 5/8,** and to half without the K/V pass, at every batch.
- **Time follows the calls only at small batch.** The speedup is the call ratio at batch 1, smaller at batch 16, and below 1 at batch 64; the next subsection says why.
- **FLOPs are 5× normal decode’s at every point,** 4× without the K/V pass.
- **Peak memory does not move.** Prefill sets the peak at every point and is the same for both. The decode-phase peak is higher for block diffusion by 2 MiB at batch 1, 27 MiB at batch 16 and 110 MiB at batch 64. Everything fits in 80 GiB.
- **The first token arrives later.** At batch 1 the first block lands at 0.085s, against 0.049s for the first token of normal decode, with or without the K/V pass. RAPID-LLM counts prefill (0.037s) and one decode call for normal decode; a server that emits the first token from the prompt forward would show 0.037s.

Per-call times, first-token times and decode-phase peaks for every point are in `results/block_diffusion/required_eval.md`.

### Why the win fades with batch

Every call pays a fixed cost, reading the weights, and a variable cost, compute that grows with the token positions in the call. Block diffusion makes 5/8 of the calls here, so it wins only while one of its calls costs less than 8/5 = 1.6 normal calls. Without the K/V pass it makes half the calls and can afford 2.

| batch | positions per call, normal | positions per call, diffusion | ms per call, normal | ms per call, diffusion | diffusion ÷ normal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 8 | 12.1 | 12.2 | 1.00× |
| 16 | 16 | 128 | 13.6 | 16.4 | 1.20× |
| 64 | 64 | 512 | 18.3 | 41.2 | 2.25× |

At batch 1 the call is almost all weight reading, so seven extra positions are nearly free. At batch 64 the weight read is a small part of a 41 ms call. Across a 256-token output block diffusion does 81,920 position-passes against 16,384 and saves 96 weight reads. Memory is not the limit: the crossover happens below 27 GiB of 80.

## 7. Case studies

Same model and one A100, batch 1, prompt 512, output 256, `b=8`, `R=4`, unless a section says otherwise. Sections 7.1 to 7.8 are Llama-3.1-8B, 7.9 is five other models, 7.10 is the sweep the class slides suggest, and 7.11 puts the two schedules side by side.

Every study is run with and without the K/V pass. Tables give both, and a cell written `x / y` is with the pass / without it. Plots are with the pass; the no-pass plots and full tables are in the matching `results/block_diffusion_no_kv_pass*` directory. Normal decode and the cost of one call are the same in both; only the number of calls per block differs.

### 7.1 Block size and rounds

Full tables: `results/block_diffusion/comparison.md` and `results/block_diffusion_no_kv_pass/comparison.md`. At `R=4`:

| b | calls, with the pass | total s | speedup | calls, without | total s | speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1280 | 15.5379 | 0.20× | 1024 | 12.4376 | 0.25× |
| 2 | 640 | 7.7924 | 0.40× | 512 | 6.2412 | 0.50× |
| 4 | 320 | 3.9197 | 0.80× | 256 | 3.1431 | 1.00× |
| 8 | 160 | 1.9833 | 1.58× | 128 | 1.5940 | 1.97× |
| 16 | 80 | 1.0151 | 3.09× | 64 | 0.8194 | 3.83× |
| 32 | 40 | 0.5743 | 5.46× | 32 | 0.4668 | 6.72× |
| 64 | 20 | 0.3100 | 10.12× | 16 | 0.2553 | 12.29× |

- **Block diffusion only helps when `b > R + 1`.** `b=4` at `R=4` makes more calls than normal decode and is slower. Without the K/V pass the rule is `b > R`, and `b=4` ties.
- **At batch 1 the speedup tracks the ratio of calls and falls short of it as `b` grows.** `b=64` would be 12.8× by calls and is 10.1× in time, because a 64-token call costs 13.7 ms against 12.1 ms. Without the pass it would be 16× and is 12.3×.
- **Part of that shortfall is the simulator’s attention step** (section 7.5). Without the step `b=64` is 10.9×, or 13.2× without the pass.
- **Rounds work the other way.** At `b=8`: `R=1` is 3.85×, `R=2` is 2.60×, `R=4` is 1.58× and `R=8`, nine calls for eight tokens, is 0.89×. Without the pass they are 7.36×, 3.85×, 1.97× and a tie.
- **A schedule without the pass costs exactly what the schedule with the pass and one round fewer costs.** `R=2` without and `R=1` with are both 64 calls and 0.8153s.

`R=1` is one refinement call per block, an optimistic schedule and not a quality claim.

### 7.2 Memory bandwidth

The hardware file is not edited. The scale is applied to a copy in memory.

| HBM scale | normal total s | diffusion total s, with the pass | speedup | diffusion total s, without | speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 4.9623 | 3.1376 | 1.58× | 2.5197 | 1.97× |
| 1 | 3.1368 | 1.9833 | 1.58× | 1.5940 | 1.97× |
| 2 | 2.2284 | 1.4104 | 1.58× | 1.1354 | 1.96× |
| 4 | 1.8281 | 1.1581 | 1.58× | 0.9333 | 1.96× |

Faster memory speeds both up and leaves the ratio alone. At batch 1 normal decode and block diffusion are bound by the same weight read, so the knob that sets the win is the number of calls.

### 7.3 Batch size

Batch doubles until the first point that does not fit in 80 GiB. Full tables: `results/block_diffusion/batch_sweep.md` and `results/block_diffusion_no_kv_pass/batch_sweep.md`.

| batch | total s, normal | total s, with the pass | speedup | total s, without | speedup | diffusion call ÷ normal call | peak GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.1368 | 1.9833 | 1.58× | 1.5940 | 1.97× | 1.00× | 15.142 |
| 2 | 3.1898 | 2.0357 | 1.57× | 1.6414 | 1.94× | 1.01× | 15.327 |
| 4 | 3.2981 | 2.1430 | 1.54× | 1.7388 | 1.90× | 1.02× | 15.696 |
| 8 | 3.5111 | 2.3540 | 1.49× | 1.9300 | 1.82× | 1.03× | 16.436 |
| 16 | 3.9392 | 3.0783 | 1.28× | 2.5548 | 1.54× | 1.20× | 17.914 |
| 32 | 4.7955 | 4.9376 | 0.97× | 4.1328 | 1.16× | 1.66× | 20.871 |
| 64 | 6.5100 | 8.4175 | 0.77× | 7.0982 | 0.92× | 2.25× | 26.785 |
| 128 | 10.4174 | 15.3844 | 0.68× | 13.0342 | 0.80× | 2.77× | 38.613 |
| 256 | 18.8917 | 29.7161 | 0.64× | 25.2251 | 0.75× | 3.09× | 62.270 |
| 512 | 35.4536 | 57.8060 | 0.61× | 49.1479 | 0.72× | 3.31× | 109.582 † |

† does not fit in 80 GiB.

![Batch sweep: tokens per second and the ratio against normal decode](results/block_diffusion/batch_sweep.png)

- **The break-even batch is between 16 and 32.** Block diffusion is ahead at 16 and just behind at 32. The plot shows decode alone; the table is total time.
- **The call ratio explains it.** Through batch 8 the two calls cost about the same. At batch 32 a diffusion call costs 1.66 normal calls, past the 1.6 that 5/8 of the calls can afford.
- **Without the K/V pass the break-even is between 32 and 64.** Half the calls can afford 2 normal calls, so the batch-32 call is inside the budget and the batch-64 call at 2.25× is not.

### 7.4 Block size × batch

The required `b=8` is not the best block size once the batch grows. Speedup in total time at `R=4`, with the K/V pass / without it; the best block size in each row is in bold. Full tables: `results/block_diffusion/block_batch_grid.md` and `results/block_diffusion_no_kv_pass/block_batch_grid.md`.

| batch | b=8 | b=16 | b=32 | b=64 | b=128 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.58× / 1.97× | 3.09× / 3.83× | 5.46× / 6.72× | 10.12× / 12.29× | **15.86× / 18.95×** |
| 4 | 1.54× / 1.90× | 2.86× / 3.48× | 3.64× / 4.40× | 5.01× / 5.98× | **6.30× / 7.44×** |
| 16 | 1.28× / 1.54× | 1.67× / 1.99× | 1.50× / 1.79× | 1.91× / 2.26× | **2.17× / 2.55×** |
| 32 | 0.97× / 1.16× | 1.20× / 1.42× | 0.98× / 1.17× | 1.20× / 1.42× | **1.36× / 1.60×** |
| 64 | 0.77× / 0.92× | 0.90× / 1.06× | 0.68× / 0.82× | 0.84× / 0.99× | **0.93× / 1.10×** |
| 128 | 0.68× / 0.80× | 0.75× / 0.88× | 0.56× / 0.67× | 0.68× / 0.80× | **0.75× / 0.88×** |
| 256 | 0.64× / 0.75× | **0.70× / 0.82×** | 0.51× / 0.61× | 0.62× / 0.73× | 0.68× / 0.80× |

![Speedup by batch and block size, with the K/V pass](results/block_diffusion/block_batch_grid.png)

- **A larger block moves the break-even batch out, by one step.** At batch 32, `b=8` is behind and `b=16`, `b=64` and `b=128` are ahead. No block size is ahead at batch 64, 128 or 256.
- **Without the K/V pass the same happens one batch later.** Every block size is ahead at batch 32. At batch 64 `b=8` is behind and `b=16` and `b=128` are ahead. Nothing is ahead at batch 128 or 256.
- **The gain from a larger block shrinks with batch.** Going from `b=8` to `b=128` is worth 10× at batch 1 and 1.2× at batch 64, under both schedules. At a large batch the weight read is no longer most of the call.
- **`b=32` dips below `b=16` and `b=64` from batch 16 up.** That is the simulator, not the schedule. The next section removes it.

### 7.5 A step in the simulator’s attention pricing

RAPID-LLM prices a 2-byte GEMM with its native tile roofline when `min(m, n) < 128` and with its extended roofline otherwise (`extended_timing.py`, the “skinny GEMV” gate). Decode attention is priced one (batch × KV head) slice at a time. Its `m` is the tokens per call times the query heads per KV head, which is `4b` for Llama-3.1-8B, so at `b=32` attention crosses the gate. At batch 16 the attention time of one layer goes from 0.11 ms at `b=24` to 0.67 ms at `b=32`, and then stays almost flat to `b=64`. Normal decode never crosses it (`m=4`), and the required `b=8` is below it.

The step is a switch between two cost models, not an operand outgrowing a cache. The threshold does not depend on batch, or on context length once the context is 128 tokens or more.

`project_param.decode_attention_model: native` (`--attention-model native` in the case-study script) keeps decode attention on the native roofline on both sides. Nothing else is repriced, the course code is not edited, and below the boundary the two settings give identical numbers. The grid of section 7.4 priced that way, with the K/V pass / without it, from `results/block_diffusion_native_attention/` and `results/block_diffusion_no_kv_pass_native_attention/`:

| batch | b=8 | b=16 | b=32 | b=64 | b=128 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.58× / 1.97× | 3.09× / 3.83× | 5.91× / 7.26× | 10.87× / 13.17× | **16.74× / 19.95×** |
| 4 | 1.54× / 1.90× | 2.86× / 3.48× | 4.50× / 5.40× | 5.75× / 6.83× | **6.84× / 8.05×** |
| 16 | 1.28× / 1.54× | 1.67× / 1.99× | 2.03× / 2.40× | 2.29× / 2.68× | **2.38× / 2.79×** |
| 32 | 0.97× / 1.16× | 1.20× / 1.42× | 1.37× / 1.61× | 1.45× / 1.70× | **1.50× / 1.75×** |
| 64 | 0.77× / 0.92× | 0.90× / 1.06× | 0.97× / 1.13× | 1.02× / 1.19× | **1.03× / 1.20×** |
| 128 | 0.68× / 0.80× | 0.75× / 0.88× | 0.80× / 0.93× | 0.82× / 0.96× | **0.83× / 0.97×** |
| 256 | 0.64× / 0.75× | 0.70× / 0.82× | 0.73× / 0.85× | 0.75× / 0.88× | **0.76× / 0.88×** |

![Speedup by batch and block size, decode attention on the native roofline, with the K/V pass](results/block_diffusion_native_attention/block_batch_grid.png)

- **Only the `b ≥ 32` columns move.** The speedup now rises steadily with block size at every batch and flattens out: at batch 64 the last doubling, `b=64` to `b=128`, adds 0.01×.
- **With the K/V pass the pricing decides one batch.** As shipped, the best block size is behind at batch 64 (0.93×). On the native roofline `b=64` and `b=128` are just ahead there (1.02× and 1.03×). Under both, block diffusion at `R=4` is ahead through batch 32 and behind from batch 128.
- **Without the K/V pass the two pricings agree** on which batches are ahead: through batch 64 (best 1.10× as shipped, 1.20× native) and behind from batch 128 (0.88× and 0.97×).
- **We do not know which pricing is closer to a real A100.** The native one sits near the memory-bandwidth roofline.

### 7.6 Schedule variants

The baseline is the required setup, with the K/V pass. The two schedule switches of section 4.5 are applied alone and together, against normal decode. Full table: `results/block_diffusion/schedule_variants.md`.

| batch | normal s | baseline | no K/V pass | masked only | masked only + no K/V pass |
| ---: | ---: | --- | --- | --- | --- |
| 1 | 3.1368 | 160 calls, 1.9833s, 1.58× | 128 calls, 1.5940s, 1.97× | 160 calls, 1.9802s, 1.58× | 128 calls, 1.5909s, 1.97× |
| 16 | 3.9392 | 160 calls, 3.0783s, 1.28× | 128 calls, 2.5548s, 1.54× | 160 calls, 2.8490s, 1.38× | 128 calls, 2.3254s, 1.69× |
| 64 | 6.5100 | 160 calls, 8.4175s, 0.77× | 128 calls, 7.0982s, 0.92× | 160 calls, 7.0782s, 0.92× | 128 calls, 5.7589s, 1.13× |

- **Dropping the K/V pass removes a fifth of the calls** and a fifth of the decode time. Total time is 0.80×, 0.83× and 0.84× of the baseline’s at batch 1, 16 and 64.
- **Masked-only rounds do nothing at batch 1 and a lot at batch 64.** At batch 1 a narrower call still reads all the weights. At batch 64 the call is compute-bound and the narrower rounds bring the total to 0.84× of the baseline’s.
- **Only the two together are ahead at batch 64** (1.13×). Either one alone stays behind (0.92×).
- **Time to first token barely moves.** The K/V pass comes after the tokens. Masked-only rounds bring the first block in slightly earlier: 1.94s against 1.98s at batch 64.

### 7.7 A faster GPU

The batch sweep of section 7.3 on the course’s H100 file, `configs/hardware-config/course_project/H100_SXM5_80GB.yaml`, also one GPU and read as it is. Results: `results/block_diffusion_h100/` and `results/block_diffusion_no_kv_pass_h100/`.

| batch | A100 speedup, with the pass | A100 speedup, without | H100 total s, normal | H100 total s, with the pass | H100 speedup | H100 total s, without | H100 speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.58× | 1.97× | 2.3810 | 1.5007 | 1.59× | 1.2044 | 1.98× |
| 2 | 1.57× | 1.94× | 2.4123 | 1.5297 | 1.58× | 1.2299 | 1.96× |
| 4 | 1.54× | 1.90× | 2.4773 | 1.5902 | 1.56× | 1.2831 | 1.93× |
| 8 | 1.49× | 1.82× | 2.6086 | 1.7122 | 1.52× | 1.3907 | 1.88× |
| 16 | 1.28× | 1.54× | 2.8700 | 2.1026 | 1.36× | 1.7229 | 1.67× |
| 32 | 0.97× | 1.16× | 3.3941 | 2.8351 | 1.20× | 2.3487 | 1.45× |
| 64 | 0.77× | 0.92× | 4.4421 | 4.6539 | 0.95× | 3.8836 | 1.14× |
| 128 | 0.68× | 0.80× | 6.7673 | 7.9488 | 0.85× | 6.6776 | 1.01× |
| 256 | 0.64× | 0.75× | 11.3367 | 14.9220 | 0.76× | 12.5722 | 0.90× |
| 512 † | 0.61× | 0.72× | 21.0432 | 29.0416 | 0.72× | 24.5001 | 0.86× |

† batch 512 does not fit on either GPU.

- **The H100 moves the break-even batch out by a factor of two,** to between 32 and 64. Without the K/V pass it moves out by a factor of four, to between 128 and 256.
- **The two hardware files differ more in compute than in memory bandwidth.** The H100 file has 1.7× the HBM bandwidth (3350 against 1986 GB/s) and roughly 3× the nominal compute rate (flops per tensor core, core count and clock, read from the config fields).
- **A GPU with more compute per byte of bandwidth favours block diffusion,** which spends its extra work on compute and saves on weight reads. Scaling bandwidth alone (section 7.2) did nothing for the ratio.
- **Why the schedules sit further apart here.** On the H100 a block call costs 1.69 normal calls at batch 64 and 1.97 at batch 128: under the 2 that half the calls can afford and over the 1.6 that 5/8 of the calls can.

### 7.8 Prompt length

Batch 1, output 1024. The full grids, with output 64 to 4096, are `results/block_diffusion/length_sweep.md` and `results/block_diffusion_no_kv_pass/length_sweep.md`.

| prompt | prefill s | total s, normal | total s, with the pass | speedup | total s, without | speedup | peak GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.0150 | 12.3975 | 7.8019 | 1.59× | 6.2445 | 1.99× | 15.100 |
| 512 | 0.0366 | 12.4637 | 7.8481 | 1.59× | 6.2858 | 1.98× | 15.146 |
| 2048 | 0.1327 | 12.6640 | 8.0424 | 1.57× | 6.4605 | 1.96× | 15.696 |
| 8192 | 0.6720 | 13.6203 | 8.9745 | 1.52× | 7.3140 | 1.86× | 17.914 |
| 32768 | 5.3729 | 19.9888 | 15.2463 | 1.31× | 13.2716 | 1.51× | 26.785 |
| 131072 | 64.7703 | 86.0570 | 80.9279 | 1.06× | 77.6964 | 1.11× | 62.270 |
| 262144 | 245.0024 | 275.1832 | 270.8307 | 1.02× | 265.6650 | 1.04× | 109.582 † |

† does not fit in 80 GiB. Prompt 131072 is the longest that fits.

![Prompt-length sweep: ratio against normal decode and request latency](results/block_diffusion/length_sweep.png)

Two things shrink the win as the prompt grows, and neither makes block diffusion slower than normal decode at batch 1.

- **Decode itself gains less.** The decode-time ratio falls from 1.59× at prompt 128 to 1.32× at prompt 131072 (1.99× to 1.65× without the K/V pass). Reading the KV cache of a long context is no longer small next to the weights, and a block’s eight queries each attend to all of it.
- **Prefill takes over the request.** At prompt 131072 prefill is 65s of an 86s request. With a short output the win disappears: prompt 131072 and output 64 is 66.10s for normal decode against 65.78s, or 65.58s without the pass.
- **The two schedules end close together at long prompts,** because the decode they differ in is a small part of the request.
- **Output length barely matters.** At prompt 512 the speedup is 1.59× for output 1024, 1.58× for output 4096 and 1.55× for output 64. Without the pass it is 1.98× for output 1024 and 4096 and 1.91× for output 64.
- **On the H100** (`results/block_diffusion_h100/length_sweep.md`) the decode speedup at prompt 131072 is about the same, 1.35×. Prefill is three times faster (21.3s against 64.8s), so the request keeps more of the win: 1.12×. Without the pass the two figures are 1.69× and 1.20×.

### 7.9 Other models

The batch sweep of section 7.3 on five more model files already in the repository: four that the course branch ships and one, Llama-2-13B, restored from upstream RAPID-LLM. Only the architecture is read from each file. Full tables: `results/block_diffusion_models/model_study.md` and `results/block_diffusion_no_kv_pass_models/model_study.md`.

Speedup at each batch, with the K/V pass / without it:

| model | feed-forward; attention | batch 1 | batch 8 | batch 16 | batch 32 | batch 64 | batch 128 | batch 256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM3-4B | dense; MLA | 1.58× / 1.97× | 1.52× / 1.88× | 1.46× / 1.79× | 1.35× / 1.65× | 1.26× / 1.54× | 1.23× / 1.50× | 1.22× / 1.48× |
| MiMo-7B | dense; GQA, 8 KV heads | 1.58× / 1.97× | 1.49× / 1.82× | 1.32× / 1.59× | 1.00× / 1.19× | 0.81× / 0.96× | 0.70× / 0.83× | 0.67× / 0.79× |
| Llama-3.1-8B | dense; GQA, 8 KV heads | 1.58× / 1.97× | 1.49× / 1.82× | 1.28× / 1.54× | 0.97× / 1.16× | 0.77× / 0.92× | 0.68× / 0.80× | 0.64× / 0.75× |
| Llama-2-13B | dense; MHA, 40 KV heads | 1.58× / 1.97× | 1.50× / 1.84× | 1.38× / 1.67× | 1.13× / 1.36× | 0.98× / 1.17× | 0.89× / 1.06× † | 0.86× / 1.03× † |
| Qwen3-30B-A3B | MoE, 128 experts, top 8; GQA, 4 KV heads | 1.60× / 1.99× | 1.59× / 1.98× | 1.57× / 1.96× | 1.55× / 1.93× | 1.51× / 1.87× | 1.45× / 1.78× † | 1.14× / 1.39× † |
| Llama-3.1-70B | dense; GQA, 8 KV heads | 1.58× / 1.97× † | 1.48× / 1.80× † | 1.25× / 1.49× † | 0.91× / 1.08× † | 0.66× / 0.77× † | 0.53× / 0.63× † | 0.50× / 0.58× † |

† peak memory exceeds 80 GiB at that batch. Llama-3.1-70B needs 130 GiB at batch 1 and never fits on this GPU; it is here for its size only. Llama-2-13B and Qwen3-30B-A3B fit through batch 64.

![Speedup against normal decode by batch, for six models, with the K/V pass](results/block_diffusion_models/model_study.png)

**Model size is not what moves the break-even.** MiMo-7B, Llama-3.1-8B and Llama-3.1-70B are the same kind of model at 7B, 8B and 70B. All three are ahead through batch 16, tied or behind at batch 32 and behind from batch 64. Without the K/V pass all three are ahead through batch 32 and behind from batch 64. A larger model has more weights to read per call and also more compute per token position, in about the same proportion. We expected a larger model to stay ahead longer; it does not.

**What moves it is how much of a call is paid once per call.** One layer of one decode call at batch 64, in milliseconds, for a one-token call and for a call on a block of 8 tokens:

| model | attention, 1 token | attention, block | other, 1 token | other, block | ms per call, normal | ms per call, diffusion | diffusion ÷ normal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM3-4B | 0.887 | 0.988 | 0.174 | 0.332 | 66.0 | 82.2 | 1.25× |
| MiMo-7B | 0.229 | 0.308 | 0.286 | 0.796 | 19.2 | 40.7 | 2.12× |
| Llama-3.1-8B | 0.229 | 0.308 | 0.326 | 0.956 | 18.3 | 41.2 | 2.25× |
| Llama-2-13B | 0.956 | 1.055 | 0.419 | 1.202 | 55.2 | 90.5 | 1.64× |
| Qwen3-30B-A3B | 0.138 | 0.217 | 3.030 | 3.091 | 152.4 | 159.4 | 1.05× |
| Llama-3.1-70B | 0.240 | 0.398 | 0.929 | 3.089 | 94.6 | 280.2 | 2.96× |

Attention reads the KV cache; “other” is the projections, feed-forward and norms. Block diffusion is ahead while its call costs less than 1.6 normal calls, or 2 without the K/V pass.

- **Attention barely grows with the block.** The KV cache is read once per call whatever `b` is, so an 8-token call’s attention costs 1.1× to 1.7× a one-token call’s, not 8×. The rest of a dense layer grows 1.9× to 3.3×.
- **MLA keeps the win.** For MiniCPM3-4B attention is 84% of a normal layer’s time at batch 64. Most of the call is the part block diffusion pays once, and it is still ahead at batch 256.
- **Multi-head attention sits at the boundary.** Llama-2-13B has 40 KV heads against 8, so its KV cache per token is five times larger and attention is 70% of a normal layer’s time. Its block call costs 1.64 normal calls at batch 64: just over 1.6, so it is almost even with the K/V pass (0.98×), and well under 2, so it is ahead without it (1.17×).
- **GQA dense models lose it.** With 8 KV heads attention is 21% to 44% of the layer, the per-position part dominates, and the diffusion call costs 2.1× to 3.0× a normal one at batch 64.
- **The mixture-of-experts model barely notices the block.** A Qwen3-30B-A3B layer’s feed-forward costs 3.03 ms for one token and 3.09 ms for a block. The simulator reads all 128 experts on every call, so the call is almost entirely fixed cost.

A caveat on the mixture-of-experts result: about 80% of that fixed cost is the simulator’s kernel-launch overhead, 9 µs for each of 128 experts and two GEMMs per layer. With the overhead set to zero in a copy of the hardware config, a layer falls from 3.07 ms to 0.61 ms. In a one-off run that is not in `results/`, the speedup at batch 64 then falls from 1.51× to 1.29× (from 1.87× to 1.56× without the K/V pass). The direction holds; the size depends on that assumption.

### 7.10 The slides’ block size and round sweep

The class slides suggest a sweep of their own (“Which block size and round count win?”): prompt 2K, 8K and 32K, output 128, batch 1, 8, 32 and 64 or the largest that fits, block size `b` = 4, 8, 16 and 32, and rounds `R` = 2, 4 and 8 with `R < b`. They ask for latency and tokens per second against `(b, R)` next to normal decode, peak memory against normal decode, and where normal decode catches up for each `(b, R)`. The slide is marked preliminary and `PROJECTS.md` specifies the fixed evaluation of section 6, so it is run here as a case study with nine schedules. Full tables and plots: `results/block_diffusion_slides_sweep/` and `results/block_diffusion_no_kv_pass_slides_sweep/`.

Not every batch fits. Normal decode runs first at each workload, and a workload that does not fit gets no block-diffusion runs.

- **Prompt 2K:** batch 1, 8, 32 and 64 all fit (62.3 GiB at batch 64).
- **Prompt 8K:** batch 1 and 8 fit. Batch 32 needs 109.6 GiB for normal decode alone. Batch 16 is the largest power of two that fits (62.3 GiB) and is run in place of 32 and 64. The true limit is batch 21 (77.1 GiB; batch 22 needs 80.0 GiB), which was checked for normal decode but not swept.
- **Prompt 32K:** only batch 1 of the slide’s list fits. Batch 8 needs 109.6 GiB. Batch 4 is the largest power of two that fits (62.3 GiB) and is run in its place. The true limit is batch 5 (74.1 GiB), also not swept.

Speedup in total time over normal decode at a 2K prompt, and the first batch at which normal decode is ahead. Each cell is with the K/V pass / without it:

| schedule | model calls | batch 1 | batch 8 | batch 32 | batch 64 | normal decode ahead from |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `b=4`, `R=2` | 96 / 64 | 1.30× / 1.85× | 1.17× / 1.45× | 1.04× / 1.18× | 0.98× / 1.08× | batch 64 / not through batch 64 |
| `b=8`, `R=2` | 48 / 32 | 2.34× / 3.22× | 1.62× / 1.87× | 1.17× / 1.28× | 1.07× / 1.16× | not through batch 64 / not through batch 64 |
| `b=8`, `R=4` | 80 / 64 | 1.52× / 1.84× | 1.27× / 1.42× | 0.99× / 1.07× | 0.92× / 0.99× | batch 32 / batch 64 |
| `b=16`, `R=2` | 24 / 16 | 3.93× / 5.11× | 1.94× / 2.15× | 1.25× / 1.35× | 1.12× / 1.20× | not through batch 64 / not through batch 64 |
| `b=16`, `R=4` | 40 / 32 | 2.69× / 3.19× | 1.62× / 1.76× | 1.09× / 1.17× | 0.99× / 1.05× | batch 64 / not through batch 64 |
| `b=16`, `R=8` | 72 / 64 | 1.65× / 1.83× | 1.22× / 1.30× | 0.88× / 0.92× | 0.81× / 0.85× | batch 32 / batch 32 |
| `b=32`, `R=2` \* | 12 / 8 | 5.43× / 6.72× | 1.80× / 2.03× | 1.10× / 1.23× | 0.97× / 1.08× | batch 64 / not through batch 64 |
| `b=32`, `R=4` \* | 20 / 16 | 3.93× / 4.56× | 1.46× / 1.61× | 0.91× / 1.00× | 0.81× / 0.88× | batch 32 / batch 64 |
| `b=32`, `R=8` \* | 36 / 32 | 2.53× / 2.77× | 1.06× / 1.14× | 0.68× / 0.73× | 0.60× / 0.65× | batch 32 / batch 32 |

Normal decode makes 128 calls. \* `b=32` is past the simulator’s attention-pricing step of section 7.5. Both sweeps use the pricing as shipped; the single cost model of that section would raise the `b=32` rows.

The same at the two longer prompts, where memory stops the batch sooner:

| schedule | 8K, batch 1 | 8K, batch 8 | 8K, batch 16 | 32K, batch 1 | 32K, batch 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `b=4`, `R=2` | 1.21× / 1.54× | 1.06× / 1.16× | 1.04× / 1.10× | 1.06× / 1.14× | 1.02× / 1.05× |
| `b=8`, `R=2` | 1.77× / 2.11× | 1.20× / 1.26× | 1.12× / 1.16× | 1.18× / 1.23× | 1.06× / 1.08× |
| `b=8`, `R=4` | 1.34× / 1.53× | 1.09× / 1.14× | 1.04× / 1.08× | 1.09× / 1.13× | 1.03× / 1.05× |
| `b=16`, `R=2` | 2.31× / 2.59× | 1.27× / 1.31× | 1.15× / 1.19× | 1.25× / 1.28× | 1.09× / 1.10× |
| `b=16`, `R=4` | 1.90× / 2.08× | 1.19× / 1.23× | 1.09× / 1.12× | 1.19× / 1.22× | 1.06× / 1.08× |
| `b=16`, `R=8` | 1.40× / 1.50× | 1.06× / 1.09× | 0.99× / 1.01× | 1.09× / 1.12× | 1.02× / 1.03× |
| `b=32`, `R=2` \* | 2.45× / 2.70× | 1.15× / 1.23× | 1.04× / 1.11× | 1.21× / 1.25× | 1.03× / 1.06× |
| `b=32`, `R=4` \* | 2.07× / 2.24× | 1.03× / 1.09× | 0.93× / 0.99× | 1.13× / 1.17× | 0.98× / 1.00× |
| `b=32`, `R=8` \* | 1.57× / 1.67× | 0.85× / 0.89× | 0.77× / 0.81× | 1.01× / 1.04× | 0.88× / 0.91× |

![Latency by block size and rounds, next to normal decode, at every prompt and batch that fits, with the K/V pass](results/block_diffusion_slides_sweep/slides_sweep_latency.png)

- **At batch 1 every schedule wins, and fewer calls is a larger win.** All nine are ahead at batch 1 at all three prompts. The `b=32` schedules fall short of their call counts: `b=32`, `R=8` makes 36 calls and is behind `b=16`, `R=4` with 40 calls.
- **Past batch 1 the best schedule is `b=16`, `R=2`, not the widest block.** It leads at every larger batch of every prompt, under both schedules. `b=32`, `R=2` makes half as many calls and is behind it: a wider call costs more once the batch makes it compute-bound, and `b=32` also pays the simulator’s attention step.
- **More rounds bring the catch-up forward.** With the K/V pass at a 2K prompt, two schedules are still ahead at batch 64, three are caught at batch 64 and four at batch 32. The two `R=8` schedules with `b=16` and `b=32` are behind by batch 32 under both schedules.
- **Without the K/V pass every catch-up moves out or stays.** Five schedules are still ahead at batch 64 where two were, and the required `b=8`, `R=4` is caught at batch 64 where it was caught at batch 32.
- **Calls decide batch 1 and width decides later.** Without the pass `b=4`, `R=2`, `b=8`, `R=4` and `b=16`, `R=8` all make 64 calls and are at 1.85×, 1.84× and 1.83× at batch 1. By batch 32 they have spread to 1.18×, 1.07× and 0.92×.
- **At the longer prompts memory ends the sweep before most schedules are caught.** With an 8K prompt six of the nine are still ahead at batch 16 (seven without the pass). With a 32K prompt seven are still ahead at batch 4 under both.
- **A long prompt pulls every result toward 1.** Prefill is the same for normal decode and block diffusion and grows with the prompt: 0.13 s of a 1.70 s request at 2K and batch 1, and 5.37 s of 7.20 s at 32K. Decode alone holds up much better: with the pass, `b=8`, `R=4` is 1.59×, 1.56× and 1.48× at the three prompts, and `b=16`, `R=2` is 5.24×, 5.06× and 4.55×.

![Peak memory against normal decode at each prompt](results/block_diffusion_slides_sweep/slides_sweep_memory.png)

- **Peak memory does not depend on the schedule.** The request peak is set by prefill, so it is the same for normal decode and for all nine schedules at every workload, from 15.7 GiB (2K, batch 1) to 62.3 GiB, with or without the K/V pass.
- **The decode-phase peak of the widest block,** `b=32`, is higher than normal decode’s by 8 MiB at batch 1 and by 485 MiB at batch 64 with a 2K prompt.
- **Memory limits the batch through the prompt, not through the block.**

### 7.11 The two schedules side by side

Every conclusion of this chapter, for the slides’ schedule and for the `PROJECTS.md` reading. `b=8`, `R=4`, Llama-3.1-8B, one A100, prompt 512, output 256 unless the row says otherwise.

| conclusion | with the K/V pass (`R + 1` calls) | without the K/V pass (`R` calls) |
| --- | --- | --- |
| Model calls against normal decode | 5/8 | 1/2 |
| A block call can cost up to | 1.6 normal calls | 2 normal calls |
| Required evaluation, batch 1 (section 6) | 1.57–1.58× | 1.95–1.97× |
| Required evaluation, batch 16 | 1.24–1.28× | 1.46–1.54× |
| Required evaluation, batch 64 | 0.77–0.81× | 0.92–0.93× |
| FLOPs against normal decode | 5× | 4× |
| Block size needed to win at batch 1 (7.1) | `b > R + 1`; `b=4`, `R=4` is 0.80× | `b > R`; `b=4`, `R=4` ties |
| Memory bandwidth 0.5× to 4×, batch 1 (7.2) | 1.58× throughout | 1.96–1.97× |
| Break-even batch, A100 (7.3) | between 16 and 32 (1.28×, 0.97×) | between 32 and 64 (1.16×, 0.92×) |
| Break-even batch, H100 (7.7) | between 32 and 64 (1.20×, 0.95×) | between 128 and 256 (1.01×, 0.90×) |
| Best block size at batch 32, as shipped (7.4) | `b=128`, 1.36× | `b=128`, 1.60× |
| Best block size at batch 64, as shipped | `b=128`, 0.93×: none ahead | `b=128`, 1.10×; `b=16` also ahead |
| Best block size at batch 32, native roofline (7.5) | `b=128`, 1.50× | `b=128`, 1.75× |
| Best block size at batch 64, native roofline | `b=128`, 1.03× | `b=128`, 1.20× |
| Any block size ahead at batch 128 | no: 0.75× as shipped, 0.83× native | no: 0.88× as shipped, 0.97× native |
| Masked-only rounds at batch 64 (7.6) | 0.92× | 1.13× |
| 131K prompt, output 1024, batch 1 (7.8) | 1.06×; decode alone 1.32× | 1.11×; decode alone 1.65× |
| Dense GQA models (7B, 8B, 70B) fall behind (7.9) | ahead at batch 16, tied or behind at 32 | ahead at batch 32, behind at 64 |
| Models ahead at batch 64 | MiniCPM3-4B, Qwen3-30B-A3B | those two and Llama-2-13B |
| Models ahead at batch 256 | MiniCPM3-4B, Qwen3-30B-A3B † | those two and Llama-2-13B † |
| Slides’ sweep, best schedule past batch 1 (7.10) | `b=16`, `R=2`; 1.12× at batch 64 | `b=16`, `R=2`; 1.20× at batch 64 |
| Slides’ sweep, schedules ahead at batch 64, 2K prompt | 2 of 9 | 5 of 9 |
| Slides’ sweep, `b=8`, `R=4` caught at | batch 32 (0.99×) | batch 64 (0.99×) |
| Peak memory | set by prefill, same as normal decode | the same |
| Time to first token | prefill plus `R` calls | the same |

† past 80 GiB at that batch.

- **The K/V pass costs one call per block and changes nothing else.** Decode time without it is `R / (R + 1)` of decode time with it in every one of the 303 block-diffusion rows of these studies, and prefill, first token and memory are identical.
- **It moves every break-even by about one doubling of the batch,** two on the H100. Block diffusion makes fewer calls without it, so it can afford a dearer call: 2 normal calls against 1.6.
- **It does not change what the answer depends on.** Under both schedules the win is the weight reads saved, it fades as the batch makes a call compute-bound, a larger block or fewer rounds postpone that, and the models that keep it are the ones whose call is mostly once-per-call work.
- **Among other things it decides three outright:** whether the required `b=8`, `R=4` is ahead at batch 32 on the A100, whether any block size is ahead at batch 64 as shipped, and whether the multi-head-attention model is ahead at batch 64.

## 8. Validation against published data

The slides ask for the model to be validated against published data. We found no published timing of the exact course schedule on an 8B model, so the comparison is in two parts: normal decode, which every result here is a ratio against, and the cost of a wide call that reads a cached prefix, which is what the project adds.

The sources, and what each is used for:

| source | kind | used for |
| --- | --- | --- |
| Fast-dLLM (Wu et al., arXiv:2505.22618) | paper | The quantitative diffusion comparison (section 8.2). |
| Fast-dLLM v2 (arXiv:2509.26328) | paper | A direction check only (section 8.3). |
| BD3-LM (Arriola et al., arXiv:2503.09573) and its code | paper | Defines the schedule and the K/V pass (section 3). No timings. |
| LLaDA (Nie et al., arXiv:2502.09992) | paper | Background (section 3). No timings. |
| Discrete Diffusion Forcing (arXiv:2508.09192) | paper | One normal-decode baseline figure (section 8.2). |
| LMDeploy v0.1.0a1 static benchmark | benchmark document | Measured normal decode, Llama-2-7B and Llama-2-13B (section 8.1). |
| TensorRT-LLM v0.8.0 performance tables | benchmark document | Measured normal decode, Llama-2-7B (section 8.1). |
| llama.cpp GPU benchmark repository | benchmark document | Measured normal decode, Llama-3-8B (section 8.1). |

The network in our environment only allowed raw files from GitHub, so the numbers come from the benchmark documents and from the papers’ own repositories (result tables, figures and code), not from the text of the papers.

### 8.1 Normal decode against measured serving benchmarks

`validation_scripts/block_diffusion_data/benchmark.csv` holds 39 published rows, all on one A100 in FP16, each with its source. `validation_scripts/block_diffusion_bench.py` estimates the same workload for each and reports the error. Full output: `results/block_diffusion_bench/benchmark_validation.md`.

- **LMDeploy v0.1.0a1 static benchmark,** A100-80G: Llama-2-7B and Llama-2-13B at batch 1, 16, 32 and 64, prompt 128 and 2048, output 128 and 2048. Output tokens per second, and first-token latency.
- **TensorRT-LLM v0.8.0,** A100 FP16 tables: Llama-2-7B at static batches of 16, 32 and 256, and first-token latency at batch 1.
- **llama.cpp,** Llama-3-8B F16 on an A100 80 GB, one stream.

The Llama-2-13B model file is from upstream RAPID-LLM. The Llama-2-7B file was written by hand from the published sizes (32 layers, hidden 4096, 32 heads, feed-forward 11008).

Error is estimate over measured, minus one. For tokens per second, negative means the simulator is slower than the measurement. For first-token latency, negative means the simulator is faster. A server’s first token comes out of the forward over the prompt, so the measured first-token latency is compared with the estimated prefill time; RAPID-LLM’s own time to first token adds one decode call, which the measurements do not contain.

| group | rows | mean error | range |
| --- | ---: | ---: | --- |
| LMDeploy, batch 1, tokens/s | 8 | −8.6% | −15.2% to −3.2% |
| LMDeploy, batch 1, first-token latency, prompt 128 | 4 | −43.4% | −47.0% to −39.7% |
| LMDeploy, batch 1, first-token latency, prompt 2048 | 4 | −13.2% | −15.0% to −11.4% |
| LMDeploy, batch 16–64, prompt 128, tokens/s | 12 | −21.5% | −37.0% to −6.3% |
| LMDeploy, batch 16–64, prompt 2048, tokens/s | 12 | +10.0% | −4.0% to +34.5% |
| TensorRT-LLM, static batch 16–256, tokens/s | 4 | −21.4% | −50.7% to −5.8% |
| TensorRT-LLM, batch 1, first-token latency | 2 | −9.5% | −17.7% and −1.3% |
| llama.cpp, batch 1, tokens/s | 1 | +51.7% | |

Some of the rows:

| source | model | batch | prompt | output | estimate | measured | error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LMDeploy | Llama-2-7B | 1 | 128 | 128 | 86.7 tok/s | 102.2 tok/s | −15.2% |
| LMDeploy | Llama-2-13B | 1 | 128 | 128 | 53.1 tok/s | 56.6 tok/s | −6.1% |
| LMDeploy | Llama-2-13B | 1 | 2048 | 2048 | 50.3 tok/s | 52.1 tok/s | −3.6% |
| LMDeploy | Llama-2-7B | 1 | 128 | 128 | 13.3 ms to first token | 22.0 ms | −39.7% |
| LMDeploy | Llama-2-13B | 1 | 2048 | 2048 | 214.4 ms to first token | 243.0 ms | −11.8% |
| TensorRT-LLM | Llama-2-7B | 1 | 128 | – | 13.3 ms to first token | 16.1 ms | −17.7% |
| TensorRT-LLM | Llama-2-7B | 1 | 2048 | – | 119.0 ms to first token | 120.5 ms | −1.3% |
| LMDeploy | Llama-2-7B | 16 | 128 | 128 | 993 tok/s | 1272 tok/s | −22.0% |
| LMDeploy | Llama-2-7B | 32 | 128 | 128 | 1524 tok/s | 2125 tok/s | −28.3% |
| LMDeploy | Llama-2-7B | 64 | 128 | 128 | 2080 tok/s | 3024 tok/s | −31.2% |
| LMDeploy | Llama-2-13B | 64 | 128 | 128 | 1282 tok/s | 2033 tok/s | −37.0% |
| TensorRT-LLM | Llama-2-7B | 256 | 128 | 128 | 2641 tok/s | 5353 tok/s | −50.7% |
| LMDeploy | Llama-2-7B | 16 | 2048 | 2048 | 577 tok/s | 602 tok/s | −4.0% |
| LMDeploy | Llama-2-13B | 64 | 2048 | 2048 | 522 tok/s | 388 tok/s | +34.5% |
| llama.cpp | Llama-3-8B | 1 | 1 | 1024 | 82.8 tok/s | 54.6 tok/s | +51.7% |

- **Batch-1 decode is close.** The simulator is 3–15% slower than LMDeploy: 13% on average for Llama-2-7B and 4% for Llama-2-13B.
- **Prefill is close for a long prompt and too fast for a short one.** With a 2,048-token prompt the estimated prefill is 1% below TensorRT-LLM’s first-token latency and 11–15% below LMDeploy’s. With a 128-token prompt it is 18% below TensorRT-LLM’s and 40–47% below LMDeploy’s.
- **What an optimistic prefill does to our results.** Prefill is the same for normal decode and block diffusion, so it makes a total-time speedup look slightly further from 1 than it should. At the 512-token prompt of the required evaluation prefill is 1–2% of the batch-1 request for normal decode and 2–5% for block diffusion.
- **The simulator overstates how decode cost grows with batch.** With a short prompt it is 6–37% slower than LMDeploy at batch 16 to 64, and the gap widens with batch: 22%, 28% and 31% for Llama-2-7B at batch 16, 32 and 64. Against TensorRT-LLM at batch 256 it is 51% slower.
- **Long prompts at large batch are mixed.** With a 2,048-token prompt the error runs from −4% to +35%.
- **Some of those rows are not comparable.** The simulator says seven of the batch-32 and batch-64 rows do not fit in 80 GiB (up to 224 GiB for Llama-2-13B at batch 64 with 2,048 tokens in and out). LMDeploy ran them and reports 77–78 GB in use, with average first-token latencies from half a second to 190 s, so it was queueing requests and not decoding all of them at once.
- **llama.cpp is slower than the estimate.** The simulator is 52% above its single-stream F16 speed. It is not a batching server stack.

### 8.2 The block call against Fast-dLLM

Fast-dLLM (Wu et al., arXiv:2505.22618) times LLaDA-8B-Instruct on an A100 at batch 1, with blocks of 32, with and without a block-wise KV cache. Its sampler is not the course schedule, but both of its step kinds are things this project prices:

- **Without the cache,** every step is one forward over the prompt and the whole response. That is a prefill of `prompt + response` positions.
- **With the prefix cache,** each block starts with one such full forward, and its other 31 steps run on the block and everything after it, reading the cached prefix (`generate_with_prefix_cache` in the paper’s code). That is the project’s decode call on `q` positions over `prefix + q` keys.

Both runs unmask one token per step, so the number of steps is fixed and the speedup of the cache can be estimated with no fitted parameter. `validation_scripts/block_diffusion_published.py` does it; output in `results/block_diffusion_published/fast_dllm.md`.

Published speedup of "+Cache" over the LLaDA baseline (Fast-dLLM Table 1):

| benchmark | prompt | generation 256 | generation 512 |
| --- | --- | ---: | ---: |
| HumanEval | 0-shot | 1.3× | 1.6× |
| MATH | 4-shot | 2.6× | 2.5× |
| MBPP | 3-shot | 2.8× | 2.3× |
| GSM8K | 5-shot | 3.2× | 3.3× |

Estimated here, by prompt length:

| generation length | prompt 128 | prompt 256 | prompt 512 | prompt 1024 | prompt 2048 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 1.59× | 2.03× | 2.69× | 3.89× | 6.07× |
| 512 | 1.64× | 1.94× | 2.42× | 3.36× | 4.85× |

- **The trend matches, and the estimates are at or above the published values.** A prompt with no examples is on the order of 100 to 200 tokens, where we estimate 1.6× to 2.0× against a published 1.3× to 1.6×; the published 1.3× is below every estimate. A prompt with three to five examples is on the order of 500 to 1,000 tokens, where we estimate 2.4× to 3.9× against a published 2.3× to 3.3×.
- **It is a loose check.** The paper does not give prompt lengths, and the estimates span 1.6× to 6.1× over the lengths tried.
- **These calls are all in the pricing regime that section 7.5 questions.** Every cached call here is 32 or more positions wide. The required `b=8` is below that point, so this comparison does not exercise the pricing the required evaluation uses.
- **On the native roofline the estimates rise by 4% to 11%:** 1.67×, 2.86× and 4.21× at prompts of 128, 512 and 1,024 with a generation length of 256, and 1.71×, 2.55× and 3.58× at 512.

The paper’s Figure 1(c) also gives seconds per step, for GSM8K with 8 examples and a generation length of 1024: 0.26 s without a cache, 0.14 s with the prefix cache and 0.09 s with the dual cache (block only, prefix and suffix both cached), at about 140 steps for the cached runs. Our estimates:

| prompt | full forward s | prefix cache, average step s | dual cache, average step s |
| ---: | ---: | ---: | ---: |
| 1024 | 0.133 | 0.065 | 0.042 |
| 1536 | 0.166 | 0.075 | 0.050 |
| 2048 | 0.205 | 0.085 | 0.059 |

- **Absolute step times are 1.3× to 2.2× faster than the paper’s.** At a 1,024-token prompt each of our three is about half the published time; at 2,048 tokens the gap is 1.3× to 1.6×. The paper runs plain PyTorch with no inference framework.
- **Normal decode in such stacks shows a gap of the same size.** llama.cpp is at 54.6 tok/s (section 8.1) and the Discrete Diffusion Forcing repository reports LLaMA3-Instruct-8B at 48.0 tok/s on an A100 40 GB, against our 82.6 tok/s for Llama-3.1-8B.
- **The ratios between the three agree.** Published, a prefix-cache step is 0.54 of a full forward and a dual-cache step 0.35. We estimate 0.41 to 0.49 and 0.29 to 0.32 over the three prompt lengths.

The limits of this comparison:

- **The prompt lengths are not published,** so each estimate is a range.
- **LLaDA-8B is stood in for by the course Llama-3.1-8B file:** the same depth and width, with 8 KV heads where LLaDA has 32.
- **Only ratios and per-step times are compared.** The paper’s tokens per second count only the tokens before the stop sequence.
- **This checks the cost of a wide call that reads a cached prefix,** the thing the project adds to RAPID-LLM. It does not check the course schedule end to end.

### 8.3 A direction check that we did not reproduce

Fast-dLLM v2 (arXiv:2509.26328) reports its 7B block-diffusion model at 102.5 tok/s against 39.5 tok/s for the autoregressive Qwen2.5-7B-Instruct at batch 1 (2.6×), and 217.5 against 113.2 at batch 4 (1.9×). The advantage shrinks as the batch grows, the same direction as section 7.3. Its number of steps per block depends on the model’s confidence, so we did not simulate it.

### 8.4 What this means for our conclusions

The advantage of block diffusion ends when a call on a block costs more than 1.6 normal calls (2 without the K/V pass), and that happens because call cost grows with the number of positions. Section 8.1 shows the simulator overstates that growth for normal decode with short prompts: it is close at batch 1, about 20% slow on average at batch 16 to 64, and 51% slow at batch 256. If a block call is overpriced in the same way, the real break-even batch is larger than the estimates in sections 6 and 7. We did not correct for this. The batch-1 results, where the simulator is closest to the measurements, are the most reliable ones here.

## 9. How the results were checked

- **The baseline is unchanged.** With no `project_param` block the stock course Llama config gives the figures in the course `README.md` (section 5).
- **`b=1`, `R=1` without the K/V pass reproduces normal decode exactly:** model calls, position-passes, FLOPs, prefill, decode, total, first token, tokens/s and both memory peaks. This holds at all 6 required points, 10 batch sizes on each GPU, every prompt and output length, every grid and variants batch, and all 54 model and batch points of section 7.9. The scripts exit if it does not.
- **The other model kinds are unchanged with block diffusion off.** The stock files of the five other models gave identical times, KV traffic, token rates and peak memory on the unmodified course code and on ours. That covers MLA, multi-head attention and mixture of experts. The comparison predates the K/V pass, which does not touch the normal-decode path.
- **The K/V pass multiplies exactly.** Over all 303 block-diffusion rows of the batch, length, grid, H100, native-roofline, model and slides studies, decode time without the pass is `R / (R + 1)` of decode time with it (largest relative error 3.7e-16), and prefill, time to first token and both memory peaks are identical. The 310 normal-decode and identity rows are identical between the two sets of runs.
- **The `R`-call results committed before the K/V pass was added are reproduced.** The no-K/V-pass runs match all 512 rows of those nine files exactly, for example 1.5940s and 128 calls at batch 1 and 7.0982s at batch 64.
- **A regression test pins the committed numbers.** `tests/test_block_diffusion_golden.py` re-runs 65 committed rows through the timer, eight of them without the K/V pass, and `tests/test_block_diffusion_models.py` re-runs eight more from the two model studies. Either fails if a time, memory or call count moves by more than `1e-9` relative.
- **What the full regression run covers.** `RAPID_GOLDEN_FULL=1` re-runs 351 rows: everything under `results/block_diffusion/`, the native-attention grid, and the no-K/V-pass batch sweep and grid. The H100 directories, both slides’ sweeps and the other no-K/V-pass files are not re-run by any test; they are covered by the `R / (R + 1)` comparison above.
- **The test suite:** 233 passed and 2 skipped, including the course's own tests.
- **Three independent reviews** covered the switches and case-study code, then the K/V pass, FLOPs and validation scripts, then the slides’ sweep, the no-K/V-pass runs and this report. The last recomputed about 1,000 values from the result files and found no table cell that disagrees with them.
- **Three minor script limits are known and left as they are.** The results-directory guards only protect each script’s own default directory, a rewrite of a sweep run with a custom batch list needs the list given again, and the sweep decides whether a workload fits from normal decode alone (every committed row does fit).

## 10. Limits and open questions

- **These are roofline estimates,** not measured LLaDA or BD3-LM speeds.
- **The slides and `PROJECTS.md` differ on the K/V pass.** We follow the slides as the main line and report the other reading next to it everywhere. Which one the grader expects is a question for the instructor.
- **The simulator is pessimistic at large batch** against measured servers (section 8.1), so the break-even batches here are probably low.
- **The simulator’s prefill is too fast for short prompts:** 18–47% below measured first-token latency at a 128-token prompt (section 8.1).
- **The validation is indirect.** Normal decode is compared with Llama-2 measurements, and the block call with a different sampler on a stand-in model, over a range of assumed prompt lengths. We read repositories and benchmark documents, not the papers’ text.
- **Quality is not modeled.** Which `(b, R)` should count as quality-matched with normal decode?
- **The sampler’s real work sits between two bounds.** The required evaluation pays for all `b` positions in every round. `masked_only` is the other extreme.
- **The simulator’s attention pricing has a step** at 32 tokens per call for this model. Results at `b ≥ 32` are given both ways, and we do not know which is closer to real hardware. With the K/V pass, the two disagree at batch 64 on whether any block size is ahead; without it they agree.
- **Wide blocks use the decode GEMM path,** not the prefill FlashAttention kernel.
- **FLOPs are GEMM FLOPs of decode only,** with the LM head added by us, and they are not meaningful for the mixture-of-experts model (section 4.4).
- **The H100 compute figure is read from the config fields,** not from a simulator report.
- **The mixture-of-experts result leans on the simulator’s kernel-launch overhead** (section 7.9), and the simulator reads every expert on every call.
- **The slides’ sweep stops at powers of two.** Batch 21 at an 8K prompt and batch 5 at a 32K prompt fit and were not swept (section 7.10).
- **Not covered:** multi-GPU settings, and energy numbers under the switches.

## 11. Reproducing the results

Setup (Python 3.12). `requirements.txt` is the course file plus `matplotlib`, which the plotting scripts need.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
pytest -q                                   # several minutes
```

One block-diffusion run (`b=8`, `R=4`, batch 1, prompt 512, output 256), and the required evaluation with and without the K/V pass (a few minutes):

```bash
python run_perf.py \
  --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
  --model_config configs/model-config/course_project/Llama3.1-8B_inf_block_diffusion.yaml

python examples/block_diffusion_eval.py
```

The case studies with the K/V pass. The A100 run is under an hour; its five sweeps are `core` (block size, rounds, HBM), `batch`, `length`, `grid` and `variants`, and `--sweeps` runs a subset. The model study is under an hour and the slides’ sweep about 13 minutes. `--rewrite` on the last two rebuilds the report and plots from the committed CSVs without simulating.

```bash
H100=configs/hardware-config/course_project/H100_SXM5_80GB.yaml
PROMPTS="128 512 2048 8192 32768 131072"

python examples/block_diffusion_compare.py
python examples/block_diffusion_compare.py --hardware-config $H100 \
  --sweeps core batch --results-dir results/block_diffusion_h100
python examples/block_diffusion_compare.py --hardware-config $H100 \
  --sweeps length --prompts $PROMPTS --results-dir results/block_diffusion_h100
python examples/block_diffusion_compare.py --attention-model native \
  --sweeps grid --results-dir results/block_diffusion_native_attention
python examples/block_diffusion_model_study.py
python examples/block_diffusion_slides_sweep.py --jobs 3
```

The same studies without the K/V pass, about 45 minutes side by side on four cores. `--no-kv-pass` sets `skip_kv_pass` on every block-diffusion run and has to be given its own `--results-dir`. The variants sweep already runs both schedules and is left out.

```bash
python examples/block_diffusion_compare.py --no-kv-pass \
  --sweeps core batch length grid --results-dir results/block_diffusion_no_kv_pass
python examples/block_diffusion_compare.py --no-kv-pass --hardware-config $H100 \
  --sweeps core batch --results-dir results/block_diffusion_no_kv_pass_h100
python examples/block_diffusion_compare.py --no-kv-pass --hardware-config $H100 \
  --sweeps length --prompts $PROMPTS --results-dir results/block_diffusion_no_kv_pass_h100
python examples/block_diffusion_compare.py --no-kv-pass --attention-model native \
  --sweeps grid --results-dir results/block_diffusion_no_kv_pass_native_attention
python examples/block_diffusion_model_study.py --no-kv-pass \
  --results-dir results/block_diffusion_no_kv_pass_models
python examples/block_diffusion_slides_sweep.py --no-kv-pass --jobs 3 \
  --results-dir results/block_diffusion_no_kv_pass_slides_sweep
```

The two comparisons with published data, each under an hour:

```bash
python validation_scripts/block_diffusion_bench.py        # section 8.1
python validation_scripts/block_diffusion_published.py    # section 8.2
```

`--help` lists the flags for another model, hardware file, workload, primary `(b, R)` or grid. Anything that is not the default study has to name its own `--results-dir`.

| Results | What is in it |
| --- | --- |
| `results/block_diffusion/required_eval.*` | The required evaluation, with and without the K/V pass (section 6). |
| `results/block_diffusion/comparison.*`, `b_sweep.png`, `r_sweep.png`, `hbm_sweep.png` | Block size, rounds and HBM (sections 7.1, 7.2). |
| `results/block_diffusion/batch_sweep.*` | Batch size (7.3). |
| `results/block_diffusion/block_batch_grid.*` | Block size × batch (7.4). |
| `results/block_diffusion_native_attention/` | The grid with native attention pricing (7.5). |
| `results/block_diffusion/schedule_variants.*` | No K/V pass and masked only (7.6). |
| `results/block_diffusion_h100/` | The H100 batch and prompt-length sweeps (7.7, 7.8). |
| `results/block_diffusion/length_sweep.*` | Prompt and output length (7.8). |
| `results/block_diffusion_models/` | The batch sweep on six models and the per-layer split of a call (7.9). |
| `results/block_diffusion_slides_sweep/` | The slides’ sweep over block size, rounds, batch and prompt length (7.10). |
| `results/block_diffusion_no_kv_pass/` | Block size, rounds, HBM, batch, prompt length and the grid, without the K/V pass (7.1 to 7.4, 7.8). |
| `results/block_diffusion_no_kv_pass_h100/` | The H100 sweeps without the K/V pass (7.7, 7.8). |
| `results/block_diffusion_no_kv_pass_native_attention/` | The native-roofline grid without the K/V pass (7.5). |
| `results/block_diffusion_no_kv_pass_models/` | The six-model study without the K/V pass (7.9). |
| `results/block_diffusion_no_kv_pass_slides_sweep/` | The slides’ sweep without the K/V pass (7.10). |
| `results/block_diffusion_bench/` | Normal decode against published serving benchmarks (8.1). |
| `results/block_diffusion_published/` | The block call against Fast-dLLM (8.2). |

## References

Papers:

- Nie et al., “Large Language Diffusion Models” (LLaDA), arXiv:2502.09992.
- Arriola et al., “Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models” (BD3-LM), arXiv:2503.09573. Code: `github.com/kuleshov-group/bd3lms`.
- Wu et al., “Fast-dLLM”, arXiv:2505.22618, and “Fast-dLLM v2”, arXiv:2509.26328. Code, tables and figures: `github.com/NVlabs/Fast-dLLM`.
- Discrete Diffusion Forcing (D2F), arXiv:2508.09192. Repository: `github.com/zhijie-group/Discrete-Diffusion-Forcing`.

Benchmark documents:

- LMDeploy benchmark on A100 (FP16): `InternLM/lmdeploy`, `docs/en/benchmark/a100_fp16.md`, tag `v0.1.0`.
- TensorRT-LLM performance tables: `NVIDIA/TensorRT-LLM`, `docs/source/performance.md`, tag `v0.8.0`.
- llama.cpp GPU benchmarks: `XiongjieDai/GPU-Benchmarks-on-LLM-Inference`.

Course material:

- The ECE 201C project slides (Project 3: Diffusion LLMs), and `PROJECTS.md` and `COURSE_README.md` in this repository: the assignment and the course’s guide to the code.
