# Benchmark rows for the AR vs block-diffusion comparison

`benchmark.csv` holds measured numbers, one workload per row. Do not put estimates in it.

The committed rows are published measurements of normal decode on one A100, each with its source in the `source` column: the LMDeploy v0.1.0a1 static benchmark (Llama-2-7B and Llama-2-13B, FP16, A100-80G), the TensorRT-LLM v0.8.0 A100 FP16 tables (Llama-2-7B), and a llama.cpp F16 run of Llama-3-8B. `REPORT.md` section 8 discusses the comparison. A measured block-diffusion row can be added the same way.

```bash
# Check the file without simulating anything
python validation_scripts/block_diffusion_bench.py --check

# Estimate every row and write the comparison
python validation_scripts/block_diffusion_bench.py
```

The run writes `results/block_diffusion_bench/benchmark_validation.csv`, `.md`, and, once any row has a measured value, `.png`. Simulator logs go under `output/block_diffusion_bench/`.

## Columns

| column | required | meaning |
| --- | --- | --- |
| `label` | yes | Unique name for the row. |
| `source` | no | Where the number came from (paper table, eval run, date). |
| `hardware_config` | no | Repo-relative hardware YAML. Blank uses `--hardware-config` (default `configs/hardware-config/course_project/a100_80GB_1gpu.yaml`). |
| `model_config` | no | Repo-relative model YAML. Blank uses `--model-config` (default `configs/model-config/course_project/Llama3.1-8B_inf.yaml`). Only the architecture is read from it. Batch and lengths come from this row. |
| `decode_mode` | yes | `autoregressive` or `block_diffusion`. |
| `block_size` | diffusion rows | `b`. Blank or 1 on autoregressive rows. |
| `diffusion_rounds` | diffusion rows | `R`. Blank or 1 on autoregressive rows. |
| `skip_kv_pass` | no | `true` when the benchmark runs `R` calls per block with no separate pass to save the block's keys and values. Blank or `false` is the default schedule, `R + 1` calls per block. Diffusion rows only. |
| `masked_only` | no | `true` when each round only recomputes the positions still masked. Blank is `false`. Diffusion rows only. |
| `batch` | yes | Sequences decoded together. |
| `prompt_len` | yes | Prompt tokens per sequence. |
| `decode_len` | yes | Generated tokens per sequence. |
| `tp`, `pp` | no | Tensor-parallel degree and pipeline stages. Blank is 1, which leaves the hardware file as written. The course projects are one GPU. |
| `baseline_label` | no | `label` of the autoregressive row this row is compared against. Adds a tokens/s ratio (estimated and measured). |
| `tok_per_s_basis` | no | `decode` (default): output tokens / decode time. `request`: output tokens / (prefill + decode time). A row and its baseline must use the same basis. |
| `measured_tok_per_s` | no | Aggregate across the batch, on the basis above. |
| `measured_ttft_s` | no | Seconds to the first token. For normal decode it is compared with the estimated prefill time, because a server's first token comes out of the forward over the prompt. For block diffusion it is the first committed block: prefill plus the refinement calls. |
| `measured_decode_s` | no | Seconds of decode for the whole batch. |
| `measured_total_s` | no | Seconds of prefill plus decode. |
| `measured_peak_mem_gib` | no | Peak device memory in GiB. |
| `notes` | no | Free text. |

Leave a measured cell blank when the benchmark does not report that metric. A row with every measured cell blank is still estimated, which is a way to write down the prediction before the measurement exists.

Unknown columns, duplicate labels, and a `baseline_label` that matches no row are rejected, with the line number.

## Reading the output

Error is `(estimate - measured) / measured`, as a percent. Positive means RAPID-LLM is high: too fast for tokens/s, too slow for the time columns.

The estimate is the schedule of the class slides and BD3-LM Algorithm 2, described in `REPORT.md` (section 4): `R` refinement calls on a block and one more call that saves its keys and values. `skip_kv_pass` and `masked_only` cover the two variations the simulator can price. If the benchmark runs something else (full-sequence masking, early token commit, an adaptive number of rounds), expect that to show up here as a consistent error on the diffusion rows and not on the autoregressive ones.
