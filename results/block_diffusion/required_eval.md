# Project 3 required evaluation (analytical estimate)

`configs/model-config/course_project/Llama3.1-8B_inf.yaml` on `configs/hardware-config/course_project/a100_80GB_1gpu.yaml`.
Prompt 512, block diffusion `b=8`, `R=4`, against normal decode (one token per call).
A block is `R` refinement calls on all `b` positions and one more call that saves the block's final keys and values, `R + 1 = 5` calls. That is the schedule of the class slides ("Run R rounds per block, recomputing its K/V; then one more pass to save final K/V") and of BD3-LM Algorithm 2.
A model call is one decode forward pass of the whole model. Prefill is one more call in every column.
A position-pass is one position in one call; the count is for the whole batch.
GEMM FLOPs are the matrix multiplies of all decode calls for the whole batch: per layer the QKV, attention, output-projection and feed-forward GEMMs, plus the LM head. Prefill is not included.
Total time is prefill plus decode for the whole batch. Peak memory is per GPU.
`b=1`, `R=1` without the K/V pass reproduced normal decode at all 6 points (max relative error 0.000e+00, tolerance 1e-06).

| batch | output | calls, normal | calls, diffusion | total s, normal | total s, diffusion | speedup | position-passes, normal | position-passes, diffusion | FLOPs ×10¹², normal | FLOPs ×10¹², diffusion | peak GiB, normal | peak GiB, diffusion | fits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 128 | 128 | 80 | 1.5862 | 1.0094 | 1.57× | 128 | 640 | 1.96 | 9.80 | 15.142 | 15.142 | yes |
| 1 | 256 | 256 | 160 | 3.1368 | 1.9833 | 1.58× | 256 | 1280 | 3.93 | 19.64 | 15.142 | 15.142 | yes |
| 16 | 128 | 128 | 80 | 2.1912 | 1.7613 | 1.24× | 2048 | 10240 | 31.36 | 156.79 | 17.914 | 17.914 | yes |
| 16 | 256 | 256 | 160 | 3.9392 | 3.0783 | 1.28× | 4096 | 20480 | 62.85 | 314.26 | 17.914 | 17.914 | yes |
| 64 | 128 | 128 | 80 | 4.1307 | 5.0865 | 0.81× | 8192 | 40960 | 125.43 | 627.16 | 26.785 | 26.785 | yes |
| 64 | 256 | 256 | 160 | 6.5100 | 8.4175 | 0.77× | 16384 | 81920 | 251.41 | 1257.06 | 26.785 | 26.785 | yes |

Speedup is normal total time over diffusion total time. Below 1 means diffusion is slower.

## Without the K/V pass

`PROJECTS.md` describes a block as "refined over R model calls" and does not mention the extra pass, so the same points are also run with `skip_kv_pass: true`: `R = 4` calls per block, which assumes the last refinement call already produced the block's final keys and values. Normal decode is the same as above.

| batch | output | calls | total s | speedup | position-passes | FLOPs ×10¹² | peak GiB | fits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 128 | 64 | 0.8149 | 1.95× | 512 | 7.84 | 15.142 | yes |
| 1 | 256 | 128 | 1.5940 | 1.97× | 1024 | 15.71 | 15.142 | yes |
| 16 | 128 | 64 | 1.5012 | 1.46× | 8192 | 125.43 | 17.914 | yes |
| 16 | 256 | 128 | 2.5548 | 1.54× | 16384 | 251.41 | 17.914 | yes |
| 64 | 128 | 64 | 4.4334 | 0.93× | 32768 | 501.73 | 26.785 | yes |
| 64 | 256 | 128 | 7.0982 | 0.92× | 65536 | 1005.65 | 26.785 | yes |

## Where the time goes

Block diffusion with the K/V pass. Its first block's tokens are final after the `R` rounds, before the K/V pass.

| batch | output | prefill s | decode s, normal | decode s, diffusion | s per call, normal | s per call, diffusion | first token s, normal | first block s, diffusion | decode peak GiB, normal | decode peak GiB, diffusion |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.0366 | 1.5496 | 0.9729 | 0.01211 | 0.01216 | 0.0487 | 0.0852 | 15.035 | 15.037 |
| 1 | 256 | 0.0366 | 3.1003 | 1.9467 | 0.01211 | 0.01217 | 0.0487 | 0.0852 | 15.051 | 15.053 |
| 16 | 128 | 0.4606 | 1.7306 | 1.3007 | 0.01352 | 0.01626 | 0.4741 | 0.5253 | 16.211 | 16.238 |
| 16 | 256 | 0.4606 | 3.4786 | 2.6177 | 0.01359 | 0.01636 | 0.4741 | 0.5253 | 16.461 | 16.488 |
| 64 | 128 | 1.8208 | 2.3098 | 3.2657 | 0.01805 | 0.04082 | 1.8386 | 1.9827 | 19.972 | 20.079 |
| 64 | 256 | 1.8208 | 4.6892 | 6.5967 | 0.01832 | 0.04123 | 1.8386 | 1.9827 | 20.972 | 21.079 |

Plot: `required_eval.png`. Every row, including the `b=1`, `R=1` identity runs, is in `required_eval.csv`.
