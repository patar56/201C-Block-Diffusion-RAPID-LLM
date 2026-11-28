#!/usr/bin/env python3
"""Check the block call the project adds against published diffusion-LM timings.

Fast-dLLM (Wu et al., arXiv:2505.22618) times LLaDA-8B on an A100 at batch 1
with and without a block-wise prefix KV cache. Its sampler is not the course
schedule, but both of its step kinds are things this project prices:

* without the cache, every step is one forward over the prompt and the whole
  response. That is a prefill of ``prompt + gen`` positions.
* with the prefix cache (``generate_with_prefix_cache`` in the paper's code),
  each block of 32 starts with one such full forward, and its other 31 steps
  run on the block and everything after it, reading the cached prefix. That is
  the project's decode call on ``q`` positions over ``prefix + q`` keys.

So the published speedup of "+Cache" over the baseline, which uses one token
per step in both and therefore a fixed number of steps, can be estimated from
RAPID-LLM with no fitted parameter. The published tokens/s cannot: the paper
counts only the tokens before the stop sequence. The ratio does not have that
problem. The paper does not give its prompt lengths, so the estimate is made
over a range of them.

LLaDA-8B is stood in for by the course Llama-3.1-8B file: the same depth and
width, but 8 KV heads where LLaDA has one per query head.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "examples"))

import config  # noqa: E402
from block_diffusion_runner import run_case  # noqa: E402

HARDWARE = REPO / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
MODEL = REPO / "configs/model-config/course_project/Llama3.1-8B_inf.yaml"
RESULTS_DIR = REPO / "results/block_diffusion_published"
RUN_ROOT = REPO / "output/block_diffusion_published"

BLOCK = 32
PROMPTS = (128, 256, 512, 1024, 2048)
GEN_LENGTHS = (256, 512)
SOURCE = "Fast-dLLM Table 1 (LLaDA-8B-Instruct, A100, batch 1), +Cache over the LLaDA baseline"
# benchmark, shots, speedup at gen 256, speedup at gen 512
PUBLISHED = (
    ("HumanEval", "0-shot", 1.3, 1.6),
    ("MATH", "4-shot", 2.6, 2.5),
    ("MBPP", "3-shot", 2.8, 2.3),
    ("GSM8K", "5-shot", 3.2, 3.3),
)
# Fast-dLLM Figure 1(c): GSM8K 8-shot, gen 1024, seconds per step.
FIG1C = {"gen": 1024, "steps": 140, "no_cache_s": 0.26, "prefix_cache_s": 0.14, "dual_cache_s": 0.09}
FIG1C_PROMPTS = (1024, 1536, 2048)


def _run(hw, model, case: dict) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return run_case(hw, model, case, run_root=RUN_ROOT)


def full_pass_s(hw, model, positions: int) -> float:
    """One forward over ``positions`` tokens with nothing cached: a prefill."""
    row = _run(hw, model, {
        "mode": "autoregressive", "block_size": 1, "rounds": 1, "batch": 1,
        "prompt_len": positions, "decode_len": 1, "slug": f"full_p{positions}",
    })
    return float(row["prefill_s"])


def cached_call_s(hw, model, prefix: int, query: int, attention: str = "extended") -> float:
    """One call on ``query`` positions that reads ``prefix`` cached tokens.

    ``attention`` is the decode attention pricing (REPORT.md section 7.5). Every
    call here is at least 32 positions wide, past the point where the two differ.
    """
    row = _run(hw, model, {
        "mode": "block_diffusion", "block_size": query, "rounds": 1, "skip_kv_pass": True, "batch": 1,
        "prompt_len": prefix, "decode_len": query, "decode_attention_model": attention,
        "slug": f"call_prefix{prefix}_q{query}_{attention}",
    })
    if int(row["model_calls"]) != 1:
        raise SystemExit(f"expected one call, got {row['model_calls']}")
    return float(row["decode_s"])


def prefix_cache_times(hw, model, prompt: int, gen: int, attention: str = "extended") -> tuple[float, float, list[float]]:
    """(seconds without the cache, seconds with it, the cached call of each block)."""
    full = full_pass_s(hw, model, prompt + gen)
    calls = [cached_call_s(hw, model, prompt + start, gen - start, attention) for start in range(0, gen, BLOCK)]
    with_cache = sum(full + (BLOCK - 1) * call for call in calls)
    return gen * full, with_cache, calls


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    hw = config.parse_config(str(HARDWARE), config_type="hardware")
    model = config.parse_config(str(MODEL), config_type="LLM")

    rows = []
    for gen in GEN_LENGTHS:
        for prompt in PROMPTS:
            without, with_cache, _calls = prefix_cache_times(hw, model, prompt, gen)
            _same, native_cache, _calls = prefix_cache_times(hw, model, prompt, gen, "native")
            rows.append({"prompt_len": prompt, "gen_len": gen, "block": BLOCK, "steps": gen,
                         "no_cache_s": without, "prefix_cache_s": with_cache, "speedup": without / with_cache,
                         "prefix_cache_native_s": native_cache, "speedup_native": without / native_cache})
            print(f"prompt {prompt} gen {gen}: {without:.2f}s -> {with_cache:.2f}s  {without / with_cache:.2f}x "
                  f"(native attention {without / native_cache:.2f}x)", flush=True)

    steps = []
    gen, total_steps = FIG1C["gen"], FIG1C["steps"]
    blocks = gen // BLOCK
    for prompt in FIG1C_PROMPTS:
        full = full_pass_s(hw, model, prompt + gen)
        prefix_calls = [cached_call_s(hw, model, prompt + start, gen - start) for start in range(0, gen, BLOCK)]
        dual_call = cached_call_s(hw, model, prompt + gen - BLOCK, BLOCK)
        cached_steps = total_steps - blocks
        prefix_avg = (blocks * full + cached_steps * sum(prefix_calls) / blocks) / total_steps
        dual_avg = (blocks * full + cached_steps * dual_call) / total_steps
        steps.append({"prompt_len": prompt, "gen_len": gen, "full_pass_s": full,
                      "prefix_cache_step_s": prefix_avg, "dual_cache_step_s": dual_avg})
        print(f"prompt {prompt} gen {gen}: full {full:.3f}s prefix {prefix_avg:.3f}s dual {dual_avg:.3f}s", flush=True)

    out = args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("fast_dllm_cache_speedup.csv", rows), ("fast_dllm_step_time.csv", steps)):
        with open(out / name, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)

    def at(gen: int, key: str = "speedup") -> str:
        return " | ".join(f"{row[key]:.2f}×" for row in rows if row["gen_len"] == gen)

    lines = [
        "# Published diffusion-LM timings against RAPID-LLM",
        "",
        "These are analytical estimates. The published numbers are measurements from the cited paper.",
        "",
        "## Speedup of a block-wise prefix KV cache (Fast-dLLM, LLaDA-8B, A100, batch 1)",
        "",
        f"Published ({SOURCE}). Block 32, one token per step, so the step count equals the generation length:",
        "",
        "| benchmark | prompt | gen 256 | gen 512 |",
        "| --- | --- | ---: | ---: |",
        *(f"| {name} | {shots} | {a:.1f}× | {b:.1f}× |" for name, shots, a, b in PUBLISHED),
        "",
        "Estimated here. Without the cache every step is a full forward over prompt + response. With it, each "
        "block is one full forward and 31 calls on the block and the rest of the response, reading the cached prefix:",
        "",
        "| generation length | " + " | ".join(f"prompt {prompt}" for prompt in PROMPTS) + " |",
        "| --- | " + " | ".join("---:" for _ in PROMPTS) + " |",
        f"| 256 | {at(256)} |",
        f"| 512 | {at(512)} |",
        "",
        "Every cached call here is 32 or more positions wide, where RAPID-LLM prices decode attention on its "
        "extended roofline (`REPORT.md` section 7.5). The same estimate with decode attention kept on the native "
        "roofline (`decode_attention_model: native`):",
        "",
        "| generation length | " + " | ".join(f"prompt {prompt}" for prompt in PROMPTS) + " |",
        "| --- | " + " | ".join("---:" for _ in PROMPTS) + " |",
        f"| 256 | {at(256, 'speedup_native')} |",
        f"| 512 | {at(512, 'speedup_native')} |",
        "",
        "The paper does not give prompt lengths. A 0-shot HumanEval prompt is on the order of 100 to 200 tokens and "
        "a 3- to 5-shot prompt on the order of 500 to 1,000.",
        "",
        "## Seconds per step (Fast-dLLM Figure 1(c), GSM8K 8-shot, generation length 1024)",
        "",
        f"Published: {FIG1C['no_cache_s']} s without a cache, {FIG1C['prefix_cache_s']} s with the prefix cache, "
        f"{FIG1C['dual_cache_s']} s with the dual cache, at about {FIG1C['steps']} steps for the cached runs.",
        "",
        "| prompt | full forward s | prefix cache, average step s | dual cache, average step s |",
        "| ---: | ---: | ---: | ---: |",
        *(f"| {row['prompt_len']} | {row['full_pass_s']:.3f} | {row['prefix_cache_step_s']:.3f} | "
          f"{row['dual_cache_step_s']:.3f} |" for row in steps),
        "",
        f"The average step is over {FIG1C['steps']} steps, of which {blocks} are the full forward that starts a block.",
        "",
        "LLaDA-8B is stood in for by the course Llama-3.1-8B file (same depth and width, 8 KV heads where LLaDA has 32).",
        "",
    ]
    (out / "fast_dllm.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out / 'fast_dllm.md'}")


if __name__ == "__main__":
    main()
