# Copyright 2026 NanoCad lab, UCLA
# https://nanocad.ee.ucla.edu/
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The evaluation PROJECTS.md specifies for Project 3 (block diffusion).

Llama-3.1-8B on one A100 80 GB, batch 1, 16 and 64, prompt 512, output 128 and
256, b = 8, R = 4, against normal decode. Reports total time, number of model
calls, position-passes, GEMM FLOPs and peak memory. Both course configs are
read as they are; batch, lengths and the decode schedule are set on a copy of
the model config.

The block-diffusion schedule is the class slides': "Run R rounds per block,
recomputing its K/V; then one more pass to save final K/V", so a block is
R + 1 = 5 calls. PROJECTS.md says only "refined over R model calls", so the
same points are also run without that last pass (R = 4 calls per block) and
reported next to the main rows.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from examples.block_diffusion_runner import IDENTITY_KEYS, run_case  # noqa: E402
from examples.block_diffusion_sweep_plan import SANITY_RTOL, max_rel_error  # noqa: E402

HW_PATH = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
MODEL_PATH = ROOT / "configs/model-config/course_project/Llama3.1-8B_inf.yaml"
RESULTS_DIR = ROOT / "results" / "block_diffusion"
RUN_ROOT = ROOT / "output" / "block_diffusion_eval"

BATCHES = (1, 16, 64)
PROMPT_LEN = 512
DECODE_LENS = (128, 256)
BLOCK_SIZE = 8
ROUNDS = 4

FIELDS = [
    "case",
    "mode",
    "block_size",
    "diffusion_rounds",
    "skip_kv_pass",
    "batch",
    "prompt_len",
    "decode_len",
    "model_calls",
    "position_passes",
    "decode_flops",
    "prefill_s",
    "decode_s",
    "total_s",
    "ttft_s",
    "tok_per_s",
    "peak_mem_gib",
    "prefill_peak_gib",
    "decode_peak_gib",
    "fits_hbm",
    "speedup_total",
    "identity_rel",
    "label",
]


def eval_points() -> list[tuple[int, int]]:
    return [(batch, decode_len) for batch in BATCHES for decode_len in DECODE_LENS]


def _case(mode: str, block_size: int, rounds: int, batch: int, decode_len: int, *, skip_kv_pass: bool = False) -> dict:
    tag = "_nokvpass" if skip_kv_pass else ""
    return {
        "mode": mode,
        "block_size": block_size,
        "rounds": rounds,
        "skip_kv_pass": skip_kv_pass,
        "batch": batch,
        "prompt_len": PROMPT_LEN,
        "decode_len": decode_len,
        "slug": f"eval_{mode}_b{block_size}_r{rounds}{tag}_batch{batch}_p{PROMPT_LEN}_d{decode_len}",
    }


def run_eval(hw, model, run_root: Path = RUN_ROOT) -> list[dict]:
    """Four runs at every required point.

    Normal decode; the identity check (b=1, R=1 without the K/V pass, which is
    one call per token); b=8 R=4 with the K/V pass, the main result; and b=8
    R=4 without it.
    """
    rows = []
    for batch, decode_len in eval_points():
        ar = run_case(hw, model, _case("autoregressive", 1, 1, batch, decode_len), run_root=run_root)
        identity = run_case(
            hw, model, _case("block_diffusion", 1, 1, batch, decode_len, skip_kv_pass=True), run_root=run_root
        )
        diffusion = run_case(
            hw, model, _case("block_diffusion", BLOCK_SIZE, ROUNDS, batch, decode_len), run_root=run_root
        )
        no_kv_pass = run_case(
            hw,
            model,
            _case("block_diffusion", BLOCK_SIZE, ROUNDS, batch, decode_len, skip_kv_pass=True),
            run_root=run_root,
        )
        rel = max_rel_error(ar, identity, IDENTITY_KEYS)
        if rel > SANITY_RTOL:
            raise SystemExit(
                f"b=1,R=1 without the K/V pass did not match normal decode at batch {batch}, "
                f"output {decode_len}: rel={rel}"
            )
        for row in (ar, identity, diffusion, no_kv_pass):
            row["identity_rel"] = rel
            row["speedup_total"] = ar["total_s"] / row["total_s"]
        rows.extend((ar, identity, diffusion, no_kv_pass))
    return rows


def _triples(rows: list[dict]) -> list[tuple[dict, dict, dict]]:
    """(normal decode, b=8 R=4, b=8 R=4 without the K/V pass) per required point, in evaluation order."""
    triples = []
    for batch, decode_len in eval_points():
        at_point = [row for row in rows if row["batch"] == batch and row["decode_len"] == decode_len]
        ar = next(row for row in at_point if row["mode"] == "autoregressive")
        primary = [
            row for row in at_point if row["mode"] == "block_diffusion" and row["block_size"] == BLOCK_SIZE
        ]
        diffusion = next(row for row in primary if not row["skip_kv_pass"])
        no_kv_pass = next(row for row in primary if row["skip_kv_pass"])
        triples.append((ar, diffusion, no_kv_pass))
    return triples


def _flops(value: float) -> str:
    """FLOPs in units of 10^12, the size of these runs."""
    return f"{float(value) / 1e12:.2f}"


def write_report(rows: list[dict], results_dir: Path = RESULTS_DIR) -> list[Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "required_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    triples = _triples(rows)
    worst = max(float(row["identity_rel"]) for row in rows)
    lines = [
        "# Project 3 required evaluation (analytical estimate)",
        "",
        f"`{MODEL_PATH.relative_to(ROOT).as_posix()}` on `{HW_PATH.relative_to(ROOT).as_posix()}`.",
        f"Prompt {PROMPT_LEN}, block diffusion `b={BLOCK_SIZE}`, `R={ROUNDS}`, against normal decode "
        "(one token per call).",
        f"A block is `R` refinement calls on all `b` positions and one more call that saves the block's final "
        f"keys and values, `R + 1 = {ROUNDS + 1}` calls. That is the schedule of the class slides "
        '("Run R rounds per block, recomputing its K/V; then one more pass to save final K/V") '
        "and of BD3-LM Algorithm 2.",
        "A model call is one decode forward pass of the whole model. Prefill is one more call in every column.",
        "A position-pass is one position in one call; the count is for the whole batch.",
        "GEMM FLOPs are the matrix multiplies of all decode calls for the whole batch: per layer the QKV, "
        "attention, output-projection and feed-forward GEMMs, plus the LM head. Prefill is not included.",
        "Total time is prefill plus decode for the whole batch. Peak memory is per GPU.",
        f"`b=1`, `R=1` without the K/V pass reproduced normal decode at all {len(triples)} points "
        f"(max relative error {worst:.3e}, tolerance {SANITY_RTOL:.0e}).",
        "",
        "| batch | output | calls, normal | calls, diffusion | total s, normal | total s, diffusion | "
        "speedup | position-passes, normal | position-passes, diffusion | FLOPs ×10¹², normal | "
        "FLOPs ×10¹², diffusion | peak GiB, normal | peak GiB, diffusion | fits |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for ar, diffusion, _no_kv_pass in triples:
        fits = "yes" if ar["fits_hbm"] and diffusion["fits_hbm"] else "no"
        lines.append(
            f"| {ar['batch']} | {ar['decode_len']} | {ar['model_calls']} | {diffusion['model_calls']} | "
            f"{ar['total_s']:.4f} | {diffusion['total_s']:.4f} | {diffusion['speedup_total']:.2f}× | "
            f"{ar['position_passes']} | {diffusion['position_passes']} | {_flops(ar['decode_flops'])} | "
            f"{_flops(diffusion['decode_flops'])} | "
            f"{ar['peak_mem_gib']:.3f} | {diffusion['peak_mem_gib']:.3f} | {fits} |"
        )
    lines += [
        "",
        "Speedup is normal total time over diffusion total time. Below 1 means diffusion is slower.",
        "",
        "## Without the K/V pass",
        "",
        f"`PROJECTS.md` describes a block as \"refined over R model calls\" and does not mention the extra "
        f"pass, so the same points are also run with `skip_kv_pass: true`: `R = {ROUNDS}` calls per block, "
        "which assumes the last refinement call already produced the block's final keys and values. "
        "Normal decode is the same as above.",
        "",
        "| batch | output | calls | total s | speedup | position-passes | FLOPs ×10¹² | peak GiB | fits |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for ar, _diffusion, no_kv_pass in triples:
        fits = "yes" if ar["fits_hbm"] and no_kv_pass["fits_hbm"] else "no"
        lines.append(
            f"| {ar['batch']} | {ar['decode_len']} | {no_kv_pass['model_calls']} | {no_kv_pass['total_s']:.4f} | "
            f"{no_kv_pass['speedup_total']:.2f}× | {no_kv_pass['position_passes']} | "
            f"{_flops(no_kv_pass['decode_flops'])} | {no_kv_pass['peak_mem_gib']:.3f} | {fits} |"
        )
    lines += [
        "",
        "## Where the time goes",
        "",
        "Block diffusion with the K/V pass. Its first block's tokens are final after the `R` rounds, before the "
        "K/V pass.",
        "",
        "| batch | output | prefill s | decode s, normal | decode s, diffusion | s per call, normal | "
        "s per call, diffusion | first token s, normal | first block s, diffusion | "
        "decode peak GiB, normal | decode peak GiB, diffusion |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ar, diffusion, _no_kv_pass in triples:
        lines.append(
            f"| {ar['batch']} | {ar['decode_len']} | {ar['prefill_s']:.4f} | {ar['decode_s']:.4f} | "
            f"{diffusion['decode_s']:.4f} | {ar['decode_s'] / ar['model_calls']:.5f} | "
            f"{diffusion['decode_s'] / diffusion['model_calls']:.5f} | {ar['ttft_s']:.4f} | "
            f"{diffusion['ttft_s']:.4f} | {ar['decode_peak_gib']:.3f} | {diffusion['decode_peak_gib']:.3f} |"
        )
    lines += [
        "",
        "Plot: `required_eval.png`. Every row, including the `b=1`, `R=1` identity runs, is in `required_eval.csv`.",
        "",
    ]
    md_path = results_dir / "required_eval.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    png_path = results_dir / "required_eval.png"
    _plot(triples, png_path)
    return [csv_path, md_path, png_path]


def _plot(triples: list[tuple[dict, dict, dict]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    orange = "#eb6834"
    # (legend name, row slot, bar style). The run without the K/V pass is the same hue, unfilled.
    series = (
        ("normal decode", 0, {"color": "#2a78d6"}),
        (f"block diffusion b={BLOCK_SIZE}, R={ROUNDS} (R + 1 calls per block)", 1, {"color": orange}),
        (
            "same, without the K/V pass (R calls per block)",
            2,
            {"facecolor": "white", "edgecolor": orange, "linewidth": 1.2, "hatch": "///"},
        ),
    )
    width = 0.2
    gap = 0.04
    fig, axes = plt.subplots(1, len(DECODE_LENS), figsize=(11.0, 4.3), sharey=True)
    for ax, decode_len in zip(axes, DECODE_LENS):
        at_len = [triple for triple in triples if triple[0]["decode_len"] == decode_len]
        for name, slot, style in series:
            xs = [index + (slot - 1) * (width + gap) for index in range(len(at_len))]
            ys = [triple[slot]["total_s"] for triple in at_len]
            ax.bar(xs, ys, width=width, label=name, **style)
            for x, y in zip(xs, ys):
                ax.annotate(
                    f"{y:.2f}", (x, y), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=ink if slot < 2 else muted,
                )
        ax.set_xticks(range(len(at_len)))
        ax.set_xticklabels(
            [
                f"batch {ar['batch']}\n{diffusion['speedup_total']:.2f}× speedup\n"
                f"(no K/V pass: {no_kv_pass['speedup_total']:.2f}×)"
                for ar, diffusion, no_kv_pass in at_len
            ],
            fontsize=8.5, color=muted,
        )
        ax.set_title(f"output {decode_len} tokens", fontsize=10, color=ink, loc="left")
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, labelcolor=muted)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    axes[0].set_ylabel("total time, prefill + decode (s)", color=muted)
    axes[0].margins(y=0.12)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle(
        "Llama-3.1-8B on one A100: normal decode vs block diffusion, prompt 512",
        fontsize=11, color=ink, x=0.01, ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT, help="Per-run simulator logs.")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    hw = config.parse_config(str(HW_PATH), config_type="hardware")
    model = config.parse_config(str(MODEL_PATH), config_type="LLM")
    rows = run_eval(hw, model, run_root=args.run_root.resolve())
    for path in write_report(rows, args.results_dir.resolve()):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
