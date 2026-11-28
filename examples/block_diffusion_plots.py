#!/usr/bin/env python3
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

"""Plots for the block-diffusion case studies (examples/block_diffusion_compare.py).

Each function takes the study context and the rows a sweep produced and writes
one or more PNGs into the study's results directory. Nothing here runs the
timing model.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Rectangle

from block_diffusion import EXTENDED_ATTENTION
from examples.block_diffusion_sweep_plan import best_block_by_batch, grid_sweep_points, past_attention_switch

if TYPE_CHECKING:
    from examples.block_diffusion_compare import Context, Study

# Decode length whose latency the length plot draws. Falls back to the longest.
LENGTH_FOCUS_DECODE = 1024

# Speedup heatmap: a diverging scale with its grey midpoint at 1x. Blue is
# faster than normal decode, orange is slower. Cell text stays in ink.
FASTER_COLOR = "#2a78d6"
TIE_COLOR = "#f0efec"
SLOWER_COLOR = "#eb6834"
INK = "#0b0b0b"
SURFACE = "#ffffff"
GRID_SWITCH_FOOTNOTE = (
    "* past the point where the simulator prices decode attention with its extended GEMM roofline "
    "instead of its native one"
)
# The colour is linear in log2(speedup), the same distance either side of 1x,
# so 2x faster is as strong a blue as 2x slower is an orange. It saturates at
# the largest ratio in the grid, held between 1.25x and 4x: a grid of near ties
# still shows its sign, and one 20x cell does not wash out a 0.75x cell.
HEATMAP_MIN_SPAN = math.log2(1.25)
HEATMAP_MAX_SPAN = math.log2(4.0)


# Row lookups, shared with the report writers in block_diffusion_compare.py.


def _schedule_tag(study: Study) -> str:
    """Suffix for a plot title when the study runs without the K/V pass."""
    return ", R calls per block (no K/V pass)" if study.no_kv_pass else ""


def _find(rows, **kwargs):
    for row in rows:
        if all(row[key] == value for key, value in kwargs.items()):
            return row
    raise KeyError(kwargs)


def _primary_rows(study: Study, rows: list[dict]) -> list[dict]:
    return [
        row
        for row in rows
        if row["mode"] == "block_diffusion"
        and row["block_size"] == study.primary_b
        and row["diffusion_rounds"] == study.primary_r
        and bool(row["skip_kv_pass"]) == study.no_kv_pass
        and not row["masked_only"]
    ]


def _matching_ar(rows: list[dict], primary: dict) -> dict:
    for row in rows:
        if row["mode"] != "autoregressive":
            continue
        if all(
            row[key] == primary[key]
            for key in ("batch", "prompt_len", "decode_len", "hbm_scale")
        ):
            return row
    raise KeyError(primary["case"])


def _grid_cells(study: Study, rows: list[dict]) -> list[dict]:
    """One cell per (batch, block size) of the grid sweep, batch outermost."""
    cells = []
    for batch, block_size in grid_sweep_points(study.grid_batches, study.grid_b_values):
        row = _find(
            rows,
            mode="block_diffusion",
            batch=batch,
            block_size=block_size,
            diffusion_rounds=study.primary_r,
            skip_kv_pass=study.no_kv_pass,
        )
        cells.append(
            {
                "batch": batch,
                "block_size": block_size,
                "speedup": row["speedup_total"],
                "fits_hbm": row["fits_hbm"],
            }
        )
    return cells


def _grid_switch_columns(ctx: Context) -> list[int]:
    """Grid block sizes whose decode attention the study prices on the extended GEMM roofline.

    Empty under `--attention-model native`, which keeps it on the native one.
    The tensor width is the one the timer hands the GEMM model
    (`sw_config.precision.activations` of the hardware file).
    """
    study = ctx.study
    if study.attention_model != EXTENDED_ATTENTION:
        return []
    model_config = ctx.model.model_config
    attention = model_config.attention
    return past_attention_switch(
        study.grid_b_values,
        num_heads=attention.num_heads,
        kv_heads=attention.kv_heads or attention.num_heads,
        head_dim=attention.head_dim or model_config.hidden_dim // attention.num_heads,
        prompt_len=study.prompt_len,
        decode_len=study.decode_len,
        precision_bytes=ctx.hw.sw_config.precision.activations,
    )


def _plots(ctx: Context, rows):
    study, facts = ctx.study, ctx.facts
    primary_b, primary_r = study.primary_b, study.primary_r
    ar = _find(rows, mode="autoregressive", hbm_scale=1.0)
    block_rows = [
        _find(rows, mode="block_diffusion", block_size=b, diffusion_rounds=primary_r, hbm_scale=1.0, skip_kv_pass=study.no_kv_pass)
        for b in study.b_values
    ]
    round_rows = [
        _find(rows, mode="block_diffusion", block_size=primary_b, diffusion_rounds=r, hbm_scale=1.0, skip_kv_pass=study.no_kv_pass)
        for r in study.r_values
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    xs = [row["block_size"] for row in block_rows]
    axes[0].plot(xs, [row["total_s"] for row in block_rows], marker="o", label="diffusion total")
    axes[0].plot(xs, [row["decode_s"] for row in block_rows], marker="s", label="diffusion decode")
    axes[0].axhline(ar["total_s"], color="0.4", linestyle="--", label="AR total")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("block size b")
    axes[0].set_ylabel("latency (s)")
    axes[0].set_title(f"Latency at R={primary_r}")
    axes[0].legend(fontsize=8)
    axes[1].plot(xs, [row["tok_per_s"] for row in block_rows], marker="o", label="diffusion")
    axes[1].axhline(ar["tok_per_s"], color="0.4", linestyle="--", label="AR")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("block size b")
    axes[1].set_ylabel("decode tokens/s")
    axes[1].set_title(f"Throughput at R={primary_r}")
    axes[1].legend(fontsize=8)
    decode_delta_mib = [(row["decode_peak_gib"] - ar["decode_peak_gib"]) * 1024.0 for row in block_rows]
    axes[2].plot(xs, decode_delta_mib, marker="o", label="diffusion − AR")
    axes[2].axhline(0.0, color="0.4", linestyle="--", label="AR decode peak")
    axes[2].set_xscale("log", base=2)
    axes[2].set_xlabel("block size b")
    axes[2].set_ylabel("decode peak minus AR (MiB)")
    axes[2].set_title("Decode memory delta")
    axes[2].legend(fontsize=8)
    fig.suptitle(
        f"{facts.model_label} shape, {facts.backend} {facts.hardware_label}, "
        f"batch {study.batch}, decode {study.decode_len}{_schedule_tag(study)}"
    )
    fig.tight_layout()
    fig.savefig(study.results_dir / "b_sweep.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    rx = [row["diffusion_rounds"] for row in round_rows]
    axes[0].plot(rx, [row["decode_s"] for row in round_rows], marker="o", label="diffusion decode")
    axes[0].axhline(ar["decode_s"], color="0.4", linestyle="--", label="AR decode")
    axes[0].set_xlabel("denoising rounds R")
    axes[0].set_ylabel("decode latency (s)")
    axes[0].set_title(f"b={primary_b}")
    axes[0].legend(fontsize=8)
    axes[1].plot(rx, [row["tok_per_s"] for row in round_rows], marker="o", label="diffusion")
    axes[1].axhline(ar["tok_per_s"], color="0.4", linestyle="--", label="AR")
    axes[1].set_xlabel("denoising rounds R")
    axes[1].set_ylabel("decode tokens/s")
    axes[1].set_title(f"b={primary_b}")
    axes[1].legend(fontsize=8)
    if study.no_kv_pass:
        fig.suptitle("R calls per block, no K/V pass", fontsize=9)
    fig.tight_layout()
    fig.savefig(study.results_dir / "r_sweep.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    ar_hbm = [_find(rows, mode="autoregressive", hbm_scale=scale) for scale in study.hbm_scales]
    diff_hbm = [
        _find(
            rows,
            mode="block_diffusion",
            block_size=primary_b,
            diffusion_rounds=primary_r,
            hbm_scale=scale,
            skip_kv_pass=study.no_kv_pass,
        )
        for scale in study.hbm_scales
    ]
    sx = list(study.hbm_scales)
    hbm_label = f"HBM bandwidth scale (1 = {facts.hardware_label} {facts.hbm_bandwidth})"
    axes[0].plot(sx, [row["decode_s"] for row in ar_hbm], marker="o", label="AR")
    axes[0].plot(sx, [row["decode_s"] for row in diff_hbm], marker="s", label=f"diffusion b={primary_b} R={primary_r}")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel(hbm_label)
    axes[0].set_ylabel("decode latency (s)")
    axes[0].legend(fontsize=8)
    axes[1].plot(sx, [row["tok_per_s"] for row in ar_hbm], marker="o", label="AR")
    axes[1].plot(sx, [row["tok_per_s"] for row in diff_hbm], marker="s", label=f"diffusion b={primary_b} R={primary_r}")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel(hbm_label)
    axes[1].set_ylabel("decode tokens/s")
    axes[1].legend(fontsize=8)
    if study.no_kv_pass:
        fig.suptitle("R calls per block, no K/V pass", fontsize=9)
    fig.tight_layout()
    fig.savefig(study.results_dir / "hbm_sweep.png", dpi=140)
    plt.close(fig)


def _mark_unfit(ax, xs, rows, y_values, label):
    unfit_x = [x for x, row in zip(xs, rows) if not row["fits_hbm"]]
    unfit_y = [y for y, row in zip(y_values, rows) if not row["fits_hbm"]]
    if unfit_x:
        ax.scatter(unfit_x, unfit_y, marker="x", s=60, color="C3", zorder=3, label=label)


def _plot_batch(ctx: Context, rows: list[dict]) -> None:
    study, facts = ctx.study, ctx.facts
    unfit_label = f"exceeds {facts.hbm_gib} GiB"
    schedule_label = f"diffusion b={study.primary_b} R={study.primary_r}"
    primary = _primary_rows(study, rows)
    ar_rows = [_matching_ar(rows, row) for row in primary]
    xs = [row["batch"] for row in primary]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    axes[0].plot(xs, [row["tok_per_s"] for row in ar_rows], marker="o", label="AR")
    axes[0].plot(xs, [row["tok_per_s"] for row in primary], marker="s", label=schedule_label)
    _mark_unfit(axes[0], xs, primary, [row["tok_per_s"] for row in primary], unfit_label)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("batch size")
    axes[0].set_ylabel("aggregate decode tokens/s")
    axes[0].legend(fontsize=8)
    axes[1].plot(xs, [row["vs_ar"] for row in primary], marker="o", label="diffusion / AR")
    axes[1].axhline(1.0, color="0.4", linestyle="--", label="tie")
    _mark_unfit(axes[1], xs, primary, [row["vs_ar"] for row in primary], unfit_label)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("batch size")
    axes[1].set_ylabel("decode tokens/s ratio")
    axes[1].legend(fontsize=8)
    fig.suptitle(
        f"{facts.model_label}, {facts.backend} {facts.hardware_label}, "
        f"prompt {study.prompt_len}, decode {study.decode_len}{_schedule_tag(study)}"
    )
    fig.tight_layout()
    fig.savefig(study.results_dir / "batch_sweep.png", dpi=140)
    plt.close(fig)


def _plot_length(ctx: Context, rows: list[dict]) -> None:
    study, facts = ctx.study, ctx.facts
    unfit_label = f"exceeds {facts.hbm_gib} GiB"
    primary = _primary_rows(study, rows)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    labeled_unfit = False
    for decode_len in sorted({row["decode_len"] for row in primary}):
        series = [row for row in primary if row["decode_len"] == decode_len]
        xs = [row["prompt_len"] for row in series]
        axes[0].plot(xs, [row["vs_ar"] for row in series], marker="o", label=f"decode {decode_len}")
        _mark_unfit(
            axes[0],
            xs,
            series,
            [row["vs_ar"] for row in series],
            label=unfit_label if not labeled_unfit else None,
        )
        labeled_unfit = True
    axes[0].axhline(1.0, color="0.4", linestyle="--")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("prompt length")
    axes[0].set_ylabel("diffusion / AR tokens/s")
    axes[0].legend(fontsize=7)
    decode_focus = LENGTH_FOCUS_DECODE if LENGTH_FOCUS_DECODE in study.decodes else max(study.decodes)
    focus = [row for row in primary if row["decode_len"] == decode_focus]
    ar_focus = [_matching_ar(rows, row) for row in focus]
    xs = [row["prompt_len"] for row in focus]
    axes[1].plot(xs, [row["total_s"] for row in ar_focus], marker="o", label="AR total")
    axes[1].plot(xs, [row["total_s"] for row in focus], marker="s", label="diffusion total")
    axes[1].plot(xs, [row["ttft_s"] for row in ar_focus], marker="^", label="AR TTFT")
    _mark_unfit(axes[1], xs, focus, [row["total_s"] for row in focus], unfit_label)
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("prompt length")
    axes[1].set_ylabel(f"seconds (decode {decode_focus})")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"{facts.model_label}, {facts.backend} {facts.hardware_label}, batch {study.batch}{_schedule_tag(study)}")
    fig.tight_layout()
    fig.savefig(study.results_dir / "length_sweep.png", dpi=140)
    plt.close(fig)


def _plot_grid(ctx: Context, rows: list[dict]) -> None:
    """Heatmap of total-time speedup: one row per batch, one column per block size."""
    study, facts = ctx.study, ctx.facts
    cells = _grid_cells(study, rows)
    batches = list(dict.fromkeys(cell["batch"] for cell in cells))
    b_values = list(dict.fromkeys(cell["block_size"] for cell in cells))
    by_point = {(cell["batch"], cell["block_size"]): cell for cell in cells}
    best = best_block_by_batch(cells)
    any_unfit = not all(cell["fits_hbm"] for cell in cells)

    def doublings(cell: dict) -> float:
        value = cell["speedup"]
        return math.log2(value) if value > 0.0 else float("nan")

    grid = [[doublings(by_point[(batch, b)]) for b in b_values] for batch in batches]
    finite = [value for line in grid for value in line if value == value]
    widest = max((abs(value) for value in finite), default=0.0)
    span = min(max(widest, HEATMAP_MIN_SPAN), HEATMAP_MAX_SPAN)
    # An odd number of steps puts the tie colour exactly on 1x.
    cmap = LinearSegmentedColormap.from_list("speedup", [SLOWER_COLOR, TIE_COLOR, FASTER_COLOR], N=257)

    fig, ax = plt.subplots(figsize=(1.9 + 1.1 * len(b_values), 1.9 + 0.5 * len(batches)))
    norm = Normalize(vmin=-span, vmax=span)
    image = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
    for y, batch in enumerate(batches):
        for x, b in enumerate(b_values):
            cell = by_point[(batch, b)]
            backing = None
            if not cell["fits_hbm"]:
                ax.add_patch(
                    Rectangle(
                        (x - 0.5, y - 0.5), 1.0, 1.0, facecolor="none", edgecolor=INK, alpha=0.35,
                        hatch="////", linewidth=0.0,
                    )
                )
                # Keep the hatch lines out of the number.
                backing = {"facecolor": cmap(norm(grid[y][x])), "edgecolor": "none", "pad": 1.5}
            if best[batch] is cell:
                ax.add_patch(
                    Rectangle(
                        (x - 0.44, y - 0.41), 0.88, 0.82, facecolor="none", edgecolor=INK, linewidth=1.4,
                    )
                )
            ax.text(
                x, y, f"{cell['speedup']:.2f}×", ha="center", va="center", color=INK, fontsize=10, bbox=backing,
            )

    stepped = _grid_switch_columns(ctx)
    ax.set_xticks(range(len(b_values)), [f"{b}*" if b in stepped else str(b) for b in b_values])
    ax.set_yticks(range(len(batches)), [str(batch) for batch in batches])
    ax.set_xlabel("block size b (tokens written per block)")
    ax.set_ylabel("batch size (sequences decoded together)")
    # White gaps between the cells; no frame or tick marks.
    ax.set_xticks([x - 0.5 for x in range(1, len(b_values))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(batches))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2.0)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    clipped_low = any(value < -span for value in finite)
    clipped_high = any(value > span for value in finite)
    extend = {(False, False): "neither", (True, False): "min", (False, True): "max", (True, True): "both"}[
        (clipped_low, clipped_high)
    ]
    ticks = [-span, -span / 2.0, 0.0, span / 2.0, span]
    labels = [f"{2.0 ** tick:.2f}".rstrip("0").rstrip(".") + "×" for tick in ticks]
    if clipped_low:
        labels[0] = "≤" + labels[0]
    if clipped_high:
        labels[-1] = "≥" + labels[-1]
    bar = fig.colorbar(image, ax=ax, extend=extend, ticks=ticks, pad=0.03)
    bar.ax.set_yticklabels(labels)
    bar.ax.tick_params(length=0)
    bar.outline.set_visible(False)
    bar.set_label("normal-decode total time / block-diffusion total time\n(blue: block diffusion faster, orange: slower; log scale)", fontsize=8)

    handles = [
        Patch(
            facecolor="none", edgecolor=INK, linewidth=1.4,
            label="fastest block size that fits, per batch" if any_unfit else "fastest block size at that batch",
        )
    ]
    if any_unfit:
        handles.append(
            Patch(
                facecolor="none", edgecolor=(0.043, 0.043, 0.043, 0.35), hatch="////", linewidth=0.0,
                label=f"peak memory exceeds {facts.hbm_gib} GiB",
            )
        )
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=len(handles),
        frameon=False, fontsize=8,
    )
    if stepped:
        ax.text(
            0.5, -0.215,
            GRID_SWITCH_FOOTNOTE,
            transform=ax.transAxes, ha="center", va="top", color=INK, fontsize=8,
        )
    title = (
        f"Block-diffusion speedup over normal decode at R={study.primary_r}, by batch and block size\n"
        f"{facts.model_label}, {facts.backend} {facts.hardware_label}, "
        f"prompt {study.prompt_len}, decode {study.decode_len}, total time (prefill + decode)"
    )
    if study.attention_model != EXTENDED_ATTENTION:
        title += f"\ndecode attention priced on the {study.attention_model} roofline"
    if study.no_kv_pass:
        title += "\nR calls per block, no K/V pass"
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(study.results_dir / "block_batch_grid.png", dpi=140)
    plt.close(fig)
