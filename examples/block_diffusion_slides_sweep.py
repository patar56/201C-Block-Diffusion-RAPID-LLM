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

"""The block size and round sweep the class slides suggest for Project 3.

Slide "Which block size and round count win?": Llama-3.1-8B on one A100 80 GB
against normal decode, prompt 2K / 8K / 32K, output 128, batch 1 / 8 / 32 / 64
or the largest that fits, block size b = 4 / 8 / 16 / 32 and rounds R = 2 / 4 /
8 with R < b. It asks for latency and tokens/s against (b, R) next to normal
decode, peak memory against normal decode, and where normal decode catches up
for each (b, R).

Every schedule is the slides' own: R refinement calls on the block and one
more call that saves its keys and values, R + 1 calls per block. Both course
configs are read as they are; batch, lengths and the schedule are set on a
copy of the model config.

Normal decode runs first at every workload. A workload that does not fit in
the GPU's memory gets no block-diffusion runs, larger batches at that prompt
are not run at all, and the largest power-of-two batch that does fit is run in
their place.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from examples.block_diffusion_runner import IDENTITY_KEYS, run_case  # noqa: E402
from examples.block_diffusion_sweep_plan import (  # noqa: E402
    SANITY_RTOL,
    max_rel_error,
    past_attention_switch,
    speedup,
    speedup_verdict,
)

HW_PATH = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
MODEL_PATH = ROOT / "configs/model-config/course_project/Llama3.1-8B_inf.yaml"
RESULTS_DIR = ROOT / "results" / "block_diffusion_slides_sweep"
RUN_ROOT = ROOT / "output" / "block_diffusion_slides_sweep"

# The slide's lists.
PROMPTS = (2048, 8192, 32768)
BATCHES = (1, 8, 32, 64)
B_VALUES = (4, 8, 16, 32)
R_VALUES = (2, 4, 8)
DECODE_LEN = 128

FIELDS = [
    "prompt_len",
    "batch",
    "requested_batch",
    "role",
    "case",
    "mode",
    "block_size",
    "diffusion_rounds",
    "skip_kv_pass",
    "decode_len",
    "model_calls",
    "position_passes",
    "decode_flops",
    "prefill_s",
    "decode_s",
    "total_s",
    "ttft_s",
    "tok_per_s",
    "speedup_total",
    "speedup_decode",
    "peak_mem_gib",
    "prefill_peak_gib",
    "decode_peak_gib",
    "fits_hbm",
    "identity_rel",
    "label",
]
_INT_COLUMNS = ("prompt_len", "batch", "block_size", "diffusion_rounds", "decode_len", "model_calls", "position_passes")
_BOOL_COLUMNS = ("requested_batch", "skip_kv_pass", "fits_hbm")
_TEXT_COLUMNS = ("role", "case", "mode", "label")

Runner = Callable[[dict], dict]


def schedules(b_values=B_VALUES, r_values=R_VALUES) -> list[tuple[int, int]]:
    """Every (b, R) with R < b, block size outermost, each pair once."""
    pairs: list[tuple[int, int]] = []
    for block_size in b_values:
        for rounds in r_values:
            pair = (int(block_size), int(rounds))
            if pair[1] < pair[0] and pair not in pairs:
                pairs.append(pair)
    return pairs


def powers_of_two_between(low: int, high: int) -> list[int]:
    """Powers of two strictly between ``low`` and ``high``, largest first."""
    found = []
    value = 1
    while value < high:
        if value > low:
            found.append(value)
        value *= 2
    return found[::-1]


def _case(mode: str, block_size: int, rounds: int, batch: int, prompt_len: int, decode_len: int, *, skip_kv_pass=False):
    tag = "_nokvpass" if skip_kv_pass else ""
    return {
        "mode": mode,
        "block_size": block_size,
        "rounds": rounds,
        "skip_kv_pass": skip_kv_pass,
        "batch": batch,
        "prompt_len": prompt_len,
        "decode_len": decode_len,
        "slug": f"slides_{mode}_b{block_size}_r{rounds}{tag}_batch{batch}_p{prompt_len}_d{decode_len}",
    }


NO_KV_PASS_TAG = "R calls per block, no K/V pass"


def study_drops_kv_pass(rows: list[dict]) -> bool:
    """Whether the schedule rows ran without the K/V pass. A mix is refused."""
    flags = {bool(row["skip_kv_pass"]) for row in rows if row["role"] == "schedule"}
    if len(flags) > 1:
        raise SystemExit("the rows mix runs with and without the K/V pass; one study is one schedule")
    return flags == {True}


def run_prompt(
    run: Runner,
    prompt_len: int,
    batches=BATCHES,
    pairs: list[tuple[int, int]] | None = None,
    decode_len: int = DECODE_LEN,
    no_kv_pass: bool = False,
) -> list[dict]:
    """Every row for one prompt length.

    ``run`` estimates one case and returns its row. Batches go in increasing
    order. Normal decode runs first; a batch whose normal decode does not fit
    ends the list, and the powers of two below it are tried, largest first,
    until one fits. A batch that fits also gets the identity run (b=1, R=1,
    no K/V pass) and every schedule in ``pairs``. ``no_kv_pass`` runs the
    schedules without the K/V pass too: R calls per block.
    """
    pairs = schedules() if pairs is None else pairs
    rows: list[dict] = []

    def normal(batch: int, requested: bool) -> dict:
        row = run(_case("autoregressive", 1, 1, batch, prompt_len, decode_len))
        row.update(role="normal", requested_batch=requested, speedup_total=1.0, speedup_decode=1.0,
                   identity_rel=float("nan"))
        rows.append(row)
        return row

    def diffusion(ar: dict, requested: bool) -> None:
        batch = int(ar["batch"])
        identity = run(_case("block_diffusion", 1, 1, batch, prompt_len, decode_len, skip_kv_pass=True))
        rel = max_rel_error(ar, identity, IDENTITY_KEYS)
        if rel > SANITY_RTOL:
            raise SystemExit(
                f"b=1,R=1 without the K/V pass did not match normal decode at prompt {prompt_len}, "
                f"batch {batch}: rel={rel}"
            )
        ar["identity_rel"] = rel
        new = [(identity, "identity")]
        for block_size, rounds in pairs:
            case = _case("block_diffusion", block_size, rounds, batch, prompt_len, decode_len, skip_kv_pass=no_kv_pass)
            new.append((run(case), "schedule"))
        for row, role in new:
            row.update(
                role=role,
                requested_batch=requested,
                identity_rel=rel,
                speedup_total=speedup(ar["total_s"], row["total_s"]),
                speedup_decode=speedup(ar["decode_s"], row["decode_s"]),
            )
            rows.append(row)

    last_fit = 0
    first_unfit = None
    for batch in sorted({int(batch) for batch in batches}):
        ar = normal(batch, True)
        if not ar["fits_hbm"]:
            first_unfit = batch
            break
        last_fit = batch
        diffusion(ar, True)
    if first_unfit is not None:
        for batch in powers_of_two_between(last_fit, first_unfit):
            ar = normal(batch, False)
            if ar["fits_hbm"]:
                diffusion(ar, False)
                break
    return rows


def catch_up(points: list[tuple[int, float]]) -> dict:
    """Where a schedule is ahead of normal decode, judged on the two printed decimals.

    ``points`` are (batch, speedup in total time) in increasing batch, fitting
    batches only. Returns the batches ``ahead``, at a ``tie`` and ``behind``,
    and a sentence.
    """
    groups: dict[str, list[int]] = {"ahead": [], "tie": [], "behind": []}
    for batch, value in points:
        groups[speedup_verdict(value)].append(int(batch))
    ahead, tie, behind = groups["ahead"], groups["tie"], groups["behind"]
    if not points:
        text = "not run"
    elif not tie and not behind:
        text = f"ahead at every batch run (through {ahead[-1]}); normal decode does not catch up"
    elif not ahead:
        text = "never ahead" if not tie else f"never ahead (a tie at batch {_and(tie)})"
    else:
        not_ahead = sorted(tie + behind)
        if not_ahead[0] > ahead[-1]:
            what = "ties it" if not_ahead[0] in tie else "is ahead"
            text = f"ahead through batch {ahead[-1]}; normal decode {what} at batch {not_ahead[0]}"
        else:
            text = f"ahead at batch {_and(ahead)}; not ahead at batch {_and(not_ahead)}"
    return {"ahead": ahead, "tie": tie, "behind": behind, "text": text}


def _and(items) -> str:
    items = [str(item) for item in items]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" and {items[-1]}"


# ---------------------------------------------------------------- report


def _by_prompt(rows: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["prompt_len"]), []).append(row)
    return grouped


def _normal_rows(rows: list[dict]) -> list[dict]:
    return sorted((row for row in rows if row["role"] == "normal"), key=lambda row: row["batch"])


def _fit_batches(rows: list[dict]) -> list[int]:
    return [row["batch"] for row in _normal_rows(rows) if row["fits_hbm"]]


def _schedule_rows(rows: list[dict], block_size: int, rounds: int) -> dict[int, dict]:
    return {
        row["batch"]: row
        for row in rows
        if row["role"] == "schedule" and row["block_size"] == block_size and row["diffusion_rounds"] == rounds
    }


def _pairs_in(rows: list[dict]) -> list[tuple[int, int]]:
    pairs = []
    for row in rows:
        pair = (row["block_size"], row["diffusion_rounds"])
        if row["role"] == "schedule" and pair not in pairs:
            pairs.append(pair)
    return pairs


def _fit_sentence(prompt_len: int, rows: list[dict], requested: list[int]) -> str:
    normals = _normal_rows(rows)
    ran = {row["batch"]: row for row in normals}
    fits = [batch for batch in requested if batch in ran and ran[batch]["fits_hbm"]]
    unfit = [row for row in normals if not row["fits_hbm"]]
    skipped = [batch for batch in requested if batch not in ran]
    extra = [row["batch"] for row in normals if row["fits_hbm"] and not row["requested_batch"]]
    parts = [f"Of the slide's batches, {_and(fits)} fit{'s' if len(fits) == 1 else ''} in the GPU's memory."]
    if unfit:
        first = min(unfit, key=lambda row: row["batch"] if row["requested_batch"] else float("inf"))
        parts.append(
            f"Batch {first['batch']} does not: normal decode alone peaks at {first['peak_mem_gib']:.1f} GiB."
        )
    if skipped:
        parts.append(f"Batch {_and(skipped)} {'was' if len(skipped) == 1 else 'were'} not run for that reason.")
    probes = [row for row in unfit if not row["requested_batch"]]
    if extra:
        tried = f" (batch {_and(row['batch'] for row in probes)} peaks at " \
                f"{_and(f'{row['peak_mem_gib']:.1f}' for row in probes)} GiB)" if probes else ""
        parts.append(f"The largest power-of-two batch that fits is {extra[0]}{tried}, and it is run in their place.")
    elif unfit:
        parts.append(f"No power of two between the last batch that fits and batch {first['batch']} fits either."
                     if probes else "There is no power of two between it and the last batch that fits.")
    return " ".join(parts)


def _table(header: list[str], body: list[list[str]], first_left: int = 1) -> list[str]:
    align = ["---"] * first_left + ["---:"] * (len(header) - first_left)
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"] + [
        "| " + " | ".join(row) + " |" for row in body
    ]


def _name(block_size: int, rounds: int) -> str:
    return f"`b={block_size}`, `R={rounds}`"


def _prompt_section(prompt_len: int, rows: list[dict], requested: list[int], switched: list[int]) -> list[str]:
    batches = _fit_batches(rows)
    normals = {row["batch"]: row for row in _normal_rows(rows)}
    pairs = _pairs_in(rows)
    head = [f"batch {batch}" for batch in batches]
    star = lambda block_size: "*" if block_size in switched else ""  # noqa: E731

    lines = [f"## Prompt {prompt_len}", "", _fit_sentence(prompt_len, rows, requested), ""]

    lines += ["Speedup in total time (prefill plus decode) over normal decode. Above 1 is faster.", ""]
    body = []
    for block_size, rounds in pairs:
        cells = _schedule_rows(rows, block_size, rounds)
        calls = next(iter(cells.values()))["model_calls"]
        body.append([_name(block_size, rounds) + star(block_size), str(calls)]
                    + [f"{cells[batch]['speedup_total']:.2f}×" for batch in batches])
    lines += _table(["schedule", "model calls"] + head, body) + [""]

    lines += ["Speedup in decode time alone. The prompt's prefill is the same for both and is left out.", ""]
    body = []
    for block_size, rounds in pairs:
        cells = _schedule_rows(rows, block_size, rounds)
        body.append([_name(block_size, rounds) + star(block_size)]
                    + [f"{cells[batch]['speedup_decode']:.2f}×" for batch in batches])
    lines += _table(["schedule"] + head, body) + [""]

    lines += ["Latency: total time in seconds for the whole batch, with the time of prefill alone on the first row.", ""]
    body = [["prefill"] + [f"{normals[batch]['prefill_s']:.4f}" for batch in batches],
            ["normal decode"] + [f"{normals[batch]['total_s']:.4f}" for batch in batches]]
    for block_size, rounds in pairs:
        cells = _schedule_rows(rows, block_size, rounds)
        body.append([_name(block_size, rounds) + star(block_size)]
                    + [f"{cells[batch]['total_s']:.4f}" for batch in batches])
    lines += _table([""] + head, body) + [""]

    lines += ["Decode tokens per second, summed over the batch.", ""]
    body = [["normal decode"] + [f"{normals[batch]['tok_per_s']:.1f}" for batch in batches]]
    for block_size, rounds in pairs:
        cells = _schedule_rows(rows, block_size, rounds)
        body.append([_name(block_size, rounds) + star(block_size)]
                    + [f"{cells[batch]['tok_per_s']:.1f}" for batch in batches])
    lines += _table([""] + head, body) + [""]

    lines += [
        "Peak memory in GiB. The request peak is the larger of the prefill peak and the decode peak. "
        "The decode-phase peak is the one a wider block raises.",
        "",
    ]
    widest = max(block_size for block_size, _rounds in pairs)
    body = []
    for batch in batches:
        mine = [row for row in rows if row["role"] == "schedule" and row["batch"] == batch]
        peaks = [row["peak_mem_gib"] for row in mine]
        low, high = min(peaks), max(peaks)
        wide = max(row["decode_peak_gib"] for row in mine if row["block_size"] == widest)
        body.append([
            str(batch),
            f"{normals[batch]['peak_mem_gib']:.3f}",
            f"{low:.3f}" if f"{low:.3f}" == f"{high:.3f}" else f"{low:.3f} to {high:.3f}",
            f"{normals[batch]['decode_peak_gib']:.3f}",
            f"{wide:.3f}",
            f"{(wide - normals[batch]['decode_peak_gib']) * 1024:.0f}",
        ])
    lines += _table(
        ["batch", "request peak, normal", "request peak, block diffusion", "decode peak, normal",
         f"decode peak, b={widest}", f"b={widest} minus normal, MiB"],
        body, first_left=0,
    ) + [""]

    lines += ["Where normal decode catches up, on total time at the two decimals shown:", ""]
    body = []
    for block_size, rounds in pairs:
        cells = _schedule_rows(rows, block_size, rounds)
        verdict = catch_up([(batch, cells[batch]["speedup_total"]) for batch in batches])
        calls = rounds if study_drops_kv_pass(rows) else rounds + 1
        body.append([_name(block_size, rounds) + star(block_size), f"{calls}/{block_size}", verdict["text"]])
    lines += _table(["schedule", "calls per token", "result"], body, first_left=3) + [""]

    best = []
    for batch in batches:
        mine = [row for row in rows if row["role"] == "schedule" and row["batch"] == batch]
        top = max(mine, key=lambda row: row["speedup_total"])
        best.append(f"batch {batch}: {_name(top['block_size'], top['diffusion_rounds'])} at "
                    f"{top['speedup_total']:.2f}×")
    lines += ["Fastest schedule at each batch: " + "; ".join(best) + ".", ""]
    return lines


def write_report(rows: list[dict], results_dir: Path, *, requested, switched: list[int], decode_len: int) -> list[Path]:
    """slides_sweep.csv, slides_sweep.md and the three plots."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "slides_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    grouped = _by_prompt(rows)
    checked = [row for row in rows if row["role"] == "normal" and row["fits_hbm"]]
    worst = max(float(row["identity_rel"]) for row in checked)
    no_kv_pass = study_drops_kv_pass(rows)
    lines = [
        "# Block size and round sweep from the class slides (analytical estimate)"
        + (f", {NO_KV_PASS_TAG}" if no_kv_pass else ""),
        "",
        f"`{MODEL_PATH.relative_to(ROOT).as_posix()}` on `{HW_PATH.relative_to(ROOT).as_posix()}`, "
        f"against normal decode (one token per call).",
        f"Prompt {_and(sorted(grouped))}, output {decode_len}, batch {_and(sorted(requested))} "
        "or the largest power of two that fits.",
        (
            f"**{NO_KV_PASS_TAG}** (`--no-kv-pass`, `skip_kv_pass: true`): a block is `R` refinement calls on all "
            "`b` positions and no further call, so a schedule makes `R / b` calls per token. This assumes the last "
            "refinement call already produced the block's keys and values. The default sweep adds one call per "
            "block to save them."
            if no_kv_pass
            else "A block is `R` refinement calls on all `b` positions and one more call that saves the block's "
            "keys and values, `R + 1` calls, so a schedule makes `(R + 1) / b` calls per token."
        ),
        "Normal decode runs first at each workload. A workload that does not fit gets no block-diffusion runs.",
        f"`b=1`, `R=1` without the K/V pass reproduced normal decode at all {len(checked)} workloads that fit "
        f"(max relative error {worst:.3e}, tolerance {SANITY_RTOL:g}).",
    ]
    if switched:
        lines.append(
            f"\\* `b={_and(switched)}` is past the point where the simulator prices decode attention with its "
            "extended GEMM roofline instead of its native one (`REPORT.md` section 7.5)."
        )
    lines.append("")
    for prompt_len in sorted(grouped):
        lines += _prompt_section(prompt_len, grouped[prompt_len], sorted(requested), switched)
    lines += [
        "Plots: `slides_sweep_latency.png`, `slides_sweep_tokens.png` and `slides_sweep_memory.png`. "
        "Every row, including the identity runs and the normal-decode runs that do not fit, is in `slides_sweep.csv`.",
        "",
    ]
    md_path = results_dir / "slides_sweep.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    plots = _plots(rows, results_dir, requested=sorted(requested), decode_len=decode_len)
    return [csv_path, md_path, *plots]


# ---------------------------------------------------------------- plots

NORMAL_COLOR = "#2a78d6"
DIFFUSION_COLOR = "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _clean(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def _panel_batches(rows: list[dict], requested: list[int]) -> list[tuple[int, dict | None]]:
    """(batch, its normal-decode row or None if it was not run), fitting batches first."""
    normals = {row["batch"]: row for row in _normal_rows(rows)}
    fits = [(batch, normals[batch]) for batch in sorted(normals) if normals[batch]["fits_hbm"]]
    rest = [(batch, normals.get(batch)) for batch in requested if batch not in dict(fits)]
    return fits + rest


def _bar_figure(rows: list[dict], path: Path, *, requested, key: str, ylabel: str, title: str, fmt: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = _by_prompt(rows)
    prompts = sorted(grouped)
    columns = max(len(_panel_batches(grouped[prompt], requested)) for prompt in prompts)
    fig, axes = plt.subplots(len(prompts), columns, figsize=(3.3 * columns, 2.9 * len(prompts) + 0.6), squeeze=False)
    for r_index, prompt in enumerate(prompts):
        mine = grouped[prompt]
        pairs = _pairs_in(mine)
        panels = _panel_batches(mine, requested)
        for c_index in range(columns):
            ax = axes[r_index][c_index]
            if c_index >= len(panels):
                ax.axis("off")
                continue
            batch, normal = panels[c_index]
            ax.set_title(f"prompt {prompt}, batch {batch}", fontsize=9, color=INK, loc="left")
            if normal is None or not normal["fits_hbm"]:
                why = "not run" if normal is None else f"normal decode needs {normal['peak_mem_gib']:.0f} GiB"
                ax.text(0.5, 0.5, f"does not fit\n({why})", ha="center", va="center", fontsize=9, color=MUTED,
                        transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
                for side in ("top", "right", "left", "bottom"):
                    ax.spines[side].set_color(GRID)
                continue
            values = [normal[key]]
            labels = ["normal"]
            notes = [""]
            for block_size, rounds in pairs:
                row = _schedule_rows(mine, block_size, rounds)[batch]
                values.append(row[key])
                labels.append(f"{block_size}\n{rounds}")
                notes.append(f"{row['speedup_total']:.2f}×")
            xs = list(range(len(values)))
            ax.bar(xs, values, color=[NORMAL_COLOR] + [DIFFUSION_COLOR] * len(pairs), width=0.72, zorder=3)
            ax.axhline(normal[key], color=NORMAL_COLOR, linestyle="--", linewidth=1, zorder=2)
            top = max(values)
            for x, value, note in zip(xs, values, notes):
                ax.text(x, value + top * 0.015, note or format(value, fmt), ha="center", va="bottom", fontsize=6,
                        color=INK)
            ax.set_ylim(0, top * 1.14)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, fontsize=7)
            if c_index == 0:
                ax.set_ylabel(ylabel, color=MUTED, fontsize=8)
            ax.tick_params(axis="y", labelsize=7)
            _clean(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=NORMAL_COLOR), plt.Rectangle((0, 0), 1, 1, color=DIFFUSION_COLOR)]
    per_block = "R calls per block, no K/V pass" if study_drops_kv_pass(rows) else "R + 1 calls per block"
    fig.legend(handles, ["normal decode", f"block diffusion: block size b over rounds R ({per_block})"],
               loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.035, 1, 0.965))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _memory_figure(rows: list[dict], path: Path, *, decode_len: int, capacity_gib: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = _by_prompt(rows)
    prompts = sorted(grouped)
    fig, axes = plt.subplots(1, len(prompts), figsize=(3.6 * len(prompts), 3.6), squeeze=False)
    for index, prompt in enumerate(prompts):
        ax = axes[0][index]
        mine = grouped[prompt]
        normals = _normal_rows(mine)
        xs = list(range(len(normals)))
        width = 0.38
        top = max(row["peak_mem_gib"] for row in normals)
        for x, normal in zip(xs, normals):
            fits = normal["fits_hbm"]
            ax.bar(x - width / 2, normal["peak_mem_gib"], width=width, zorder=3,
                   color=NORMAL_COLOR if fits else "white", edgecolor=NORMAL_COLOR, hatch=None if fits else "///")
            ax.text(x - width / 2, normal["peak_mem_gib"] + top * 0.015, f"{normal['peak_mem_gib']:.0f}",
                    ha="center", va="bottom", fontsize=7, color=INK)
            if not fits:
                continue
            peak = max(row["peak_mem_gib"] for row in mine if row["role"] == "schedule" and row["batch"] == normal["batch"])
            ax.bar(x + width / 2, peak, width=width, color=DIFFUSION_COLOR, zorder=3)
            ax.text(x + width / 2, peak + top * 0.015, f"{peak:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.axhline(capacity_gib, color=MUTED, linestyle="--", linewidth=1, zorder=2)
        ax.annotate(f"{capacity_gib:.0f} GiB", (xs[0] - 0.45, capacity_gib), xytext=(0, 3), textcoords="offset points",
                    fontsize=7, color=MUTED)
        ax.set_ylim(0, max(top, capacity_gib) * 1.14)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(row["batch"]) for row in normals], fontsize=8)
        ax.set_xlabel("batch size", color=MUTED, fontsize=8)
        ax.set_title(f"prompt {prompt}", fontsize=9, color=INK, loc="left")
        if index == 0:
            ax.set_ylabel("peak memory (GiB)", color=MUTED, fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        _clean(ax)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=NORMAL_COLOR),
        plt.Rectangle((0, 0), 1, 1, color=DIFFUSION_COLOR),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=NORMAL_COLOR, hatch="///"),
    ]
    fig.legend(handles, ["normal decode", "block diffusion, highest of the schedules",
                         "normal decode, does not fit (block diffusion not run)"],
               loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Peak memory against normal decode, Llama-3.1-8B on one A100, output {decode_len}",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plots(rows: list[dict], results_dir: Path, *, requested, decode_len: int, capacity_gib: float = 80.0) -> list[Path]:
    latency = results_dir / "slides_sweep_latency.png"
    tokens = results_dir / "slides_sweep_tokens.png"
    memory = results_dir / "slides_sweep_memory.png"
    lead = f"Llama-3.1-8B on one A100, output {decode_len}"
    if study_drops_kv_pass(rows):
        lead += f", {NO_KV_PASS_TAG}"
    _bar_figure(rows, latency, requested=requested, key="total_s", ylabel="total time, prefill + decode (s)", fmt=".2f",
                title=f"Latency by block size and rounds, next to normal decode. {lead}. "
                      "Bar labels: speedup over normal decode")
    _bar_figure(rows, tokens, requested=requested, key="tok_per_s", ylabel="decode tokens/s, whole batch", fmt=".0f",
                title=f"Decode tokens per second by block size and rounds, next to normal decode. {lead}. "
                      "Bar labels: speedup in total time")
    _memory_figure(rows, memory, decode_len=decode_len, capacity_gib=capacity_gib)
    return [latency, tokens, memory]


# ---------------------------------------------------------------- run


def _typed(row: dict) -> dict:
    """A CSV row with its numbers back as numbers, so a report can be rebuilt from it."""
    typed = {}
    for key, value in row.items():
        if key in _TEXT_COLUMNS:
            typed[key] = value
        elif key in _BOOL_COLUMNS:
            typed[key] = value == "True"
        elif key in _INT_COLUMNS:
            typed[key] = int(value)
        else:
            typed[key] = float(value)
    return typed


def load_results(results_dir: Path = RESULTS_DIR) -> list[dict]:
    """Rows of an earlier run, read back from its CSV."""
    with (results_dir / "slides_sweep.csv").open(newline="", encoding="utf-8") as handle:
        return [_typed(row) for row in csv.DictReader(handle)]


def _load_configs():
    return (
        config.parse_config(str(HW_PATH), config_type="hardware"),
        config.parse_config(str(MODEL_PATH), config_type="LLM"),
    )


def _prompt_job(job: tuple) -> list[dict]:
    """One prompt length, start to finish. Top-level so a worker process can run it."""
    prompt_len, batches, pairs, decode_len, run_root, no_kv_pass = job
    os.chdir(ROOT)
    hw, model = _load_configs()

    def run(case: dict) -> dict:
        with contextlib.redirect_stdout(io.StringIO()):
            row = run_case(hw, model, case, run_root=Path(run_root))
        print(
            f"prompt {case['prompt_len']} batch {case['batch']} {case['mode']} b={case['block_size']} "
            f"R={case['rounds']}: total {row['total_s']:.4f}s, peak {row['peak_mem_gib']:.1f} GiB, "
            f"{'fits' if row['fits_hbm'] else 'does not fit'}",
            flush=True,
        )
        return row

    return run_prompt(run, prompt_len, batches, pairs, decode_len, no_kv_pass)


def _switched(model, hw, b_values, prompt_len: int, decode_len: int) -> list[int]:
    attention = model.model_config.attention
    return past_attention_switch(
        tuple(b_values),
        num_heads=attention.num_heads,
        kv_heads=attention.kv_heads or attention.num_heads,
        head_dim=attention.head_dim or model.model_config.hidden_dim // attention.num_heads,
        prompt_len=prompt_len,
        decode_len=decode_len,
        precision_bytes=hw.sw_config.precision.activations,
    )


def run_study(
    *,
    prompts=PROMPTS,
    batches=BATCHES,
    b_values=B_VALUES,
    r_values=R_VALUES,
    decode_len: int = DECODE_LEN,
    results_dir: Path = RESULTS_DIR,
    run_root: Path = RUN_ROOT,
    jobs: int = 1,
    no_kv_pass: bool = False,
) -> list[Path]:
    """Run the sweep and write its files. ``jobs`` prompt lengths run side by side."""
    pairs = schedules(b_values, r_values)
    if not pairs:
        raise SystemExit("no schedule has R < b")
    work = [
        (int(prompt), tuple(batches), pairs, int(decode_len), str(run_root), bool(no_kv_pass)) for prompt in prompts
    ]
    if jobs > 1 and len(work) > 1:
        with ProcessPoolExecutor(max_workers=min(jobs, len(work))) as pool:
            results = list(pool.map(_prompt_job, work))
    else:
        results = [_prompt_job(job) for job in work]
    rows = [row for result in results for row in result]
    os.chdir(ROOT)
    hw, model = _load_configs()
    switched = _switched(model, hw, b_values, min(prompts), decode_len)
    return write_report(rows, results_dir, requested=list(batches), switched=switched, decode_len=decode_len)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help=f"default: {RESULTS_DIR}")
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT, help="Per-run simulator logs.")
    parser.add_argument("--prompts", nargs="+", type=int, default=list(PROMPTS))
    parser.add_argument("--batches", nargs="+", type=int, default=list(BATCHES))
    parser.add_argument("--block-sizes", nargs="+", type=int, default=list(B_VALUES))
    parser.add_argument("--rounds", nargs="+", type=int, default=list(R_VALUES))
    parser.add_argument("--decode-len", type=int, default=DECODE_LEN)
    parser.add_argument("--jobs", type=int, default=1, help="Prompt lengths to run side by side.")
    parser.add_argument(
        "--no-kv-pass",
        action="store_true",
        help="Run every schedule without the K/V pass: R calls per block in place of R + 1 (skip_kv_pass: true). "
        "Needs its own --results-dir.",
    )
    parser.add_argument(
        "--rewrite",
        action="store_true",
        help="Rebuild the report and plots from the CSV already in --results-dir. Nothing is simulated.",
    )
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    results_dir = args.results_dir.resolve()
    if args.rewrite:
        rows = load_results(results_dir)
        # The schedule is read from the rows, so a rewrite cannot relabel a study.
        if args.no_kv_pass != study_drops_kv_pass(rows):
            parser.error(
                f"{results_dir} holds a sweep {'without' if study_drops_kv_pass(rows) else 'with'} the K/V pass; "
                f"{'add' if study_drops_kv_pass(rows) else 'drop'} --no-kv-pass to rewrite it"
            )
        hw, model = _load_configs()
        requested = sorted({row["batch"] for row in rows if row["requested_batch"]} | set(args.batches))
        decode_len = rows[0]["decode_len"]
        b_values = sorted({row["block_size"] for row in rows if row["role"] == "schedule"})
        switched = _switched(model, hw, b_values, min(row["prompt_len"] for row in rows), decode_len)
        written = write_report(rows, results_dir, requested=requested, switched=switched, decode_len=decode_len)
    else:
        default = (
            tuple(args.prompts) == PROMPTS and tuple(args.batches) == BATCHES and tuple(args.block_sizes) == B_VALUES
            and tuple(args.rounds) == R_VALUES and args.decode_len == DECODE_LEN
        )
        if (not default or args.no_kv_pass) and results_dir == RESULTS_DIR.resolve():
            raise SystemExit("this is not the slides' sweep, so pass another --results-dir")
        written = run_study(
            prompts=args.prompts, batches=args.batches, b_values=args.block_sizes, r_values=args.rounds,
            decode_len=args.decode_len, results_dir=results_dir, run_root=args.run_root.resolve(), jobs=args.jobs,
            no_kv_pass=args.no_kv_pass,
        )
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
