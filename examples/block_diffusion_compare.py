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

"""Analytical AR vs block-diffusion decode sweeps.

Case studies around the required evaluation (examples/block_diffusion_eval.py).
With no arguments this is the study in REPORT.md: the course Llama-3.1-8B
config on one A100, written to results/block_diffusion. Any other model,
hardware file, workload, or grid goes to its own --results-dir.

Everything runs on one GPU. The hardware files are read as they are; the only
hardware what-if is the HBM bandwidth scale, applied to a copy in memory.

The sweeps (--sweeps): `core` is b, R and HBM bandwidth at one workload, `batch`
doubles the batch at the primary (b, R), `length` crosses prompt and output
length, `grid` crosses block size with batch, and `variants` prices the
optional no-K/V-pass and masked-only switches. Coordinates come from
block_diffusion_sweep_plan.py and the plots are in block_diffusion_plots.py.

--attention-model native is a sensitivity check on how the simulator prices
decode attention (see block_diffusion.decode_attention_model). It applies to
every run of every sweep.

A block is R refinement calls and one more call that saves its keys and values
(class slides: "Run R rounds per block, recomputing its K/V; then one more pass
to save final K/V", which matches BD3-LM Algorithm 2). The `b=1`, `R=1` identity
runs switch that pass off, which makes them normal decode.

Numbers are RAPID roofline estimates. They are not measurements from LLaDA,
BD3-LM, or Mercury. See REPORT.md.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from block_diffusion import ATTENTION_MODELS, EXTENDED_ATTENTION  # noqa: E402
from examples.block_diffusion_plots import (  # noqa: E402,F401
    LENGTH_FOCUS_DECODE,
    _find,
    _grid_cells,
    _grid_switch_columns,
    _matching_ar,
    _plot_batch,
    _plot_grid,
    _plot_length,
    _plots,
    _primary_rows,
)
from examples.block_diffusion_runner import IDENTITY_KEYS, hbm_slug, run_case  # noqa: E402
from examples.block_diffusion_sweep_plan import (  # noqa: E402
    DECODES,
    EXTENDED_GEMM_MIN_DIM,
    GRID_B_VALUES,
    GRID_BATCHES,
    PRIMARY_B as PLAN_PRIMARY_B,
    PRIMARY_R as PLAN_PRIMARY_R,
    PROMPTS,
    SANITY_RTOL as PLAN_SANITY_RTOL,
    VARIANT_BATCHES,
    batches_to_run,
    best_block_by_batch,
    classify_win,
    grid_sweep_points,
    is_monotonic,
    shown_speedup,
    iter_batch_sizes,
    length_sweep_points,
    max_rel_error,
    speedup,
    speedup_verdict,
    variant_sweep_points,
)

HW_PATH = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
MODEL_PATH = ROOT / "configs/model-config/course_project/Llama3.1-8B_inf.yaml"
RESULTS_DIR = ROOT / "results" / "block_diffusion"
RUN_ROOT = ROOT / "output" / "block_diffusion"

# Workload, not architecture: one of the required evaluation points.
# 256 is divisible by every block size in the sweep, so no partial tail block.
PROMPT_LEN = 512
DECODE_LEN = 256
BATCH = 1
PRIMARY_B = PLAN_PRIMARY_B
PRIMARY_R = PLAN_PRIMARY_R
B_VALUES = (1, 2, 4, 8, 16, 32, 64)
R_VALUES = (1, 2, 4, 8)
HBM_SCALES = (0.5, 1.0, 2.0, 4.0)
SANITY_RTOL = PLAN_SANITY_RTOL
SWEEPS = ("core", "batch", "length", "grid", "variants")

# Report names for the course files. Other configs use the file stem.
_LABELS = {
    "Llama3.1-8B_inf": "Llama-3.1-8B",
    "a100_80GB_1gpu": "A100",
    "H100_SXM5_80GB": "H100",
}


@dataclass(frozen=True)
class Study:
    """What to run. The defaults are the study in REPORT.md."""

    hardware_config: Path = HW_PATH
    model_config: Path = MODEL_PATH
    results_dir: Path = RESULTS_DIR
    run_root: Path = RUN_ROOT
    model_label: str = ""
    hardware_label: str = ""
    batch: int = BATCH
    prompt_len: int = PROMPT_LEN
    decode_len: int = DECODE_LEN
    primary_b: int = PRIMARY_B
    primary_r: int = PRIMARY_R
    b_values: tuple[int, ...] = B_VALUES
    r_values: tuple[int, ...] = R_VALUES
    hbm_scales: tuple[float, ...] = HBM_SCALES
    prompts: tuple[int, ...] = PROMPTS
    decodes: tuple[int, ...] = DECODES
    max_batch: int = 4096
    grid_batches: tuple[int, ...] = GRID_BATCHES
    grid_b_values: tuple[int, ...] = GRID_B_VALUES
    variant_batches: tuple[int, ...] = VARIANT_BATCHES
    attention_model: str = EXTENDED_ATTENTION
    # Every block-diffusion run drops the K/V pass: R calls per block (PROJECTS.md's reading).
    no_kv_pass: bool = False
    sweeps: tuple[str, ...] = SWEEPS


@dataclass(frozen=True)
class Facts:
    """Report wording read from the configs, so it follows the files that ran."""

    model_label: str
    hardware_label: str
    hardware_file: str
    backend: str
    shape: str
    hbm_gib: str
    hbm_bandwidth: str


@dataclass(frozen=True)
class Context:
    study: Study
    facts: Facts
    hw: object
    model: object


def _label(path: Path, override: str) -> str:
    if override:
        return override
    stem = Path(path).stem
    return _LABELS.get(stem, stem.removesuffix("_inf"))


def _display_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _facts(study: Study, hw, model) -> Facts:
    model_cfg = model.model_config
    attention = model_cfg.attention
    shape = (
        f"`hidden={model_cfg.hidden_dim}`, `layers={model_cfg.num_layers}`, "
        f"`heads={attention.num_heads}`, `kv_heads={attention.kv_heads}`, "
        f"`intermediate={model_cfg.intermediate_size}`, `vocab={model_cfg.vocab_size}`"
    )
    backend = str(hw.execution_backend.model)
    dram = hw.tech_config.DRAM
    return Facts(
        model_label=_label(study.model_config, study.model_label),
        hardware_label=_label(study.hardware_config, study.hardware_label),
        hardware_file=Path(study.hardware_config).name,
        backend=backend,
        shape=shape,
        hbm_gib=f"{float(dram.size) / 2**30:g}",
        hbm_bandwidth=f"{float(dram.bandwidth) / 2**30:g} GB/s",
    )


def _run_case(ctx: Context, case: dict) -> dict:
    """Every run of every sweep goes through here, so they all price attention the study's way."""
    priced = {**case, "decode_attention_model": ctx.study.attention_model}
    if ctx.study.no_kv_pass and priced["mode"] == "block_diffusion" and not priced.get("skip_kv_pass"):
        raise ValueError(f"a --no-kv-pass study built a run with the K/V pass: {priced}")
    return run_case(ctx.hw, ctx.model, priced, run_root=ctx.study.run_root)


def _attention_lines(study: Study) -> list[str]:
    """The line a report leads with when attention is not priced the default way."""
    if study.attention_model == EXTENDED_ATTENTION:
        return []
    return [
        f"Decode attention is priced on the {study.attention_model} roofline "
        f"(`--attention-model {study.attention_model}`)."
    ]


NO_KV_PASS_TAG = "R calls per block, no K/V pass"


def _kv_pass_line(study: Study) -> str:
    """The schedule every primary run of a sweep uses, said once per report."""
    if study.no_kv_pass:
        return (
            f"**{NO_KV_PASS_TAG}** (`--no-kv-pass`, `skip_kv_pass: true`): each block is `R = {study.primary_r}` "
            "refinement calls and no further call, which assumes the last refinement call already produced the "
            "block's keys and values. The default study adds one call per block to save them."
        )
    return (
        f"Each block is `R` refinement calls and one more call that saves its keys and values: "
        f"`R + 1 = {study.primary_r + 1}` calls per block."
    )


def _title(study: Study, text: str) -> str:
    """A report heading, marked when the study runs without the K/V pass."""
    return f"# {text}, {NO_KV_PASS_TAG}" if study.no_kv_pass else f"# {text}"


def _workload_case(study: Study, case: dict) -> dict:
    """Fill the study's batch, prompt, and decode length into a schedule."""
    filled = {"batch": study.batch, "prompt_len": study.prompt_len, "decode_len": study.decode_len}
    filled.update(case)
    return filled


def _cases(study: Study = Study()):
    """Deduped sweep: b, R, and HBM scale, plus the AR baseline and the identity check.

    The identity check is b=1, R=1 without the K/V pass: one call per token.
    """
    wanted = []
    wanted.append({"mode": "autoregressive", "block_size": 1, "rounds": 1, "hbm_scale": 1.0, "group": "baseline"})
    wanted.append(
        {
            "mode": "block_diffusion",
            "block_size": 1,
            "rounds": 1,
            "hbm_scale": 1.0,
            "group": "sanity",
            "skip_kv_pass": True,
            "slug": "block_diffusion_b1_r1_nokvpass_hbm1",
        }
    )
    for block_size in study.b_values:
        wanted.append(
            {
                "mode": "block_diffusion",
                "block_size": block_size,
                "rounds": study.primary_r,
                "hbm_scale": 1.0,
                "group": "block_size",
            }
        )
    for rounds in study.r_values:
        wanted.append(
            {
                "mode": "block_diffusion",
                "block_size": study.primary_b,
                "rounds": rounds,
                "hbm_scale": 1.0,
                "group": "rounds",
            }
        )
    for scale in study.hbm_scales:
        wanted.append(
            {
                "mode": "autoregressive",
                "block_size": 1,
                "rounds": 1,
                "hbm_scale": scale,
                "group": "hbm",
            }
        )
        wanted.append(
            {
                "mode": "block_diffusion",
                "block_size": study.primary_b,
                "rounds": study.primary_r,
                "hbm_scale": scale,
                "group": "hbm",
            }
        )

    if study.no_kv_pass:
        for case in wanted:
            if case["mode"] == "block_diffusion" and not case.get("skip_kv_pass"):
                case["skip_kv_pass"] = True
                case["slug"] = (
                    hbm_slug("block_diffusion", case["block_size"], case["rounds"], case["hbm_scale"]) + "_nokvpass"
                )

    unique = []
    seen = set()
    for case in wanted:
        key = (case["mode"], case["block_size"], case["rounds"], case["hbm_scale"], case.get("skip_kv_pass", False))
        if key in seen:
            continue
        seen.add(key)
        unique.append(case)
    return unique


def _write_table(ctx: Context, rows):
    study, facts = ctx.study, ctx.facts
    study.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = study.results_dir / "comparison.csv"
    md_path = study.results_dir / "comparison.md"
    fields = [
        "case",
        "mode",
        "block_size",
        "diffusion_rounds",
        "skip_kv_pass",
        "hbm_scale",
        "prompt_len",
        "decode_len",
        "batch",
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
        "label",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        _title(study, "AR vs block diffusion (analytical estimate)"),
        "",
        f"{facts.model_label} shape ({facts.shape}) on `{facts.hardware_file}`.",
        f"Workload: batch {study.batch}, prompt {study.prompt_len}, decode {study.decode_len}. "
        "Decode cost is trapezoid-integrated from the first and last sample, same as stock RAPID.",
        *(
            [
                _kv_pass_line(study),
                "The calls column is `blocks × R`. The `b=1`, `R=1` row is the check against autoregressive decode.",
                "Time-to-first-token for block diffusion is prefill plus the first block's `R` rounds. "
                f"Primary pair is `b={study.primary_b}`, `R={study.primary_r}`.",
            ]
            if study.no_kv_pass
            else [
                "A block is `R` refinement calls and one more call that saves its keys and values, so the "
                "calls column is `blocks × (R + 1)`. The `b=1`, `R=1` row marked `no` runs without that call and "
                "is the check against autoregressive decode.",
                "Time-to-first-token for block diffusion is prefill plus the first block's `R` rounds; the K/V call "
                f"comes after the tokens. Primary pair is `b={study.primary_b}`, `R={study.primary_r}`.",
            ]
        ),
        *_attention_lines(study),
        "",
        "These are roofline estimates, not paper-validated latencies.",
        "",
        _peak_sentence(study, rows),
        "Decode-phase peak is the KV cache plus a block of activations; it is the memory column below.",
        "",
        "| mode | b | R | K/V pass | HBM scale | model calls | position-passes | GEMM FLOPs | prefill s | decode s | "
        "total s | TTFT s | tok/s | decode peak GiB |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        kv_pass = "–" if row["mode"] == "autoregressive" else ("no" if row["skip_kv_pass"] else "yes")
        lines.append(
            "| {mode} | {block_size} | {diffusion_rounds} | {kv_pass} | {hbm_scale:.2f} | {model_calls} | "
            "{position_passes} | {decode_flops:.3e} | {prefill_s:.4f} | "
            "{decode_s:.4f} | {total_s:.4f} | {ttft_s:.4f} | {tok_per_s:.2f} | {decode_peak_gib:.3f} |".format(
                kv_pass=kv_pass, **row
            )
        )
    lines.append("")
    lines.append("Plots: `b_sweep.png`, `r_sweep.png`, `hbm_sweep.png`.")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


def _peak_sentence(study: Study, rows) -> str:
    if all(row["peak_mem_gib"] == row["prefill_peak_gib"] for row in rows):
        return f"Max peak is the prefill for this batch-{study.batch} workload and does not move with `b`."
    return (
        "Max peak is the decode phase on at least one row. "
        "`comparison.csv` has both phases (`prefill_peak_gib`, `decode_peak_gib`)."
    )


def _check_sanity(rows) -> None:
    ar = _find(rows, mode="autoregressive", hbm_scale=1.0)
    collapsed = _find(
        rows, mode="block_diffusion", block_size=1, diffusion_rounds=1, hbm_scale=1.0, skip_kv_pass=True
    )
    for key in IDENTITY_KEYS:
        base = ar[key]
        other = collapsed[key]
        scale = max(abs(base), 1e-12)
        rel = abs(other - base) / scale
        if rel > SANITY_RTOL:
            raise SystemExit(
                f"b=1,R=1 without the K/V pass did not match autoregressive {key}: "
                f"AR={base} diffusion={other} rel={rel}"
            )
    print(
        "Sanity check passed: block diffusion b=1, R=1 without the K/V pass matches autoregressive decode.",
        flush=True,
    )


def _finite_row(row: dict) -> bool:
    for key in ("prefill_s", "decode_s", "total_s", "ttft_s", "tok_per_s", "peak_mem_gib"):
        value = float(row[key])
        if value != value or value in (float("inf"), float("-inf")) or value < 0.0:
            return False
    return True


# The optional block-diffusion switches, as run_case keys, and their part of a run's name.
_SWITCH_SLUGS = {"skip_kv_pass": "nokvpass", "masked_only": "maskedonly"}


def _schedule_case(
    group: str, mode: str, block_size: int, rounds: int, switches: tuple[str, ...] = (), **workload
) -> dict:
    slug_bits = [
        group,
        mode,
        f"b{block_size}",
        f"r{rounds}",
        *(_SWITCH_SLUGS[switch] for switch in switches),
        f"batch{int(workload['batch'])}",
        f"p{int(workload['prompt_len'])}",
        f"d{int(workload['decode_len'])}",
    ]
    case = {
        "mode": mode,
        "block_size": block_size,
        "rounds": rounds,
        "hbm_scale": 1.0,
        "group": group,
        "slug": "_".join(slug_bits),
    }
    case.update({switch: True for switch in switches})
    case.update(workload)
    return case


def _run_with_identity(ctx: Context, group: str, diffusion: list[tuple], **workload) -> list[dict]:
    """AR, the b=1 R=1 identity, then each schedule in `diffusion`, at one workload.

    The identity run is b=1, R=1 without the K/V pass: one call per token, which
    is normal decode. A schedule is `(b, R)` or `(b, R, switches)`, where
    `switches` names the optional block-diffusion switches that are on. Every row gets
    `identity_rel` (how far the identity run is from AR), `vs_ar` (decode
    tokens/s over AR) and `speedup_total` (AR total time over the row's).
    Exits if the identity run does not reproduce AR.
    """
    schedules = [("autoregressive", 1, 1, ()), ("block_diffusion", 1, 1, ("skip_kv_pass",))]
    for block_size, rounds, *rest in diffusion:
        switches = tuple(rest[0]) if rest else ()
        if ctx.study.no_kv_pass and "skip_kv_pass" not in switches:
            switches = ("skip_kv_pass", *switches)
        schedule = ("block_diffusion", block_size, rounds, switches)
        if schedule not in schedules:
            schedules.append(schedule)
    rows = [
        _run_case(ctx, _schedule_case(group, mode, block_size, rounds, switches, **workload))
        for mode, block_size, rounds, switches in schedules
    ]
    ar = rows[0]
    identity = rows[1]
    rel = max_rel_error(ar, identity, IDENTITY_KEYS)
    for row in rows:
        row["identity_rel"] = rel
        base = float(ar["tok_per_s"])
        row["vs_ar"] = float(row["tok_per_s"]) / base if base else float("nan")
        row["speedup_total"] = speedup(ar["total_s"], row["total_s"])
    if rel > SANITY_RTOL:
        raise SystemExit(
            f"{group} b=1,R=1 (no K/V pass) identity failed at {workload}: rel={rel} "
            f"AR tok/s={ar['tok_per_s']} identity tok/s={identity['tok_per_s']}"
        )
    if not all(_finite_row(row) for row in rows):
        raise SystemExit(f"{group} produced a non-finite timing at {workload}")
    return rows


def _run_triple(ctx: Context, group: str, **workload) -> list[dict]:
    """AR, the b=1 R=1 no-K/V-pass identity, and the primary diffusion point (b=8, R=4 by default)."""
    study = ctx.study
    return _run_with_identity(ctx, group, [(study.primary_b, study.primary_r)], **workload)


def _run_batch_sweep(ctx: Context) -> list[dict]:
    study = ctx.study
    rows: list[dict] = []
    observed: list[tuple[int, bool]] = []
    for batch in iter_batch_sizes(study.max_batch):
        triple = _run_triple(
            ctx,
            "batch",
            batch=batch,
            prompt_len=study.prompt_len,
            decode_len=study.decode_len,
        )
        rows.extend(triple)
        fits = all(row["fits_hbm"] for row in triple)
        observed.append((batch, fits))
        if not fits:
            break
    kept = [batch for batch, _fits in observed]
    if batches_to_run(observed) != kept:
        raise SystemExit(f"batch ladder stopped at {kept}, planner wanted {batches_to_run(observed)}")
    return rows


def _run_length_sweep(ctx: Context) -> list[dict]:
    study = ctx.study
    rows: list[dict] = []
    for prompt_len, decode_len in length_sweep_points(study.prompts, study.decodes):
        rows.extend(
            _run_triple(
                ctx,
                "length",
                batch=study.batch,
                prompt_len=prompt_len,
                decode_len=decode_len,
            )
        )
    return rows


def _run_grid_sweep(ctx: Context) -> list[dict]:
    """Every grid block size at the primary R, batch by batch, each batch with its own AR run."""
    study = ctx.study
    b_values_by_batch: dict[int, list[int]] = {}
    for batch, block_size in grid_sweep_points(study.grid_batches, study.grid_b_values):
        b_values_by_batch.setdefault(batch, []).append(block_size)
    rows: list[dict] = []
    for batch, b_values in b_values_by_batch.items():
        rows.extend(
            _run_with_identity(
                ctx,
                "grid",
                [(block_size, study.primary_r) for block_size in b_values],
                batch=batch,
                prompt_len=study.prompt_len,
                decode_len=study.decode_len,
            )
        )
    return rows


def _run_variants_sweep(ctx: Context) -> list[dict]:
    """The primary (b, R) with each combination of the optional switches, batch by batch."""
    study = ctx.study
    schedules_by_batch: dict[int, list[tuple]] = {}
    for batch, _name, skip_kv_pass, masked_only in variant_sweep_points(study.variant_batches):
        switches = tuple(
            switch
            for switch, on in (("skip_kv_pass", skip_kv_pass), ("masked_only", masked_only))
            if on
        )
        schedules_by_batch.setdefault(batch, []).append((study.primary_b, study.primary_r, switches))
    rows: list[dict] = []
    for batch, schedules in schedules_by_batch.items():
        rows.extend(
            _run_with_identity(
                ctx,
                "variants",
                schedules,
                batch=batch,
                prompt_len=study.prompt_len,
                decode_len=study.decode_len,
            )
        )
    return rows


def _batch_win_sentence(ctx: Context, rows: list[dict]) -> str:
    points = [
        {"name": str(row["batch"]), "vs_ar": row["vs_ar"], "fits_hbm": row["fits_hbm"]}
        for row in _primary_rows(ctx.study, rows)
    ]
    report = classify_win(points)
    parts = []
    if report["last_win"] is not None:
        parts.append(
            f"Last fitting batch where diffusion is ahead: {report['last_win']['name']} "
            f"({report['last_win']['vs_ar']:.2f}×)."
        )
    if report["first_loss"] is not None:
        parts.append(
            f"First batch where autoregressive decode is ahead: {report['first_loss']['name']} "
            f"({report['first_loss']['vs_ar']:.2f}×)."
        )
    if report["first_unfit"] is not None:
        parts.append(f"First batch over {ctx.facts.hbm_gib} GiB: {report['first_unfit']['name']}.")
    return " ".join(parts)


def _identity_summary(rows: list[dict]) -> str:
    worst = max(float(row["identity_rel"]) for row in rows)
    count = len(
        {
            row["case"]
            for row in rows
            if row["mode"] == "block_diffusion"
            and row["block_size"] == 1
            and row["diffusion_rounds"] == 1
            and row["skip_kv_pass"]
        }
    )
    return (
        f"`b=1`, `R=1` without the K/V pass matches autoregressive calls, FLOPs, prefill, decode, total, TTFT, "
        f"tokens/s, and both memory peaks on all {count} coordinates in this sweep "
        f"(max relative error {worst:.3e}, tolerance {SANITY_RTOL:.0e})."
    )


def _write_sweep_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


_SWEEP_FIELDS = [
    "case",
    "mode",
    "block_size",
    "diffusion_rounds",
    "skip_kv_pass",
    "hbm_scale",
    "prompt_len",
    "decode_len",
    "batch",
    "model_calls",
    "position_passes",
    "decode_flops",
    "prefill_s",
    "decode_s",
    "total_s",
    "ttft_s",
    "tok_per_s",
    "vs_ar",
    "peak_mem_gib",
    "prefill_peak_gib",
    "decode_peak_gib",
    "fits_hbm",
    "identity_rel",
    "label",
]


def _fmt_pair_table(study: Study, rows: list[dict], columns: list[tuple[str, str]]) -> list[str]:
    """One markdown row per primary diffusion point, with the paired AR numbers."""
    header = "| " + " | ".join(title for title, _key in columns) + " | AR tok/s | diffusion tok/s | ratio | AR decode s | diffusion decode s | AR total s | diffusion total s | peak GiB | fits |"
    align = "| " + " | ".join("---:" for _ in columns) + " | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    lines = [header, align]
    for primary in _primary_rows(study, rows):
        ar = _matching_ar(rows, primary)
        cells = []
        for _title, key in columns:
            value = primary[key]
            if isinstance(value, float):
                cells.append(f"{value:.0f}" if value.is_integer() else f"{value:g}")
            else:
                cells.append(str(value))
        lines.append(
            "| "
            + " | ".join(cells)
            + " | {ar_tok:.2f} | {diff_tok:.2f} | {ratio:.2f}× | {ar_dec:.4f} | {diff_dec:.4f} | "
            "{ar_tot:.4f} | {diff_tot:.4f} | {peak:.3f} | {fits} |".format(
                ar_tok=ar["tok_per_s"],
                diff_tok=primary["tok_per_s"],
                ratio=primary["vs_ar"],
                ar_dec=ar["decode_s"],
                diff_dec=primary["decode_s"],
                ar_tot=ar["total_s"],
                diff_tot=primary["total_s"],
                peak=primary["peak_mem_gib"],
                fits="yes" if primary["fits_hbm"] else "no",
            )
        )
    return lines


def _batch_ladder_sentence(ctx: Context, rows: list[dict]) -> str:
    hbm = ctx.facts.hbm_gib
    if all(row["fits_hbm"] for row in rows):
        return (
            f"Batch doubles from 1 to the `--max-batch` cap of {ctx.study.max_batch}. "
            f"Every point fits in the {hbm} GiB HBM."
        )
    return (
        f"Batch doubles from 1 until the first point whose peak memory exceeds {hbm} GiB. "
        "That point is kept and the ladder stops."
    )


def _write_batch_report(ctx: Context, rows: list[dict]) -> None:
    study, facts = ctx.study, ctx.facts
    _write_sweep_csv(study.results_dir / "batch_sweep.csv", rows, _SWEEP_FIELDS)
    lines = [
        _title(study, "Batch sweep (analytical estimate)"),
        "",
        f"{facts.model_label} shape on one {facts.backend} {facts.hardware_label}. "
        f"Prompt {study.prompt_len}, decode {study.decode_len}, "
        f"`b={study.primary_b}`, `R={study.primary_r}` against autoregressive decode.",
        _kv_pass_line(study),
        *_attention_lines(study),
        _batch_ladder_sentence(ctx, rows),
        _batch_win_sentence(ctx, rows),
        _identity_summary(rows),
        "Tokens/s are aggregate (`per-sequence rate × batch`). The ratio is the same per sequence.",
        "",
    ]
    lines.extend(_fmt_pair_table(study, rows, [("batch", "batch")]))
    lines.extend(["", "Plot: `batch_sweep.png`. Full rows, including the `b=1`, `R=1` identity runs, are in `batch_sweep.csv`.", ""])
    (study.results_dir / "batch_sweep.md").write_text("\n".join(lines), encoding="utf-8")


def _length_block_sentence(study: Study) -> str:
    if all(decode % study.primary_b == 0 for decode in study.decodes):
        return f"Every decode length is divisible by `b={study.primary_b}`."
    return f"Decode lengths that `b={study.primary_b}` does not divide end on a shorter tail block."


def _length_fit_sentence(ctx: Context, rows: list[dict]) -> str:
    primary = _primary_rows(ctx.study, rows)
    hbm = ctx.facts.hbm_gib
    unfit = [row for row in primary if not row["fits_hbm"]]
    if not unfit:
        return f"Every point in the grid fits in the {hbm} GiB HBM."
    unfit_prompts = {row["prompt_len"] for row in unfit}
    fit_prompts = {row["prompt_len"] for row in primary if row["fits_hbm"]}
    longest = max(row["prompt_len"] for row in primary)
    if unfit_prompts == {longest} and fit_prompts and longest not in fit_prompts:
        return (
            f"Prompt {longest} is the capacity wall at this batch: peak memory exceeds the {hbm} GiB HBM. "
            "Shorter prompts in the grid fit."
        )
    return (
        f"Peak memory exceeds the {hbm} GiB HBM on {len(unfit)} of {len(primary)} points. "
        "The `fits` column marks them."
    )


def _write_length_report(ctx: Context, rows: list[dict]) -> None:
    study, facts = ctx.study, ctx.facts
    _write_sweep_csv(study.results_dir / "length_sweep.csv", rows, _SWEEP_FIELDS)
    lines = [
        _title(study, "Prompt and decode length sweep (analytical estimate)"),
        "",
        f"{facts.model_label} shape, batch {study.batch}, one {facts.backend} {facts.hardware_label}. "
        f"Primary schedule `b={study.primary_b}`, `R={study.primary_r}`. "
        f"{_length_block_sentence(study)}",
        _kv_pass_line(study),
        *_attention_lines(study),
        _length_fit_sentence(ctx, rows),
        _identity_summary(rows),
        "",
    ]
    lines.extend(_fmt_pair_table(study, rows, [("prompt", "prompt_len"), ("decode", "decode_len")]))
    lines.extend(["", "Plot: `length_sweep.png`. Full rows are in `length_sweep.csv`.", ""])
    (study.results_dir / "length_sweep.md").write_text("\n".join(lines), encoding="utf-8")


# The grid reports total-time speedup where the other sweeps report the tokens/s ratio,
# and says how each row priced decode attention.
_GRID_FIELDS = ["speedup_total" if field == "vs_ar" else field for field in _SWEEP_FIELDS]
_GRID_FIELDS.insert(_GRID_FIELDS.index("hbm_scale"), "decode_attention_model")


def _and_list(items) -> str:
    words = [str(item) for item in items]
    if len(words) < 2:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def _grid_win_sentences(cells: list[dict]) -> list[str]:
    """Where block diffusion is still ahead, read off the grid cells."""
    best = best_block_by_batch(cells)
    fitting = [cell for cell in cells if cell["fits_hbm"]]
    ahead_cells = [cell for cell in fitting if speedup_verdict(cell["speedup"]) == "ahead"]
    of_what = "cells" if len(fitting) == len(cells) else "cells that fit"
    lines = [f"Block diffusion is ahead of normal decode in {len(ahead_cells)} of the {len(fitting)} {of_what}."]

    by_verdict: dict[str, list[dict]] = {"ahead": [], "tie": [], "behind": []}
    nothing_fits = []
    for batch, cell in best.items():
        if cell is None:
            nothing_fits.append(batch)
        else:
            by_verdict[speedup_verdict(cell["speedup"])].append(cell)

    def named(cell: dict) -> str:
        return f"`b={cell['block_size']}` at batch {cell['batch']} ({cell['speedup']:.2f}×)"

    ahead = by_verdict["ahead"]
    if ahead and len(ahead) == len(best):
        closest = min(ahead, key=lambda cell: cell["speedup"])
        lines.append(f"It can still win at every batch in the grid. The narrowest win is {named(closest)}.")
    elif ahead:
        largest = max(ahead, key=lambda cell: cell["batch"])
        lines.append(
            f"With the best block size it can still win at batch {_and_list(cell['batch'] for cell in ahead)}. "
            f"The largest batch with a win is {largest['batch']} "
            f"(`b={largest['block_size']}`, {largest['speedup']:.2f}×)."
        )
    else:
        lines.append("No block size in the grid is ahead at any batch.")
    if by_verdict["tie"]:
        lines.append(f"Its best is a tie: {_and_list(named(cell) for cell in by_verdict['tie'])}.")
    if by_verdict["behind"]:
        lines.append(
            f"No block size in the grid is ahead at batch {_and_list(cell['batch'] for cell in by_verdict['behind'])}. "
            f"The closest: {_and_list(named(cell) for cell in by_verdict['behind'])}."
        )
    if nothing_fits:
        lines.append(f"Nothing fits at batch {_and_list(nothing_fits)}.")

    batches_by_best: dict[int, list[int]] = {}
    for batch, cell in best.items():
        if cell is not None:
            batches_by_best.setdefault(cell["block_size"], []).append(batch)
    if len(batches_by_best) == 1:
        where = "every batch that fits" if nothing_fits else "every batch"
        lines.append(f"`b={next(iter(batches_by_best))}` is the best block size at {where}.")
    elif batches_by_best:
        groups = [f"`b={b}` at batch {_and_list(batches)}" for b, batches in batches_by_best.items()]
        lines.append(f"The best block size depends on the batch: {'; '.join(groups)}.")

    # Judged the way the table reads: on the printed decimals, over the cells that fit.
    uneven = []
    for batch in best:
        in_b_order = sorted(
            (cell for cell in fitting if cell["batch"] == batch), key=lambda cell: cell["block_size"]
        )
        if not is_monotonic([shown_speedup(cell["speedup"]) for cell in in_b_order]):
            uneven.append(batch)
    if uneven:
        lines.append(
            f"At batch {_and_list(uneven)} the speedup goes up and down as `b` grows, "
            "so a larger block is not always the faster one."
        )
    return lines


def _grid_fit_sentence(ctx: Context, cells: list[dict]) -> str:
    hbm = ctx.facts.hbm_gib
    unfit = [cell for cell in cells if not cell["fits_hbm"]]
    if not unfit:
        return f"Every cell fits in the {hbm} GiB HBM."
    return (
        f"Peak memory exceeds the {hbm} GiB HBM in {len(unfit)} of {len(cells)} cells, marked †. "
        "They are not counted as wins and cannot be the best block size."
    )


def _grid_switch_lines(ctx: Context) -> list[str]:
    """Which grid columns have decode attention priced on the simulator's other GEMM roofline, if any."""
    columns = _grid_switch_columns(ctx)
    if not columns:
        return []
    attention = ctx.model.model_config.attention
    kv_heads = attention.kv_heads or attention.num_heads
    one = len(columns) == 1
    return [
        f"{'Column' if one else 'Columns'} {_and_list(f'`b={b}`' for b in columns)} "
        f"{'is' if one else 'are'} past the point where the simulator prices decode attention with its "
        f"extended GEMM roofline instead of its native one ({EXTENDED_GEMM_MIN_DIM} query rows per KV-head "
        f"slice; a token is {attention.num_heads / kv_heads:g} of them with {attention.num_heads} heads over "
        f"{kv_heads} KV heads). `--attention-model native` prices the grid on the native roofline throughout."
    ]


def _write_grid_report(ctx: Context, rows: list[dict]) -> None:
    study, facts = ctx.study, ctx.facts
    _write_sweep_csv(study.results_dir / "block_batch_grid.csv", rows, _GRID_FIELDS)
    cells = _grid_cells(study, rows)
    best = best_block_by_batch(cells)
    b_values = list(dict.fromkeys(cell["block_size"] for cell in cells))
    lines = [
        _title(study, "Block size × batch grid (analytical estimate)"),
        "",
        f"{facts.model_label} shape on one {facts.backend} {facts.hardware_label}. "
        f"Prompt {study.prompt_len}, decode {study.decode_len}, `R={study.primary_r}`, "
        f"block sizes {_and_list(b_values)} against normal (autoregressive) decode at each batch.",
        _kv_pass_line(study),
        *_attention_lines(study),
        "Each cell is the speedup in total time, prefill plus decode: normal-decode total over "
        "block-diffusion total at the same batch. Above 1× block diffusion is faster. "
        "The best block size in each row is in bold.",
        *_grid_win_sentences(cells),
        *_grid_switch_lines(ctx),
        _grid_fit_sentence(ctx, cells),
        _identity_summary(rows),
        "",
        "| batch | " + " | ".join(f"b={b}" for b in b_values) + " | best b | best speedup |",
        "| ---: | " + " | ".join("---:" for _ in b_values) + " | ---: | ---: |",
    ]
    for batch, top in best.items():
        shown = []
        for cell in (cell for cell in cells if cell["batch"] == batch):
            text = f"{cell['speedup']:.2f}×"
            if cell is top:
                text = f"**{text}**"
            if not cell["fits_hbm"]:
                text += " †"
            shown.append(text)
        if top is None:
            tail = "none fits | n/a"
        else:
            tail = f"{top['block_size']} | {top['speedup']:.2f}×"
        lines.append(f"| {batch} | " + " | ".join(shown) + f" | {tail} |")
    lines.extend(
        [
            "",
            "Plot: `block_batch_grid.png`. Full rows, including normal decode and the `b=1`, `R=1` "
            "identity run at each batch, are in `block_batch_grid.csv`.",
            "",
        ]
    )
    (study.results_dir / "block_batch_grid.md").write_text("\n".join(lines), encoding="utf-8")


_VARIANT_FIELDS = list(_GRID_FIELDS)
_VARIANT_FIELDS[_VARIANT_FIELDS.index("skip_kv_pass") + 1 : 0] = ["masked_only"]


def _variant_rows(study: Study, rows: list[dict]) -> dict[int, dict]:
    """Per batch: the normal-decode row and each variant's row, by variant name."""
    table: dict[int, dict] = {}
    for batch, name, skip_kv_pass, masked_only in variant_sweep_points(study.variant_batches):
        entry = table.setdefault(batch, {"normal": _find(rows, mode="autoregressive", batch=batch), "variants": {}})
        entry["variants"][name] = _find(
            rows,
            mode="block_diffusion",
            batch=batch,
            block_size=study.primary_b,
            diffusion_rounds=study.primary_r,
            skip_kv_pass=skip_kv_pass,
            masked_only=masked_only,
        )
    return table


def _variant_call_sentence(study: Study, table: dict[int, dict]) -> str:
    """What each switch does to the number of decode calls, counted from the rows."""
    counts = [
        {name: row["model_calls"] for name, row in entry["variants"].items()} for entry in table.values()
    ]
    if any(count != counts[0] for count in counts):
        return "The number of decode calls depends on the batch here; the table has them."
    names = list(counts[0])
    base = counts[0][names[0]]
    blocks = -(-study.decode_len // study.primary_b)
    parts = [f"{names[0]} {base}"]
    for name in names[1:]:
        extra = counts[0][name] - base
        if extra == 0:
            note = "the same"
        elif abs(extra) == blocks:
            note = f"{blocks} {'more' if extra > 0 else 'fewer'}, one per block"
        else:
            note = f"{abs(extra)} {'more' if extra > 0 else 'fewer'}"
        parts.append(f"{name} {counts[0][name]} ({note})")
    return f"Decode calls for {study.decode_len} tokens, at every batch: {'; '.join(parts)}."


def _variant_cost_sentence(table: dict[int, dict]) -> str:
    """Each switch's total time over the baseline's, batch by batch."""
    names = list(next(iter(table.values()))["variants"])
    parts = []
    for name in names[1:]:
        ratios = [
            entry["variants"][name]["total_s"] / entry["variants"][names[0]]["total_s"] for entry in table.values()
        ]
        parts.append(f"{name} {' / '.join(f'{ratio:.2f}×' for ratio in ratios)}")
    return (
        f"Total time over the {names[0]}'s, at batch {' / '.join(str(batch) for batch in table)}: "
        f"{'; '.join(parts)}."
    )


def _variant_win_sentences(table: dict[int, dict]) -> list[str]:
    """At which batches each variant is ahead of normal decode."""
    names = list(next(iter(table.values()))["variants"])
    lines = []
    for name in names:
        batches: dict[str, list[int]] = {"ahead": [], "tie": [], "behind": [], "unfit": []}
        for batch, entry in table.items():
            row = entry["variants"][name]
            batches[speedup_verdict(row["speedup_total"]) if row["fits_hbm"] else "unfit"].append(batch)
        said = []
        if batches["ahead"]:
            said.append(f"ahead of normal decode at batch {_and_list(batches['ahead'])}")
        if batches["tie"]:
            said.append(f"level with it at batch {_and_list(batches['tie'])}")
        if batches["behind"]:
            said.append(f"behind at batch {_and_list(batches['behind'])}")
        if batches["unfit"]:
            said.append(f"does not fit at batch {_and_list(batches['unfit'])}")
        lines.append(f"{name[0].upper()}{name[1:]}: {', '.join(said)}.")
    return lines


def _variant_fit_sentence(ctx: Context, table: dict[int, dict]) -> str:
    hbm = ctx.facts.hbm_gib
    unfit = [batch for batch, entry in table.items() if not all(row["fits_hbm"] for row in entry["variants"].values())]
    if not unfit:
        return f"Every run fits in the {hbm} GiB HBM."
    return f"Peak memory exceeds the {hbm} GiB HBM at batch {_and_list(unfit)}, marked †."


def _write_variants_report(ctx: Context, rows: list[dict]) -> None:
    study, facts = ctx.study, ctx.facts
    _write_sweep_csv(study.results_dir / "schedule_variants.csv", rows, _VARIANT_FIELDS)
    table = _variant_rows(study, rows)
    names = list(next(iter(table.values()))["variants"])
    lines = [
        "# Schedule variants (analytical estimate)",
        "",
        f"{facts.model_label} shape on one {facts.backend} {facts.hardware_label}. "
        f"Prompt {study.prompt_len}, decode {study.decode_len}, `b={study.primary_b}`, `R={study.primary_r}`: "
        "the block-diffusion schedule with and without its two optional switches, "
        "against normal (autoregressive) decode at each batch.",
        *_attention_lines(study),
        "The baseline is the required setup: `R` rounds per block and one more full-width call that saves the "
        "block's keys and values (class slides, BD3-LM Algorithm 2). `skip_kv_pass` drops that call, which "
        "assumes the last round already produced them; its decode time is exactly `R / (R + 1)` of the "
        "baseline's. `masked_only` makes each round only as wide as the positions still masked, an idealised "
        "lower bound on the sampler's work; the K/V call stays the whole block.",
        _variant_call_sentence(study, table),
        _variant_cost_sentence(table),
        *_variant_win_sentences(table),
        _variant_fit_sentence(ctx, table),
        _identity_summary(rows),
        "",
        "Speedup is normal-decode total time over the variant's, prefill plus decode.",
        "",
        "| batch | normal s | " + " | ".join(f"{name} calls | {name} s | {name} speedup" for name in names) + " |",
        "| ---: | ---: | " + " | ".join("---: | ---: | ---:" for _ in names) + " |",
    ]
    for batch, entry in table.items():
        cells = []
        for name in names:
            row = entry["variants"][name]
            mark = "" if row["fits_hbm"] else " †"
            cells.append(f"{row['model_calls']} | {row['total_s']:.4f} | {row['speedup_total']:.2f}×{mark}")
        lines.append(f"| {batch} | {entry['normal']['total_s']:.4f} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Seconds until the first token: prefill plus one call for normal decode, "
            "prefill plus the first block's `R` rounds for block diffusion. The K/V call comes after the tokens.",
            "",
            "| batch | normal | " + " | ".join(names) + " |",
            "| ---: | ---: | " + " | ".join("---:" for _ in names) + " |",
        ]
    )
    for batch, entry in table.items():
        lines.append(
            f"| {batch} | {entry['normal']['ttft_s']:.4f} | "
            + " | ".join(f"{entry['variants'][name]['ttft_s']:.4f}" for name in names)
            + " |"
        )
    lines.extend(
        [
            "",
            "Full rows, including the `b=1`, `R=1` identity run at each batch, are in `schedule_variants.csv`.",
            "",
        ]
    )
    (study.results_dir / "schedule_variants.md").write_text("\n".join(lines), encoding="utf-8")


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1 (got {text})")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (got {text})")
    return value


def parse_args(argv: list[str] | None = None) -> Study:
    """Build a Study from the command line. No arguments is the study in REPORT.md."""
    default = Study()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    files = parser.add_argument_group("configs and output")
    files.add_argument("--hardware-config", type=Path, default=default.hardware_config)
    files.add_argument("--model-config", type=Path, default=default.model_config)
    files.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=f"Tables and plots. Required once any other setting leaves its default "
        f"(the default study writes {_display_path(default.results_dir)}).",
    )
    files.add_argument(
        "--run-root",
        type=Path,
        default=None,
        help="Per-run logs. Defaults to output/<results dir name>.",
    )
    files.add_argument("--model-label", default="", help="Model name in reports. Defaults to the file stem.")
    files.add_argument("--hardware-label", default="", help="Hardware name in reports. Defaults to the file stem.")

    work = parser.add_argument_group("workload and primary schedule")
    work.add_argument("--batch", type=_positive_int, default=default.batch)
    work.add_argument("--prompt-len", type=_positive_int, default=default.prompt_len)
    work.add_argument("--decode-len", type=_positive_int, default=default.decode_len)
    work.add_argument("--block-size", type=_positive_int, default=default.primary_b, help="Primary b.")
    work.add_argument("--rounds", type=_positive_int, default=default.primary_r, help="Primary R.")
    work.add_argument(
        "--attention-model",
        choices=ATTENTION_MODELS,
        default=default.attention_model,
        help="How decode attention is priced in every run. native is a sensitivity check that keeps it "
        "on the native roofline; extended is the simulator as it is.",
    )
    work.add_argument(
        "--no-kv-pass",
        action="store_true",
        help="Run every block-diffusion point without the K/V pass: R calls per block in place of R + 1 "
        "(skip_kv_pass: true). The schedule-variants sweep already runs both and is left out.",
    )

    grid = parser.add_argument_group("sweep grids")
    grid.add_argument("--sweeps", nargs="+", choices=SWEEPS, default=list(default.sweeps))
    grid.add_argument("--b-values", nargs="+", type=_positive_int, default=list(default.b_values))
    grid.add_argument("--r-values", nargs="+", type=_positive_int, default=list(default.r_values))
    grid.add_argument("--hbm-scales", nargs="+", type=_positive_float, default=list(default.hbm_scales))
    grid.add_argument("--prompts", nargs="+", type=_positive_int, default=list(default.prompts))
    grid.add_argument("--decodes", nargs="+", type=_positive_int, default=list(default.decodes))
    grid.add_argument("--max-batch", type=_positive_int, default=default.max_batch)
    grid.add_argument(
        "--grid-batches",
        nargs="+",
        type=_positive_int,
        default=list(default.grid_batches),
        help="Batches of the block size x batch grid.",
    )
    grid.add_argument(
        "--grid-b-values",
        nargs="+",
        type=_positive_int,
        default=list(default.grid_b_values),
        help="Block sizes of the grid, each run at the primary R.",
    )
    grid.add_argument(
        "--variant-batches",
        nargs="+",
        type=_positive_int,
        default=list(default.variant_batches),
        help="Batches of the schedule-variants sweep.",
    )
    args = parser.parse_args(argv)

    study = Study(
        hardware_config=args.hardware_config.resolve(),
        model_config=args.model_config.resolve(),
        model_label=args.model_label,
        hardware_label=args.hardware_label,
        batch=args.batch,
        prompt_len=args.prompt_len,
        decode_len=args.decode_len,
        primary_b=args.block_size,
        primary_r=args.rounds,
        b_values=tuple(args.b_values),
        r_values=tuple(args.r_values),
        hbm_scales=tuple(args.hbm_scales),
        prompts=tuple(args.prompts),
        decodes=tuple(args.decodes),
        max_batch=args.max_batch,
        grid_batches=tuple(args.grid_batches),
        grid_b_values=tuple(args.grid_b_values),
        variant_batches=tuple(args.variant_batches),
        attention_model=args.attention_model,
        no_kv_pass=args.no_kv_pass,
        sweeps=tuple(name for name in SWEEPS if name in args.sweeps),
    )
    if study.no_kv_pass:
        if "variants" in study.sweeps and args.sweeps != list(default.sweeps):
            parser.error("the variants sweep already runs with and without the K/V pass; leave it out of --no-kv-pass")
        study = dataclasses.replace(study, sweeps=tuple(name for name in study.sweeps if name != "variants"))
    # Running a subset of the default study rewrites the same files with the same rows.
    # Anything else must not land on them, whether the default dir is implied or spelled out.
    is_default_study = dataclasses.replace(study, sweeps=default.sweeps) == default and not study.no_kv_pass
    committed_dir = default.results_dir.resolve()
    if args.results_dir is None:
        if not is_default_study:
            parser.error(
                "this is not the default study, so pass --results-dir; "
                f"{_display_path(default.results_dir)} holds the committed study"
            )
        results_dir = default.results_dir
    else:
        results_dir = args.results_dir.resolve()
        if not is_default_study and results_dir == committed_dir:
            parser.error(
                "this is not the default study, so pass another --results-dir; "
                f"{_display_path(default.results_dir)} holds the committed study"
            )
    if args.run_root is not None:
        run_root = args.run_root.resolve()
    elif args.results_dir is None:
        run_root = default.run_root
    else:
        run_root = ROOT / "output" / results_dir.name
    return dataclasses.replace(study, results_dir=results_dir, run_root=run_root)


def load_context(study: Study) -> Context:
    hw = config.parse_config(str(study.hardware_config), config_type="hardware")
    model = config.parse_config(str(study.model_config), config_type="LLM")
    return Context(study=study, facts=_facts(study, hw, model), hw=hw, model=model)


def run_study(study: Study) -> None:
    os.chdir(ROOT)
    ctx = load_context(study)
    study.results_dir.mkdir(parents=True, exist_ok=True)

    if "core" in study.sweeps:
        rows = [_run_case(ctx, _workload_case(study, case)) for case in _cases(study)]
        _check_sanity(rows)
        csv_path, md_path = _write_table(ctx, rows)
        _plots(ctx, rows)
        print(f"Wrote {md_path}")
        print(f"Wrote {csv_path}")

    sweeps = (
        ("batch", "batch_sweep", _run_batch_sweep, _write_batch_report, _plot_batch),
        ("length", "length_sweep", _run_length_sweep, _write_length_report, _plot_length),
        ("grid", "block_batch_grid", _run_grid_sweep, _write_grid_report, _plot_grid),
        ("variants", "schedule_variants", _run_variants_sweep, _write_variants_report, None),
    )
    # Run every requested sweep before writing, so a failed identity check leaves the old files alone.
    finished = [
        (name, run(ctx), write, plot)
        for key, name, run, write, plot in sweeps
        if key in study.sweeps
    ]
    for name, rows, write, plot in finished:
        write(ctx, rows)
        if plot is not None:
            plot(ctx, rows)
    for name, _rows, _write, _plot in finished:
        print(f"Wrote {study.results_dir / (name + '.md')}")


def main(argv: list[str] | None = None) -> None:
    run_study(parse_args(argv))


if __name__ == "__main__":
    main()
