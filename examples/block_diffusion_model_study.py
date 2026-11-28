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

"""Block diffusion against normal decode on models other than Llama-3.1-8B.

The required evaluation is one model. This study runs the same batch sweep
(prompt 512, output 256, b = 8, R = 4, one A100) on five more model files that
are already in the repository, and breaks one decode call of each into the
part block diffusion pays once per call and the part it pays per token
position. Only the architecture is read from each model file; batch, lengths
and the schedule are set on a copy.

A block is R refinement calls and one more call that saves its keys and values
(class slides, BD3-LM Algorithm 2), so b = 8, R = 4 makes 5 calls per block.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from examples.block_diffusion_runner import IDENTITY_KEYS, run_case  # noqa: E402
from examples.block_diffusion_sweep_plan import (  # noqa: E402
    PRIMARY_B,
    PRIMARY_R,
    SANITY_RTOL,
    max_rel_error,
    shown_speedup,
    speedup,
)
from inference_timing import TimeCalculationLLMInference  # noqa: E402

HW_PATH = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
RESULTS_DIR = ROOT / "results" / "block_diffusion_models"
RUN_ROOT = ROOT / "output" / "block_diffusion_models"

# (slug, name in reports, model file). Smallest first. Every file is one the
# course branch or upstream RAPID-LLM ships; none of the numbers are ours.
MODELS = (
    ("minicpm3_4b", "MiniCPM3-4B", "configs/model-config/minicpm3_4b_inf.yaml"),
    ("mimo_7b", "MiMo-7B", "configs/model-config/course_project/mimo_7b_inf.yaml"),
    ("llama3_1_8b", "Llama-3.1-8B", "configs/model-config/course_project/Llama3.1-8B_inf.yaml"),
    ("llama2_13b", "Llama-2-13B", "configs/model-config/Llama2-13B_inf.yaml"),
    ("qwen3_30b_a3b", "Qwen3-30B-A3B", "configs/model-config/course_project/qwen3_30b_a3b_inf.yaml"),
    ("llama3_1_70b", "Llama-3.1-70B", "configs/model-config/Llama3.1-70B_inf.yaml"),
)
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
PROMPT_LEN = 512
DECODE_LEN = 256
# Batch at which one call is taken apart, and the batches the summary table shows.
BREAKDOWN_BATCH = 64
SUMMARY_BATCHES = (1, 16, 64, 256)

FIELDS = [
    "model",
    "model_label",
    "model_config",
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
    "speedup_total",
    "peak_mem_gib",
    "prefill_peak_gib",
    "decode_peak_gib",
    "fits_hbm",
    "identity_rel",
    "label",
]
BREAKDOWN_FIELDS = [
    "model",
    "model_label",
    "batch",
    "layers",
    "attention_ms_per_layer_1_token",
    "attention_ms_per_layer_block",
    "other_ms_per_layer_1_token",
    "other_ms_per_layer_block",
    "head_ms_1_token",
    "head_ms_block",
]


def architecture(model_cfg) -> str:
    """One phrase for the two things that turn out to matter: attention and FFN kind."""
    attention = model_cfg.attention
    kind = str(attention.attention_type).lower()
    if kind == "mla":
        attn = "MLA"
    elif int(attention.kv_heads) == int(attention.num_heads):
        attn = f"MHA, {int(attention.num_heads)} KV heads"
    else:
        attn = f"GQA, {int(attention.kv_heads)} KV heads"
    experts = int(model_cfg.moe.num_experts)
    ffn = f"MoE, {experts} experts, top {int(model_cfg.moe.top_k)}" if experts > 1 else "dense"
    return f"{ffn}; {attn}"


def break_even(points: list[tuple[int, float]]) -> tuple[int | None, int | None]:
    """(last batch ahead, first batch behind), judged on the two printed decimals.

    ``points`` are (batch, speedup) in increasing batch. A printed 1.00x is a
    tie and counts as neither.
    """
    last_ahead = None
    first_behind = None
    for batch, value in points:
        shown = shown_speedup(value)
        if shown > 1.0:
            last_ahead = batch
        elif shown < 1.0 and first_behind is None:
            first_behind = batch
    return last_ahead, first_behind


def _case(slug: str, mode: str, block_size: int, rounds: int, batch: int, *, skip_kv_pass: bool = False) -> dict:
    tag = "_nokvpass" if skip_kv_pass else ""
    return {
        "mode": mode,
        "block_size": block_size,
        "rounds": rounds,
        "skip_kv_pass": skip_kv_pass,
        "batch": batch,
        "prompt_len": PROMPT_LEN,
        "decode_len": DECODE_LEN,
        "slug": f"{slug}_{mode}_b{block_size}_r{rounds}{tag}_batch{batch}_p{PROMPT_LEN}_d{DECODE_LEN}",
    }


NO_KV_PASS_TAG = "R calls per block, no K/V pass"


def study_drops_kv_pass(rows: list[dict]) -> bool:
    """Whether the primary block-diffusion rows ran without the K/V pass. A mix is refused."""
    flags = {
        bool(row["skip_kv_pass"])
        for row in rows
        if row["mode"] == "block_diffusion" and row["block_size"] == PRIMARY_B
    }
    if len(flags) > 1:
        raise SystemExit("the rows mix runs with and without the K/V pass; one study is one schedule")
    return flags == {True}


def run_model(
    hw, model, slug: str, label: str, model_path: str, batches, run_root: Path, *, no_kv_pass: bool = False
) -> list[dict]:
    """Normal decode, the identity check and b=8 R=4 at every batch, for one model.

    The identity check is b=1, R=1 without the K/V pass: one call per token.
    ``no_kv_pass`` runs b=8 R=4 without it as well: R calls per block.
    """
    rows = []
    for batch in batches:
        with contextlib.redirect_stdout(io.StringIO()):
            ar = run_case(hw, model, _case(slug, "autoregressive", 1, 1, batch), run_root=run_root)
            identity = run_case(
                hw, model, _case(slug, "block_diffusion", 1, 1, batch, skip_kv_pass=True), run_root=run_root
            )
            diffusion = run_case(
                hw,
                model,
                _case(slug, "block_diffusion", PRIMARY_B, PRIMARY_R, batch, skip_kv_pass=no_kv_pass),
                run_root=run_root,
            )
        rel = max_rel_error(ar, identity, IDENTITY_KEYS)
        if rel > SANITY_RTOL:
            raise SystemExit(
                f"{label}: b=1,R=1 without the K/V pass did not match normal decode at batch {batch}: rel={rel}"
            )
        for row in (ar, identity, diffusion):
            row.update(
                model=slug,
                model_label=label,
                model_config=model_path,
                identity_rel=rel,
                speedup_total=speedup(ar["total_s"], row["total_s"]),
            )
        rows.extend((ar, identity, diffusion))
        print(
            f"{label} batch {batch}: normal {ar['total_s']:.4f}s, diffusion {diffusion['total_s']:.4f}s, "
            f"{diffusion['speedup_total']:.2f}x, peak {diffusion['peak_mem_gib']:.1f} GiB",
            flush=True,
        )
    return rows


def call_breakdown(hw, model, slug: str, label: str, batch: int, run_root: Path) -> dict:
    """Per-layer time of one decode call, split into attention and everything else.

    Attention reads the KV cache, whose size does not depend on how many tokens
    the call writes. Everything else in a layer (projections, feed-forward,
    norms) is priced per token position. The call is taken at the middle of the
    output, for one token and for a block of ``PRIMARY_B`` tokens.
    """
    row = {"model": slug, "model_label": label, "batch": batch, "layers": int(model.model_config.num_layers)}
    for tag, query_tokens in (("1_token", 1), ("block", PRIMARY_B)):
        candidate = copy.deepcopy(model)
        candidate.model_config.global_batch_size = batch
        candidate.model_config.decode_len = DECODE_LEN
        candidate.model_config.seq_len = PROMPT_LEN + DECODE_LEN
        candidate.project_param = {}
        with contextlib.redirect_stdout(io.StringIO()):
            timer = TimeCalculationLLMInference(hw, candidate, "LLM", output_dir=str(run_root / f"{slug}_breakdown"))
            timings, node = timer._build_decode_transformer_results(
                batch_size=batch,
                total_seq_len=PROMPT_LEN + DECODE_LEN // 2,
                use_moe_layer=bool(timer.use_moe),
                query_tokens=query_tokens,
            )
        layer_ms = float(node["transformer_time_f"]) * 1e3
        attention_ms = sum(
            timings[name].total_forward_time() * 1e3
            for name in ("attention", "attention_scale_softmax")
            if name in timings
        )
        row[f"attention_ms_per_layer_{tag}"] = attention_ms
        row[f"other_ms_per_layer_{tag}"] = layer_ms - attention_ms
        row[f"head_ms_{tag}"] = float(node["linear_softmax_f"]) * 1e3
    return row


def _pairs(rows: list[dict], slug: str) -> list[tuple[dict, dict]]:
    """(normal decode, b=8 R=4) per batch for one model, in batch order."""
    mine = [row for row in rows if row["model"] == slug]
    no_kv_pass = study_drops_kv_pass(rows)
    pairs = []
    for batch in sorted({row["batch"] for row in mine}):
        at = [row for row in mine if row["batch"] == batch]
        ar = next(row for row in at if row["mode"] == "autoregressive")
        diffusion = next(
            row
            for row in at
            if row["mode"] == "block_diffusion"
            and row["block_size"] == PRIMARY_B
            and bool(row["skip_kv_pass"]) == no_kv_pass
        )
        pairs.append((ar, diffusion))
    return pairs


def _batch_list(batches) -> str:
    batches = [str(batch) for batch in batches]
    if len(batches) <= 1:
        return "".join(batches)
    return ", ".join(batches[:-1]) + f" and {batches[-1]}"


def write_report(rows, breakdowns, descriptions: dict, results_dir: Path = RESULTS_DIR) -> list[Path]:
    """model_study.csv, call_breakdown.csv, model_study.md and model_study.png."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "model_study.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    breakdown_path = results_dir / "call_breakdown.csv"
    with breakdown_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BREAKDOWN_FIELDS)
        writer.writeheader()
        writer.writerows(breakdowns)

    slugs = [slug for slug, _label, _path in MODELS if any(row["model"] == slug for row in rows)]
    labels = {row["model"]: row["model_label"] for row in rows}
    batches = sorted({row["batch"] for row in rows})
    shown_batches = [batch for batch in SUMMARY_BATCHES if batch in batches]
    worst = max(float(row["identity_rel"]) for row in rows)
    points = len({(row["model"], row["batch"]) for row in rows})

    no_kv_pass = study_drops_kv_pass(rows)
    calls_per_block = PRIMARY_R if no_kv_pass else PRIMARY_R + 1
    lines = [
        "# Block diffusion on other models (analytical estimate)" + (f", {NO_KV_PASS_TAG}" if no_kv_pass else ""),
        "",
        f"`{HW_PATH.relative_to(ROOT).as_posix()}`, prompt {PROMPT_LEN}, output {DECODE_LEN}, "
        f"`b={PRIMARY_B}`, `R={PRIMARY_R}`, against normal decode at batch {_batch_list(batches)}.",
        "Only the architecture is read from each model file. Speedup is normal total time over "
        "block-diffusion total time, prefill plus decode.",
        (
            f"**{NO_KV_PASS_TAG}** (`--no-kv-pass`, `skip_kv_pass: true`): a block is `R = {PRIMARY_R}` refinement "
            "calls and no further call, which assumes the last refinement call already produced the block's keys "
            "and values. The default study adds one call per block to save them."
            if no_kv_pass
            else f"A block is `R` refinement calls and one more call that saves its keys and values: "
            f"`R + 1 = {PRIMARY_R + 1}` calls per block."
        ),
        f"`b=1`, `R=1` without the K/V pass reproduced normal decode at all {points} model and batch points "
        f"(max relative error {worst:.3e}, tolerance {SANITY_RTOL:.0e}).",
        "",
        "| model | architecture | layers | peak GiB at batch 1 | "
        + " | ".join(f"batch {batch}" for batch in shown_batches)
        + " | last batch ahead | first batch behind |",
        "| --- | --- | ---: | ---: | " + " | ".join("---:" for _ in shown_batches) + " | ---: | ---: |",
    ]
    unfit_models = []
    for slug in slugs:
        pairs = _pairs(rows, slug)
        by_batch = {ar["batch"]: diffusion for ar, diffusion in pairs}
        last_ahead, first_behind = break_even([(ar["batch"], d["speedup_total"]) for ar, d in pairs])
        first = pairs[0][1]
        if not first["fits_hbm"]:
            unfit_models.append(labels[slug])
        cells = []
        for batch in shown_batches:
            cell = f"{by_batch[batch]['speedup_total']:.2f}×"
            if not by_batch[batch]["fits_hbm"]:
                cell += " †"
            cells.append(cell)
        lines.append(
            f"| {labels[slug]} | {descriptions[slug]['architecture']} | {descriptions[slug]['layers']} | "
            f"{first['peak_mem_gib']:.1f} | " + " | ".join(cells)
            + f" | {last_ahead if last_ahead is not None else 'none'} | "
            f"{first_behind if first_behind is not None else f'none up to {batches[-1]}'} |"
        )
    lines += ["", "† peak memory exceeds the GPU at that batch. The time is still what the simulator prices."]
    if unfit_models:
        lines.append(
            f"{_batch_list(unfit_models)} does not fit on this GPU at any batch; it is here for its size only."
        )

    by_slug = {row["model"]: row for row in breakdowns}
    lines += [
        "",
        f"## One decode call at batch {BREAKDOWN_BATCH}",
        "",
        "Milliseconds per layer for a one-token call and for a call on a block of "
        f"{PRIMARY_B} tokens, at the middle of the output. Attention reads the KV cache. "
        "Everything else in the layer is projections, feed-forward and norms.",
        "",
        "| model | attention, 1 token | attention, block | other, 1 token | other, block | "
        "ms per call, normal | ms per call, diffusion | diffusion ÷ normal |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for slug in slugs:
        if slug not in by_slug:
            continue
        part = by_slug[slug]
        ar, diffusion = next(pair for pair in _pairs(rows, slug) if pair[0]["batch"] == part["batch"])
        normal_ms = ar["decode_s"] / ar["model_calls"] * 1e3
        diffusion_ms = diffusion["decode_s"] / diffusion["model_calls"] * 1e3
        lines.append(
            f"| {labels[slug]} | {part['attention_ms_per_layer_1_token']:.3f} | "
            f"{part['attention_ms_per_layer_block']:.3f} | {part['other_ms_per_layer_1_token']:.3f} | "
            f"{part['other_ms_per_layer_block']:.3f} | {normal_ms:.1f} | {diffusion_ms:.1f} | "
            f"{diffusion_ms / normal_ms:.2f}× |"
        )
    lines += [
        "",
        f"Block diffusion makes `{'R' if no_kv_pass else '(R + 1)'} / b` = {calls_per_block}/{PRIMARY_B} of the "
        f"calls, so it is ahead while its call costs less than {PRIMARY_B / calls_per_block:g} normal calls.",
        "",
        "Plot: `model_study.png`. Every row, including the identity runs, is in `model_study.csv`; "
        "the per-layer split is in `call_breakdown.csv`.",
        "",
    ]
    md_path = results_dir / "model_study.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    png_path = results_dir / "model_study.png"
    _plot(rows, slugs, labels, png_path)
    return [csv_path, breakdown_path, md_path, png_path]


def _plot(rows, slugs, labels, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    # Categorical slots in fixed order; a model keeps its colour whatever else is plotted.
    palette = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
    colours = {slug: palette[index % len(palette)] for index, (slug, _label, _path) in enumerate(MODELS)}
    schedule_tag = f" ({NO_KV_PASS_TAG})" if study_drops_kv_pass(rows) else ""
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for slug in slugs:
        pairs = _pairs(rows, slug)
        xs = [ar["batch"] for ar, _d in pairs]
        ys = [d["speedup_total"] for _ar, d in pairs]
        ax.plot(xs, ys, color=colours[slug], linewidth=2, label=labels[slug], zorder=3)
        fits = [d["fits_hbm"] for _ar, d in pairs]
        ax.scatter(
            xs, ys, s=30, zorder=4, linewidths=1.6, edgecolors=colours[slug],
            facecolors=[colours[slug] if fit else "white" for fit in fits],
        )
    ax.axhline(1.0, color=muted, linestyle="--", linewidth=1, zorder=2)
    ax.set_xscale("log", base=2)
    batches = sorted({row["batch"] for row in rows})
    ax.annotate("break-even", (batches[0], 1.0), xytext=(0, 5), textcoords="offset points", fontsize=8, color=muted)
    ax.set_xticks(batches)
    ax.set_xticklabels([str(batch) for batch in batches])
    ax.set_xlabel("batch size (sequences decoded together)", color=muted)
    ax.set_ylabel("speedup in total time over normal decode", color=muted)
    ax.set_title(
        f"Block diffusion b={PRIMARY_B}, R={PRIMARY_R}{schedule_tag} against normal decode, by model\n"
        f"one A100, prompt {PROMPT_LEN}, output {DECODE_LEN}; hollow points do not fit in the GPU's memory",
        fontsize=10, color=ink, loc="left",
    )
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelcolor=muted)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


_INT_COLUMNS = (
    "block_size", "diffusion_rounds", "batch", "prompt_len", "decode_len", "model_calls", "position_passes", "layers",
)
_TEXT_COLUMNS = ("model", "model_label", "model_config", "case", "mode", "label")


def _typed(row: dict) -> dict:
    """A CSV row with its numbers back as numbers, so a report can be rebuilt from it."""
    typed = {}
    for key, value in row.items():
        if key in _TEXT_COLUMNS:
            typed[key] = value
        elif key in ("fits_hbm", "skip_kv_pass"):
            typed[key] = value == "True"
        elif key in _INT_COLUMNS:
            typed[key] = int(value)
        else:
            typed[key] = float(value)
    return typed


def load_results(results_dir: Path = RESULTS_DIR) -> tuple[list[dict], list[dict]]:
    """Rows and per-layer breakdowns of an earlier run, read back from its two CSVs."""
    tables = []
    for name in ("model_study.csv", "call_breakdown.csv"):
        with (results_dir / name).open(newline="", encoding="utf-8") as handle:
            tables.append([_typed(row) for row in csv.DictReader(handle)])
    return tables[0], tables[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT, help="Per-run simulator logs.")
    parser.add_argument("--models", nargs="+", choices=[slug for slug, _l, _p in MODELS], default=None)
    parser.add_argument("--batches", nargs="+", type=int, default=list(BATCHES))
    parser.add_argument(
        "--no-kv-pass",
        action="store_true",
        help="Run b=8, R=4 without the K/V pass: R calls per block in place of R + 1 (skip_kv_pass: true). "
        "Needs its own --results-dir.",
    )
    parser.add_argument(
        "--rewrite",
        action="store_true",
        help="Rebuild the report and plot from the CSVs already in --results-dir. Nothing is simulated.",
    )
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    run_root = args.run_root.resolve()
    results_dir = args.results_dir.resolve()
    if args.no_kv_pass and not args.rewrite and results_dir == RESULTS_DIR.resolve():
        parser.error(
            "--no-kv-pass is not the default study, so pass another --results-dir; "
            f"{RESULTS_DIR.relative_to(ROOT).as_posix()} holds the committed study"
        )
    hw = config.parse_config(str(HW_PATH), config_type="hardware")
    rows, breakdowns, descriptions = [], [], {}
    if args.rewrite:
        rows, breakdowns = load_results(results_dir)
        # The schedule is read from the rows, so a rewrite cannot relabel a study.
        if args.no_kv_pass != study_drops_kv_pass(rows):
            parser.error(
                f"{results_dir} holds a study "
                f"{'without' if study_drops_kv_pass(rows) else 'with'} the K/V pass; "
                f"{'add' if study_drops_kv_pass(rows) else 'drop'} --no-kv-pass to rewrite it"
            )
    wanted = {row["model"] for row in rows} if args.rewrite else set(args.models or [slug for slug, _l, _p in MODELS])
    for slug, label, model_path in MODELS:
        if slug not in wanted:
            continue
        model = config.parse_config(str(ROOT / model_path), config_type="LLM")
        descriptions[slug] = {
            "architecture": architecture(model.model_config),
            "layers": int(model.model_config.num_layers),
        }
        if args.rewrite:
            continue
        rows.extend(
            run_model(hw, model, slug, label, model_path, args.batches, run_root, no_kv_pass=args.no_kv_pass)
        )
        if BREAKDOWN_BATCH in args.batches:
            breakdowns.append(call_breakdown(hw, model, slug, label, BREAKDOWN_BATCH, run_root))
    for path in write_report(rows, breakdowns, descriptions, results_dir):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
