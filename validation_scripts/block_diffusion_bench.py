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

"""Compare measured AR / block-diffusion benchmark rows with RAPID-LLM estimates.

Each row of the benchmark CSV is one measured workload. The script estimates the
same workload, then reports predicted, measured, and signed percent error for
every metric the row reports. Rows with no measured values still get a
prediction. The column reference is validation_scripts/block_diffusion_data/README.md.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from examples.block_diffusion_runner import MODES, run_case  # noqa: E402

DATA_DIR = ROOT / "validation_scripts" / "block_diffusion_data"
BENCHMARK_CSV = DATA_DIR / "benchmark.csv"
RESULTS_DIR = ROOT / "results" / "block_diffusion_bench"
RUN_ROOT = ROOT / "output" / "block_diffusion_bench"
HW_PATH = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
MODEL_PATH = ROOT / "configs/model-config/course_project/Llama3.1-8B_inf.yaml"

# Metric name -> unit shown in the report. The CSV column is "measured_<name>".
METRICS = {
    "tok_per_s": "tok/s",
    "ttft_s": "s",
    "decode_s": "s",
    "total_s": "s",
    "peak_mem_gib": "GiB",
}
# "decode": output tokens / decode time. "request": output tokens / (prefill + decode).
BASES = ("decode", "request")

FIELDS = [
    "label",
    "source",
    "hardware_config",
    "model_config",
    "decode_mode",
    "block_size",
    "diffusion_rounds",
    "skip_kv_pass",
    "masked_only",
    "batch",
    "prompt_len",
    "decode_len",
    "tp",
    "pp",
    "baseline_label",
    "tok_per_s_basis",
    *(f"measured_{name}" for name in METRICS),
    "notes",
]
_REQUIRED = ("label", "decode_mode", "batch", "prompt_len", "decode_len")


@dataclass(frozen=True)
class BenchRow:
    label: str
    source: str
    hardware_config: Path
    model_config: Path
    mode: str
    block_size: int
    rounds: int
    skip_kv_pass: bool
    masked_only: bool
    batch: int
    prompt_len: int
    decode_len: int
    tp: int
    pp: int
    baseline_label: str
    basis: str
    measured: dict
    notes: str


def _resolve_config(text: str, default: Path, where: str) -> Path:
    if not text:
        return Path(default).resolve()
    path = Path(text)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise ValueError(f"{where}: config file not found: {text}")
    return path.resolve()


def _positive_int(text: str, where: str, default: int | None = None) -> int:
    if text == "":
        if default is None:
            raise ValueError(f"{where} is required")
        return default
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"{where} must be a whole number (got {text!r})") from None
    if value < 1:
        raise ValueError(f"{where} must be >= 1 (got {value})")
    return value


def _flag(text: str, where: str) -> bool:
    """An optional true/false cell. Blank is false."""
    value = text.strip().lower()
    if value in ("", "false"):
        return False
    if value == "true":
        return True
    raise ValueError(f"{where} must be true, false or blank (got {text!r})")


def _measured(text: str, where: str) -> float | None:
    if text == "":
        return None
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{where} must be a number or blank (got {text!r})") from None
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{where} must be a positive number (got {text!r})")
    return value


def load_rows(
    csv_path: Path,
    default_hw: Path = HW_PATH,
    default_model: Path = MODEL_PATH,
) -> list[BenchRow]:
    """Parse and validate the benchmark CSV. A header-only file is zero rows."""
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = [name.strip() for name in (reader.fieldnames or [])]
        unknown = [name for name in header if name not in FIELDS]
        if unknown:
            raise ValueError(f"{csv_path}: unknown column(s) {unknown}; allowed: {FIELDS}")
        missing = [name for name in _REQUIRED if name not in header]
        if missing:
            raise ValueError(f"{csv_path}: missing required column(s) {missing}")
        raw_rows = [
            (line, {key.strip(): (value or "").strip() for key, value in raw.items() if key is not None})
            for line, raw in enumerate(reader, start=2)
        ]

    rows: list[BenchRow] = []
    seen: set[str] = set()
    for line, raw in raw_rows:
        if not any(raw.values()):
            continue
        get = lambda name: raw.get(name, "")  # noqa: E731
        where = f"{csv_path}:{line}"
        label = get("label")
        if not label:
            raise ValueError(f"{where}: label is required")
        if label in seen:
            raise ValueError(f"{where}: duplicate label {label!r}")
        seen.add(label)
        where = f"{where} ({label})"

        mode = get("decode_mode")
        if mode not in MODES:
            raise ValueError(f"{where}: decode_mode must be one of {MODES} (got {mode!r})")
        if mode == "block_diffusion":
            block_size = _positive_int(get("block_size"), f"{where}: block_size")
            rounds = _positive_int(get("diffusion_rounds"), f"{where}: diffusion_rounds")
        else:
            block_size = _positive_int(get("block_size"), f"{where}: block_size", default=1)
            rounds = _positive_int(get("diffusion_rounds"), f"{where}: diffusion_rounds", default=1)
            if block_size != 1 or rounds != 1:
                raise ValueError(
                    f"{where}: autoregressive rows take block_size and diffusion_rounds of 1 or blank"
                )
        skip_kv_pass = _flag(get("skip_kv_pass"), f"{where}: skip_kv_pass")
        masked_only = _flag(get("masked_only"), f"{where}: masked_only")
        if mode != "block_diffusion" and (skip_kv_pass or masked_only):
            raise ValueError(f"{where}: skip_kv_pass and masked_only only apply to block_diffusion rows")
        basis = get("tok_per_s_basis") or BASES[0]
        if basis not in BASES:
            raise ValueError(f"{where}: tok_per_s_basis must be one of {BASES} (got {basis!r})")

        measured = {}
        for name in METRICS:
            value = _measured(get(f"measured_{name}"), f"{where}: measured_{name}")
            if value is not None:
                measured[name] = value
        rows.append(
            BenchRow(
                label=label,
                source=get("source"),
                hardware_config=_resolve_config(get("hardware_config"), default_hw, where),
                model_config=_resolve_config(get("model_config"), default_model, where),
                mode=mode,
                block_size=block_size,
                rounds=rounds,
                skip_kv_pass=skip_kv_pass,
                masked_only=masked_only,
                batch=_positive_int(get("batch"), f"{where}: batch"),
                prompt_len=_positive_int(get("prompt_len"), f"{where}: prompt_len"),
                decode_len=_positive_int(get("decode_len"), f"{where}: decode_len"),
                tp=_positive_int(get("tp"), f"{where}: tp", default=1),
                pp=_positive_int(get("pp"), f"{where}: pp", default=1),
                baseline_label=get("baseline_label"),
                basis=basis,
                measured=measured,
                notes=get("notes"),
            )
        )

    by_label = {row.label: row for row in rows}
    for row in rows:
        if not row.baseline_label:
            continue
        if row.baseline_label == row.label:
            raise ValueError(f"{csv_path} ({row.label}): baseline_label points at its own row")
        baseline = by_label.get(row.baseline_label)
        if baseline is None:
            raise ValueError(
                f"{csv_path} ({row.label}): baseline_label {row.baseline_label!r} is not a label in this file"
            )
        if baseline.basis != row.basis:
            raise ValueError(
                f"{csv_path} ({row.label}): tok_per_s_basis differs from baseline {baseline.label!r}"
            )
    return rows


def percent_error(predicted: float, measured: float) -> float:
    """Signed. Positive means the estimate is above the measurement."""
    return (predicted - measured) / measured * 100.0


def predicted_first_token_s(estimate: dict) -> float:
    """The estimate that lines up with a measured first-token latency.

    A server's first token of normal decode comes out of the forward over the
    prompt, so the measured latency is compared with the prefill time. The
    simulator's own time to first token for normal decode is prefill plus one
    decode call, which would count a call the measurement does not contain.
    A block-diffusion block needs its refinement calls after the prompt
    forward, so there the simulator's time to the first block is the match.
    """
    if estimate["mode"] == "autoregressive":
        return float(estimate["prefill_s"])
    return float(estimate["ttft_s"])


def predicted_metrics(estimate: dict, basis: str) -> dict:
    """Pick the estimate's columns that line up with the measured ones."""
    tok_per_s = float(estimate["tok_per_s"])
    if basis == "request":
        tok_per_s = estimate["batch"] * estimate["decode_len"] / float(estimate["total_s"])
    return {
        "tok_per_s": tok_per_s,
        "ttft_s": predicted_first_token_s(estimate),
        "decode_s": float(estimate["decode_s"]),
        "total_s": float(estimate["total_s"]),
        "peak_mem_gib": float(estimate["peak_mem_gib"]),
    }


def _slug(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or "row"


def estimate_rows(rows: list[BenchRow], run_root: Path = RUN_ROOT, verbose: bool = False) -> list[dict]:
    """Run the estimate for every row. Returns one result dict per row, in order."""
    parsed: dict[tuple[Path, str], object] = {}

    def _parsed(path: Path, config_type: str):
        key = (path, config_type)
        if key not in parsed:
            parsed[key] = config.parse_config(str(path), config_type=config_type)
        return parsed[key]

    results = []
    for index, row in enumerate(rows):
        case = {
            "mode": row.mode,
            "block_size": row.block_size,
            "rounds": row.rounds,
            "skip_kv_pass": row.skip_kv_pass,
            "masked_only": row.masked_only,
            "batch": row.batch,
            "prompt_len": row.prompt_len,
            "decode_len": row.decode_len,
            "slug": f"{index:03d}_{_slug(row.label)}",
        }
        # The hardware file is used as written unless the row asks for more than one GPU.
        if row.tp != 1 or row.pp != 1:
            case.update(tp=row.tp, pp=row.pp)
        hw = _parsed(row.hardware_config, "hardware")
        model = _parsed(row.model_config, "LLM")
        if verbose:
            estimate = run_case(hw, model, case, run_root=run_root)
        else:
            log_dir = Path(run_root) / case["slug"]
            log_dir.mkdir(parents=True, exist_ok=True)
            with (log_dir / "run.log").open("w", encoding="utf-8") as log:
                with contextlib.redirect_stdout(log):
                    estimate = run_case(hw, model, case, run_root=run_root)
        predicted = predicted_metrics(estimate, row.basis)
        result = {
            "row": row,
            "predicted": predicted,
            "fits_hbm": bool(estimate["fits_hbm"]),
            "error_pct": {
                name: percent_error(predicted[name], value) for name, value in row.measured.items()
            },
        }
        results.append(result)
        print(f"[{index + 1}/{len(rows)}] {row.label}: {predicted['tok_per_s']:.2f} tok/s estimated", flush=True)

    by_label = {result["row"].label: result for result in results}
    for result in results:
        row = result["row"]
        result["speedup"] = None
        if not row.baseline_label:
            continue
        baseline = by_label[row.baseline_label]
        speedup = {
            "predicted": result["predicted"]["tok_per_s"] / baseline["predicted"]["tok_per_s"],
            "measured": None,
            "error_pct": None,
        }
        if "tok_per_s" in row.measured and "tok_per_s" in baseline["row"].measured:
            speedup["measured"] = row.measured["tok_per_s"] / baseline["row"].measured["tok_per_s"]
            speedup["error_pct"] = percent_error(speedup["predicted"], speedup["measured"])
        result["speedup"] = speedup
    return results


def summarize(results: list[dict]) -> dict:
    """Per metric: how many rows report it, mean absolute percent error, and the worst row."""
    summary = {}
    for name in METRICS:
        errors = [
            (result["error_pct"][name], result["row"].label)
            for result in results
            if name in result["error_pct"]
        ]
        if not errors:
            continue
        worst_error, worst_label = max(errors, key=lambda item: abs(item[0]))
        summary[name] = {
            "rows": len(errors),
            "mean_abs_error_pct": sum(abs(error) for error, _label in errors) / len(errors),
            "worst_error_pct": worst_error,
            "worst_label": worst_label,
        }
    return summary


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _flat(result: dict) -> dict:
    row = result["row"]
    flat = {
        "label": row.label,
        "source": row.source,
        "hardware_config": _rel(row.hardware_config),
        "model_config": _rel(row.model_config),
        "decode_mode": row.mode,
        "block_size": row.block_size,
        "diffusion_rounds": row.rounds,
        "skip_kv_pass": row.skip_kv_pass,
        "masked_only": row.masked_only,
        "batch": row.batch,
        "prompt_len": row.prompt_len,
        "decode_len": row.decode_len,
        "tp": row.tp,
        "pp": row.pp,
        "baseline_label": row.baseline_label,
        "tok_per_s_basis": row.basis,
        "fits_hbm": result["fits_hbm"],
    }
    for name in METRICS:
        flat[f"predicted_{name}"] = result["predicted"][name]
        flat[f"measured_{name}"] = row.measured.get(name, "")
        flat[f"error_pct_{name}"] = result["error_pct"].get(name, "")
    speedup = result["speedup"] or {}
    for key in ("predicted", "measured", "error_pct"):
        value = speedup.get(key)
        name = "error_pct_speedup" if key == "error_pct" else f"{key}_speedup"
        flat[name] = "" if value is None else value
    flat["notes"] = row.notes
    return flat


def _calls_per_block(row: BenchRow) -> str:
    """How a row's block is scheduled, for the report tables."""
    if row.mode != "block_diffusion":
        return "1"
    text = "R" if row.skip_kv_pass else "R + 1"
    return f"{text}, masked only" if row.masked_only else text


def _cell(value, fmt: str) -> str:
    return "" if value is None or value == "" else format(value, fmt)


def write_report(results: list[dict], results_dir: Path = RESULTS_DIR, csv_path: Path = BENCHMARK_CSV) -> list[Path]:
    """Write benchmark_validation.csv / .md, plus a parity plot when anything was measured."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    flat_rows = [_flat(result) for result in results]
    out_csv = results_dir / "benchmark_validation.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)

    summary = summarize(results)
    lines = [
        "# Measured benchmark vs RAPID-LLM estimate",
        "",
        f"Benchmark rows: `{_rel(csv_path)}` ({len(results)} rows).",
        "Error is `(estimate - measured) / measured`. Positive means the estimate is high.",
        "",
    ]
    if summary:
        lines += [
            "| metric | rows | mean abs error | worst error | worst row |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
        for name, stats in summary.items():
            lines.append(
                f"| {name} | {stats['rows']} | {stats['mean_abs_error_pct']:.1f}% | "
                f"{stats['worst_error_pct']:+.1f}% | {stats['worst_label']} |"
            )
    else:
        lines.append("No row reports a measured value yet. The tables below are estimates only.")
    lines.append("")

    for name, unit in METRICS.items():
        lines += [
            f"## {name} ({unit})",
            "",
            "| row | mode | b | R | calls per block | batch | prompt | decode | tp | pp | estimate | measured | error |",
            "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for result in results:
            row = result["row"]
            error = result["error_pct"].get(name)
            lines.append(
                f"| {row.label} | {row.mode} | {row.block_size} | {row.rounds} | {_calls_per_block(row)} | {row.batch} | "
                f"{row.prompt_len} | {row.decode_len} | {row.tp} | {row.pp} | "
                f"{result['predicted'][name]:.4g} | {_cell(row.measured.get(name), '.4g')} | "
                f"{_cell(error, '+.1f') + ('%' if error is not None else '')} |"
            )
        lines.append("")

    paired = [result for result in results if result["speedup"]]
    if paired:
        lines += [
            "## Tokens/s ratio against the baseline row",
            "",
            "| row | baseline | estimate | measured | error |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for result in paired:
            speedup = result["speedup"]
            error = speedup["error_pct"]
            lines.append(
                f"| {result['row'].label} | {result['row'].baseline_label} | "
                f"{speedup['predicted']:.2f}× | "
                f"{_cell(speedup['measured'], '.2f') + ('×' if speedup['measured'] is not None else '')} | "
                f"{_cell(error, '+.1f') + ('%' if error is not None else '')} |"
            )
        lines.append("")

    unfit = [result["row"].label for result in results if not result["fits_hbm"]]
    if unfit:
        lines += [f"Estimated peak memory exceeds the device on: {', '.join(unfit)}.", ""]

    out_md = results_dir / "benchmark_validation.md"
    written = [out_csv, out_md]
    if summary:
        out_png = results_dir / "benchmark_validation.png"
        _parity_plot(results, summary, out_png)
        lines += ["Plot: `benchmark_validation.png` (estimate against measured, one panel per metric).", ""]
        written.append(out_png)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return written


def _parity_plot(results: list[dict], summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(summary)
    fig, axes = plt.subplots(1, len(names), figsize=(3.9 * len(names), 3.8), squeeze=False)
    styles = {"autoregressive": ("o", "C0"), "block_diffusion": ("s", "C1")}
    for ax, name in zip(axes[0], names):
        low, high = math.inf, 0.0
        for mode, (marker, color) in styles.items():
            points = [
                (result["row"].measured[name], result["predicted"][name])
                for result in results
                if result["row"].mode == mode and name in result["row"].measured
            ]
            if not points:
                continue
            xs, ys = zip(*points)
            ax.scatter(xs, ys, marker=marker, color=color, label=mode.replace("_", " "))
            low = min(low, *xs, *ys)
            high = max(high, *xs, *ys)
        ax.plot([low, high], [low, high], color="0.4", linestyle="--", label="estimate = measured")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"measured {name} ({METRICS[name]})")
        ax.set_ylabel(f"estimated {name} ({METRICS[name]})")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--benchmark-csv", type=Path, default=BENCHMARK_CSV)
    parser.add_argument("--hardware-config", type=Path, default=HW_PATH, help="Used by rows that leave hardware_config blank.")
    parser.add_argument("--model-config", type=Path, default=MODEL_PATH, help="Used by rows that leave model_config blank.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT, help="Per-row simulator logs.")
    parser.add_argument("--check", action="store_true", help="Validate the CSV and stop. Nothing is simulated.")
    parser.add_argument("--verbose", action="store_true", help="Print the simulator's own output.")
    args = parser.parse_args(argv)

    try:
        rows = load_rows(args.benchmark_csv, args.hardware_config, args.model_config)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if not rows:
        print(f"No benchmark rows in {_rel(args.benchmark_csv)}. Add rows and run again.")
        return 0
    reporting = sum(1 for row in rows if row.measured)
    print(f"{len(rows)} benchmark rows, {reporting} with measured values.")
    if args.check:
        return 0

    results = estimate_rows(rows, run_root=args.run_root, verbose=args.verbose)
    for path in write_report(results, args.results_dir, args.benchmark_csv):
        print(f"Wrote {_rel(path)}")
    for name, stats in summarize(results).items():
        print(
            f"{name}: mean abs error {stats['mean_abs_error_pct']:.1f}% over {stats['rows']} "
            f"row{'' if stats['rows'] == 1 else 's'}, "
            f"worst {stats['worst_error_pct']:+.1f}% ({stats['worst_label']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
