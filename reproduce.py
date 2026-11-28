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

"""Rerun the studies behind the 15-slide Project 3 deck and check the numbers.

Writes tables and plots under output/slide_reproduce/. Compares each CSV to the
committed file in results/. Does not modify results/. Exits nonzero if a slide
number or a committed cell does not match.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "slide_reproduce"
COMMITTED = ROOT / "results"

# CSVs that feed the deck, and the plots the slides show.
TABLES = (
    "block_diffusion/required_eval.csv",
    "block_diffusion/batch_sweep.csv",
    "block_diffusion/block_batch_grid.csv",
    "block_diffusion_h100/batch_sweep.csv",
    "block_diffusion_models/model_study.csv",
    "block_diffusion_models/call_breakdown.csv",
    "block_diffusion_slides_sweep/slides_sweep.csv",
    "block_diffusion_bench/benchmark_validation.csv",
)
PLOTS = (
    "block_diffusion/required_eval.png",
    "block_diffusion/batch_sweep.png",
    "block_diffusion/block_batch_grid.png",
    "block_diffusion_h100/batch_sweep.png",
    "block_diffusion_models/model_study.png",
    "block_diffusion_slides_sweep/slides_sweep_memory.png",
    "block_diffusion_bench/benchmark_validation.png",
)

# Speedups printed on the slides, rounded to two decimals. (calls, speedup).
REQUIRED_WITH_PASS = {
    (1, 128): (80, 1.57),
    (1, 256): (160, 1.58),
    (16, 128): (80, 1.24),
    (16, 256): (160, 1.28),
    (64, 128): (80, 0.81),
    (64, 256): (160, 0.77),
}
REQUIRED_NO_PASS = {
    (1, 128): (64, 1.95),
    (1, 256): (128, 1.97),
    (16, 128): (64, 1.46),
    (16, 256): (128, 1.54),
    (64, 128): (64, 0.93),
    (64, 256): (128, 0.92),
}
# Total-time speedup on the H100 slide, not the decode tokens/s ratio.
H100_TOTAL = {32: 1.20, 64: 0.95}
# Heatmap cells called out on the larger-blocks slide. (batch, block size) -> speedup.
GRID_CELLS = {(32, 8): 0.97, (32, 16): 1.20, (32, 128): 1.36, (64, 128): 0.93}
# Batch-64 total-time speedups on the other-models slide.
MODEL_BATCH_64 = {
    "MiniCPM3-4B": 1.26,
    "MiMo-7B": 0.81,
    "Llama-3.1-8B": 0.77,
    "Qwen3-30B-A3B": 1.51,
}


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _close(left: str, right: str) -> bool:
    if left == right:
        return True
    try:
        a = float(left)
        b = float(right)
    except ValueError:
        return False
    scale = max(abs(a), abs(b), 1.0)
    return abs(a - b) <= 1e-9 * scale


def _compare_table(rel: str) -> list[str]:
    fresh = OUT / rel
    committed = COMMITTED / rel
    problems = []
    if not fresh.is_file():
        return [f"{rel}: missing from {fresh}"]
    if not committed.is_file():
        return [f"{rel}: no committed copy at {committed}"]
    new_rows = _read_csv(fresh)
    old_rows = _read_csv(committed)
    if len(new_rows) != len(old_rows):
        problems.append(f"{rel}: {len(new_rows)} rows, committed file has {len(old_rows)}")
    if new_rows and old_rows and list(new_rows[0]) != list(old_rows[0]):
        problems.append(f"{rel}: columns differ")
    for index, (new, old) in enumerate(zip(new_rows, old_rows)):
        for key in old:
            if key not in new or not _close(new.get(key, ""), old[key]):
                problems.append(
                    f"{rel} row {index} {key}: committed {old.get(key)!r}, rerun {new.get(key)!r}"
                )
                if len(problems) > 12:
                    problems.append(f"{rel}: further mismatches omitted")
                    return problems
    if not problems:
        print(f"match  {rel}  ({len(new_rows)} rows)")
    return problems


def _rounded_speedup(row: dict) -> float:
    return round(float(row["speedup_total"]), 2)


def _check_required(rows: list[dict], expected: dict, skip_kv_pass: bool) -> list[str]:
    problems = []
    want = "True" if skip_kv_pass else "False"
    label = "without the K/V pass" if skip_kv_pass else "with the K/V pass"
    for (batch, decode_len), (calls, speedup) in expected.items():
        matches = [
            row for row in rows
            if row["mode"] == "block_diffusion"
            and row["block_size"] == "8"
            and row["diffusion_rounds"] == "4"
            and row["skip_kv_pass"] == want
            and int(row["batch"]) == batch
            and int(row["decode_len"]) == decode_len
        ]
        if len(matches) != 1:
            problems.append(f"required eval {label} batch {batch} output {decode_len}: {len(matches)} rows")
            continue
        row = matches[0]
        got_calls = int(row["model_calls"])
        got_speedup = _rounded_speedup(row)
        if got_calls != calls or got_speedup != speedup:
            problems.append(
                f"required eval {label} batch {batch} output {decode_len}: "
                f"{got_calls} calls, {got_speedup:.2f}x (slide says {calls} calls, {speedup:.2f}x)"
            )
        else:
            print(f"slide  {label} batch {batch} output {decode_len}: {got_calls} calls, {got_speedup:.2f}x")
    return problems


def _check_h100(rows: list[dict]) -> list[str]:
    problems = []
    for batch, speedup in H100_TOTAL.items():
        matches = [
            row for row in rows
            if row["mode"] == "block_diffusion" and row["block_size"] == "8" and int(row["batch"]) == batch
        ]
        if len(matches) != 1:
            problems.append(f"H100 batch {batch}: {len(matches)} diffusion rows")
            continue
        row = matches[0]
        normal = [
            item for item in rows
            if item["mode"] == "autoregressive" and int(item["batch"]) == batch
        ]
        if len(normal) != 1:
            problems.append(f"H100 batch {batch}: {len(normal)} normal rows")
            continue
        got = round(float(normal[0]["total_s"]) / float(row["total_s"]), 2)
        if got != speedup:
            problems.append(f"H100 batch {batch}: total-time speedup {got:.2f}x (slide says {speedup:.2f}x)")
        else:
            print(f"slide  H100 batch {batch}: {got:.2f}x")
    return problems


def _check_grid(rows: list[dict]) -> list[str]:
    problems = []
    for (batch, block_size), speedup in GRID_CELLS.items():
        matches = [
            row for row in rows
            if row["mode"] == "block_diffusion"
            and row["skip_kv_pass"] == "False"
            and int(row["batch"]) == batch
            and int(row["block_size"]) == block_size
            and row["diffusion_rounds"] == "4"
        ]
        if len(matches) != 1:
            problems.append(f"grid batch {batch} b={block_size}: {len(matches)} rows")
            continue
        got = _rounded_speedup(matches[0])
        if got != speedup:
            problems.append(f"grid batch {batch} b={block_size}: {got:.2f}x (slide says {speedup:.2f}x)")
        else:
            print(f"slide  grid batch {batch} b={block_size}: {got:.2f}x")
    best_at_64 = [
        _rounded_speedup(row)
        for row in rows
        if row["mode"] == "block_diffusion" and row["skip_kv_pass"] == "False" and int(row["batch"]) == 64
    ]
    if best_at_64 and max(best_at_64) != 0.93:
        problems.append(f"grid batch 64 best speedup {max(best_at_64):.2f}x (slide says 0.93x)")
    return problems


def _check_models(rows: list[dict]) -> list[str]:
    problems = []
    for label, speedup in MODEL_BATCH_64.items():
        matches = [
            row for row in rows
            if row["model_label"] == label
            and row["mode"] == "block_diffusion"
            and row["skip_kv_pass"] == "False"
            and int(row["batch"]) == 64
            and row["block_size"] == "8"
        ]
        if len(matches) != 1:
            problems.append(f"{label} batch 64: {len(matches)} rows")
            continue
        got = _rounded_speedup(matches[0])
        if got != speedup:
            problems.append(f"{label} batch 64: {got:.2f}x (slide says {speedup:.2f}x)")
        else:
            print(f"slide  {label} batch 64: {got:.2f}x")
    return problems


def _check_plots() -> list[str]:
    problems = []
    for rel in PLOTS:
        path = OUT / rel
        if not path.is_file() or path.stat().st_size < 1000:
            problems.append(f"plot missing or empty: {rel}")
        else:
            print(f"plot   {rel}")
    return problems


def _run(name: str, args: list[str]) -> None:
    print(f"\n== {name}", flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def main() -> int:
    jobs = str(min(3, os.cpu_count() or 1))
    py = sys.executable
    h100 = "configs/hardware-config/course_project/H100_SXM5_80GB.yaml"
    steps = (
        ("required evaluation", [
            py, "examples/block_diffusion_eval.py",
            "--results-dir", str(OUT / "block_diffusion"),
            "--run-root", str(OUT / "logs" / "eval"),
        ]),
        ("A100 batch sweep and block-size grid", [
            py, "examples/block_diffusion_compare.py",
            "--sweeps", "batch", "grid",
            "--results-dir", str(OUT / "block_diffusion"),
            "--run-root", str(OUT / "logs" / "a100"),
        ]),
        ("H100 batch sweep", [
            py, "examples/block_diffusion_compare.py",
            "--hardware-config", h100,
            "--sweeps", "batch",
            "--results-dir", str(OUT / "block_diffusion_h100"),
            "--run-root", str(OUT / "logs" / "h100"),
        ]),
        ("other models", [
            py, "examples/block_diffusion_model_study.py",
            "--results-dir", str(OUT / "block_diffusion_models"),
            "--run-root", str(OUT / "logs" / "models"),
        ]),
        ("longer-prompt memory sweep", [
            py, "examples/block_diffusion_slides_sweep.py",
            "--jobs", jobs,
            "--results-dir", str(OUT / "block_diffusion_slides_sweep"),
            "--run-root", str(OUT / "logs" / "slides"),
        ]),
        ("published normal-decode benchmarks", [
            py, "validation_scripts/block_diffusion_bench.py",
            "--results-dir", str(OUT / "block_diffusion_bench"),
            "--run-root", str(OUT / "logs" / "bench"),
        ]),
    )
    for name, args in steps:
        _run(name, args)

    print("\n== check against results/ and the slide numbers", flush=True)
    problems = []
    for rel in TABLES:
        problems.extend(_compare_table(rel))
    problems.extend(_check_plots())
    problems.extend(_check_required(_read_csv(OUT / "block_diffusion/required_eval.csv"), REQUIRED_WITH_PASS, False))
    problems.extend(_check_required(_read_csv(OUT / "block_diffusion/required_eval.csv"), REQUIRED_NO_PASS, True))
    problems.extend(_check_h100(_read_csv(OUT / "block_diffusion_h100/batch_sweep.csv")))
    problems.extend(_check_grid(_read_csv(OUT / "block_diffusion/block_batch_grid.csv")))
    problems.extend(_check_models(_read_csv(OUT / "block_diffusion_models/model_study.csv")))
    if problems:
        print("\nmismatches:", file=sys.stderr)
        for line in problems:
            print(line, file=sys.stderr)
        return 1
    print("\nAll slide tables match the committed results, and the slide numbers match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
