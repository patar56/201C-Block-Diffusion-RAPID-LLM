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

"""The committed results/block_diffusion tables must still come out of the model.

Each test re-runs one row of a committed CSV through the analytical timer and
compares every timing and memory column. A change that moves these numbers has
to regenerate the tables on purpose (examples/block_diffusion_eval.py and
examples/block_diffusion_compare.py).

The default selection is the required evaluation, every row of comparison.csv,
the sweep points the write-up leans on, and a few rows of the no-K/V-pass study. RAPID_GOLDEN_FULL=1 re-runs every
committed row, which takes several minutes.
"""

import csv
import os

import pytest

import config
from examples.block_diffusion_compare import HW_PATH, MODEL_PATH, RESULTS_DIR
from examples.block_diffusion_runner import IDENTITY_KEYS, run_case

RTOL = 1e-9
FULL = os.environ.get("RAPID_GOLDEN_FULL", "") not in ("", "0")

# Files re-run in full (apart from the b=1, R=1 no-K/V-pass identity rows, which
# repeat the normal-decode numbers), and (batch, prompt_len, decode_len) of the sweep
# points kept in the default run.
_WHOLE_FILES = ("required_eval.csv", "comparison.csv")
_SWEEP_POINTS = {
    # The last batch where block diffusion is ahead. Batch 64, where it falls
    # behind, is already in the required evaluation.
    "batch_sweep.csv": {(32, 512, 256)},
    # A long prompt. The points past the HBM take about a minute each to price,
    # so they are left to the full run.
    "length_sweep.csv": {(1, 8192, 1024)},
    # One row of the block-size x batch grid: it crosses the simulator's
    # attention roofline switch between b=16 and b=32.
    "block_batch_grid.csv": {(16, 512, 256)},
    # The no-K/V-pass and masked-only switches where both change the time.
    "schedule_variants.csv": {(16, 512, 256)},
}
# The same grid row with decode attention on the native roofline, and the same
# studies run without the K/V pass (--no-kv-pass, R calls per block): the batch
# where that schedule falls behind normal decode, and the same grid row.
_OTHER_DIRS = {
    "block_diffusion_native_attention": {"block_batch_grid.csv": {(16, 512, 256)}},
    "block_diffusion_no_kv_pass": {"batch_sweep.csv": {(64, 512, 256)}, "block_batch_grid.csv": {(16, 512, 256)}},
}


def _point(row: dict) -> tuple:
    return tuple(int(row[key]) for key in ("batch", "prompt_len", "decode_len"))


def _is_identity(row: dict) -> bool:
    """The b=1, R=1 run without the K/V pass: one call per token, the check against normal decode."""
    return (
        row["mode"] == "block_diffusion"
        and row["block_size"] == "1"
        and row["diffusion_rounds"] == "1"
        and row.get("skip_kv_pass") == "True"
    )


def _committed_rows() -> list:
    sources = [(RESULTS_DIR, name, None) for name in _WHOLE_FILES]
    sources += [(RESULTS_DIR, name, points) for name, points in _SWEEP_POINTS.items()]
    for directory, files in _OTHER_DIRS.items():
        sources += [(RESULTS_DIR.parent / directory, name, points) for name, points in files.items()]
    params = []
    for directory, name, points in sources:
        with (directory / name).open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            if FULL or (name == "comparison.csv" and points is None):
                keep = True
            elif points is None:
                keep = not _is_identity(row)
            else:
                keep = _point(row) in points and not _is_identity(row)
            if keep:
                params.append(pytest.param(row, id=f"{directory.name}/{name}:{row['case']}"))
    return params


@pytest.fixture(scope="module")
def configs():
    hw = config.parse_config(str(HW_PATH), config_type="hardware")
    model = config.parse_config(str(MODEL_PATH), config_type="LLM")
    return hw, model


@pytest.mark.parametrize("committed", _committed_rows())
def test_committed_row_is_reproduced(committed, configs, tmp_path):
    hw, model = configs
    assert "skip_kv_pass" in committed, (
        "this results file predates the K/V pass becoming part of every block; regenerate it "
        "(examples/block_diffusion_eval.py and examples/block_diffusion_compare.py)"
    )
    batch, prompt_len, decode_len = _point(committed)
    row = run_case(
        hw,
        model,
        {
            "mode": committed["mode"],
            "block_size": int(committed["block_size"]),
            "rounds": int(committed["diffusion_rounds"]),
            "hbm_scale": float(committed.get("hbm_scale") or 1.0),
            "batch": batch,
            "prompt_len": prompt_len,
            "decode_len": decode_len,
            # Every table says whether a row ran the K/V pass. Only the variants
            # table has masked_only; a missing one is the default.
            "skip_kv_pass": committed["skip_kv_pass"],
            "masked_only": committed.get("masked_only") or "",
            "decode_attention_model": committed.get("decode_attention_model") or "extended",
            "slug": committed["case"],
        },
        run_root=tmp_path,
    )
    for key in ("skip_kv_pass", "masked_only", "decode_attention_model"):
        if key in committed:
            assert str(row[key]) == committed[key], key
    for key in IDENTITY_KEYS:
        assert row[key] == pytest.approx(float(committed[key]), rel=RTOL), key
    if "fits_hbm" in committed:
        assert str(row["fits_hbm"]) == committed["fits_hbm"]
