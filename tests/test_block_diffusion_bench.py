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

"""Benchmark intake: CSV validation, error arithmetic, and one end-to-end run.

The "measured" numbers below are made up inside the tests from the committed
estimates. No benchmark data is checked in.
"""

import csv

import pytest

import validation_scripts.block_diffusion_bench as bench
from examples.block_diffusion_compare import RESULTS_DIR


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=bench.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(**overrides):
    row = {
        "label": "ar",
        "decode_mode": "autoregressive",
        "batch": "1",
        "prompt_len": "512",
        "decode_len": "256",
    }
    row.update(overrides)
    return row


def _diffusion(**overrides):
    return _row(
        **{
            "label": "bd",
            "decode_mode": "block_diffusion",
            "block_size": "8",
            "diffusion_rounds": "4",
            **overrides,
        }
    )


def test_committed_benchmark_file_holds_sourced_published_rows():
    """The committed file is the published data of REPORT.md's validation section."""
    with bench.BENCHMARK_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == bench.FIELDS
        raw = list(reader)
    assert raw, "the published rows are missing"
    assert len(bench.load_rows(bench.BENCHMARK_CSV)) == len(raw)
    measured = [name for name in bench.FIELDS if name.startswith("measured_")]
    for row in raw:
        assert row["source"].strip(), f"{row['label']} has no source"
        assert any(row[name].strip() for name in measured), f"{row['label']} has no measured value"
        assert (bench.ROOT / row["model_config"]).is_file(), row["model_config"]
    assert bench.main(["--benchmark-csv", str(bench.BENCHMARK_CSV), "--check"]) == 0


def test_blank_cells_take_defaults_and_stay_unmeasured(tmp_path):
    rows = bench.load_rows(_write(tmp_path / "b.csv", [_row(), _diffusion(measured_ttft_s="0.08")]))
    ar, bd = rows
    assert (ar.block_size, ar.rounds, ar.tp, ar.pp, ar.basis) == (1, 1, 1, 1, "decode")
    assert ar.measured == {}
    assert ar.hardware_config == bench.HW_PATH and ar.model_config == bench.MODEL_PATH
    assert (bd.block_size, bd.rounds) == (8, 4)
    assert bd.measured == {"ttft_s": 0.08}
    # A blank schedule cell is the default: the K/V pass is on and every round is the whole block.
    assert (ar.skip_kv_pass, ar.masked_only, bd.skip_kv_pass, bd.masked_only) == (False, False, False, False)


def test_a_row_can_state_its_schedule(tmp_path):
    rows = bench.load_rows(
        _write(
            tmp_path / "b.csv",
            [
                _diffusion(label="plain", skip_kv_pass="true"),
                _diffusion(label="masked", masked_only="TRUE", skip_kv_pass="false"),
                _row(skip_kv_pass="false", masked_only=""),
            ],
        )
    )
    assert [(row.skip_kv_pass, row.masked_only) for row in rows] == [(True, False), (False, True), (False, False)]
    assert [bench._calls_per_block(row) for row in rows] == ["R", "R + 1, masked only", "1"]


def test_schedule_columns_reach_the_estimate(tmp_path):
    csv_path = _write(
        tmp_path / "bench.csv",
        [_diffusion(label="with-pass", decode_len="64"), _diffusion(label="without", decode_len="64", skip_kv_pass="true")],
    )
    results_dir = tmp_path / "results"
    assert bench.main(
        ["--benchmark-csv", str(csv_path), "--results-dir", str(results_dir), "--run-root", str(tmp_path / "runs")]
    ) == 0
    with (results_dir / "benchmark_validation.csv").open(newline="", encoding="utf-8") as handle:
        out = {row["label"]: row for row in csv.DictReader(handle)}
    assert (out["with-pass"]["skip_kv_pass"], out["without"]["skip_kv_pass"]) == ("False", "True")
    # R + 1 = 5 calls per block against R = 4, each the same call.
    assert float(out["with-pass"]["predicted_decode_s"]) == pytest.approx(
        float(out["without"]["predicted_decode_s"]) * 5 / 4, rel=1e-9
    )
    assert float(out["with-pass"]["predicted_ttft_s"]) == float(out["without"]["predicted_ttft_s"])
    report = (results_dir / "benchmark_validation.md").read_text(encoding="utf-8")
    assert "| row | mode | b | R | calls per block | batch |" in report
    assert "| with-pass | block_diffusion | 8 | 4 | R + 1 | 1 |" in report
    assert "| without | block_diffusion | 8 | 4 | R | 1 |" in report


@pytest.mark.parametrize(
    "rows, message",
    [
        ([_row(decode_mode="speculative")], "decode_mode"),
        ([_row(), _row()], "duplicate label"),
        ([_row(label="")], "label is required"),
        ([_row(batch="")], "batch is required"),
        ([_row(prompt_len="0")], "prompt_len must be >= 1"),
        ([_row(block_size="8")], "autoregressive rows"),
        ([_row(skip_kv_pass="true")], "only apply to block_diffusion"),
        ([_row(masked_only="true")], "only apply to block_diffusion"),
        ([_diffusion(skip_kv_pass="yes")], "skip_kv_pass must be true, false or blank"),
        ([_diffusion(masked_only="1")], "masked_only must be true, false or blank"),
        ([_diffusion(block_size="")], "block_size is required"),
        ([_row(measured_tok_per_s="fast")], "measured_tok_per_s"),
        ([_row(measured_tok_per_s="-1")], "positive"),
        ([_row(tok_per_s_basis="wall")], "tok_per_s_basis"),
        ([_row(baseline_label="ar")], "its own row"),
        ([_diffusion(baseline_label="missing")], "not a label"),
        ([_row(), _diffusion(baseline_label="ar", tok_per_s_basis="request")], "differs from baseline"),
        ([_row(model_config="configs/model-config/nope.yaml")], "config file not found"),
    ],
)
def test_bad_rows_are_rejected(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        bench.load_rows(_write(tmp_path / "b.csv", rows))


def test_unknown_column_is_rejected_and_main_reports_it(tmp_path, capsys):
    path = tmp_path / "b.csv"
    path.write_text("label,decode_mode,batch,prompt_len,decode_len,tokens_per_sec\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown column"):
        bench.load_rows(path)
    assert bench.main(["--benchmark-csv", str(path)]) == 2
    assert "tokens_per_sec" in capsys.readouterr().err


def test_error_sign_and_request_basis():
    assert bench.percent_error(110.0, 100.0) == pytest.approx(10.0)
    assert bench.percent_error(90.0, 100.0) == pytest.approx(-10.0)
    estimate = {
        "tok_per_s": 400.0,
        "batch": 2,
        "decode_len": 100,
        "mode": "block_diffusion",
        "prefill_s": 0.3,
        "ttft_s": 0.1,
        "decode_s": 0.5,
        "total_s": 0.8,
        "peak_mem_gib": 16.0,
    }
    assert bench.predicted_metrics(estimate, "decode")["tok_per_s"] == 400.0
    # 2 sequences * 100 tokens over prefill + decode.
    assert bench.predicted_metrics(estimate, "request")["tok_per_s"] == pytest.approx(250.0)


def _committed(case):
    with (RESULTS_DIR / "comparison.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["case"] == case:
                return {key: float(row[key]) for key in ("tok_per_s", "ttft_s", "total_s", "peak_mem_gib")}
    raise KeyError(case)


def test_end_to_end_report_against_made_up_measurements(tmp_path):
    ar = _committed("autoregressive_b1_r1_hbm1p00")
    bd = _committed("block_diffusion_b8_r4_hbm1p00")
    # Pretend the hardware measured 80% of the estimated tokens/s on both rows,
    # so the estimate is 25% high and the ratio between the rows is exact.
    csv_path = _write(
        tmp_path / "bench.csv",
        [
            _row(measured_tok_per_s=repr(ar["tok_per_s"] * 0.8), measured_peak_mem_gib=repr(ar["peak_mem_gib"])),
            _diffusion(
                baseline_label="ar",
                measured_tok_per_s=repr(bd["tok_per_s"] * 0.8),
                measured_ttft_s=repr(bd["ttft_s"] * 2.0),
            ),
            _diffusion(label="bd-request", tok_per_s_basis="request"),
        ],
    )
    results_dir = tmp_path / "results"
    code = bench.main(
        [
            "--benchmark-csv", str(csv_path),
            "--results-dir", str(results_dir),
            "--run-root", str(tmp_path / "runs"),
        ]
    )
    assert code == 0

    with (results_dir / "benchmark_validation.csv").open(newline="", encoding="utf-8") as handle:
        out = {row["label"]: row for row in csv.DictReader(handle)}
    assert float(out["ar"]["predicted_tok_per_s"]) == pytest.approx(ar["tok_per_s"], rel=1e-9)
    assert float(out["ar"]["error_pct_tok_per_s"]) == pytest.approx(25.0)
    assert float(out["ar"]["error_pct_peak_mem_gib"]) == pytest.approx(0.0, abs=1e-6)
    assert out["ar"]["error_pct_ttft_s"] == ""
    assert float(out["bd"]["error_pct_tok_per_s"]) == pytest.approx(25.0)
    assert float(out["bd"]["error_pct_ttft_s"]) == pytest.approx(-50.0)
    assert float(out["bd"]["predicted_speedup"]) == pytest.approx(bd["tok_per_s"] / ar["tok_per_s"], rel=1e-9)
    assert float(out["bd"]["error_pct_speedup"]) == pytest.approx(0.0, abs=1e-6)
    assert out["ar"]["predicted_speedup"] == ""
    # 256 tokens over prefill + decode, with nothing measured on this row.
    assert float(out["bd-request"]["predicted_tok_per_s"]) == pytest.approx(256.0 / bd["total_s"], rel=1e-9)
    assert out["bd-request"]["error_pct_tok_per_s"] == ""

    report = (results_dir / "benchmark_validation.md").read_text(encoding="utf-8")
    assert "| tok_per_s | 2 | 25.0% | +25.0% |" in report
    assert "| ttft_s | 1 | 50.0% | -50.0% | bd |" in report
    assert (results_dir / "benchmark_validation.png").stat().st_size > 0


def test_rows_without_measurements_report_estimates_only(tmp_path):
    csv_path = _write(tmp_path / "bench.csv", [_row()])
    results_dir = tmp_path / "results"
    assert bench.main(
        ["--benchmark-csv", str(csv_path), "--results-dir", str(results_dir), "--run-root", str(tmp_path / "runs")]
    ) == 0
    report = (results_dir / "benchmark_validation.md").read_text(encoding="utf-8")
    assert "No row reports a measured value yet" in report
    assert not (results_dir / "benchmark_validation.png").exists()


def test_check_flag_validates_without_simulating(tmp_path):
    csv_path = _write(tmp_path / "bench.csv", [_row()])
    results_dir = tmp_path / "results"
    assert bench.main(["--benchmark-csv", str(csv_path), "--results-dir", str(results_dir), "--check"]) == 0
    assert not results_dir.exists()


def test_first_token_latency_is_compared_with_prefill_for_normal_decode():
    """A server's first token comes out of the prompt forward; a block needs its rounds as well."""
    normal = {"mode": "autoregressive", "prefill_s": 0.03, "ttft_s": 0.042}
    block = {"mode": "block_diffusion", "prefill_s": 0.03, "ttft_s": 0.078}
    assert bench.predicted_first_token_s(normal) == 0.03
    assert bench.predicted_first_token_s(block) == 0.078
