"""--no-kv-pass: every case study can also be run with R calls per block.

The default study follows the class slides (R refinement calls and a K/V pass).
PROJECTS.md says "refined over R model calls", so the three study scripts take
a switch that drops the pass from every block-diffusion run. These tests cover
the switch itself; the numbers it produces are pinned in the golden test.
"""

from __future__ import annotations

import csv
import dataclasses
import math

import pytest

import examples.block_diffusion_compare as compare
import examples.block_diffusion_model_study as models
import examples.block_diffusion_slides_sweep as slides
from examples.block_diffusion_runner import IDENTITY_KEYS
from test_block_diffusion_slides import _stub
from test_block_diffusion_sweeps import _fake_run_case

TAG = "R calls per block, no K/V pass"


def _diffusion(cases):
    return [case for case in cases if case["mode"] == "block_diffusion"]


# ---------------------------------------------------------------- case studies


def test_the_switch_is_off_by_default_in_all_three_scripts():
    assert compare.Study().no_kv_pass is False
    default = compare.parse_args([])
    assert default.no_kv_pass is False and "variants" in default.sweeps
    assert not any(case.get("skip_kv_pass") for case in compare._cases() if case["group"] != "sanity")
    assert compare.NO_KV_PASS_TAG == models.NO_KV_PASS_TAG == slides.NO_KV_PASS_TAG == TAG


def test_the_switch_drops_the_pass_from_every_core_case(tmp_path):
    study = compare.parse_args(["--no-kv-pass", "--results-dir", str(tmp_path / "out")])
    assert study.no_kv_pass is True
    # The variants sweep already runs both schedules, so it is left out.
    assert study.sweeps == ("core", "batch", "length", "grid")
    cases = compare._cases(study)
    plain = compare._cases(dataclasses.replace(study, no_kv_pass=False))
    assert len(cases) == len(plain)
    assert [(c["mode"], c["block_size"], c["rounds"], c["hbm_scale"]) for c in cases] == [
        (c["mode"], c["block_size"], c["rounds"], c["hbm_scale"]) for c in plain
    ]
    assert all(case["skip_kv_pass"] is True for case in _diffusion(cases))
    assert all("nokvpass" in case["slug"] for case in _diffusion(cases))
    assert len({case["slug"] for case in _diffusion(cases)}) == len(_diffusion(cases))
    assert not any(case.get("skip_kv_pass") for case in cases if case["mode"] == "autoregressive")


def test_the_switch_reaches_every_sweep_run_and_every_report(tmp_path, monkeypatch):
    run, _calls = _fake_run_case()
    monkeypatch.setattr(compare, "run_case", run)
    study = dataclasses.replace(
        compare.Study(), results_dir=tmp_path, run_root=tmp_path / "runs", no_kv_pass=True,
        grid_batches=(1, 16), grid_b_values=(8, 32), max_batch=2,
    )
    ctx = compare.load_context(study)
    grid = compare._run_grid_sweep(ctx)
    batch = compare._run_batch_sweep(ctx)
    assert _diffusion(run.seen) and all(case["skip_kv_pass"] is True for case in _diffusion(run.seen))
    assert all("nokvpass" in case["slug"] for case in _diffusion(run.seen))
    # R calls per block: 256 / 8 blocks of 4 calls.
    primary = [row for row in batch if row["block_size"] == 8]
    assert primary and all(row["model_calls"] == 32 * 4 and row["skip_kv_pass"] for row in primary)
    assert compare._primary_rows(study, batch) == primary

    compare._write_grid_report(ctx, grid)
    compare._write_batch_report(ctx, batch)
    for name in ("block_batch_grid.md", "batch_sweep.md"):
        report = (tmp_path / name).read_text(encoding="utf-8")
        assert report.splitlines()[0].endswith(f", {TAG}")
        assert f"**{TAG}**" in report and "`R + 1" not in report

    # The same sweep without the switch says R + 1 and carries no tag.
    plain = compare.load_context(dataclasses.replace(study, no_kv_pass=False, results_dir=tmp_path / "plain"))
    (tmp_path / "plain").mkdir()
    compare._write_batch_report(plain, compare._run_batch_sweep(plain))
    report = (tmp_path / "plain" / "batch_sweep.md").read_text(encoding="utf-8")
    assert TAG not in report and "`R + 1 = 5` calls per block" in report


def test_a_run_with_the_pass_cannot_slip_into_a_no_pass_study(tmp_path, monkeypatch):
    run, _calls = _fake_run_case()
    monkeypatch.setattr(compare, "run_case", run)
    ctx = compare.load_context(dataclasses.replace(compare.Study(), results_dir=tmp_path, no_kv_pass=True))
    case = {"mode": "block_diffusion", "block_size": 8, "rounds": 4, "batch": 1, "prompt_len": 512, "decode_len": 256}
    with pytest.raises(ValueError, match="with the K/V pass"):
        compare._run_case(ctx, case)
    assert compare._run_case(ctx, {**case, "skip_kv_pass": True})["skip_kv_pass"] is True
    assert compare._run_case(ctx, {**case, "mode": "autoregressive", "block_size": 1, "rounds": 1})


def test_a_no_pass_study_needs_its_own_results_dir_and_refuses_the_variants_sweep(tmp_path, capsys):
    with pytest.raises(SystemExit):
        compare.parse_args(["--no-kv-pass"])
    assert "pass --results-dir" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        compare.parse_args(["--no-kv-pass", "--results-dir", str(compare.RESULTS_DIR)])
    assert "holds the committed study" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        compare.parse_args(["--no-kv-pass", "--sweeps", "grid", "variants", "--results-dir", str(tmp_path / "x")])
    assert "variants sweep already runs with and without the K/V pass" in capsys.readouterr().err
    kept = compare.parse_args(["--no-kv-pass", "--sweeps", "grid", "--results-dir", str(tmp_path / "x")])
    assert kept.sweeps == ("grid",) and kept.results_dir == (tmp_path / "x").resolve()


def test_a_small_real_no_pass_study_end_to_end(tmp_path):
    study = compare.parse_args(
        [
            "--no-kv-pass", "--sweeps", "core", "--b-values", "8", "--r-values", "4", "--hbm-scales", "1",
            "--decode-len", "32", "--results-dir", str(tmp_path / "results"), "--run-root", str(tmp_path / "runs"),
        ]
    )
    compare.run_study(study)
    with (tmp_path / "results" / "comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_mode = {(row["mode"], row["block_size"]): row for row in rows}
    normal, identity, block = (
        by_mode[("autoregressive", "1")], by_mode[("block_diffusion", "1")], by_mode[("block_diffusion", "8")]
    )
    assert identity["skip_kv_pass"] == block["skip_kv_pass"] == "True"
    for key in IDENTITY_KEYS:
        assert float(identity[key]) == pytest.approx(float(normal[key]), rel=1e-9)
    # 32 tokens in blocks of 8, R = 4 calls each and no fifth call.
    assert int(block["model_calls"]) == 4 * 4
    assert int(block["position_passes"]) == 4 * 4 * 8
    report = (tmp_path / "results" / "comparison.md").read_text(encoding="utf-8")
    assert report.splitlines()[0].endswith(f", {TAG}") and "The calls column is `blocks × R`" in report
    assert (tmp_path / "results" / "b_sweep.png").stat().st_size > 0


# ---------------------------------------------------------------- model study


def _model_rows(skip_primary):
    rows = []
    for batch, skip in zip((1, 2), skip_primary):
        rows.append({"mode": "autoregressive", "block_size": 1, "skip_kv_pass": False, "batch": batch})
        rows.append({"mode": "block_diffusion", "block_size": 1, "skip_kv_pass": True, "batch": batch})
        rows.append({"mode": "block_diffusion", "block_size": models.PRIMARY_B, "skip_kv_pass": skip, "batch": batch})
    return rows


def test_model_study_reads_its_schedule_from_the_rows():
    assert models.study_drops_kv_pass(_model_rows((False, False))) is False
    assert models.study_drops_kv_pass(_model_rows((True, True))) is True
    with pytest.raises(SystemExit, match="mix runs with and without"):
        models.study_drops_kv_pass(_model_rows((True, False)))


def test_model_study_switch_runs_the_primary_schedule_without_the_pass(tmp_path, monkeypatch, capsys):
    seen = []

    def fake(hw, model, case, *, run_root):
        seen.append(dict(case))
        row = {key: 1.0 for key in IDENTITY_KEYS}
        row.update(total_s=2.0, peak_mem_gib=1.0, fits_hbm=True, batch=case["batch"])
        return row

    monkeypatch.setattr(models, "run_case", fake)
    models.run_model(None, None, "m", "M", "m.yaml", (1, 2), tmp_path, no_kv_pass=True)
    assert [case["skip_kv_pass"] for case in seen] == [False, True, True] * 2
    assert all("nokvpass" in case["slug"] for case in _diffusion(seen))
    seen.clear()
    models.run_model(None, None, "m", "M", "m.yaml", (1,), tmp_path)
    assert [case["skip_kv_pass"] for case in seen] == [False, True, False]

    with pytest.raises(SystemExit):
        models.main(["--no-kv-pass"])
    assert "pass another --results-dir" in capsys.readouterr().err


def test_model_study_rewrite_cannot_relabel_the_committed_study(capsys):
    with pytest.raises(SystemExit):
        models.main(["--rewrite", "--no-kv-pass"])
    assert "holds a study with the K/V pass; drop --no-kv-pass" in capsys.readouterr().err


# ---------------------------------------------------------------- the slides' sweep


def test_slides_sweep_switch_drops_the_pass_from_every_schedule():
    log = []
    rows = slides.run_prompt(_stub(64, log), 2048, batches=(1, 8), pairs=[(8, 2), (16, 4)], decode_len=128,
                             no_kv_pass=True)
    schedule_runs = [entry for entry in log if entry[0] == "block_diffusion" and entry[1] != 1]
    assert schedule_runs and all(entry[4] is True for entry in schedule_runs)
    assert slides.study_drops_kv_pass(rows) is True
    for row in rows:
        if row["role"] == "schedule":
            assert row["model_calls"] == math.ceil(128 / row["block_size"]) * row["diffusion_rounds"]

    log.clear()
    plain = slides.run_prompt(_stub(64, log), 2048, batches=(1,), pairs=[(8, 2)], decode_len=128)
    assert slides.study_drops_kv_pass(plain) is False
    with pytest.raises(SystemExit, match="mix runs with and without"):
        slides.study_drops_kv_pass([*rows, *plain])


def test_slides_sweep_no_pass_report_says_so_and_needs_its_own_results_dir(tmp_path, capsys):
    rows = slides.run_prompt(_stub(64, []), 2048, batches=(1, 8), pairs=[(8, 2), (16, 4)], decode_len=128,
                             no_kv_pass=True)
    slides.write_report(rows, tmp_path, requested=[1, 8], switched=[], decode_len=128)
    report = (tmp_path / "slides_sweep.md").read_text(encoding="utf-8")
    assert report.splitlines()[0].endswith(f", {TAG}")
    assert f"**{TAG}**" in report and "`R / b` calls per token" in report and "`R + 1` calls" not in report
    # The catch-up table counts R calls per block for each schedule, not R + 1.
    assert "| 2/8 |" in report and "| 4/16 |" in report
    assert "| 3/8 |" not in report and "| 5/16 |" not in report

    with pytest.raises(SystemExit, match="another --results-dir"):
        slides.main(["--no-kv-pass"])
    # A rewrite reads the schedule from the CSV: the flag has to agree with it.
    with pytest.raises(SystemExit):
        slides.main(["--rewrite", "--results-dir", str(tmp_path)])
    assert "holds a sweep without the K/V pass; add --no-kv-pass" in capsys.readouterr().err
    before = report
    slides.main(["--rewrite", "--no-kv-pass", "--results-dir", str(tmp_path), "--batches", "1", "8"])
    assert (tmp_path / "slides_sweep.md").read_text(encoding="utf-8") == before
