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

"""Planning checks for the normal-decode vs block-diffusion case studies.

These do not run the analytical timing model. Numerical rows come from
examples/block_diffusion_compare.py and examples/block_diffusion_eval.py.
"""

import copy
import csv
import dataclasses

import pytest

import examples.block_diffusion_sweep_plan as plan
import examples.block_diffusion_compare as compare
import examples.block_diffusion_eval as required
import examples.block_diffusion_plots as plots
from examples.block_diffusion_runner import IDENTITY_KEYS


def test_required_evaluation_is_the_one_projects_md_specifies():
    assert required.eval_points() == [(1, 128), (1, 256), (16, 128), (16, 256), (64, 128), (64, 256)]
    assert (required.PROMPT_LEN, required.BLOCK_SIZE, required.ROUNDS) == (512, 8, 4)
    assert required.HW_PATH.name == "a100_80GB_1gpu.yaml"
    assert required.MODEL_PATH.name == "Llama3.1-8B_inf.yaml"
    assert required.HW_PATH.parent.name == required.MODEL_PATH.parent.name == "course_project"
    # The case studies start from the same schedule and files.
    assert (plan.PRIMARY_B, plan.PRIMARY_R) == (required.BLOCK_SIZE, required.ROUNDS)
    assert (compare.HW_PATH, compare.MODEL_PATH) == (required.HW_PATH, required.MODEL_PATH)


def test_core_cases_cover_b_r_and_hbm_once_each():
    keys = [
        (case["mode"], case["block_size"], case["rounds"], case["hbm_scale"], case["group"])
        for case in compare._cases()
    ]
    assert keys[0] == ("autoregressive", 1, 1, 1.0, "baseline")
    assert keys[1] == ("block_diffusion", 1, 1, 1.0, "sanity")
    # The check against normal decode is the one case without the K/V pass.
    assert [case.get("skip_kv_pass", False) for case in compare._cases()] == [False, True] + [False] * 16
    assert ("block_diffusion", 64, 4, 1.0, "block_size") in keys
    assert ("block_diffusion", 8, 8, 1.0, "rounds") in keys
    assert ("autoregressive", 1, 1, 0.5, "hbm") in keys
    assert ("block_diffusion", 8, 4, 4.0, "hbm") in keys
    # Deduped: b=8,R=4 at HBM 1.0 is only stored once.
    assert keys.count(("block_diffusion", 8, 4, 1.0, "block_size")) == 1
    assert len(keys) == 18


def test_length_grid_varies_both_axes_and_block_divides_decode():
    points = plan.length_sweep_points()
    prompts = {prompt for prompt, _decode in points}
    decodes = {decode for _prompt, decode in points}
    assert prompts == {128, 512, 2048, 8192, 32768, 131072, 262144}
    assert decodes == {64, 256, 1024, 4096}
    assert len(points) == len(prompts) * len(decodes)
    assert all(decode % plan.PRIMARY_B == 0 for _prompt, decode in points)
    assert plan.PRIMARY_B == compare.PRIMARY_B == 8
    assert plan.length_sweep_points((100,), (8, 16)) == [(100, 8), (100, 16)]


def test_batch_ladder_keeps_powers_of_two_through_the_first_unfit_point():
    assert list(plan.iter_batch_sizes(max_batch=16)) == [1, 2, 4, 8, 16]
    selected = plan.batches_to_run(
        [(1, True), (2, True), (4, False), (8, True)]
    )
    assert selected == [1, 2, 4]
    assert plan.batches_to_run([(1, True), (2, True)]) == [1, 2]


def test_grid_defaults_cross_batches_with_block_sizes_that_divide_the_output():
    assert plan.GRID_BATCHES == (1, 4, 16, 32, 64, 128, 256)
    assert plan.GRID_B_VALUES == (8, 16, 32, 64, 128)
    study = compare.Study()
    assert (study.grid_batches, study.grid_b_values) == (plan.GRID_BATCHES, plan.GRID_B_VALUES)
    points = plan.grid_sweep_points()
    assert len(points) == len(plan.GRID_BATCHES) * len(plan.GRID_B_VALUES) == 35
    # Batch outermost, so each batch needs one normal-decode run.
    assert points[:6] == [(1, 8), (1, 16), (1, 32), (1, 64), (1, 128), (4, 8)]
    assert points[-1] == (256, 128)
    assert all(study.decode_len % block_size == 0 for _batch, block_size in points)
    # The grid includes the required schedule and the batches around its break-even.
    assert plan.PRIMARY_B in plan.GRID_B_VALUES
    assert {16, 64} <= set(plan.GRID_BATCHES)
    assert plan.grid_sweep_points((2, 2, 1), (8, 16, 8)) == [(2, 8), (2, 16), (1, 8), (1, 16)]


def test_grid_helpers_pick_the_best_fitting_block_per_batch():
    assert plan.speedup(6.0, 3.0) == 2.0
    assert plan.speedup(3.0, 6.0) == 0.5
    assert plan.speedup(3.0, 0.0) != plan.speedup(3.0, 0.0)  # nan, not a crash

    # Ahead or behind is judged at the two decimals the reports print.
    assert plan.speedup_verdict(1.06) == "ahead"
    assert plan.speedup_verdict(0.99) == "behind"
    assert plan.speedup_verdict(1.004) == plan.speedup_verdict(0.996) == "tie"

    assert plan.is_monotonic([1.9, 3.8, 6.7])
    assert plan.is_monotonic([0.9, 0.8, 0.8, 0.7])
    assert not plan.is_monotonic([1.54, 1.99, 1.79, 2.26])
    assert plan.is_monotonic([2.0]) and plan.is_monotonic([])

    def cell(batch, block_size, speedup, fits=True):
        return {"batch": batch, "block_size": block_size, "speedup": speedup, "fits_hbm": fits}

    cells = [
        cell(16, 8, 1.54), cell(16, 16, 1.99), cell(16, 32, 1.79), cell(16, 64, 2.26),
        cell(64, 8, 0.92), cell(64, 16, 1.06), cell(64, 32, 0.82), cell(64, 64, 0.99),
        # The fastest cell does not fit, so the best is the fastest that does.
        cell(128, 8, 0.80), cell(128, 16, 0.80), cell(128, 32, 0.95, fits=False),
        cell(512, 8, 0.72, fits=False),
    ]
    best = plan.best_block_by_batch(cells)
    assert list(best) == [16, 64, 128, 512]
    assert (best[16]["block_size"], best[64]["block_size"]) == (64, 16)
    # Equal speedups keep the first, which is the smaller block.
    assert best[128]["block_size"] == 8
    assert best[512] is None


def _fake_run_case(drift=0.0):
    """Stand-in for the timer: a call gets dearer with batch x b, so the best b shrinks as batch grows.

    A block-diffusion block is `rounds + 1` calls, `rounds` under `skip_kv_pass`,
    and `masked_only` halves the part of a call that grows with its width.
    Returns the function and the
    `(mode, batch, b, R)` of each call; `run.seen` has the full cases.
    """
    calls = []
    seen = []

    def run(hw, model, case, *, run_root):
        calls.append((case["mode"], case["batch"], case["block_size"], case["rounds"]))
        seen.append(dict(case))
        skip_kv_pass = bool(case.get("skip_kv_pass", False))
        masked_only = bool(case.get("masked_only", False))
        kv_pass = case["mode"] == "block_diffusion" and not skip_kv_pass
        per_call = 1.0 + (case["batch"] * case["block_size"] / 200.0) ** 2 * (0.5 if masked_only else 1.0)
        model_calls = case["decode_len"] // case["block_size"] * (case["rounds"] + kv_pass)
        decode_s = per_call * model_calls
        if case["mode"] == "block_diffusion" and case["block_size"] == 1:
            decode_s *= 1.0 + drift
        row = {key: 1.0 for key in IDENTITY_KEYS}
        row.update(
            case=case.get("slug", "core"), mode=case["mode"], block_size=case["block_size"],
            diffusion_rounds=case["rounds"], skip_kv_pass=skip_kv_pass, masked_only=masked_only,
            decode_attention_model=case.get("decode_attention_model", "extended"),
            hbm_scale=case.get("hbm_scale", 1.0), batch=case["batch"], prompt_len=case["prompt_len"],
            decode_len=case["decode_len"], model_calls=model_calls,
            decode_s=decode_s, total_s=1.0 + decode_s, tok_per_s=case["decode_len"] / decode_s,
            fits_hbm=case["batch"] < 64, label="fake",
        )
        return row

    run.seen = seen
    return run, calls


def _grid_study(tmp_path):
    return dataclasses.replace(
        compare.Study(), results_dir=tmp_path, run_root=tmp_path / "runs",
        grid_batches=(1, 16, 64), grid_b_values=(8, 32),
    )


def test_grid_sweep_runs_normal_decode_and_the_identity_once_per_batch(tmp_path, monkeypatch):
    run, calls = _fake_run_case()
    monkeypatch.setattr(compare, "run_case", run)
    ctx = compare.load_context(_grid_study(tmp_path))
    rows = compare._run_grid_sweep(ctx)
    assert calls == [
        (mode, batch, b, r)
        for batch in (1, 16, 64)
        for mode, b, r in (
            ("autoregressive", 1, 1), ("block_diffusion", 1, 1), ("block_diffusion", 8, 4), ("block_diffusion", 32, 4)
        )
    ]
    assert len(rows) == len(calls)
    for row in rows:
        normal = next(r for r in rows if r["mode"] == "autoregressive" and r["batch"] == row["batch"])
        assert row["speedup_total"] == normal["total_s"] / row["total_s"]
        assert row["identity_rel"] == 0.0
    assert all(row["speedup_total"] == 1.0 for row in rows if row["block_size"] == 1)

    drifted, _calls = _fake_run_case(drift=1e-3)
    monkeypatch.setattr(compare, "run_case", drifted)
    with pytest.raises(SystemExit, match="identity failed"):
        compare._run_grid_sweep(ctx)


def test_grid_report_and_heatmap_are_written_from_the_rows(tmp_path, monkeypatch):
    run, _calls = _fake_run_case()
    monkeypatch.setattr(compare, "run_case", run)
    ctx = compare.load_context(_grid_study(tmp_path))
    rows = compare._run_grid_sweep(ctx)
    cells = {(cell["batch"], cell["block_size"]): cell["speedup"] for cell in compare._grid_cells(ctx.study, rows)}
    assert list(cells) == [(1, 8), (1, 32), (16, 8), (16, 32), (64, 8), (64, 32)]
    # The fake model: b=32 is best at batch 1, b=8 at batch 16, and batch 64 does not fit.
    assert cells[(1, 32)] > cells[(1, 8)] > 1.0
    assert cells[(16, 8)] > cells[(16, 32)]

    compare._write_grid_report(ctx, rows)
    compare._plot_grid(ctx, rows)

    with (tmp_path / "block_batch_grid.csv").open(newline="", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == len(rows) == 12
    assert {"speedup_total", "model_calls", "fits_hbm", "identity_rel", "total_s", "peak_mem_gib"} <= set(written[0])
    assert "vs_ar" not in written[0]
    # Only the newer tables say how attention was priced; the older CSVs keep their columns.
    assert {row["decode_attention_model"] for row in written} == {"extended"}
    assert "decode_attention_model" in compare._VARIANT_FIELDS
    assert "decode_attention_model" not in compare._SWEEP_FIELDS

    report = (tmp_path / "block_batch_grid.md").read_text(encoding="utf-8")
    assert "| batch | b=8 | b=32 | best b | best speedup |" in report
    assert f"| 1 | {cells[(1, 8)]:.2f}× | **{cells[(1, 32)]:.2f}×** | 32 | {cells[(1, 32)]:.2f}× |" in report
    assert f"| 16 | **{cells[(16, 8)]:.2f}×** | {cells[(16, 32)]:.2f}× | 8 | {cells[(16, 8)]:.2f}× |" in report
    assert f"| 64 | {cells[(64, 8)]:.2f}× † | {cells[(64, 32)]:.2f}× † | none fits | n/a |" in report
    assert "it can still win at batch 1 and 16" in report
    assert "Nothing fits at batch 64." in report
    assert "`b=32` at batch 1; `b=8` at batch 16" in report
    assert "Peak memory exceeds the 80 GiB HBM in 2 of 6 cells, marked †." in report
    assert "on all 3 coordinates" in report
    assert (tmp_path / "block_batch_grid.png").read_bytes().startswith(b"\x89PNG")


# Llama-3.1-8B on the course A100 file: 32 heads over 8 KV heads (4 query rows per token),
# head_dim 128, 2-byte tensors, prompt 512, output 256.
_LLAMA_ATTENTION = dict(num_heads=32, kv_heads=8, head_dim=128, prompt_len=512, decode_len=256, precision_bytes=2.0)


def test_attention_switch_rule_needs_both_gemms_past_it_in_every_call():
    b_values = (8, 16, 32, 64, 128)
    assert plan.EXTENDED_GEMM_MIN_DIM == 128
    assert plan.past_attention_switch(b_values, **_LLAMA_ATTENTION) == [32, 64, 128]
    assert plan.past_attention_switch((31, 32, 32), **_LLAMA_ATTENTION) == [32]
    # Without grouped KV heads a token is one query row, so only b=128 is past it.
    assert plan.past_attention_switch(b_values, **{**_LLAMA_ATTENTION, "kv_heads": 32}) == [128]

    # A block is never wider than the output: decode 16 makes every call 16 tokens, 64 rows.
    assert plan.past_attention_switch((64,), **{**_LLAMA_ATTENTION, "decode_len": 16}) == []
    assert plan.past_attention_switch((64,), **{**_LLAMA_ATTENTION, "decode_len": 32}) == [64]
    # A shorter last block counts too: 48 + 16 tokens ends on a 64-row call.
    assert plan.past_attention_switch((48,), **{**_LLAMA_ATTENTION, "decode_len": 64}) == []
    assert plan.past_attention_switch((48,), **{**_LLAMA_ATTENTION, "decode_len": 96}) == [48]
    # Short context: prompt 32 + a 32-token block is 64 keys, so the score GEMM stays native
    # and only the output GEMM would cross. That is not the claim.
    assert plan.past_attention_switch((32,), **{**_LLAMA_ATTENTION, "prompt_len": 32, "decode_len": 64}) == []
    assert plan.past_attention_switch((32,), **{**_LLAMA_ATTENTION, "prompt_len": 96, "decode_len": 64}) == [32]
    # The output GEMM's other side is head_dim.
    assert plan.past_attention_switch(b_values, **{**_LLAMA_ATTENTION, "head_dim": 64}) == []
    # The extended roofline declines tensors that are not 2 bytes wide.
    assert plan.past_attention_switch(b_values, **{**_LLAMA_ATTENTION, "precision_bytes": 4.0}) == []
    assert plan.past_attention_switch(b_values, **{**_LLAMA_ATTENTION, "min_dim": 1024}) == []


def test_grid_names_the_columns_past_the_attention_roofline_switch(tmp_path, monkeypatch):
    b_values = (8, 16, 32, 64, 128)
    run, _calls = _fake_run_case()
    monkeypatch.setattr(compare, "run_case", run)
    study = dataclasses.replace(_grid_study(tmp_path), grid_batches=(1,), grid_b_values=b_values)
    ctx = compare.load_context(study)
    # The rule's inputs come from the configs and the study.
    attention = ctx.model.model_config.attention
    assert (attention.num_heads, attention.kv_heads) == (32, 8)
    assert ctx.model.model_config.hidden_dim // attention.num_heads == 128
    assert ctx.hw.sw_config.precision.activations == 2.0
    assert plots._grid_switch_columns(ctx) == [32, 64, 128]
    compare._write_grid_report(ctx, compare._run_grid_sweep(ctx))
    compare._plot_grid(ctx, compare._run_grid_sweep(ctx))
    report = (tmp_path / "block_batch_grid.md").read_text(encoding="utf-8")
    assert (
        "Columns `b=32`, `b=64` and `b=128` are past the point where the simulator prices decode attention "
        "with its extended GEMM roofline instead of its native one (128 query rows per KV-head slice; "
        "a token is 4 of them with 32 heads over 8 KV heads). "
        "`--attention-model native` prices the grid on the native roofline throughout."
    ) in report
    # Neither the report nor the plot says which way, or how far, the time moves.
    assert "steps" not in report and "steps" not in plots.GRID_SWITCH_FOOTNOTE
    assert plots.GRID_SWITCH_FOOTNOTE == (
        "* past the point where the simulator prices decode attention with its extended GEMM roofline "
        "instead of its native one"
    )

    def changed(**study_changes):
        return dataclasses.replace(ctx, study=dataclasses.replace(study, **study_changes))

    # Without grouped KV heads only b=128 is past the switch.
    plain = copy.deepcopy(ctx.model)
    plain.model_config.attention.kv_heads = plain.model_config.attention.num_heads
    plain_ctx = dataclasses.replace(ctx, model=plain)
    assert plots._grid_switch_columns(plain_ctx) == [128]
    assert compare._grid_switch_lines(plain_ctx)[0].startswith("Column `b=128` is past the point where")
    # A grid that stays below the switch says nothing about it.
    assert compare._grid_switch_lines(changed(grid_b_values=(8, 16))) == []

    # The reviewer's three cases, where extended and native price the same or only one GEMM crosses.
    # (a) Block wider than the output: decode 16 makes a b=64 call 16 tokens wide.
    assert plots._grid_switch_columns(changed(decode_len=16, grid_b_values=(64,))) == []
    # (b) Short context: prompt 32, decode 64, b=32.
    short = changed(prompt_len=32, decode_len=64, grid_b_values=(32,))
    assert plots._grid_switch_columns(short) == []
    assert compare._grid_switch_lines(short) == []
    # (c) 4-byte tensors: the extended roofline declines the GEMM.
    precision = dataclasses.replace(ctx.hw.sw_config.precision, tensor=4.0)
    wide_hw = dataclasses.replace(ctx.hw, sw_config=dataclasses.replace(ctx.hw.sw_config, precision=precision))
    wide = dataclasses.replace(ctx, hw=wide_hw)
    assert plots._grid_switch_columns(wide) == []
    assert compare._grid_switch_lines(wide) == []

    # Under native pricing there is nothing to point at.
    native = changed(attention_model="native")
    assert plots._grid_switch_columns(native) == []
    assert compare._grid_switch_lines(native) == []


def test_grid_wording_follows_the_printed_table():
    def cell(batch, block_size, speedup, fits=True):
        return {"batch": batch, "block_size": block_size, "speedup": speedup, "fits_hbm": fits}

    def uneven_line(cells):
        return [line for line in compare._grid_win_sentences(cells) if "goes up and down" in line]

    # Three cells that all print as 1.20× are not an up and down.
    flat = [cell(8, 8, 1.2012), cell(8, 16, 1.2049), cell(8, 32, 1.2001)]
    assert plan.shown_speedup(1.2049) == plan.shown_speedup(1.2001) == 1.2
    assert uneven_line(flat) == []
    # A real dip is still reported, at that batch only.
    dip = [cell(16, 8, 1.54), cell(16, 16, 1.99), cell(16, 32, 1.79), cell(16, 64, 2.26)]
    assert uneven_line(flat + dip) == [
        "At batch 16 the speedup goes up and down as `b` grows, so a larger block is not always the faster one."
    ]
    # A batch where nothing fits has no best block size and no claim about its shape.
    unfit = [cell(512, 8, 0.72, False), cell(512, 16, 0.80, False), cell(512, 32, 0.61, False)]
    lines = compare._grid_win_sentences(flat + unfit)
    assert "Nothing fits at batch 512." in lines
    assert uneven_line(flat + unfit) == []
    # A cell that does not fit cannot make the cells that do look uneven.
    assert uneven_line([cell(64, 8, 0.90), cell(64, 16, 1.10), cell(64, 32, 0.80, False)]) == []
    assert uneven_line([cell(64, 8, 0.90), cell(64, 16, 1.10), cell(64, 32, 0.80)]) != []


def test_a_changed_study_cannot_be_pointed_at_the_committed_results(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(compare.ROOT)
    committed = compare.RESULTS_DIR
    spellings = (
        "results/block_diffusion",
        "results/block_diffusion/",
        "./results/../results/block_diffusion",
        str(committed),
    )
    for spelling in spellings:
        for change in (["--batch", "8"], ["--attention-model", "native"], ["--grid-b-values", "8", "16"]):
            with pytest.raises(SystemExit):
                compare.parse_args([*change, "--results-dir", spelling])
            assert "another --results-dir" in capsys.readouterr().err
        # The default study may name its own directory, whole or as a subset of sweeps.
        assert compare.parse_args(["--results-dir", spelling]) == compare.Study()
        assert compare.parse_args(["--sweeps", "grid", "--results-dir", spelling]).results_dir == committed
    # A link to the committed directory is the committed directory.
    link = tmp_path / "link"
    link.symlink_to(committed, target_is_directory=True)
    with pytest.raises(SystemExit):
        compare.parse_args(["--batch", "8", "--results-dir", str(link)])
    # Any other directory is fine.
    assert compare.parse_args(["--batch", "8", "--results-dir", str(tmp_path / "other")]).batch == 8


def test_variants_plan_is_the_two_switches_alone_and_together():
    assert plan.VARIANT_BATCHES == (1, 16, 64)
    assert set(plan.VARIANT_BATCHES) == {batch for batch, _output in required.eval_points()}
    # (name, skip_kv_pass, masked_only). The baseline keeps the K/V pass.
    assert plan.SCHEDULE_VARIANTS == (
        ("baseline", False, False),
        ("no K/V pass", True, False),
        ("masked only", False, True),
        ("masked only + no K/V pass", True, True),
    )
    assert compare.Study().variant_batches == plan.VARIANT_BATCHES
    points = plan.variant_sweep_points()
    assert len(points) == 12
    assert points[:5] == [
        (1, "baseline", False, False),
        (1, "no K/V pass", True, False),
        (1, "masked only", False, True),
        (1, "masked only + no K/V pass", True, True),
        (16, "baseline", False, False),
    ]
    assert [batch for batch, name, *_flags in plan.variant_sweep_points((4, 4, 2)) if name == "baseline"] == [4, 2]


def _variants_study(tmp_path):
    return dataclasses.replace(
        compare.Study(), results_dir=tmp_path, run_root=tmp_path / "runs", variant_batches=(1, 16, 32, 64),
    )


def test_variants_sweep_runs_each_switch_combination_after_the_identity(tmp_path, monkeypatch):
    run, calls = _fake_run_case()
    monkeypatch.setattr(compare, "run_case", run)
    ctx = compare.load_context(_variants_study(tmp_path))
    rows = compare._run_variants_sweep(ctx)
    per_batch = [
        ("autoregressive", 1, 1, False, False),
        # The identity run is one call per token: b=1, R=1 and no K/V pass.
        ("block_diffusion", 1, 1, True, False),
        ("block_diffusion", 8, 4, False, False),
        ("block_diffusion", 8, 4, True, False),
        ("block_diffusion", 8, 4, False, True),
        ("block_diffusion", 8, 4, True, True),
    ]
    assert [
        (case["batch"], case["mode"], case["block_size"], case["rounds"],
         case.get("skip_kv_pass", False), case.get("masked_only", False))
        for case in run.seen
    ] == [(batch, *schedule) for batch in (1, 16, 32, 64) for schedule in per_batch]
    # Every run has its own name, so its logs do not land on another run's.
    slugs = [case["slug"] for case in run.seen]
    assert len(set(slugs)) == len(slugs) == 24
    assert slugs[2:6] == [
        "variants_block_diffusion_b8_r4_batch1_p512_d256",
        "variants_block_diffusion_b8_r4_nokvpass_batch1_p512_d256",
        "variants_block_diffusion_b8_r4_maskedonly_batch1_p512_d256",
        "variants_block_diffusion_b8_r4_nokvpass_maskedonly_batch1_p512_d256",
    ]
    assert slugs[1] == "variants_block_diffusion_b1_r1_nokvpass_batch1_p512_d256"
    assert all(row["identity_rel"] == 0.0 for row in rows)
    for row in rows:
        normal = next(r for r in rows if r["mode"] == "autoregressive" and r["batch"] == row["batch"])
        assert row["speedup_total"] == normal["total_s"] / row["total_s"]

    drifted, _calls = _fake_run_case(drift=1e-3)
    monkeypatch.setattr(compare, "run_case", drifted)
    with pytest.raises(SystemExit, match="identity failed"):
        compare._run_variants_sweep(ctx)


def test_variants_report_is_written_from_the_rows(tmp_path, monkeypatch):
    run, _calls = _fake_run_case()
    monkeypatch.setattr(compare, "run_case", run)
    ctx = compare.load_context(_variants_study(tmp_path))
    rows = compare._run_variants_sweep(ctx)
    compare._write_variants_report(ctx, rows)

    with (tmp_path / "schedule_variants.csv").open(newline="", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == len(rows) == 24
    assert {
        "skip_kv_pass", "masked_only", "decode_attention_model", "model_calls", "speedup_total", "ttft_s",
        "position_passes", "decode_flops",
        "total_s", "decode_s", "prefill_s", "peak_mem_gib", "identity_rel", "fits_hbm",
    } <= set(written[0])
    assert [(row["skip_kv_pass"], row["masked_only"]) for row in written[2:6]] == [
        ("False", "False"), ("True", "False"), ("False", "True"), ("True", "True")
    ]

    table = compare._variant_rows(ctx.study, rows)
    assert list(table) == [1, 16, 32, 64]
    at16 = table[16]["variants"]
    assert list(at16) == ["baseline", "no K/V pass", "masked only", "masked only + no K/V pass"]
    report = (tmp_path / "schedule_variants.md").read_text(encoding="utf-8")
    assert (
        "| batch | normal s | baseline calls | baseline s | baseline speedup | no K/V pass calls | no K/V pass s | "
        "no K/V pass speedup | masked only calls | masked only s | masked only speedup | "
        "masked only + no K/V pass calls | masked only + no K/V pass s | masked only + no K/V pass speedup |"
    ) in report
    row16 = " | ".join(
        f"{row['model_calls']} | {row['total_s']:.4f} | {row['speedup_total']:.2f}×" for row in at16.values()
    )
    assert f"| 16 | {table[16]['normal']['total_s']:.4f} | {row16} |" in report
    assert "| 64 | " in report and "× † |" in report
    # The lead is counted from the rows: what each switch does to calls, and where each variant wins.
    assert (
        "Decode calls for 256 tokens, at every batch: baseline 160; no K/V pass 128 (32 fewer, one per block); "
        "masked only 160 (the same); masked only + no K/V pass 128 (32 fewer, one per block)."
    ) in report
    assert "Baseline: ahead of normal decode at batch 1 and 16, behind at batch 32, does not fit at batch 64." in report
    assert "No K/V pass: ahead of normal decode at batch 1 and 16, behind at batch 32" in report
    assert "Masked only: ahead of normal decode at batch 1 and 16, behind at batch 32, does not fit at batch 64." in report
    assert "Masked only + no K/V pass: ahead of normal decode at batch 1, 16 and 32, does not fit at batch 64." in report
    # The baseline is said to carry the K/V pass, and the switch is said to remove it.
    assert "one more full-width call that saves the block's keys and values" in report
    assert "`skip_kv_pass` drops that call" in report
    ratios = " / ".join(
        f"{table[batch]['variants']['masked only']['total_s'] / table[batch]['variants']['baseline']['total_s']:.2f}×"
        for batch in table
    )
    assert "at batch 1 / 16 / 32 / 64: " in report and f"masked only {ratios}" in report
    assert "Peak memory exceeds the 80 GiB HBM at batch 64, marked †." in report
    assert "on all 4 coordinates" in report
    assert "| batch | normal | baseline | no K/V pass | masked only | masked only + no K/V pass |" in report


def _small_study(tmp_path, **changes):
    """Every sweep, cut down to a handful of runs for the fake timer."""
    return dataclasses.replace(
        compare.Study(), results_dir=tmp_path, run_root=tmp_path / "runs",
        b_values=(8, 16), r_values=(4,), hbm_scales=(1.0, 2.0), prompts=(128,), decodes=(64,), max_batch=2,
        grid_batches=(1,), grid_b_values=(8, 32), variant_batches=(1,), **changes,
    )


_REPORTS = ("comparison.md", "batch_sweep.md", "length_sweep.md", "block_batch_grid.md", "schedule_variants.md")
_NATIVE_LINE = "Decode attention is priced on the native roofline (`--attention-model native`)."


def test_attention_model_reaches_every_run_and_every_report(tmp_path, monkeypatch, capsys):
    assert compare.Study().attention_model == "extended"
    with pytest.raises(SystemExit):
        compare.parse_args(["--attention-model", "native"])
    assert "--results-dir" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        compare.parse_args(["--attention-model", "flash", "--results-dir", str(tmp_path / "bad")])
    parsed = compare.parse_args(["--attention-model", "native", "--results-dir", str(tmp_path / "native")])
    assert parsed.attention_model == "native"
    assert dataclasses.replace(
        parsed, attention_model="extended", results_dir=compare.RESULTS_DIR, run_root=compare.RUN_ROOT
    ) == compare.Study()
    assert compare.parse_args(["--attention-model", "extended"]) == compare.Study()

    monkeypatch.chdir(compare.ROOT)
    native_dir, extended_dir = tmp_path / "native", tmp_path / "extended"
    run, calls = _fake_run_case()
    monkeypatch.setattr(compare, "run_case", run)
    compare.run_study(_small_study(native_dir, attention_model="native"))
    assert len(calls) == 6 + 2 * 3 + 3 + 4 + 6
    assert {case["decode_attention_model"] for case in run.seen} == {"native"}
    for name in _REPORTS:
        assert (native_dir / name).read_text(encoding="utf-8").count(_NATIVE_LINE) == 1, name
    assert "extended GEMM roofline" not in (native_dir / "block_batch_grid.md").read_text(encoding="utf-8")

    run, calls = _fake_run_case()
    monkeypatch.setattr(compare, "run_case", run)
    compare.run_study(_small_study(extended_dir))
    assert {case["decode_attention_model"] for case in run.seen} == {"extended"}
    for name in _REPORTS:
        assert "Decode attention is priced on" not in (extended_dir / name).read_text(encoding="utf-8"), name
    assert "extended GEMM roofline" in (extended_dir / "block_batch_grid.md").read_text(encoding="utf-8")
    # Same runs either way: the flag changes how a run is priced, not which runs there are.
    assert [name.name for name in sorted(native_dir.iterdir())] == [name.name for name in sorted(extended_dir.iterdir())]


def test_plots_moved_out_but_stay_importable_from_the_compare_module():
    for name in ("_plots", "_plot_batch", "_plot_length", "_plot_grid"):
        assert getattr(compare, name) is getattr(plots, name)
    # The heatmap scale: blue is faster, orange is slower, grey is a tie, text is ink.
    assert (plots.FASTER_COLOR, plots.TIE_COLOR, plots.SLOWER_COLOR, plots.INK) == (
        "#2a78d6", "#f0efec", "#eb6834", "#0b0b0b",
    )


def test_identity_and_win_classifiers():
    ar = {"tok_per_s": 10.0, "decode_s": 2.0, "peak_mem_gib": 15.0}
    same = {"tok_per_s": 10.0, "decode_s": 2.0, "peak_mem_gib": 15.0}
    drifted = {"tok_per_s": 10.0, "decode_s": 2.0 + 1e-3, "peak_mem_gib": 15.0}
    assert plan.max_rel_error(ar, same, ("tok_per_s", "decode_s", "peak_mem_gib")) == 0.0
    assert plan.max_rel_error(ar, drifted, ("tok_per_s", "decode_s", "peak_mem_gib")) > plan.SANITY_RTOL

    series = [
        {"name": "b1", "vs_ar": 4.0, "fits_hbm": True},
        {"name": "b64", "vs_ar": 1.1, "fits_hbm": True},
        {"name": "b128", "vs_ar": 0.8, "fits_hbm": True},
        {"name": "b512", "vs_ar": 0.5, "fits_hbm": False},
    ]
    report = plan.classify_win(series)
    assert report["last_win"]["name"] == "b64"
    assert report["first_loss"]["name"] == "b128"
    assert report["first_unfit"]["name"] == "b512"

    still_winning = [
        {"name": "p128", "vs_ar": 3.9, "fits_hbm": True},
        {"name": "p262144", "vs_ar": 2.2, "fits_hbm": False},
    ]
    length_report = plan.classify_win(still_winning)
    assert length_report["last_win"]["name"] == "p128"
    assert length_report["first_loss"] is None
    assert length_report["first_unfit"]["name"] == "p262144"


def test_default_study_describes_the_course_configs():
    ctx = compare.load_context(compare.Study())
    assert ctx.facts.model_label == "Llama-3.1-8B"
    assert ctx.facts.hardware_label == "A100"
    assert ctx.facts.hardware_file == "a100_80GB_1gpu.yaml"
    assert ctx.facts.backend == "analytical"
    assert ctx.facts.hbm_gib == "80"
    assert ctx.facts.hbm_bandwidth == "1986 GB/s"
    assert ctx.facts.shape == (
        "`hidden=4096`, `layers=32`, `heads=32`, `kv_heads=8`, `intermediate=14336`, `vocab=128256`"
    )
    # One GPU, exactly as the hardware file describes it.
    assert (ctx.hw.sch_config.tp, ctx.hw.sch_config.pp, ctx.hw.sch_config.inference.replica_count) == (1, 1, 1)


def test_command_line_defaults_are_the_committed_study():
    assert compare.parse_args([]) == compare.Study()
    assert compare.SWEEPS == compare.Study().sweeps == ("core", "batch", "length", "grid", "variants")
    subset = compare.parse_args(["--sweeps", "length", "core"])
    assert subset.sweeps == ("core", "length")
    assert dataclasses.replace(subset, sweeps=compare.SWEEPS) == compare.Study()
    grid_only = compare.parse_args(["--sweeps", "grid"])
    assert grid_only.sweeps == ("grid",)
    assert dataclasses.replace(grid_only, sweeps=compare.SWEEPS) == compare.Study()
    assert grid_only.results_dir == compare.RESULTS_DIR
    assert compare.parse_args(["--sweeps", "grid", "batch"]).sweeps == ("batch", "grid")
    variants_only = compare.parse_args(["--sweeps", "variants"])
    assert variants_only.sweeps == ("variants",)
    assert dataclasses.replace(variants_only, sweeps=compare.SWEEPS) == compare.Study()
    with pytest.raises(SystemExit):
        compare.parse_args(["--sweeps", "gpu"])


def test_other_studies_must_name_their_own_results_dir(tmp_path, capsys):
    with pytest.raises(SystemExit):
        compare.parse_args(["--batch", "8"])
    assert "--results-dir" in capsys.readouterr().err

    study = compare.parse_args(
        [
            "--batch", "8",
            "--block-size", "32",
            "--rounds", "8",
            "--b-values", "8", "32",
            "--hbm-scales", "1", "2",
            "--hardware-config", "configs/hardware-config/course_project/H100_SXM5_80GB.yaml",
            "--results-dir", str(tmp_path / "h100_study"),
        ]
    )
    assert (study.batch, study.primary_b, study.primary_r) == (8, 32, 8)
    assert study.b_values == (8, 32)
    assert study.hbm_scales == (1.0, 2.0)
    assert study.hardware_config.name == "H100_SXM5_80GB.yaml"
    assert study.results_dir == tmp_path / "h100_study"
    assert study.run_root == compare.ROOT / "output" / "h100_study"
    assert study.results_dir != compare.RESULTS_DIR
    assert compare.load_context(study).facts.hardware_label == "H100"

    # The grid is part of the study: changing it also needs a results dir.
    with pytest.raises(SystemExit):
        compare.parse_args(["--grid-batches", "1", "8"])
    with pytest.raises(SystemExit):
        compare.parse_args(["--grid-b-values", "16", "32"])
    assert "--results-dir" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        compare.parse_args(["--grid-b-values", "0", "--results-dir", str(tmp_path / "bad")])
    grid_study = compare.parse_args(
        [
            "--sweeps", "grid",
            "--grid-batches", "1", "8",
            "--grid-b-values", "16", "32",
            "--results-dir", str(tmp_path / "grid_study"),
        ]
    )
    assert grid_study.grid_batches == (1, 8)
    assert grid_study.grid_b_values == (16, 32)
    assert grid_study.sweeps == ("grid",)
    assert plan.grid_sweep_points(grid_study.grid_batches, grid_study.grid_b_values) == [
        (1, 16), (1, 32), (8, 16), (8, 32)
    ]
    with pytest.raises(SystemExit):
        compare.parse_args(["--variant-batches", "1", "8"])
    variant_study = compare.parse_args(
        ["--sweeps", "variants", "--variant-batches", "2", "8", "--results-dir", str(tmp_path / "variant_study")]
    )
    assert variant_study.variant_batches == (2, 8)
    assert (study.variant_batches, study.attention_model) == (plan.VARIANT_BATCHES, "extended")
    # Flags that are not given keep the committed grid.
    assert (study.grid_batches, study.grid_b_values) == (plan.GRID_BATCHES, plan.GRID_B_VALUES)

    keys = [(case["mode"], case["block_size"], case["rounds"], case["hbm_scale"]) for case in compare._cases(study)]
    assert ("block_diffusion", 32, 8, 2.0) in keys
    assert ("block_diffusion", 8, 8, 1.0) in keys
    assert ("block_diffusion", 8, 4, 1.0) not in keys
