"""The class slides' block size and round sweep (examples/block_diffusion_slides_sweep.py)."""

from __future__ import annotations

import csv
import math

import pytest

from examples import block_diffusion_slides_sweep as sweep
from examples.block_diffusion_runner import IDENTITY_KEYS


def test_schedules_are_the_slides_pairs_with_r_below_b():
    pairs = sweep.schedules()
    assert pairs == [(4, 2), (8, 2), (8, 4), (16, 2), (16, 4), (16, 8), (32, 2), (32, 4), (32, 8)]
    assert all(rounds < block_size for block_size, rounds in pairs)
    assert sweep.schedules((4, 4, 2), (2, 4)) == [(4, 2)]
    assert sweep.schedules((2,), (2, 4, 8)) == []


def test_powers_of_two_between_are_strict_and_largest_first():
    assert sweep.powers_of_two_between(8, 32) == [16]
    assert sweep.powers_of_two_between(1, 8) == [4, 2]
    assert sweep.powers_of_two_between(32, 64) == []
    assert sweep.powers_of_two_between(0, 4) == [2, 1]


def _stub(fits_up_to: int, log: list):
    """A runner whose memory fits through ``fits_up_to`` and whose time follows the call count."""

    def run(case: dict) -> dict:
        log.append((case["mode"], case["block_size"], case["rounds"], case["batch"], bool(case.get("skip_kv_pass"))))
        block, rounds, batch, out = case["block_size"], case["rounds"], case["batch"], case["decode_len"]
        per_block = rounds + (0 if case.get("skip_kv_pass") or case["mode"] == "autoregressive" else 1)
        calls = math.ceil(out / block) * per_block
        decode = calls * 0.01 * (1 + 0.02 * batch * block)
        row = {key: 1.0 for key in IDENTITY_KEYS}
        row.update(
            case=case["slug"], mode=case["mode"], block_size=block, diffusion_rounds=rounds,
            skip_kv_pass=bool(case.get("skip_kv_pass")), batch=batch, prompt_len=case["prompt_len"], decode_len=out,
            model_calls=calls, position_passes=calls * block * batch, decode_flops=float(calls * block * batch),
            prefill_s=0.5, decode_s=decode, total_s=0.5 + decode, ttft_s=0.5, tok_per_s=out * batch / decode,
            peak_mem_gib=10.0 * batch, prefill_peak_gib=10.0 * batch, decode_peak_gib=9.0 * batch,
            fits_hbm=batch <= fits_up_to, label="stub",
        )
        return row

    return run


def test_a_batch_that_does_not_fit_stops_the_list_and_the_largest_fitting_power_of_two_is_added():
    log: list = []
    rows = sweep.run_prompt(_stub(20, log), 8192, (1, 8, 32, 64), [(4, 2), (8, 4)], 16)
    normal = [(row["batch"], row["fits_hbm"], row["requested_batch"]) for row in rows if row["role"] == "normal"]
    # 1 and 8 fit, 32 does not, 64 is never tried, and 16 is the power of two that takes their place.
    assert normal == [(1, True, True), (8, True, True), (32, False, True), (16, True, False)]
    assert not any(entry[3] == 64 for entry in log)
    scheduled = sorted({row["batch"] for row in rows if row["role"] == "schedule"})
    assert scheduled == [1, 8, 16]
    assert not any(row["batch"] == 32 and row["role"] != "normal" for row in rows)
    for batch in scheduled:
        mine = [row for row in rows if row["batch"] == batch]
        assert [row["role"] for row in mine] == ["normal", "identity", "schedule", "schedule"]
        assert mine[1]["skip_kv_pass"] and mine[1]["block_size"] == 1
    block = next(row for row in rows if row["role"] == "schedule" and row["block_size"] == 8 and row["batch"] == 1)
    assert block["model_calls"] == math.ceil(16 / 8) * (4 + 1)
    ar = next(row for row in rows if row["role"] == "normal" and row["batch"] == 1)
    assert block["speedup_total"] == pytest.approx(ar["total_s"] / block["total_s"])
    assert block["speedup_decode"] == pytest.approx(ar["decode_s"] / block["decode_s"])


def test_no_extra_batch_when_every_batch_fits_or_none_lies_between():
    rows = sweep.run_prompt(_stub(1000, []), 2048, (1, 8), [(4, 2)], 8)
    assert [row["batch"] for row in rows if row["role"] == "normal"] == [1, 8]
    assert all(row["requested_batch"] for row in rows)
    rows = sweep.run_prompt(_stub(1, []), 2048, (1, 2), [(4, 2)], 8)
    assert [(row["batch"], row["fits_hbm"]) for row in rows if row["role"] == "normal"] == [(1, True), (2, False)]
    # Probes that do not fit are kept, and the search stops at the first that fits.
    rows = sweep.run_prompt(_stub(2, []), 32768, (1, 16), [(4, 2)], 8)
    assert [(row["batch"], row["fits_hbm"]) for row in rows if row["role"] == "normal"] == [
        (1, True), (16, False), (8, False), (4, False), (2, True),
    ]


def test_an_identity_run_that_differs_from_normal_decode_stops_the_sweep():
    good = _stub(100, [])

    def bad(case: dict) -> dict:
        row = good(case)
        if case["mode"] == "block_diffusion" and case["block_size"] == 1:
            row["decode_s"] *= 1.001
        return row

    with pytest.raises(SystemExit, match="did not match normal decode"):
        sweep.run_prompt(bad, 2048, (1,), [(4, 2)], 8)


def test_catch_up_is_judged_on_the_two_printed_decimals():
    assert sweep.catch_up([(1, 1.58), (8, 1.2), (32, 0.97)])["text"] == (
        "ahead through batch 8; normal decode is ahead at batch 32"
    )
    always = sweep.catch_up([(1, 1.5), (8, 1.004999)])
    assert always["ahead"] == [1] and always["tie"] == [8]
    assert always["text"] == "ahead through batch 1; normal decode ties it at batch 8"
    assert sweep.catch_up([(1, 3.0), (64, 1.01)])["text"] == (
        "ahead at every batch run (through 64); normal decode does not catch up"
    )
    assert sweep.catch_up([(1, 0.8), (8, 0.7)])["text"] == "never ahead"
    assert sweep.catch_up([(1, 1.0), (8, 0.7)])["text"] == "never ahead (a tie at batch 1)"
    mixed = sweep.catch_up([(1, 0.9), (8, 1.1), (32, 0.8)])
    assert mixed["text"] == "ahead at batch 8; not ahead at batch 1 and 32"
    assert sweep.catch_up([])["text"] == "not run"


def test_a_small_real_sweep_end_to_end(tmp_path):
    written = sweep.run_study(
        prompts=(64,), batches=(1, 2), b_values=(4, 8), r_values=(2, 4), decode_len=12,
        results_dir=tmp_path / "results", run_root=tmp_path / "runs",
    )
    assert [path.name for path in written] == [
        "slides_sweep.csv", "slides_sweep.md", "slides_sweep_latency.png", "slides_sweep_tokens.png",
        "slides_sweep_memory.png",
    ]
    assert all(path.is_file() and path.stat().st_size > 0 for path in written)
    rows = sweep.load_results(tmp_path / "results")
    with (tmp_path / "results" / "slides_sweep.csv").open(newline="", encoding="utf-8") as handle:
        assert csv.DictReader(handle).fieldnames == sweep.FIELDS
    assert {(row["block_size"], row["diffusion_rounds"]) for row in rows if row["role"] == "schedule"} == {
        (4, 2), (8, 2), (8, 4),
    }
    for row in rows:
        if row["role"] == "normal":
            assert row["model_calls"] == 12 and row["identity_rel"] == 0.0
        elif row["role"] == "identity":
            assert row["model_calls"] == 12 and row["skip_kv_pass"]
        else:
            # ceil(12 / b) blocks of R + 1 calls; b = 8 has a shorter last block.
            assert row["model_calls"] == math.ceil(12 / row["block_size"]) * (row["diffusion_rounds"] + 1)
            assert not row["skip_kv_pass"]
    for batch in (1, 2):
        ar = next(row for row in rows if row["role"] == "normal" and row["batch"] == batch)
        identity = next(row for row in rows if row["role"] == "identity" and row["batch"] == batch)
        for key in IDENTITY_KEYS:
            assert identity[key] == pytest.approx(ar[key], rel=1e-9)
    text = (tmp_path / "results" / "slides_sweep.md").read_text(encoding="utf-8")
    assert "## Prompt 64" in text and "`b=8`, `R=4`" in text and "reproduced normal decode at all 2 workloads" in text

    # --rewrite rebuilds the same report from the CSV alone.
    before = (tmp_path / "results" / "slides_sweep.md").read_text(encoding="utf-8")
    sweep.main(["--rewrite", "--results-dir", str(tmp_path / "results"), "--batches", "1", "2"])
    assert (tmp_path / "results" / "slides_sweep.md").read_text(encoding="utf-8") == before


def test_a_non_default_sweep_must_name_its_own_results_dir():
    with pytest.raises(SystemExit, match="another --results-dir"):
        sweep.main(["--prompts", "64"])
