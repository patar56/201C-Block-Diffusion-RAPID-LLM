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

"""The model study: which files it runs, its helpers, and its committed numbers.

The last test re-runs committed rows of results/block_diffusion_models through
the analytical timer for the three model kinds no other test covers (MLA,
multi-head attention, mixture of experts).
"""

import csv

import pytest

import config
import examples.block_diffusion_model_study as study
from examples.block_diffusion_runner import IDENTITY_KEYS, run_case

RTOL = 1e-9
# Batch 16 of the model kinds the Llama-based tests never touch.
_PINNED_MODELS = ("minicpm3_4b", "llama2_13b", "qwen3_30b_a3b")
_PINNED_BATCH = 16


def test_models_are_files_in_the_repository_smallest_first():
    slugs = [slug for slug, _label, _path in study.MODELS]
    assert len(set(slugs)) == len(slugs)
    for _slug, _label, path in study.MODELS:
        assert (study.ROOT / path).is_file(), path
    # The required model is in the line-up, from the course's own file.
    assert ("llama3_1_8b", "Llama-3.1-8B", "configs/model-config/course_project/Llama3.1-8B_inf.yaml") in study.MODELS
    assert (study.PRIMARY_B, study.PRIMARY_R) == (8, 4)
    assert (study.PROMPT_LEN, study.DECODE_LEN) == (512, 256)
    assert study.BREAKDOWN_BATCH in study.BATCHES
    assert study.HW_PATH.name == "a100_80GB_1gpu.yaml"


def test_architecture_names_the_attention_and_feed_forward_kind():
    described = {
        slug: study.architecture(config.parse_config(str(study.ROOT / path), config_type="LLM").model_config)
        for slug, _label, path in study.MODELS
    }
    assert described["llama3_1_8b"] == "dense; GQA, 8 KV heads"
    assert described["mimo_7b"] == "dense; GQA, 8 KV heads"
    assert described["llama2_13b"] == "dense; MHA, 40 KV heads"
    assert described["minicpm3_4b"] == "dense; MLA"
    assert described["qwen3_30b_a3b"] == "MoE, 128 experts, top 8; GQA, 4 KV heads"
    assert described["llama3_1_70b"] == "dense; GQA, 8 KV heads"


def test_break_even_is_read_off_the_printed_speedups():
    assert study.break_even([(1, 1.58), (16, 1.28), (32, 0.97), (64, 0.77), (128, 0.68)]) == (16, 32)
    # Never behind in the range.
    assert study.break_even([(1, 1.99), (64, 1.87), (256, 1.60)]) == (256, None)
    # A printed 1.00x is a tie: neither ahead nor behind.
    assert study.break_even([(1, 1.5), (2, 1.004), (4, 0.996), (8, 0.9)]) == (1, 8)
    assert study.break_even([(1, 0.9)]) == (None, 1)


def test_one_small_model_runs_end_to_end(tmp_path):
    results_dir = tmp_path / "results"
    study.main(
        [
            "--models", "minicpm3_4b",
            "--batches", "1",
            "--results-dir", str(results_dir),
            "--run-root", str(tmp_path / "runs"),
        ]
    )
    with (results_dir / "model_study.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["mode"] for row in rows] == ["autoregressive", "block_diffusion", "block_diffusion"]
    assert {row["model"] for row in rows} == {"minicpm3_4b"}
    normal, identity, diffusion = rows
    # The identity run is b=1, R=1 without the K/V pass; the study's schedule keeps the pass.
    assert (normal["skip_kv_pass"], identity["skip_kv_pass"], diffusion["skip_kv_pass"]) == ("False", "True", "False")
    assert float(identity["total_s"]) == float(normal["total_s"])
    assert float(identity["decode_flops"]) == float(normal["decode_flops"])
    # 32 blocks of 8 tokens, R + 1 = 5 calls each.
    assert (int(normal["model_calls"]), int(diffusion["model_calls"])) == (256, 160)
    assert (int(normal["position_passes"]), int(diffusion["position_passes"])) == (256, 1280)
    assert float(diffusion["decode_flops"]) > 4.9 * float(normal["decode_flops"])
    assert float(diffusion["speedup_total"]) == pytest.approx(float(normal["total_s"]) / float(diffusion["total_s"]))
    report = (results_dir / "model_study.md").read_text(encoding="utf-8")
    assert "| MiniCPM3-4B | dense; MLA | 62 |" in report
    assert "`R + 1 = 5` calls per block" in report
    assert "`(R + 1) / b` = 5/8 of the calls" in report
    assert (results_dir / "model_study.png").stat().st_size > 0


# The same study without the K/V pass (--no-kv-pass): the multi-head-attention
# model at the batch where the two schedules disagree on whether it is ahead.
_NO_KV_PASS_DIR = study.RESULTS_DIR.parent / "block_diffusion_no_kv_pass_models"
_NO_KV_PASS_PINNED = (("llama2_13b", 64),)


def _pinned_rows() -> list:
    params = []
    sources = [(study.RESULTS_DIR, [(model, _PINNED_BATCH) for model in _PINNED_MODELS])]
    sources.append((_NO_KV_PASS_DIR, list(_NO_KV_PASS_PINNED)))
    for directory, points in sources:
        with (directory / "model_study.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        params += [
            pytest.param(row, id=f"{directory.name}:{row['case']}")
            for row in rows
            if (row["model"], int(row["batch"])) in points
            and not (row["mode"] == "block_diffusion" and row["block_size"] == "1")
        ]
    return params


@pytest.fixture(scope="module")
def hardware():
    return config.parse_config(str(study.HW_PATH), config_type="hardware")


@pytest.mark.parametrize("committed", _pinned_rows())
def test_committed_model_study_row_is_reproduced(committed, hardware, tmp_path):
    assert "skip_kv_pass" in committed, (
        "model_study.csv predates the K/V pass becoming part of every block; regenerate it "
        "(examples/block_diffusion_model_study.py)"
    )
    model = config.parse_config(str(study.ROOT / committed["model_config"]), config_type="LLM")
    row = run_case(
        hardware,
        model,
        {
            "mode": committed["mode"],
            "block_size": int(committed["block_size"]),
            "rounds": int(committed["diffusion_rounds"]),
            "skip_kv_pass": committed["skip_kv_pass"],
            "batch": int(committed["batch"]),
            "prompt_len": int(committed["prompt_len"]),
            "decode_len": int(committed["decode_len"]),
            "slug": committed["case"],
        },
        run_root=tmp_path,
    )
    assert str(row["skip_kv_pass"]) == committed["skip_kv_pass"]
    for key in IDENTITY_KEYS:
        assert row[key] == pytest.approx(float(committed[key]), rel=RTOL), key
    assert str(row["fits_hbm"]) == committed["fits_hbm"]
