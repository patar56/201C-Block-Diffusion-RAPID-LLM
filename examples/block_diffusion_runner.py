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

"""Run one AR or block-diffusion inference estimate and return a flat row.

Shared by the sweep script (``block_diffusion_compare.py``), the benchmark
intake (``validation_scripts/block_diffusion_bench.py``), and the tests that
pin the committed results.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference_timing import TimeCalculationLLMInference  # noqa: E402
from examples.block_diffusion_sweep_plan import simulated_device_count  # noqa: E402

MODES = ("autoregressive", "block_diffusion")

# Columns that b=1, R=1 must reproduce from the autoregressive run.
IDENTITY_KEYS = (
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
)


def hbm_slug(mode: str, block_size: int, rounds: int, hbm_scale: float) -> str:
    scale = f"{hbm_scale:.2f}".replace(".", "p")
    return f"{mode}_b{block_size}_r{rounds}_hbm{scale}"


def _case_flag(case: dict, key: str) -> bool:
    """An optional true/false case key. Rows read back from a CSV carry it as text."""
    value = case.get(key, False)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("", "false", "true"):
        return value.strip().lower() == "true"
    raise ValueError(f"case key {key!r} must be true or false (got {value!r})")


def run_case(hw_template, model_template, case: dict, *, run_root: Path) -> dict:
    """Estimate one workload on copies of the parsed configs.

    ``case`` needs ``mode``, ``block_size``, ``rounds``, ``batch``,
    ``prompt_len``, and ``decode_len``. Those go into the copy of the model
    config, the schedule through its ``project_param`` block. A block-diffusion
    block is ``rounds`` refinement calls and one more that saves its keys and
    values. The optional ``skip_kv_pass`` and ``masked_only`` keys (default
    false) switch on the two block-diffusion options, and ``decode_attention_model``
    (default ``extended``) selects the attention pricing. The case decides all
    of these: a value already in the model file's ``project_param`` is replaced,
    and the returned row says what ran. The hardware copy
    is left exactly as the file describes it unless the case carries a
    hardware what-if: ``hbm_scale`` (multiplies the DRAM bandwidth), ``tp``,
    ``pp``, or ``replica_count``. Per-run logs go under ``run_root / slug``.
    """
    mode = str(case["mode"])
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES} (got {mode!r})")
    hw = copy.deepcopy(hw_template)
    model = copy.deepcopy(model_template)
    batch = int(case["batch"])
    prompt_len = int(case["prompt_len"])
    decode_len = int(case["decode_len"])
    block_size = int(case["block_size"])
    rounds = int(case["rounds"])
    if "cache_fill_pass" in case:
        raise ValueError("case key 'cache_fill_pass' was replaced by 'skip_kv_pass' (its opposite)")
    skip_kv_pass = _case_flag(case, "skip_kv_pass")
    masked_only = _case_flag(case, "masked_only")
    hbm_scale = float(case.get("hbm_scale", 1.0))

    model.model_config.global_batch_size = batch
    model.model_config.decode_len = decode_len
    model.model_config.seq_len = prompt_len + decode_len
    model.inference_config.sample_every = -1
    model.project_param = {
        **(model.project_param or {}),
        "decode_mode": mode,
        "block_size": block_size,
        "diffusion_rounds": rounds,
        "skip_kv_pass": skip_kv_pass,
        "masked_only": masked_only,
        "decode_attention_model": str(case.get("decode_attention_model") or "extended"),
    }
    if hbm_scale != 1.0:
        hw.tech_config.DRAM.bandwidth = float(hw_template.tech_config.DRAM.bandwidth) * hbm_scale
    if "tp" in case or "pp" in case:
        hw.sch_config.tp = int(case.get("tp", hw.sch_config.tp))
        hw.sch_config.pp = int(case.get("pp", hw.sch_config.pp))
        hw.sch_config.mb = 1
    if "replica_count" in case:
        hw.sch_config.inference.replica_count = int(case["replica_count"])
    tp = int(hw.sch_config.tp)
    pp = int(hw.sch_config.pp)
    replica_count = int(hw.sch_config.inference.replica_count)

    slug = case.get("slug") or hbm_slug(mode, block_size, rounds, hbm_scale)
    out_dir = Path(run_root) / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {slug} ===", flush=True)
    timer = TimeCalculationLLMInference(hw, model, "LLM", output_dir=str(out_dir))
    expected_devices = simulated_device_count(tp, pp)
    if int(timer.num_workers) != expected_devices:
        raise SystemExit(
            f"{slug} simulated {timer.num_workers} devices, expected tp*pp={expected_devices}"
        )
    timing = timer.calc_total_inference_time()
    rates = timing.get("decode_tokens_per_s") or {}
    overall = float(rates.get("overall", 0.0))
    replica = max(1, int(getattr(timer, "replica_count", 1)))
    if replica != replica_count:
        raise SystemExit(f"{slug} replica_count={replica}, expected {replica_count}")
    if timing["decode_mode"] != mode:
        raise SystemExit(f"{slug} ran decode_mode={timing['decode_mode']}, expected {mode}")
    row = {
        "case": slug,
        "mode": mode,
        "block_size": int(timing["block_size"]),
        "diffusion_rounds": int(timing["diffusion_rounds"]),
        "skip_kv_pass": bool(timing["skip_kv_pass"]),
        "masked_only": bool(timing["masked_only"]),
        "decode_attention_model": str(timing["decode_attention_model"]),
        "hbm_scale": hbm_scale,
        "prompt_len": prompt_len,
        "decode_len": decode_len,
        "batch": batch,
        "tp": tp,
        "pp": pp,
        "replica_count": replica_count,
        "gpus_simulated": expected_devices,
        "axis": case.get("axis", ""),
        "model_calls": int(timing["decode_model_calls"]),
        "position_passes": int(timing["decode_position_passes"]),
        "decode_flops": float(timing["decode_flops"]),
        "prefill_s": float(timing["prefill_time"]),
        "decode_s": float(timing["decode_time"]),
        "total_s": float(timing["total_inference_time"]),
        "ttft_s": float(timing["time_to_first_token"]),
        "tok_per_s": overall * batch * replica,
        "peak_mem_gib": float(timing.get("peak_memory_gb") or 0.0),
        "prefill_peak_gib": float(timing.get("prefill_peak_gb") or 0.0),
        "decode_peak_gib": float(timing.get("decode_peak_gb") or 0.0),
        "fits_hbm": not bool(getattr(timer, "memory_capacity_exceeded", False)),
        "label": "analytical estimate",
    }
    print(
        f"=== {slug} decode={row['decode_s']:.4f}s total={row['total_s']:.4f}s calls={row['model_calls']} "
        f"tok/s={row['tok_per_s']:.2f} peak={row['peak_mem_gib']:.3f} GiB",
        flush=True,
    )
    return row
