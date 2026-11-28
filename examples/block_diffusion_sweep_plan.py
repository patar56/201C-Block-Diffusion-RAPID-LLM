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

"""Sweep coordinates for the Llama-3.1-8B normal-decode vs block-diffusion case studies.

Pure planning. The analytical timer is reached through ``block_diffusion_runner.py``.
"""

from __future__ import annotations

# The schedule PROJECTS.md evaluates: blocks of 8 tokens, 4 refinement calls per
# block. One more call per block saves its keys and values (class slides).
PRIMARY_B = 8
PRIMARY_R = 4
SANITY_RTOL = 1e-6

# The longest prompt is there to find the capacity wall of the 80 GiB A100 at
# batch 1. Every decode length is divisible by PRIMARY_B.
PROMPTS = (128, 512, 2048, 8192, 32768, 131072, 262144)
DECODES = (64, 256, 1024, 4096)

# Block size x batch grid, at the primary R. The batches straddle the point
# where the primary schedule stops winning, and every block size divides the
# case studies' output length of 256.
GRID_BATCHES = (1, 4, 16, 32, 64, 128, 256)
GRID_B_VALUES = (8, 16, 32, 64, 128)

# RAPID-LLM prices a GEMM on its extended roofline once min(m, n) >= 128 and on
# the native tile roofline below that, and only for 2-byte tensors (both tests
# are in extended_timing.py's gemm_latency_s). past_attention_switch applies
# that to the two decode attention GEMMs.
EXTENDED_GEMM_MIN_DIM = 128
EXTENDED_GEMM_PRECISION_BYTES = 2.0

# Schedule variants at the primary (b, R): the two optional block-diffusion
# switches, alone and together. (name in reports, skip_kv_pass, masked_only).
# The baseline keeps the K/V pass and is the required setup. The batches are
# the required evaluation's.
VARIANT_BATCHES = (1, 16, 64)
SCHEDULE_VARIANTS = (
    ("baseline", False, False),
    ("no K/V pass", True, False),
    ("masked only", False, True),
    ("masked only + no K/V pass", True, True),
)


def length_sweep_points(
    prompts: tuple[int, ...] = PROMPTS,
    decodes: tuple[int, ...] = DECODES,
) -> list[tuple[int, int]]:
    return [(int(prompt), int(decode)) for prompt in prompts for decode in decodes]


def grid_sweep_points(
    batches: tuple[int, ...] = GRID_BATCHES,
    b_values: tuple[int, ...] = GRID_B_VALUES,
) -> list[tuple[int, int]]:
    """(batch, block size) pairs, batch outermost, each pair once."""
    points: list[tuple[int, int]] = []
    for batch in batches:
        for block_size in b_values:
            point = (int(batch), int(block_size))
            if point not in points:
                points.append(point)
    return points


def past_attention_switch(
    b_values: tuple[int, ...],
    *,
    num_heads: int,
    kv_heads: int,
    head_dim: int,
    prompt_len: int,
    decode_len: int,
    precision_bytes: float,
    min_dim: int = EXTENDED_GEMM_MIN_DIM,
) -> list[int]:
    """Block sizes whose decode attention is priced on the extended GEMM roofline in every call.

    Decode attention is two GEMMs per (batch x KV head) slice. A call on `q`
    tokens has `q * num_heads / kv_heads` query rows; the score GEMM's other
    side is the context (the prompt plus everything written so far, the
    block included) and the output GEMM's is `head_dim`. A block size counts
    only when both GEMMs are past `min_dim` on both sides for every block of
    the run: the first block has the shortest context, and a block is never
    wider than the output, whose last block can be narrower still. Tensors
    that are not 2 bytes wide are never priced on the extended roofline.
    """
    if abs(float(precision_bytes) - EXTENDED_GEMM_PRECISION_BYTES) > 1e-6 or int(head_dim) < int(min_dim):
        return []
    past: list[int] = []
    for block_size in b_values:
        first_block = min(int(block_size), int(decode_len))
        narrowest_block = int(decode_len) % first_block or first_block
        if (
            narrowest_block * int(num_heads) >= int(min_dim) * int(kv_heads)
            and int(prompt_len) + first_block >= int(min_dim)
            and int(block_size) not in past
        ):
            past.append(int(block_size))
    return past


def variant_sweep_points(
    batches: tuple[int, ...] = VARIANT_BATCHES,
    variants: tuple[tuple[str, bool, bool], ...] = SCHEDULE_VARIANTS,
) -> list[tuple[int, str, bool, bool]]:
    """(batch, variant name, skip_kv_pass, masked_only), batch outermost, each batch once."""
    return [
        (int(batch), name, bool(skip_kv_pass), bool(masked_only))
        for batch in dict.fromkeys(batches)
        for name, skip_kv_pass, masked_only in variants
    ]


def iter_batch_sizes(max_batch: int = 4096):
    batch = 1
    while batch <= max_batch:
        yield batch
        batch *= 2


def batches_to_run(fit_by_batch: list[tuple[int, bool]]) -> list[int]:
    """Keep every power of two through the first point that does not fit."""
    selected: list[int] = []
    for batch, fits in fit_by_batch:
        selected.append(int(batch))
        if not fits:
            break
    return selected


def simulated_device_count(tp: int, pp: int) -> int:
    """Devices on the analytical mesh. Replica count is not a device axis."""
    return int(tp) * int(pp)


def max_rel_error(left: dict, right: dict, keys: tuple[str, ...]) -> float:
    worst = 0.0
    for key in keys:
        base = abs(float(left[key]))
        scale = base if base > 1e-12 else 1e-12
        worst = max(worst, abs(float(right[key]) - float(left[key])) / scale)
    return worst


def classify_win(points: list[dict]) -> dict:
    """`points` are in sweep order and already carry `vs_ar` and `fits_hbm`."""
    last_win = None
    first_loss = None
    first_unfit = None
    for point in points:
        if first_unfit is None and not point["fits_hbm"]:
            first_unfit = point
        if point["vs_ar"] >= 1.0 and point["fits_hbm"]:
            last_win = point
        elif first_loss is None and point["vs_ar"] < 1.0:
            first_loss = point
    return {"last_win": last_win, "first_loss": first_loss, "first_unfit": first_unfit}


def speedup(baseline_s: float, candidate_s: float) -> float:
    """How many times faster the candidate is: baseline time over candidate time."""
    candidate_s = float(candidate_s)
    return float(baseline_s) / candidate_s if candidate_s > 0.0 else float("nan")


def shown_speedup(value: float) -> float:
    """A speedup at the two decimals the reports print. Wording is judged on this, not on the raw ratio."""
    return round(float(value), 2)


def speedup_verdict(value: float) -> str:
    """`ahead`, `tie` or `behind`, at the two decimals the reports print."""
    shown = shown_speedup(value)
    if shown > 1.0:
        return "ahead"
    if shown < 1.0:
        return "behind"
    return "tie"


def best_block_by_batch(cells: list[dict]) -> dict[int, dict | None]:
    """The fastest block size that fits, per batch, in the order batches appear.

    `cells` carry `batch`, `block_size`, `speedup` and `fits_hbm`. A batch where
    nothing fits maps to None. Equal speedups keep the cell that came first.
    """
    best: dict[int, dict | None] = {}
    for cell in cells:
        batch = int(cell["batch"])
        current = best.setdefault(batch, None)
        if not cell["fits_hbm"]:
            continue
        if current is None or cell["speedup"] > current["speedup"]:
            best[batch] = cell
    return best


def is_monotonic(values: list[float]) -> bool:
    """True when the values never rise or never fall."""
    steps = [later - earlier for earlier, later in zip(values, values[1:])]
    return all(step >= 0 for step in steps) or all(step <= 0 for step in steps)
