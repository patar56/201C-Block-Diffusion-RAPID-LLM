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

"""Block-diffusion decode (Project 3): schedule, GEMM shapes, and the cost identities.

The timing tests run the analytical model on the course Llama-3.1-8B config
with a short workload, so they take a few seconds.
"""

import pytest

import config
import llm_util
from block_diffusion import DecodeSchedule
from examples.block_diffusion_runner import IDENTITY_KEYS, run_case

HW = "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
MODEL = "configs/model-config/course_project/Llama3.1-8B_inf.yaml"
DIFFUSION_MODEL = "configs/model-config/course_project/Llama3.1-8B_inf_block_diffusion.yaml"


class _GemmCtx:
    use_moe = False
    moe_num_experts = 1
    moe_top_k = 1
    moe_intermediate_size = 14336
    head_dim = None
    model_type = "llama"
    attention_type = "gqa"
    run_type = "inference"


def _shapes(**kwargs):
    return llm_util.process_decode_gemm_shapes(
        _GemmCtx(),
        batch_size=2,
        current_seq_len=100,
        d_model=4096,
        num_heads=32,
        kv_heads=8,
        intermediate_size=14336,
        vocab_size=128256,
        model_type="llama",
        **kwargs,
    )


def test_one_query_token_is_the_stock_decode_shape():
    assert _shapes() == _shapes(query_tokens=1)
    with pytest.raises(ValueError, match="query_tokens"):
        _shapes(query_tokens=0)


def test_query_tokens_widen_the_new_positions_and_keep_the_kv_context():
    base = _shapes(query_tokens=1)
    wide = _shapes(query_tokens=4)
    # Projections, FFN and the head are reshaped to (batch * tokens, K, N). batch=2, so M goes 2 -> 8.
    for name in ("qkv_proj", "output_proj", "ffn1", "ffn2", "linear"):
        assert wide[name][0] == 4 * base[name][0], name
        assert wide[name][1:] == base[name][1:], name
    # Attention stays 4D: (batch * kv_heads, tokens * shared_heads, head_dim, context).
    assert wide["attention_score"][1] == 4 * base["attention_score"][1]
    assert wide["attention_score"][3] == base["attention_score"][3] == 100
    assert wide["attention_output"][2] == 100


def test_schedule_defaults_to_normal_decode():
    for params in (None, {}, {"decode_mode": "autoregressive", "block_size": 8, "diffusion_rounds": 4}):
        schedule = DecodeSchedule.from_project_param(params)
        assert (schedule.mode, schedule.block_size, schedule.rounds) == ("autoregressive", 1, 1)
        assert not schedule.is_block_diffusion
        assert schedule.model_calls(256) == 256
        assert schedule.blocks(512, 3) == [(1, 513), (1, 514), (1, 515)]


def test_schedule_reads_block_diffusion_and_counts_calls():
    schedule = DecodeSchedule.from_project_param(
        {"decode_mode": "block_diffusion", "block_size": 8, "diffusion_rounds": 4, "unrelated": True}
    )
    assert schedule.is_block_diffusion
    assert (schedule.block_size, schedule.rounds) == (8, 4)
    # The required evaluation: 128 and 256 output tokens in blocks of 8, four
    # refinement calls and the K/V pass on each.
    assert schedule.model_calls(128) == 80
    assert schedule.model_calls(256) == 160
    assert schedule.blocks(512, 16) == [(8, 520), (8, 528)]
    # A length the block does not divide ends on a shorter block, still R + 1 calls.
    assert schedule.blocks(512, 20) == [(8, 520), (8, 528), (4, 532)]
    assert (schedule.full_blocks(20), schedule.tail_tokens(20), schedule.model_calls(20)) == (2, 4, 15)
    assert schedule.peak_query_tokens(256) == 8
    assert schedule.peak_query_tokens(5) == 5


@pytest.mark.parametrize(
    "params, message",
    [
        ({"decode_mode": "speculative"}, "decode_mode"),
        ({"decode_mode": "block_diffusion", "block_size": 0}, "block_size must be >= 1"),
        ({"decode_mode": "block_diffusion", "block_size": 8, "diffusion_rounds": -1}, "diffusion_rounds must be >= 1"),
        ({"decode_mode": "block_diffusion", "block_size": 2.5}, "block_size must be an integer"),
        ({"decode_mode": "block_diffusion", "block_size": "eight"}, "block_size must be an integer"),
        ({"decode_mode": "block_diffusion", "block_size": True}, "block_size must be an integer"),
    ],
)
def test_schedule_rejects_bad_settings(params, message):
    with pytest.raises(ValueError, match=message):
        DecodeSchedule.from_project_param(params)


def test_optional_switches_default_to_off_and_parse_true():
    plain = DecodeSchedule.from_project_param(
        {"decode_mode": "block_diffusion", "block_size": 8, "diffusion_rounds": 4}
    )
    assert (plain.skip_kv_pass, plain.masked_only) == (False, False)
    assert plain.has_kv_pass
    assert DecodeSchedule().skip_kv_pass is False and DecodeSchedule().masked_only is False
    # Normal decode has no K/V pass: a token's keys and values come out of its one call.
    assert not DecodeSchedule().has_kv_pass
    for skip, masked in ((True, False), (False, True), (True, True)):
        schedule = DecodeSchedule.from_project_param(
            {
                "decode_mode": "block_diffusion",
                "block_size": 8,
                "diffusion_rounds": 4,
                "skip_kv_pass": skip,
                "masked_only": masked,
            }
        )
        assert (schedule.skip_kv_pass, schedule.masked_only) == (skip, masked)
        assert schedule.has_kv_pass is (not skip)
        assert (schedule.block_size, schedule.rounds) == (8, 4)


def test_the_old_cache_fill_switch_is_refused_not_ignored():
    # cache_fill_pass: true used to add the K/V pass. It is now part of every
    # block, so a config that still carries the old key is told to change.
    with pytest.raises(ValueError, match="skip_kv_pass"):
        DecodeSchedule.from_project_param(
            {"decode_mode": "block_diffusion", "block_size": 8, "diffusion_rounds": 4, "cache_fill_pass": True}
        )


@pytest.mark.parametrize("key", ["skip_kv_pass", "masked_only"])
@pytest.mark.parametrize("value", ["true", "false", "yes", 1, 0, 1.0, None])
def test_optional_switches_reject_anything_but_a_boolean(key, value):
    with pytest.raises(ValueError, match=f"project_param.{key}"):
        DecodeSchedule.from_project_param({"decode_mode": "block_diffusion", "block_size": 8, key: value})


def test_optional_switches_are_ignored_in_normal_decode():
    for extra in ({"skip_kv_pass": True, "masked_only": True}, {"skip_kv_pass": "yes", "masked_only": 3}):
        for mode in ({}, {"decode_mode": "autoregressive"}):
            schedule = DecodeSchedule.from_project_param({**mode, "block_size": 8, "diffusion_rounds": 4, **extra})
            assert schedule == DecodeSchedule()
            assert schedule.call_widths(1) == [1]
            assert schedule.model_calls(128) == 128


def test_a_block_is_r_rounds_and_one_kv_pass():
    schedule = DecodeSchedule(mode="block_diffusion", block_size=8, rounds=4)
    # 128 output tokens: 16 blocks, four refinement calls and one K/V pass each.
    assert schedule.model_calls(128) == 80
    assert (schedule.calls_per_block, schedule.calls_before_first_token) == (5, 4)
    assert schedule.call_widths(8) == [8, 8, 8, 8, 8]
    # A shorter last block gets its own K/V pass.
    assert schedule.model_calls(20) == 15
    assert schedule.peak_query_tokens(128) == 8
    # Each of the five calls re-reads the committed prefix.
    assert schedule.kv_fetch_tokens(8, 520) == 5 * 512
    # The slides' example: 16 tokens, b=4, R=2 is 12 calls and 48 position-passes;
    # at R=4 it is 20 calls and 80 position-passes. Normal decode: 16 and 16.
    slides = DecodeSchedule(mode="block_diffusion", block_size=4, rounds=2)
    assert (slides.model_calls(16), slides.position_passes(16)) == (12, 48)
    slides_r4 = DecodeSchedule(mode="block_diffusion", block_size=4, rounds=4)
    assert (slides_r4.model_calls(16), slides_r4.position_passes(16)) == (20, 80)
    assert (DecodeSchedule().model_calls(16), DecodeSchedule().position_passes(16)) == (16, 16)
    # A shorter last block counts its own width: 8 + 8 + 4 tokens, five calls each.
    assert schedule.position_passes(20) == 5 * 20


def test_masked_only_shrinks_the_calls_linearly():
    schedule = DecodeSchedule(mode="block_diffusion", block_size=8, rounds=4, skip_kv_pass=True, masked_only=True)
    assert schedule.call_widths(8) == [8, 6, 4, 2]
    # The shorter last block follows the same rule on its own length, rounded up.
    assert schedule.call_widths(5) == [5, 4, 3, 2]
    assert schedule.call_widths(1) == [1, 1, 1, 1]
    # Same number of calls, and round 1 is still the whole block.
    assert schedule.model_calls(128) == 64
    assert (schedule.calls_per_block, schedule.calls_before_first_token) == (4, 4)
    assert schedule.peak_query_tokens(128) == 8
    # A call fetches the keys it does not compute: the prefix and the block positions it skips.
    assert schedule.kv_fetch_tokens(8, 520) == 512 + 514 + 516 + 518
    assert schedule.position_passes(16) == 2 * (8 + 6 + 4 + 2)

    one_round = DecodeSchedule(mode="block_diffusion", block_size=8, rounds=1, skip_kv_pass=True, masked_only=True)
    assert one_round.call_widths(8) == [8]
    both = DecodeSchedule(mode="block_diffusion", block_size=8, rounds=4, masked_only=True)
    # The K/V pass is the whole block again.
    assert both.call_widths(8) == [8, 6, 4, 2, 8]
    assert both.call_widths(5) == [5, 4, 3, 2, 5]
    assert both.model_calls(128) == 80
    assert both.position_passes(16) == 2 * (8 + 6 + 4 + 2 + 8)


def test_skip_kv_pass_is_the_plain_r_call_block():
    schedule = DecodeSchedule(mode="block_diffusion", block_size=8, rounds=4, skip_kv_pass=True)
    assert schedule.call_widths(8) == [8, 8, 8, 8]
    assert schedule.call_widths(5) == [5, 5, 5, 5]
    assert (schedule.calls_per_block, schedule.calls_before_first_token) == (4, 4)
    assert (schedule.model_calls(128), schedule.model_calls(256), schedule.model_calls(20)) == (64, 128, 12)
    assert schedule.kv_fetch_tokens(8, 520) == 4 * 512
    assert schedule.position_passes(256) == 4 * 256
    assert DecodeSchedule().call_widths(1) == [1]


def test_model_yaml_carries_the_schedule_in_project_param():
    stock = config.parse_config(MODEL, config_type="LLM")
    assert stock.project_param == {}
    diffusion = config.parse_config(DIFFUSION_MODEL, config_type="LLM")
    assert diffusion.project_param == {"decode_mode": "block_diffusion", "block_size": 8, "diffusion_rounds": 4}
    assert diffusion.model_config.seq_len - diffusion.model_config.decode_len == 512
    # Same architecture as the course file.
    for field in ("hidden_dim", "num_layers", "vocab_size", "intermediate_size", "tied_embeddings"):
        assert getattr(diffusion.model_config, field) == getattr(stock.model_config, field), field


@pytest.fixture(scope="module")
def configs():
    return config.parse_config(HW, config_type="hardware"), config.parse_config(MODEL, config_type="LLM")


def _run(configs, tmp_path, mode, block_size, rounds, decode_len=32, batch=2, **switches):
    hw, model = configs
    slug = f"{mode}_b{block_size}_r{rounds}_d{decode_len}"
    for name, value in sorted(switches.items()):
        slug += f"_{name}{int(value)}"
    return run_case(
        hw,
        model,
        {
            "mode": mode,
            "block_size": block_size,
            "rounds": rounds,
            "batch": batch,
            "prompt_len": 64,
            "decode_len": decode_len,
            "slug": slug,
            **switches,
        },
        run_root=tmp_path,
    )


def test_one_token_blocks_with_one_round_and_no_kv_pass_are_normal_decode(configs, tmp_path):
    normal = _run(configs, tmp_path, "autoregressive", 1, 1)
    collapsed = _run(configs, tmp_path, "block_diffusion", 1, 1, skip_kv_pass=True)
    for key in IDENTITY_KEYS:
        assert collapsed[key] == normal[key], key
    assert normal["model_calls"] == 32
    assert normal["position_passes"] == 2 * 32  # batch 2
    assert (normal["skip_kv_pass"], normal["masked_only"]) == (False, False)
    assert (collapsed["skip_kv_pass"], collapsed["masked_only"]) == (True, False)
    # With the K/V pass a one-token block is two calls, which is not normal decode.
    two_calls = _run(configs, tmp_path, "block_diffusion", 1, 1)
    assert two_calls["skip_kv_pass"] is False
    assert two_calls["model_calls"] == 64
    assert two_calls["decode_s"] == pytest.approx(2 * normal["decode_s"], rel=1e-12)
    assert two_calls["ttft_s"] == normal["ttft_s"]


def test_rounds_multiply_the_block_cost_exactly(configs, tmp_path):
    one = _run(configs, tmp_path, "block_diffusion", 8, 1)
    four = _run(configs, tmp_path, "block_diffusion", 8, 4)
    # Four blocks: R + 1 calls each.
    assert (one["model_calls"], four["model_calls"]) == (8, 20)
    assert four["decode_s"] == pytest.approx(one["decode_s"] * 5 / 2, rel=1e-12)
    assert four["prefill_s"] == one["prefill_s"]
    assert four["peak_mem_gib"] == one["peak_mem_gib"]
    # The first token waits for the first block's R rounds, not for its K/V pass.
    assert four["ttft_s"] - four["prefill_s"] == pytest.approx(4 * (one["ttft_s"] - one["prefill_s"]), rel=1e-9)
    # Without the K/V pass the block is exactly R calls.
    one_plain = _run(configs, tmp_path, "block_diffusion", 8, 1, skip_kv_pass=True)
    four_plain = _run(configs, tmp_path, "block_diffusion", 8, 4, skip_kv_pass=True)
    assert (one_plain["model_calls"], four_plain["model_calls"]) == (4, 16)
    assert four_plain["decode_s"] == pytest.approx(4 * one_plain["decode_s"], rel=1e-12)


def test_wider_blocks_cost_more_per_call_and_more_decode_memory(configs, tmp_path):
    normal = _run(configs, tmp_path, "autoregressive", 1, 1)
    block = _run(configs, tmp_path, "block_diffusion", 8, 1)
    per_call_normal = normal["decode_s"] / normal["model_calls"]
    per_call_block = block["decode_s"] / block["model_calls"]
    assert per_call_block > per_call_normal
    # Eight tokens in one call cost less than eight one-token calls: the weights are read once.
    assert per_call_block < 8 * per_call_normal
    assert block["decode_peak_gib"] > normal["decode_peak_gib"]


def test_a_shorter_last_block_is_priced_on_its_own(configs, tmp_path):
    even = _run(configs, tmp_path, "block_diffusion", 8, 4, decode_len=32)
    ragged = _run(configs, tmp_path, "block_diffusion", 8, 4, decode_len=36)
    assert ragged["model_calls"] == even["model_calls"] + 5
    extra = ragged["decode_s"] - even["decode_s"]
    full_block = even["decode_s"] / 4
    # The four-token tail block costs something, and no more than a full block.
    assert 0.0 < extra <= full_block * 1.01
    assert ragged["position_passes"] == even["position_passes"] + 2 * 5 * 4  # batch 2, five calls, four tokens


def test_the_kv_pass_costs_one_more_call_per_block_after_the_first_token(configs, tmp_path):
    rounds = 4
    without = _run(configs, tmp_path, "block_diffusion", 8, rounds, skip_kv_pass=True)
    with_pass = _run(configs, tmp_path, "block_diffusion", 8, rounds)
    assert (without["skip_kv_pass"], with_pass["skip_kv_pass"]) == (True, False)
    assert (without["model_calls"], with_pass["model_calls"]) == (16, 20)
    # The K/V pass has the shape of a refinement call, so the block is (R + 1) / R as long.
    assert with_pass["decode_s"] == pytest.approx(without["decode_s"] * (rounds + 1) / rounds, rel=1e-12)
    assert with_pass["position_passes"] * rounds == without["position_passes"] * (rounds + 1)
    assert with_pass["decode_flops"] == pytest.approx(without["decode_flops"] * (rounds + 1) / rounds, rel=1e-12)
    # The tokens are final before the K/V pass: the first token does not wait for it.
    assert with_pass["ttft_s"] == without["ttft_s"]
    assert with_pass["prefill_s"] == without["prefill_s"]
    for key in ("peak_mem_gib", "prefill_peak_gib", "decode_peak_gib"):
        assert with_pass[key] == without[key], key


def test_the_block_switches_are_ignored_by_normal_decode(configs, tmp_path):
    normal = _run(configs, tmp_path, "autoregressive", 1, 1)
    flagged = _run(configs, tmp_path, "autoregressive", 1, 1, skip_kv_pass=True, masked_only=True)
    for key in IDENTITY_KEYS:
        assert flagged[key] == normal[key], key
    assert (flagged["skip_kv_pass"], flagged["masked_only"]) == (False, False)


def test_masked_only_sits_between_one_round_and_the_full_schedule(configs, tmp_path):
    full = _run(configs, tmp_path, "block_diffusion", 8, 4)
    masked = _run(configs, tmp_path, "block_diffusion", 8, 4, masked_only=True)
    one_round = _run(configs, tmp_path, "block_diffusion", 8, 1)
    assert (full["masked_only"], masked["masked_only"]) == (False, True)
    # Rounds 2 to 4 are narrower than the block, and there are still four of them and the K/V pass.
    assert one_round["decode_s"] < masked["decode_s"] < full["decode_s"]
    assert one_round["ttft_s"] < masked["ttft_s"] < full["ttft_s"]
    assert masked["model_calls"] == full["model_calls"] == 20
    assert masked["position_passes"] < full["position_passes"]
    assert masked["decode_flops"] < full["decode_flops"]
    assert masked["prefill_s"] == full["prefill_s"]
    # Round 1 is the whole block, so the decode activation peak does not move.
    for key in ("peak_mem_gib", "prefill_peak_gib", "decode_peak_gib"):
        assert masked[key] == full[key], key


def test_masked_only_changes_nothing_with_one_round_or_one_token_blocks(configs, tmp_path):
    for block_size, rounds in ((8, 1), (1, 4)):
        base = _run(configs, tmp_path, "block_diffusion", block_size, rounds)
        masked = _run(configs, tmp_path, "block_diffusion", block_size, rounds, masked_only=True)
        for key in IDENTITY_KEYS:
            assert masked[key] == base[key], (block_size, rounds, key)


def test_the_kv_pass_is_one_full_width_call_under_masked_only_too(configs, tmp_path):
    plain = _run(configs, tmp_path, "block_diffusion", 8, 4, skip_kv_pass=True)
    with_pass = _run(configs, tmp_path, "block_diffusion", 8, 4)
    masked_plain = _run(configs, tmp_path, "block_diffusion", 8, 4, skip_kv_pass=True, masked_only=True)
    masked = _run(configs, tmp_path, "block_diffusion", 8, 4, masked_only=True)
    assert masked["model_calls"] == with_pass["model_calls"] == 20
    assert masked_plain["model_calls"] == plain["model_calls"] == 16
    # The K/V pass is the same full-width call in both schedules.
    extra = with_pass["decode_s"] - plain["decode_s"]
    assert masked["decode_s"] - masked_plain["decode_s"] == pytest.approx(extra, rel=1e-9)
    assert masked["ttft_s"] == masked_plain["ttft_s"]


def test_masked_only_prices_a_shorter_last_block_by_its_own_widths(configs, tmp_path):
    even = _run(configs, tmp_path, "block_diffusion", 8, 4, decode_len=32, masked_only=True)
    ragged = _run(configs, tmp_path, "block_diffusion", 8, 4, decode_len=37, masked_only=True)
    ragged_full = _run(configs, tmp_path, "block_diffusion", 8, 4, decode_len=37)
    assert ragged["model_calls"] == even["model_calls"] + 5 == ragged_full["model_calls"]
    # The five-token tail runs rounds of 5, 4, 3 and 2 positions: cheaper than four rounds of 5.
    assert even["decode_s"] < ragged["decode_s"] < ragged_full["decode_s"]


def test_decode_attention_model_setting():
    from block_diffusion import decode_attention_model

    assert decode_attention_model(None) == "extended"
    assert decode_attention_model({}) == "extended"
    assert decode_attention_model({"decode_attention_model": "Native"}) == "native"
    with pytest.raises(ValueError, match="decode_attention_model"):
        decode_attention_model({"decode_attention_model": "flash"})


def _attention_run(configs, tmp_path, block_size, attention_model, mode="block_diffusion"):
    hw, model = configs
    return run_case(
        hw,
        model,
        {
            "mode": mode,
            "block_size": block_size,
            "rounds": 1,
            "batch": 16,
            "prompt_len": 512,
            "decode_len": 64,
            "decode_attention_model": attention_model,
            "slug": f"{mode}_b{block_size}_{attention_model}",
        },
        run_root=tmp_path,
    )


def test_native_attention_only_differs_past_the_roofline_switch(configs, tmp_path):
    # Llama-3.1-8B has 4 query heads per KV head, so the attention GEMM's M is
    # 4 * tokens per call. The extended roofline takes over at M >= 128, which
    # is 32 tokens per call. Below that both settings price the same thing.
    for block_size in (8, 16):
        extended = _attention_run(configs, tmp_path, block_size, "extended")
        native = _attention_run(configs, tmp_path, block_size, "native")
        assert native["decode_attention_model"] == "native"
        for key in IDENTITY_KEYS:
            assert native[key] == extended[key], (block_size, key)

    extended = _attention_run(configs, tmp_path, 32, "extended")
    native = _attention_run(configs, tmp_path, 32, "native")
    assert native["decode_s"] < extended["decode_s"]
    assert native["prefill_s"] == extended["prefill_s"]
    assert native["peak_mem_gib"] == extended["peak_mem_gib"]
    assert native["model_calls"] == extended["model_calls"]


def test_native_attention_leaves_normal_decode_alone(configs, tmp_path):
    extended = _attention_run(configs, tmp_path, 1, "extended", mode="autoregressive")
    native = _attention_run(configs, tmp_path, 1, "native", mode="autoregressive")
    for key in IDENTITY_KEYS:
        assert native[key] == extended[key], key


def test_native_attention_changes_nothing_on_an_mla_model(tmp_path):
    # MLA decode prices attention through a different builder, whose time does
    # not come from the extended backend's kernel latency. There is no step at
    # the 128-row boundary to remove, so the setting must leave MLA alone.
    hw = config.parse_config(HW, config_type="hardware")
    mla = config.parse_config("configs/model-config/minicpm3_4b_inf.yaml", config_type="LLM")
    assert str(mla.model_config.attention.attention_type).lower() == "mla"

    def run(block_size, attention_model):
        return run_case(
            hw,
            mla,
            {
                "mode": "block_diffusion",
                "block_size": block_size,
                "rounds": 1,
                "batch": 4,
                "prompt_len": 512,
                "decode_len": 256,
                "decode_attention_model": attention_model,
                "slug": f"mla_b{block_size}_{attention_model}",
            },
            run_root=tmp_path,
        )

    for block_size in (64, 128):
        native, extended = run(block_size, "native"), run(block_size, "extended")
        assert native["decode_attention_model"] == "native"
        for key in IDENTITY_KEYS:
            assert native[key] == extended[key], (block_size, key)


def test_schedule_built_directly_cannot_mix_normal_decode_with_block_settings():
    with pytest.raises(ValueError, match="block_diffusion"):
        DecodeSchedule(skip_kv_pass=True)
    with pytest.raises(ValueError, match="block_diffusion"):
        DecodeSchedule(block_size=8, rounds=4)
    assert DecodeSchedule(mode="block_diffusion", block_size=8, rounds=4).calls_per_block == 5
    assert DecodeSchedule(mode="block_diffusion", block_size=8, rounds=4, skip_kv_pass=True).calls_per_block == 4
    assert DecodeSchedule().calls_per_block == 1


def test_kv_fetch_bytes_follow_the_switches_end_to_end(configs, tmp_path):
    import copy

    from inference_timing import TimeCalculationLLMInference

    hw, model_template = configs
    prompt_len, decode_len, block_size, rounds = 64, 20, 8, 4

    def fetch_bytes(**switches):
        model = copy.deepcopy(model_template)
        model.model_config.global_batch_size = 1
        model.model_config.decode_len = decode_len
        model.model_config.seq_len = prompt_len + decode_len
        model.project_param = {
            "decode_mode": "block_diffusion",
            "block_size": block_size,
            "diffusion_rounds": rounds,
            **switches,
        }
        timer = TimeCalculationLLMInference(hw, model, "LLM", output_dir=str(tmp_path))
        timing = timer.calc_total_inference_time()
        # Bytes one cached token costs, from the store counter: prompt tokens over every layer.
        per_token = timing["kv_cache_prefill_store_bytes"] / prompt_len
        return timing["kv_cache_decode_fetch_bytes"] / per_token

    # Blocks of 8, 8 and 4 tokens at contexts 72, 80 and 84. A call fetches every
    # key it does not project itself.
    plain = 4 * (72 - 8) + 4 * (80 - 8) + 4 * (84 - 4)
    kv_pass = (72 - 8) + (80 - 8) + (84 - 4)
    assert fetch_bytes(skip_kv_pass=True) == pytest.approx(plain)
    # The K/V pass is one more full-width call per block.
    assert fetch_bytes() == pytest.approx(plain + kv_pass)
    # Rounds 8, 6, 4, 2 wide (4, 3, 2, 1 on the tail) fetch the positions they skip.
    masked = sum(72 - w for w in (8, 6, 4, 2)) + sum(80 - w for w in (8, 6, 4, 2)) + sum(84 - w for w in (4, 3, 2, 1))
    assert fetch_bytes(skip_kv_pass=True, masked_only=True) == pytest.approx(masked)
    assert fetch_bytes(masked_only=True) == pytest.approx(masked + kv_pass)


def _required_point(configs, tmp_path, batch, **case):
    hw, model = configs
    base = {
        "mode": "block_diffusion",
        "block_size": 8,
        "rounds": 4,
        "batch": batch,
        "prompt_len": 512,
        "decode_len": 256,
    }
    base.update(case)
    base["slug"] = "required_" + "_".join(f"{key}{value}" for key, value in sorted(base.items()) if key != "slug")
    return run_case(hw, model, base, run_root=tmp_path)


def test_skip_kv_pass_reproduces_the_numbers_from_before_the_kv_pass_was_standard(configs, tmp_path):
    # Until the class slides' K/V pass became part of every block, a block was R
    # calls. These are that schedule's committed totals for b=8, R=4, prompt 512,
    # output 256 on the course A100: REPORT.md section 6 of that revision.
    batch1 = _required_point(configs, tmp_path, 1, skip_kv_pass=True)
    assert batch1["model_calls"] == 128
    assert batch1["total_s"] == pytest.approx(1.5940, abs=5e-5)
    assert batch1["decode_s"] == pytest.approx(1.557390, abs=5e-7)
    batch64 = _required_point(configs, tmp_path, 64, skip_kv_pass=True)
    assert batch64["model_calls"] == 128
    assert batch64["total_s"] == pytest.approx(7.0982, abs=5e-5)
    # The standard schedule is the same calls plus one per block: 5/4 of the decode time.
    with_pass = _required_point(configs, tmp_path, 1)
    assert with_pass["model_calls"] == 160
    assert with_pass["decode_s"] == pytest.approx(batch1["decode_s"] * 5 / 4, rel=1e-12)
    assert with_pass["total_s"] == pytest.approx(1.9833, abs=5e-5)
    assert with_pass["ttft_s"] == batch1["ttft_s"]
    assert with_pass["peak_mem_gib"] == batch1["peak_mem_gib"]


def test_decode_flops_count_the_gemms_of_every_call(configs, tmp_path):
    normal = _required_point(configs, tmp_path, 1, mode="autoregressive", block_size=1, rounds=1)
    block = _required_point(configs, tmp_path, 1)
    # One token through Llama-3.1-8B is about two FLOPs per weight outside the
    # embedding table: 7.5e9 weights in the layers and the LM head.
    per_token = normal["decode_flops"] / normal["position_passes"]
    assert 1.45e10 < per_token < 1.6e10
    # Block diffusion computes five position-passes per token here. Its FLOPs
    # follow, a little above: every query also attends to the rest of its block.
    assert block["position_passes"] == 5 * normal["position_passes"] == 1280
    ratio = block["decode_flops"] / normal["decode_flops"]
    assert 5.0 <= ratio < 5.01
    # FLOPs do not depend on what the hardware is. Batch only multiplies them.
    wide = _required_point(configs, tmp_path, 4)
    assert wide["decode_flops"] == pytest.approx(4 * block["decode_flops"], rel=1e-12)
    assert wide["position_passes"] == 4 * block["position_passes"]



def test_decode_flops_follow_the_closed_form_and_ignore_the_hardware(configs, tmp_path):
    """Pins the attention term and the weight term, which a loose window would not."""
    hw, model = configs
    layers, hidden = int(model.model_config.num_layers), int(model.model_config.hidden_dim)

    def normal(prompt_len):
        return _required_point(
            configs, tmp_path, 1, mode="autoregressive", block_size=1, rounds=1, prompt_len=prompt_len
        )

    short, long = normal(512), normal(2048)
    # Attention is two GEMMs per layer, each 2 * hidden FLOPs per key for one
    # query. A longer prompt adds exactly that for every extra key of every call.
    per_key = 2 * layers * 2 * hidden
    assert per_key == 524_288
    extra = long["decode_flops"] - short["decode_flops"]
    assert extra == pytest.approx(per_key * (2048 - 512) * short["position_passes"], rel=1e-9)
    # What is left is the same for both: two FLOPs per weight outside the embedding table.
    def without_attention(row, prompt_len):
        keys = sum(prompt_len + step + 1 for step in range(256))
        return row["decode_flops"] - per_key * keys
    assert without_attention(short, 512) == pytest.approx(without_attention(long, 2048), rel=1e-4)
    assert 1.49e10 < without_attention(short, 512) / 256 < 1.51e10

    # The count is of operations, so a different GPU does not change it.
    h100 = config.parse_config(
        "configs/hardware-config/course_project/H100_SXM5_80GB.yaml", config_type="hardware"
    )
    other = run_case(
        h100,
        model,
        {"mode": "autoregressive", "block_size": 1, "rounds": 1, "batch": 1, "prompt_len": 512, "decode_len": 256,
         "slug": "flops_h100"},
        run_root=tmp_path,
    )
    assert other["decode_flops"] == short["decode_flops"]
    assert other["decode_s"] != short["decode_s"]
