"""The published-data comparison: the Fast-dLLM step arithmetic and the Llama-2-7B model file."""

from pathlib import Path

import yaml

from validation_scripts import block_diffusion_published as published

ROOT = Path(__file__).resolve().parents[1]


def test_prefix_cache_time_is_one_full_forward_and_31_cached_calls_per_block(monkeypatch):
    full_calls, cached_calls = [], []

    def fake_full(hw, model, positions):
        full_calls.append(positions)
        return 10.0

    def fake_cached(hw, model, prefix, query, attention="extended"):
        cached_calls.append((prefix, query))
        return 1.0

    monkeypatch.setattr(published, "full_pass_s", fake_full)
    monkeypatch.setattr(published, "cached_call_s", fake_cached)
    without, with_cache, calls = published.prefix_cache_times(None, None, prompt=100, gen=96)

    # No cache: one full forward over prompt + response for each of the 96 steps.
    assert full_calls == [196]
    assert without == 96 * 10.0
    # Prefix cache: three blocks of 32. Each is one full forward and 31 calls on
    # the block and everything after it, reading the prompt and the earlier blocks.
    assert cached_calls == [(100, 96), (132, 64), (164, 32)]
    assert calls == [1.0, 1.0, 1.0]
    assert with_cache == 3 * (10.0 + 31 * 1.0)


def test_llama2_7b_file_has_the_published_sizes():
    params = yaml.safe_load((ROOT / "configs/model-config/Llama2-7B_inf.yaml").read_text())["model_param"]
    assert params["num_layers"] == 32
    assert params["hidden_dim"] == 4096
    assert params["intermediate_size"] == 11008
    assert params["vocab_size"] == 32000
    assert params["attention"]["attention_type"] == "mha"
    assert params["attention"]["num_heads"] == 32
