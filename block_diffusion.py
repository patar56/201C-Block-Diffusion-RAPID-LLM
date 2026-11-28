"""Decode schedule for the block-diffusion course project (Project 3).

A block-diffusion model writes its output in blocks of ``b`` tokens and refines
each block over ``R`` model calls. Every call works on all ``b`` positions at
once and reads the KV cache of the text before the block. One more call on the
finished block then saves its final keys and values, so a block is ``R + 1``
calls. This is the schedule of the class slides ("Run R rounds per block,
recomputing its K/V; then one more pass to save final K/V"), which matches
BD3-LM Algorithm 2. The settings come from the model YAML's ``project_param``
block (course helper H1):

    project_param:
      decode_mode: block_diffusion   # or autoregressive (the default)
      block_size: 8                  # b
      diffusion_rounds: 4            # R

Without the block, or with ``decode_mode: autoregressive``, decode is the stock
one-token-per-call loop and ``block_size`` / ``diffusion_rounds`` are ignored.

Two optional switches change what a block costs. Both default to off, and with
both off a block is ``R`` identical calls of ``b`` positions and the K/V pass,
which has the same shape:

    project_param:
      skip_kv_pass: true             # R calls per block: no separate K/V pass
      masked_only: true              # each round recomputes only the still-masked positions

``skip_kv_pass`` drops the K/V pass, which assumes the last refinement round
already produced the block's final keys and values. A block is then exactly
``R`` calls, the reading of PROJECTS.md ("refined over R model calls"). The
tokens are final before the K/V pass, so the pass never delays the first
token. ``masked_only`` is an idealised lower bound: under a linear unmasking
schedule round ``r`` of ``R`` has ``ceil(q * (R - r + 1) / R)`` positions left
to compute on a block of ``q`` tokens. The attention keys stay the prefix plus
the whole block in every call, and the K/V pass stays the whole block wide.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Optional, Tuple

AUTOREGRESSIVE = "autoregressive"
BLOCK_DIFFUSION = "block_diffusion"
DECODE_MODES = (AUTOREGRESSIVE, BLOCK_DIFFUSION)

# How decode attention GEMMs are priced. "extended" is the course code as it
# is. "native" is a sensitivity check; see decode_attention_model below.
EXTENDED_ATTENTION = "extended"
NATIVE_ATTENTION = "native"
ATTENTION_MODELS = (EXTENDED_ATTENTION, NATIVE_ATTENTION)


def decode_attention_model(project_param: Optional[Mapping[str, object]]) -> str:
    """``project_param.decode_attention_model``: ``extended`` (default) or ``native``.

    RAPID-LLM prices a 2-byte GEMM with its extended roofline once
    ``min(m, n) >= 128`` and with the native tile roofline below that
    (extended_timing.py). Decode attention is priced one (batch x KV head)
    slice at a time and multiplied by the slice count, so its time changes
    abruptly at that boundary. For Llama-3.1-8B with a context of at least 128
    tokens that is between 31 and 32 tokens per call, where the attention time
    rises several-fold. ``native`` keeps the attention-score and
    attention-output GEMMs of decode on the native roofline on both sides of
    the boundary, to show how much of a result depends on that step. Nothing
    else is repriced, and unlike the schedule switches it is not limited to
    block diffusion. On MLA models decode attention time does not come from
    the extended backend's kernel latency, so the setting changes nothing there.
    """
    params = project_param or {}
    model = str(params.get("decode_attention_model", EXTENDED_ATTENTION) or EXTENDED_ATTENTION).strip().lower()
    if model not in ATTENTION_MODELS:
        raise ValueError(
            f"project_param.decode_attention_model must be one of {ATTENTION_MODELS} "
            f"(got {params.get('decode_attention_model')!r})"
        )
    return model


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"project_param.{name} must be true or false (got {value!r})")
    return value


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"project_param.{name} must be an integer (got {value!r})")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"project_param.{name} must be an integer (got {value!r})") from None
    if parsed != value and not isinstance(value, str):
        raise ValueError(f"project_param.{name} must be an integer (got {value!r})")
    if parsed < 1:
        raise ValueError(f"project_param.{name} must be >= 1 (got {parsed})")
    return parsed


@dataclass(frozen=True)
class DecodeSchedule:
    """How decode produces its tokens: one per call, or ``block_size`` per ``rounds`` calls.

    Block diffusion ends every block with one more full-width call that saves
    the block's keys and values, unless ``skip_kv_pass`` is on. ``skip_kv_pass``
    and ``masked_only`` only apply to block diffusion.
    """

    mode: str = AUTOREGRESSIVE
    block_size: int = 1
    rounds: int = 1
    skip_kv_pass: bool = False
    masked_only: bool = False

    def __post_init__(self) -> None:
        if self.mode == AUTOREGRESSIVE and (
            self.block_size != 1 or self.rounds != 1 or self.skip_kv_pass or self.masked_only
        ):
            raise ValueError(
                "an autoregressive schedule is one token and one call per step; "
                "block_size, rounds and the block switches need mode='block_diffusion'"
            )

    @classmethod
    def from_project_param(cls, project_param: Optional[Mapping[str, object]]) -> "DecodeSchedule":
        params = project_param or {}
        mode = str(params.get("decode_mode", AUTOREGRESSIVE) or AUTOREGRESSIVE).strip().lower()
        if mode not in DECODE_MODES:
            raise ValueError(
                f"project_param.decode_mode must be one of {DECODE_MODES} (got {params.get('decode_mode')!r})"
            )
        if mode == AUTOREGRESSIVE:
            return cls()
        if "cache_fill_pass" in params:
            raise ValueError(
                "project_param.cache_fill_pass was replaced by skip_kv_pass: the K/V pass is now part of "
                "every block, and skip_kv_pass: true takes it out"
            )
        return cls(
            mode=mode,
            block_size=_positive_int(params.get("block_size", 1), "block_size"),
            rounds=_positive_int(params.get("diffusion_rounds", 1), "diffusion_rounds"),
            skip_kv_pass=_flag(params.get("skip_kv_pass", False), "skip_kv_pass"),
            masked_only=_flag(params.get("masked_only", False), "masked_only"),
        )

    @property
    def is_block_diffusion(self) -> bool:
        return self.mode == BLOCK_DIFFUSION

    def blocks(self, prompt_len: int, decode_len: int) -> List[Tuple[int, int]]:
        """``(query_tokens, context_len)`` of every block, in order.

        ``context_len`` is the attention key length of one call on that block:
        the prompt, the blocks already committed, and the block itself. The
        last block is shorter when ``block_size`` does not divide ``decode_len``.
        """
        out: List[Tuple[int, int]] = []
        generated = 0
        while generated < decode_len:
            query_tokens = min(self.block_size, decode_len - generated)
            out.append((query_tokens, prompt_len + generated + query_tokens))
            generated += query_tokens
        return out

    def full_blocks(self, decode_len: int) -> int:
        return int(decode_len) // self.block_size

    def tail_tokens(self, decode_len: int) -> int:
        return int(decode_len) % self.block_size

    @property
    def calls_before_first_token(self) -> int:
        """Calls on a block before its tokens are final: the refinement rounds."""
        return self.rounds

    @property
    def has_kv_pass(self) -> bool:
        """Whether a block ends with the call that saves its final keys and values.

        Normal decode has none: a token's keys and values come out of the one
        call that writes it.
        """
        return self.is_block_diffusion and not self.skip_kv_pass

    @property
    def calls_per_block(self) -> int:
        """The refinement rounds, plus the K/V pass unless it is skipped."""
        return self.rounds + (1 if self.has_kv_pass else 0)

    def call_widths(self, query_tokens: int) -> List[int]:
        """Query width of every call on a block of ``query_tokens`` tokens, in order.

        The first ``calls_before_first_token`` entries are the refinement
        rounds. They are all ``query_tokens`` wide unless ``masked_only`` is on,
        which leaves round ``r`` (1-indexed) of ``R`` with
        ``ceil(query_tokens * (R - r + 1) / R)`` positions. The K/V pass
        comes last and is always the full block.
        """
        q = int(query_tokens)
        if self.masked_only:
            total = self.rounds
            widths = [-(-q * (total - done) // total) for done in range(total)]
        else:
            widths = [q] * self.rounds
        if self.has_kv_pass:
            widths.append(q)
        return widths

    def kv_fetch_tokens(self, query_tokens: int, context_len: int) -> int:
        """Cached tokens read over all calls on one block.

        A call attends to ``context_len`` keys and projects its own positions,
        so it fetches the rest: the committed prefix, and under ``masked_only``
        the block positions it no longer recomputes.
        """
        return sum(int(context_len) - width for width in self.call_widths(query_tokens))

    def model_calls(self, decode_len: int) -> int:
        """Decode forward passes of the model for ``decode_len`` output tokens."""
        blocks = self.full_blocks(decode_len) + (1 if self.tail_tokens(decode_len) else 0)
        return blocks * self.calls_per_block

    def position_passes(self, decode_len: int) -> int:
        """Positions computed over all decode calls of one sequence.

        The class slides call one position in one call a position-pass. Normal
        decode makes one per output token. A block of ``q`` tokens makes
        ``q * (R + 1)``, less under ``masked_only`` and ``q * R`` without the
        K/V pass.
        """
        full = self.full_blocks(decode_len) * sum(self.call_widths(self.block_size))
        tail = self.tail_tokens(decode_len)
        return full + (sum(self.call_widths(tail)) if tail else 0)

    def peak_query_tokens(self, decode_len: int) -> int:
        """Widest decode call, which sets the decode activation footprint."""
        return max(1, min(self.block_size, int(decode_len)))
