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

"""
LLM Inference Simulation - Extended Graph Generation for Prefill + Decode

This module extends RAPID-LLM's LLM training simulation to support full inference
workflows including both prefill and autoregressive decode phases.
"""

import math
import os
import shutil
from typing import Any, Callable, Dict, List, Tuple, Optional
from dataclasses import dataclass

from simulate_train_graph import Graph
import llm_util
from block_diffusion import DecodeSchedule
from train_timing import LLMExecutionDispatcher

@dataclass
class InferenceConfig:
    """Configuration for inference simulation parameters."""
    batch_size: int
    seq_len: int  # prefill sequence length
    decode_len: int  # number of decode steps
    hidden_dim: int
    num_heads: int
    kv_heads: int
    intermediate_size: int
    vocab_size: int
    num_layers: int
    use_moe: bool 
    num_experts: int
    top_k: int

    
    moe_dp: int = 1  # inference expert pool expansion (used to size MoE routing group)
    pp: int = 1  # layer parallel
    tp: int = 1  # tensor parallel degree
    cp: int = 1  # context parallel degree
    tp_sp: bool = False  # sequence-parallel toggle
    # Decode sampling configuration
    sample_every: int = 32  # Sample every N decode steps

@dataclass
class DecodeSample:
    """Represents a sampled decode step with execution results."""
    step_id: int
    current_seq_len: int
    execution_time: float
    execution_energy: float
    graph_root: Any
    kv_cache_tokens: int
    # Time of the calls that precede this step's tokens. None means the whole step.
    # Block diffusion finishes its tokens one call early: the K/V pass comes after them.
    first_token_time: Optional[float] = None
    # GEMM floating-point operations of the step, all of its calls and the whole batch.
    flops: float = 0.0


class DecodeGraph(Graph):
    """
    Graph builder for autoregressive decode phase.

    Extends the base Graph class to handle step-by-step token generation
    with evolving sequence lengths and KV-cache considerations.
    """

    def __init__(
        self,
        config: InferenceConfig,
        hw_config,
        model_config,
        time_calc_cls: Callable[..., Any],
        use_moe,
        num_experts,
        top_k,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.config = config
        self.hw_config = hw_config
        self.model_config = model_config
        self.time_calc_cls = time_calc_cls
        self._decode_sample_root: Optional[str] = None
        self._last_call_flops: float = 0.0
        self.use_moe = config.use_moe
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        # Mirror MoE configuration expected by shared GEMM utilities
        self.moe_num_experts = int(getattr(config, "num_experts", 1) or 1)
        self.moe_top_k = int(getattr(config, "top_k", 1) or 1)
        model_cfg = getattr(model_config, "model_config", None)
        self.moe_intermediate_size = int(
            getattr(model_cfg, "moe_intermediate_size", getattr(config, "intermediate_size", 0))
        )
        self.n_shared_experts = int(getattr(model_cfg, "n_shared_experts", 0) or 0)
        self.head_dim = getattr(model_cfg, "head_dim", None)
        attention_cfg = getattr(model_cfg, "attention", None)
        self.attention_type = getattr(attention_cfg, "attention_type", "mha")
        self.kv_lora_rank = getattr(attention_cfg, "kv_lora_rank", None)
        self.q_lora_rank = getattr(attention_cfg, "q_lora_rank", None)
        self.qk_nope_head_dim = getattr(attention_cfg, "qk_nope_head_dim", None)
        self.qk_rope_head_dim = getattr(attention_cfg, "qk_rope_head_dim", None)
        self.v_head_dim = getattr(attention_cfg, "v_head_dim", None)
        self.run_type = str(getattr(model_cfg, "run_type", "inference")).lower()

    def build_decode_graph(self) -> Tuple[float, float, List[DecodeSample]]:
        """
        Build decode phase using sample-based approach for efficiency.

        Instead of simulating every decode step, we sample at regular intervals
        and integrate between sample points using linear interpolation.

        Block diffusion (project_param.decode_mode) runs the same sampler over
        blocks instead of tokens. A step is then one block: ``rounds`` model
        calls of ``block_size`` new positions each and one more to save the
        block's keys and values, all at the same context, so the block costs
        exactly ``rounds + 1`` times one call. A shorter last block is priced on
        its own and added after the integration. Autoregressive decode is the
        one-token, one-call case of the same loop.

        The optional ``skip_kv_pass`` and ``masked_only`` switches change the
        list of calls a block makes (``DecodeSchedule.call_widths``); each
        distinct call width is priced once per sampled block.

        Returns:
            Tuple of (total_decode_time, total_decode_energy, list_of_decode_samples)
        """
        schedule = DecodeSchedule.from_project_param(getattr(self.model_config, "project_param", None))
        decode_len = self.config.decode_len
        # Course helper H2: new tokens per decode call.
        query_tokens = schedule.block_size
        rounds = schedule.rounds
        n_steps = schedule.full_blocks(decode_len)
        tail_tokens = schedule.tail_tokens(decode_len)

        # Determine decode steps we actually simulate
        sample_points = self._generate_sample_points(n_steps)

        # Execute graphs at sample points
        decode_samples = []
        for step_id in sample_points:
            generated_tokens = (step_id + 1) * query_tokens
            decode_samples.append(
                self._price_decode_step(
                    step_id=step_id,
                    total_seq_len=self.config.seq_len + generated_tokens,
                    query_tokens=query_tokens,
                    schedule=schedule,
                )
            )

        total_decode_time, total_decode_energy = 0.0, 0.0
        if decode_samples:
            total_decode_time, total_decode_energy = self._integrate_decode_samples(decode_samples, n_steps)

        if tail_tokens:
            tail_sample = self._price_decode_step(
                step_id=n_steps,
                total_seq_len=self.config.seq_len + decode_len,
                query_tokens=tail_tokens,
                schedule=schedule,
            )
            decode_samples.append(tail_sample)
            total_decode_time += tail_sample.execution_time
            total_decode_energy += tail_sample.execution_energy

        if schedule.is_block_diffusion:
            switches = ""
            if schedule.skip_kv_pass or schedule.masked_only:
                switches = f", skip_kv_pass={schedule.skip_kv_pass}, masked_only={schedule.masked_only}"
            print(
                f"[block-diffusion] block_size={schedule.block_size}, rounds={rounds}, "
                f"blocks={n_steps + (1 if tail_tokens else 0)}, model_calls={schedule.model_calls(decode_len)}, "
                f"decode_tokens={decode_len}, decode_time={total_decode_time:.4f}s{switches}"
            )

        return total_decode_time, total_decode_energy, decode_samples

    def _price_decode_step(
        self,
        *,
        step_id: int,
        total_seq_len: int,
        query_tokens: int,
        schedule: DecodeSchedule,
    ) -> DecodeSample:
        """Price one decode step: a token, or a block and all of its model calls.

        The schedule lists the query width of every call on the block. All of
        them attend to the same ``total_seq_len`` keys. Each distinct width is
        priced once and multiplied by how often it occurs, so a block of
        identical calls is ``call_time`` times the number of calls.
        """
        widths = schedule.call_widths(query_tokens)
        priced: Dict[int, Tuple[float, float]] = {}
        call_flops: Dict[int, float] = {}
        for width in widths:
            if width not in priced:
                priced[width] = self._price_decode_call(
                    step_id=step_id,
                    total_seq_len=total_seq_len,
                    query_tokens=width,
                    # Narrower calls of the same block keep their own debug artifacts.
                    sample_label=None if width == query_tokens else f"q{width}",
                )
                call_flops[width] = self._last_call_flops

        block_time, block_energy = self._calls_cost(widths, priced)
        block_flops = sum(call_flops[width] for width in widths)
        first_token_time, _ = self._calls_cost(widths[: schedule.calls_before_first_token], priced)
        if schedule.is_block_diffusion:
            if len(priced) == 1 and schedule.skip_kv_pass:
                call_time = priced[query_tokens][0]
                print(
                    f"[block-diffusion] block {step_id}: tokens={query_tokens}, context={total_seq_len}, "
                    f"calls={len(widths)}, call_time={call_time:.4f}s, block_time={block_time:.4f}s"
                )
            else:
                call_times = ", ".join(f"{width}: {priced[width][0]:.4f}s" for width in priced)
                print(
                    f"[block-diffusion] block {step_id}: tokens={query_tokens}, context={total_seq_len}, "
                    f"calls={len(widths)}, call_widths={widths}, call_time_by_width={{{call_times}}}, "
                    f"first_token_time={first_token_time:.4f}s, block_time={block_time:.4f}s"
                )

        return DecodeSample(
            step_id=step_id,
            current_seq_len=total_seq_len,
            execution_time=block_time,
            execution_energy=block_energy,
            graph_root=None,
            kv_cache_tokens=total_seq_len,
            first_token_time=first_token_time,
            flops=block_flops,
        )

    def _price_decode_call(
        self,
        *,
        step_id: int,
        total_seq_len: int,
        query_tokens: int,
        sample_label: Optional[str] = None,
    ) -> Tuple[float, float]:
        """Time and energy of one model call: ``query_tokens`` new positions over ``total_seq_len`` keys."""
        gemm_shapes = llm_util.process_decode_gemm_shapes(
            self,
            batch_size=self.config.batch_size,
            current_seq_len=total_seq_len,
            d_model=self.config.hidden_dim,
            num_heads=self.config.num_heads,
            kv_heads=self.config.kv_heads,
            intermediate_size=self.moe_intermediate_size if self.use_moe else self.config.intermediate_size,
            vocab_size=self.config.vocab_size,
            model_type=self.model_config.model_config.model_type,
            query_tokens=query_tokens,
        )

        return self._execute_decode_step(
            step_id=step_id,
            total_seq_len=total_seq_len,
            gemm_shapes=gemm_shapes,
            query_tokens=query_tokens,
            sample_label=sample_label,
        )

    @staticmethod
    def _calls_cost(widths: List[int], priced: Dict[int, Tuple[float, float]]) -> Tuple[float, float]:
        """Total time and energy of the calls in ``widths``.

        Equal widths are one multiplication, ``call * count``, not a running
        sum, so ``rounds`` identical calls give the same float as before the
        optional switches existed.
        """
        counts: Dict[int, int] = {}
        for width in widths:
            counts[width] = counts.get(width, 0) + 1
        total_time: Optional[float] = None
        total_energy: Optional[float] = None
        for width, count in counts.items():
            call_time, call_energy = priced[width]
            time = call_time * count
            energy = call_energy * count
            total_time = time if total_time is None else total_time + time
            total_energy = energy if total_energy is None else total_energy + energy
        return (total_time or 0.0), (total_energy or 0.0)

    def _generate_sample_points(self, n_steps: Optional[int] = None) -> List[int]:
        """Generate decode step sample points based on sampling configuration.

        ``n_steps`` is the number of steps to cover: decode tokens by default,
        full blocks for block diffusion.
        """
        if n_steps is None:
            n_steps = self.config.decode_len
        if n_steps <= 0:
            return []
        sample_points = []

        # Always sample step 0 (first decode step)
        sample_points.append(0)

        # Sample at regular intervals
        for step_id in range(self.config.sample_every - 1, n_steps, self.config.sample_every):
            sample_points.append(step_id)

        # Always sample the last step if configured
        last_step = n_steps - 1
        if last_step not in sample_points:
            sample_points.append(last_step)

        return sorted(sample_points)

    def _execute_decode_step(
        self,
        *,
        step_id: int,
        total_seq_len: int,
        gemm_shapes: Dict[str, Tuple[int, ...]],
        query_tokens: int = 1,
        sample_label: Optional[str] = None,
    ) -> float:
        """Execute decode step using appropriate RAPID-LLM execution mode.

        ``sample_label`` tells apart several calls priced for the same step
        (block diffusion with ``masked_only``) in the log and the debug folder.
        """

        if not self.hw_config or not self.model_config:
            raise RuntimeError("Hardware config and model config are required for decode step execution.")
        if not self.time_calc_cls:
            raise RuntimeError("time_calc_cls must be provided for decode execution.")

        temp_time_calc = self.time_calc_cls(
            hw_config=self.hw_config,
            model_config=self.model_config,
            mode="LLM",
            output_dir="./output/LLM/",
        )

        base_dir = temp_time_calc.output_dir.rstrip(os.sep)
        sample_dir = None
        if self._debug_graphs_enabled():
            step_dir = f"step_{step_id:04d}" + (f"_{sample_label}" if sample_label else "")
            sample_dir = os.path.join(base_dir, "decode_samples", step_dir)
            root_dir = os.path.dirname(sample_dir)
            if self._decode_sample_root is None:
                self._decode_sample_root = root_dir
                if os.path.isdir(root_dir):
                    shutil.rmtree(root_dir, ignore_errors=True)
            os.makedirs(sample_dir, exist_ok=True)
            gemm_shapes_file = os.path.join(sample_dir, "decode_gemm_shapes.txt")
            with open(gemm_shapes_file, "w", encoding="utf-8") as f:
                for key, shape in gemm_shapes.items():
                    f.write(f"{key}: {shape}\n")
            prev_output_dir = temp_time_calc.output_dir
            temp_time_calc.output_dir = sample_dir

        execution_graphs, energy = temp_time_calc.prepare_decode_graphs(
            batch_size=self.config.batch_size,
            total_seq_len=total_seq_len,
            gemm_shapes=gemm_shapes,
            query_tokens=query_tokens,
        )
        (
            pipeline_graph,
            pipeline_root,
            _,
            _,
            transformer_graph,
            transformer_forward_root,
            transformer_backward_root,
            moe_transformer_graph,
            moe_transformer_forward_root,
            moe_transformer_backward_root,
            interconnect_params,
        ) = execution_graphs

        dispatcher = LLMExecutionDispatcher(
            time_calc=temp_time_calc,
            pipeline_graph=pipeline_graph,
            pipeline_root=pipeline_root,
            interconnect_params=interconnect_params,
            transformer_graph=transformer_graph,
            transformer_forward_root=transformer_forward_root,
            transformer_backward_root=transformer_backward_root,
            moe_transformer_graph=moe_transformer_graph,
            moe_transformer_forward_root=moe_transformer_forward_root,
            moe_transformer_backward_root=moe_transformer_backward_root,
        )

        result = dispatcher.run(temp_time_calc.execution_mode)
        # GEMM FLOPs of this call, counted by the timing object while it priced the call.
        self._last_call_flops = float(getattr(temp_time_calc, "last_decode_call_flops", 0.0) or 0.0)
        width_note = f", query_tokens={query_tokens}" if sample_label else ""
        if sample_dir:
            temp_time_calc.output_dir = prev_output_dir
            print(
                f"[decode] sample step {step_id}: seq_len={total_seq_len}{width_note}, "
                f"time={result.total_time:.4f}s, artifacts={sample_dir}"
            )
        else:
            print(
                f"[decode] sample step {step_id}: seq_len={total_seq_len}{width_note}, "
                f"time={result.total_time:.4f}s"
            )
        return result.total_time, energy

    def _integrate_decode_samples(
        self, samples: List[DecodeSample], n_steps: Optional[int] = None
    ) -> Tuple[float, float]:
        """
        Integrate execution times between sample points using linear interpolation.

        Since attention cost grows linearly, we can use trapezoid rule integration
        to get accurate total time from sparse samples. ``n_steps`` is the number
        of steps the samples span: decode tokens by default, full blocks for
        block diffusion.
        """
        if not samples:
            raise ValueError("No decode samples available for integration")
        if n_steps is None:
            n_steps = self.config.decode_len

        total_time = 0.0
        total_energy = 0.0

        for idx, sample in enumerate(samples):
            if idx == 0:
                total_time += sample.execution_time
                total_energy += sample.execution_energy
                if self._debug_graphs_enabled():
                    print(
                        f"[decode] integration seed step {sample.step_id:02d}: "
                        f"time={sample.execution_time:.4f}s, energy={sample.execution_energy:.4f}J"
                    )
                continue

            prev_sample = samples[idx - 1]
            step_gap = sample.step_id - prev_sample.step_id
            if step_gap <= 0:
                raise ValueError("Sample points must be strictly increasing")

            midpoint = 0.5 * (prev_sample.execution_time + sample.execution_time)
            segment_time = midpoint * step_gap
            total_time += segment_time

            midpoint_energy = 0.5 * (prev_sample.execution_energy + sample.execution_energy)
            segment_energy = midpoint_energy * step_gap
            total_energy += segment_energy

            print(
                f"[decode] integration segment {prev_sample.step_id}->{sample.step_id}: "
                f"width={step_gap}, midpoint={midpoint:.4f}s, contribution={segment_time:.4f}s"
            )

        last_sample = samples[-1]
        remaining_steps = n_steps - (last_sample.step_id + 1)
        if remaining_steps > 0:
            tail_time = remaining_steps * last_sample.execution_time
            total_time += tail_time
            total_energy += remaining_steps * last_sample.execution_energy
            print(
                f"[decode] integration tail from {last_sample.step_id} covering {remaining_steps} steps: "
                f"contribution={tail_time:.4f}s"
            )

        print(
            f"[decode] total interpolated decode time: {total_time:.4f}s, energy: {total_energy:.4f}J "
            f"from {len(samples)} samples"
        )

        return total_time, total_energy

    def _debug_graphs_enabled(self) -> bool:
        flag = os.environ.get("RAPID_VISUALIZE_GRAPHS")
        if flag is None:
            return False
        return flag.strip().lower() not in {"", "0", "false", "no"}



class InferenceEngine:
    """
    Main orchestrator for complete LLM inference simulation.

    Manages the transition from prefill to decode phases and coordinates
    the overall inference execution using existing RAPID-LLM infrastructure.
    """

    def __init__(
        self,
        config: InferenceConfig,
        hw_config=None,
        model_config=None,
        *,
        time_calc_cls: Optional[Callable[..., Any]] = None,
    ):
        self.config = config
        self.hw_config = hw_config
        self.model_config = model_config
        self.prefill_graph: Optional[Graph] = None
        self.decode_graph: Optional[DecodeGraph] = None
        self.time_calc_cls = time_calc_cls


    def _build_decode_graph(self) -> Tuple[float, List[DecodeSample]]:
        """
        Build decode phase using sample-based approach with proper RAPID-LLM integration.

        Returns:
            Tuple of (total_decode_time, decode_samples)
        """
        if self.time_calc_cls is None:
            raise RuntimeError("InferenceEngine requires time_calc_cls for decode graph building.")

        self.decode_graph = DecodeGraph(
            config=self.config,
            mode="inference",
            dp=1,
            pp=self.config.pp,
            tp=self.config.tp,
            cp=self.config.cp,
            ep=self.config.moe_dp,
            comp_times={},
            comm_metadata={},
            misc_metadata={
                "sequence_parallel": self.config.tp_sp,
            },
            hw_config=self.hw_config,
            model_config=self.model_config,
            time_calc_cls=self.time_calc_cls,
            use_moe=self.config.use_moe,
            num_experts=self.config.num_experts,
            top_k=self.config.top_k,
        )

        return self.decode_graph.build_decode_graph()
