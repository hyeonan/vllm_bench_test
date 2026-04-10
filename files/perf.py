# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Analytic flops/memory estimation module for transformer components,
to help derive MFU (Model Flops Utilization) stats for a running model.
"""

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import prometheus_client
import torch
from pydantic import BaseModel, Field, ValidationError, model_validator
from typing_extensions import Self

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    get_dtype_size,
    get_kv_cache_torch_dtype,
)
from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)


class InvalidComponent(Exception):
    """
    Custom exception to indicate that a certain ComponentMetric is not
    applicable to the given VllmConfig.
    """

    pass


#### Basic Data Types ####


@dataclass
class DebugPerfStats:
    ## Stats for debugging the metrics calculation
    calc_duration: float = 0.0  # time spent calculating these stats
    num_prefill_requests: int = 0
    num_decode_requests: int = 0
    context_breakdown: dict[str, int] | None = None
    num_flops_per_gpu_breakdown: dict[str, int] | None = None
    num_read_bytes_per_gpu_breakdown: dict[str, int] | None = None
    num_write_bytes_per_gpu_breakdown: dict[str, int] | None = None


@dataclass
class PerfStats:
    num_flops_per_gpu: int = 0
    num_read_bytes_per_gpu: int = 0
    num_write_bytes_per_gpu: int = 0
    debug_stats: DebugPerfStats | None = None


@dataclass
class ExecutionContext:
    """
    Represents an execution context for a batch of requests.

    This class aggregates statistics across multiple requests in a batch,
    separately tracking prefill and decode phases.

    Example)
    - Batch with one full prefill (2048 tokens) and one decode (1 token, 8192 context):
      ctx = ExecutionContext()
      ctx.add(2048, 2048, is_prefill=True)
      ctx.add(1, 8192, is_prefill=False)
    """

    # Prefill phase statistics
    num_prefill_requests: int = 0
    prefill_num_tokens: int = 0  # sum of num_tokens for prefill requests
    prefill_context_len: int = 0  # sum of context_len for prefill requests
    prefill_token_context_product: int = 0  # sum of (num_tokens * context_len)

    # Decode phase statistics
    num_decode_requests: int = 0
    decode_num_tokens: int = 0  # sum of num_tokens for decode requests
    decode_context_len: int = 0  # sum of context_len for decode requests
    decode_token_context_product: int = 0  # sum of (num_tokens * context_len)

    # Multimodal encoder statistics
    encoder_num_items: int = 0
    encoder_num_embeds: int = 0
    encoder_embeds_per_item: list[int] = field(default_factory=list)

    def add(self, num_tokens: int, context_len: int, is_prefill: bool) -> None:
        """Add a single request's statistics to this batch context."""
        if is_prefill:
            self.num_prefill_requests += 1
            self.prefill_num_tokens += num_tokens
            self.prefill_context_len += context_len
            self.prefill_token_context_product += num_tokens * context_len
        else:
            self.num_decode_requests += 1
            self.decode_num_tokens += num_tokens
            self.decode_context_len += context_len
            self.decode_token_context_product += num_tokens * context_len

    def add_encoder(self, num_embeds: int, num_items: int = 1) -> None:
        """Add scheduled multimodal encoder workload for this step."""
        if num_embeds <= 0 or num_items <= 0:
            return
        self.encoder_num_items += num_items
        self.encoder_num_embeds += num_embeds
        self.encoder_embeds_per_item.extend([num_embeds] * num_items)

    def total_num_tokens(self) -> int:
        """Total number of tokens across all requests in the batch."""
        return self.prefill_num_tokens + self.decode_num_tokens

    def total_token_context_product(self) -> int:
        """Total sum of (num_tokens * context_len) across all requests."""
        return self.prefill_token_context_product + self.decode_token_context_product

    def num_logits_tokens(self) -> int:
        """Number of tokens that require logits computation (unembedding).

        For prefill, only the last token per request needs logits.
        For decode, all tokens need logits.
        """
        return self.num_prefill_requests + self.decode_num_tokens

    @classmethod
    def from_single_request(
        cls, num_tokens: int, context_len: int, is_prefill: bool
    ) -> "ExecutionContext":
        """Create an ExecutionContext from a single request.

        This is a convenience method primarily for testing.
        """
        ctx = cls()
        ctx.add(num_tokens, context_len, is_prefill)
        return ctx


class ParsedArgs:
    """
    Syntactic sugar so that Parsers can use dot notations
    to access/update the parsed arguments.

    e.g.)
        args = ParsedArgs()
        args.x = 3
        args.y = args.x + 1
    """

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)

    def model_dump(self) -> dict[str, Any]:
        return vars(self).copy()


#### Abstract ####


class Parser(Protocol):
    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        """
        Parse the vllm config and update the current ParsedArgs and pass it on.
        If the parser isn't applicable to the vllm_config, it will do nothing.
        """
        ...


class ParserChain:
    """
    Applies chain of parser in a sequential order.
    Later parsers might overwrite results from previous parsers,
    so parsers should be chained in the appropriate order if they
    are not mutually exclusive.
    """

    def __init__(self, *parsers: Parser) -> None:
        self.parsers = list(parsers)

    def add_parser(self, parser: Parser) -> None:
        self.parsers.append(parser)

    def parse(self, vllm_config: VllmConfig) -> ParsedArgs:
        args = ParsedArgs()
        for parser in self.parsers:
            args = parser.parse(args, vllm_config)
        return args


_COMPONENT_METRICS_REGISTRY: dict[str, type["ComponentMetrics"]] = {}


class ComponentMetrics(BaseModel, ABC):
    """
    Each concrete ComponentMetrics class is associated with:
    - fields that are required for metric derivation
      (fields are specified/validated through pydantic model)
    - parser to parse VllmConfig into fields
    - metric methods that derive flops/bytes for a given execution context
    """

    @classmethod
    @abstractmethod
    def component_type(cls) -> str: ...

    @classmethod
    @abstractmethod
    def get_parser(cls) -> ParserChain:
        """
        Return a ParserChain that provides values for all required fields.
        The returned parser chain must populate ParsedArgs with values for every
        field defined on this ComponentMetrics class. Missing fields will cause
        a ValidationError when from_vllm_config() is called.
        See individual Parser docstrings for which args they provide, and field
        comments on ComponentMetrics subclasses for which parser provides each field.
        """
        ...

    def __init_subclass__(cls):
        _COMPONENT_METRICS_REGISTRY[cls.component_type()] = cls

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> Self:
        """
        Instantiate this class from VllmConfig.
        Raises ValidationError if parsing fails.
        """

        parser = cls.get_parser()
        parsed_args = parser.parse(vllm_config)
        try:
            return cls.model_validate(parsed_args.model_dump())
        except ValidationError as e:
            raise InvalidComponent(f"Invalid {cls.component_type()} config: {e}") from e

    @classmethod
    def registered_metrics(cls) -> Iterable[type["ComponentMetrics"]]:
        return iter(_COMPONENT_METRICS_REGISTRY.values())

    @abstractmethod
    def get_num_flops_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]: ...

    @abstractmethod
    def get_read_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]: ...

    @abstractmethod
    def get_write_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]: ...

    def get_num_flops(self, ctx: ExecutionContext, per_gpu: bool = True) -> int:
        return sum(self.get_num_flops_breakdown(ctx, per_gpu).values())

    def get_read_bytes(self, ctx: ExecutionContext, per_gpu: bool = True) -> int:
        return sum(self.get_read_bytes_breakdown(ctx, per_gpu).values())

    def get_write_bytes(self, ctx: ExecutionContext, per_gpu: bool = True) -> int:
        return sum(self.get_write_bytes_breakdown(ctx, per_gpu).values())


#### parsers ####


class BaseConfigParser(Parser):
    """
    Parses base model configuration.
    Provides: vocab_size, hidden_size, num_attention_heads, num_hidden_layers,
    weight_byte_size, activation_byte_size, dp_size, tp_size, pp_size, enable_ep
    """

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        model_config = vllm_config.model_config

        args.vocab_size = model_config.get_vocab_size()
        args.hidden_size = model_config.get_hidden_size()
        # NOTE: model_config.get_attention_heads() divide by TP
        # so we access field manually here to get total num_heads
        args.num_attention_heads = get_required(
            model_config.hf_text_config, "num_attention_heads"
        )
        args.num_hidden_layers = get_required(
            model_config.hf_text_config, "num_hidden_layers"
        )

        model_dtype = vllm_config.model_config.dtype

        if isinstance(model_dtype, torch.dtype):
            torch_dtype = model_dtype
        elif isinstance(model_dtype, str) and model_dtype in STR_DTYPE_TO_TORCH_DTYPE:
            torch_dtype = STR_DTYPE_TO_TORCH_DTYPE[model_dtype]
        else:
            # FIXME: handle this better
            logger.warning(
                "Unknown model_dtype %s, defaulting to bfloat16",
                model_dtype,
            )
            torch_dtype = torch.bfloat16

        args.weight_byte_size = get_dtype_size(torch_dtype)

        # FIXME: handle this better by parsing whether activations use
        # bf16, fp32, etc...
        args.activation_byte_size = 2

        args.dp_size = vllm_config.parallel_config.data_parallel_size
        args.tp_size = vllm_config.parallel_config.tensor_parallel_size
        args.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        args.enable_ep = vllm_config.parallel_config.enable_expert_parallel

        return args


#### Attention ####


class BaseAttentionConfigParser(Parser):
    """
    Parses attention-specific configuration.
    Provides: num_key_value_heads, head_dim, cache_byte_size
    """

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        model_config = vllm_config.model_config

        args.num_key_value_heads = model_config.get_total_num_kv_heads()
        args.head_dim = model_config.get_head_size()

        model_dtype = vllm_config.model_config.dtype
        cache_dtype = vllm_config.cache_config.cache_dtype

        kv_cache_torch_dtype = get_kv_cache_torch_dtype(cache_dtype, model_dtype)
        args.cache_byte_size = get_dtype_size(kv_cache_torch_dtype)

        return args


class AttentionLayerTypeParser(Parser):
    """Parses mixed-attention settings (full vs linear attention)."""

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        cfg = vllm_config.model_config.hf_config
        if hasattr(cfg, "text_config") and cfg.text_config is not None:
            cfg = cfg.text_config

        layer_types = getattr(cfg, "layer_types", None)
        if isinstance(layer_types, list) and layer_types:
            num_full = layer_types.count("full_attention")
            num_linear = layer_types.count("linear_attention")
            # Treat unknown types conservatively as full-attention.
            num_unknown = max(0, len(layer_types) - num_full - num_linear)
            num_full += num_unknown
        else:
            num_full = args.num_hidden_layers
            num_linear = 0

        if num_full + num_linear <= 0:
            num_full = args.num_hidden_layers
            num_linear = 0

        args.num_full_attention_layers = max(0, int(num_full))
        args.num_linear_attention_layers = max(0, int(num_linear))

        args.attn_output_gate = bool(getattr(cfg, "attn_output_gate", False))
        args.linear_num_key_heads = int(
            getattr(cfg, "linear_num_key_heads", args.num_key_value_heads)
        )
        args.linear_num_value_heads = int(
            getattr(cfg, "linear_num_value_heads", args.num_key_value_heads)
        )
        args.linear_key_head_dim = int(getattr(cfg, "linear_key_head_dim", args.head_dim))
        args.linear_value_head_dim = int(
            getattr(cfg, "linear_value_head_dim", args.head_dim)
        )
        args.linear_conv_kernel_dim = int(getattr(cfg, "linear_conv_kernel_dim", 1))

        return args


class LinearAttentionStateDtypeParser(Parser):
    """Parses linear-attention state cache dtypes for byte-accurate estimates."""

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        model_dtype = vllm_config.model_config.dtype
        cache_cfg = vllm_config.cache_config

        conv_state_dtype = get_kv_cache_torch_dtype(
            cache_cfg.mamba_cache_dtype, model_dtype
        )

        ssm_cache_dtype = cache_cfg.mamba_ssm_cache_dtype
        if ssm_cache_dtype == "auto":
            ssm_state_dtype = conv_state_dtype
        elif isinstance(ssm_cache_dtype, torch.dtype):
            ssm_state_dtype = ssm_cache_dtype
        elif (
            isinstance(ssm_cache_dtype, str)
            and ssm_cache_dtype in STR_DTYPE_TO_TORCH_DTYPE
        ):
            ssm_state_dtype = STR_DTYPE_TO_TORCH_DTYPE[ssm_cache_dtype]
        else:
            logger.warning(
                "Unknown mamba_ssm_cache_dtype=%s; fallback to mamba_cache_dtype",
                ssm_cache_dtype,
            )
            ssm_state_dtype = conv_state_dtype

        args.linear_conv_state_byte_size = get_dtype_size(conv_state_dtype)
        args.linear_ssm_state_byte_size = get_dtype_size(ssm_state_dtype)
        return args


class AttentionQuantizationConfigParser(Parser):
    """
    Parses quantization configuration for attention layers.
    Overrides: weight_byte_size
    """

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        cfg = vllm_config.quant_config

        if cfg is None:
            return args

        quant_method = cfg.get_name()
        if quant_method in ["fp8", "fbgemm_fp8"]:
            # FIXME: This is a hacky coarse-grained fp8 quantization detection.
            # FIXME: These configs also have concept of "ignored layers" and we
            # need to solve the same problem as above.
            args.weight_byte_size = 1
        elif quant_method == "mxfp4":
            # FIXME: Also has "ignored layers" issue above
            args.weight_byte_size = 0.5
        else:
            # FIXME: Add more parsing logic for different quant methods.
            raise InvalidComponent

        return args


class AttentionMetrics(ComponentMetrics):
    # From BaseConfigParser
    num_hidden_layers: int = Field(..., gt=0)
    hidden_size: int = Field(..., gt=0)
    num_attention_heads: int = Field(..., gt=0)
    activation_byte_size: int = Field(..., gt=0)
    tp_size: int = Field(..., gt=0)
    pp_size: int = Field(..., gt=0)

    # From BaseAttentionConfigParser
    num_key_value_heads: int = Field(..., gt=0)
    head_dim: int = Field(..., gt=0)
    cache_byte_size: int = Field(..., gt=0)

    # From AttentionLayerTypeParser
    num_full_attention_layers: int = Field(..., ge=0)
    num_linear_attention_layers: int = Field(..., ge=0)
    attn_output_gate: bool = Field(False)
    linear_num_key_heads: int = Field(..., ge=0)
    linear_num_value_heads: int = Field(..., ge=0)
    linear_key_head_dim: int = Field(..., ge=0)
    linear_value_head_dim: int = Field(..., ge=0)
    linear_conv_kernel_dim: int = Field(..., ge=0)
    linear_conv_state_byte_size: int = Field(..., gt=0)
    linear_ssm_state_byte_size: int = Field(..., gt=0)

    # From BaseConfig Parser, overridden by AttentionQuantizationConfigParser
    weight_byte_size: int | float = Field(..., gt=0)

    @classmethod
    def component_type(cls) -> str:
        return "attn"

    @classmethod
    def get_parser(cls) -> ParserChain:
        return ParserChain(
            BaseConfigParser(),
            BaseAttentionConfigParser(),
            AttentionLayerTypeParser(),
            LinearAttentionStateDtypeParser(),
            AttentionQuantizationConfigParser(),
        )

    @staticmethod
    def _to_int(x: float) -> int:
        return max(0, int(round(float(x))))

    def _split_layers(self, num_layers: int, per_gpu: bool) -> float:
        if not per_gpu:
            return float(num_layers)
        return float(num_layers) / max(1, self.pp_size)

    def _split_query_heads(self, num_heads: int, per_gpu: bool) -> float:
        if not per_gpu:
            return float(num_heads)
        return float(num_heads) / max(1, self.tp_size)

    def _split_kv_heads(self, num_heads: int, per_gpu: bool) -> float:
        if not per_gpu:
            return float(num_heads)
        if num_heads >= self.tp_size:
            return float(num_heads) / max(1, self.tp_size)
        # KV heads are replicated when kv_heads < tp_size.
        return 1.0

    def _resolve_layer_counts(self, per_gpu: bool) -> tuple[float, float]:
        l_full = self.num_full_attention_layers
        l_linear = self.num_linear_attention_layers
        if l_full + l_linear <= 0:
            l_full = self.num_hidden_layers
            l_linear = 0
        return self._split_layers(l_full, per_gpu), self._split_layers(l_linear, per_gpu)

    def get_num_flops_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        D = float(self.hidden_size)
        d = float(self.head_dim)
        T = float(ctx.total_num_tokens())
        TC = float(ctx.total_token_context_product())

        l_full, l_linear = self._resolve_layer_counts(per_gpu)
        q_full = self._split_query_heads(self.num_attention_heads, per_gpu)
        kv_full = self._split_kv_heads(self.num_key_value_heads, per_gpu)

        q_factor_full = (2.0 * q_full) if self.attn_output_gate else q_full

        # Qwen3.5 linear-attention (Gated DeltaNet) dimensions.
        k_linear = self._split_kv_heads(self.linear_num_key_heads, per_gpu)
        v_linear = self._split_kv_heads(self.linear_num_value_heads, per_gpu)
        dk_linear = float(max(1, self.linear_key_head_dim))
        dv_linear = float(max(1, self.linear_value_head_dim))
        conv_kernel = float(max(1, self.linear_conv_kernel_dim))
        key_dim_linear = k_linear * dk_linear
        value_dim_linear = v_linear * dv_linear
        conv_dim_linear = 2.0 * key_dim_linear + value_dim_linear

        flops: dict[str, int] = {}

        if l_full > 0:
            flops["full_qkv_proj"] = self._to_int(
                2.0 * T * D * (q_factor_full + 2.0 * kv_full) * d * l_full
            )
            flops["full_attn_qk"] = self._to_int(2.0 * q_full * TC * d * l_full)
            flops["full_attn_av"] = self._to_int(2.0 * q_full * TC * d * l_full)
            flops["full_out_proj"] = self._to_int(2.0 * T * D * q_full * d * l_full)
            # Extra ops omitted in the original estimator (norm/rope/gate).
            flops["full_qk_norm_rope"] = self._to_int(
                12.0 * T * (q_full + kv_full) * d * l_full
            )
            if self.attn_output_gate:
                flops["full_output_gate"] = self._to_int(8.0 * T * q_full * d * l_full)

        if l_linear > 0:
            flops["linear_in_proj_qkvz"] = self._to_int(
                2.0 * T * D * (2.0 * key_dim_linear + 2.0 * value_dim_linear) * l_linear
            )
            flops["linear_in_proj_ba"] = self._to_int(2.0 * T * D * (2.0 * v_linear) * l_linear)
            flops["linear_conv1d"] = self._to_int(
                2.0 * T * conv_kernel * conv_dim_linear * l_linear
            )
            # Recurrent update with state matrix [v_head, dv, dk].
            flops["linear_recurrent_core"] = self._to_int(
                4.0 * T * v_linear * dv_linear * dk_linear * l_linear
            )
            flops["linear_out_proj"] = self._to_int(
                2.0 * T * value_dim_linear * D * l_linear
            )
            flops["linear_norm_gate"] = self._to_int(8.0 * T * value_dim_linear * l_linear)

        return flops

    def get_read_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        D = float(self.hidden_size)
        d = float(self.head_dim)
        T = float(ctx.total_num_tokens())
        t_prefill = float(ctx.prefill_num_tokens)
        t_decode = float(ctx.decode_num_tokens)
        c_prefill = float(ctx.prefill_context_len)
        c_decode = float(ctx.decode_context_len)

        l_full, l_linear = self._resolve_layer_counts(per_gpu)
        q_full = self._split_query_heads(self.num_attention_heads, per_gpu)
        kv_full = self._split_kv_heads(self.num_key_value_heads, per_gpu)
        q_factor_full = (2.0 * q_full) if self.attn_output_gate else q_full

        k_linear = self._split_kv_heads(self.linear_num_key_heads, per_gpu)
        v_linear = self._split_kv_heads(self.linear_num_value_heads, per_gpu)
        dk_linear = float(max(1, self.linear_key_head_dim))
        dv_linear = float(max(1, self.linear_value_head_dim))
        conv_kernel = float(max(1, self.linear_conv_kernel_dim))
        key_dim_linear = k_linear * dk_linear
        value_dim_linear = v_linear * dv_linear
        conv_dim_linear = 2.0 * key_dim_linear + value_dim_linear

        read_bytes: dict[str, int] = {}

        if l_full > 0:
            read_bytes["full_qkv_input"] = self._to_int(
                T * D * self.activation_byte_size * l_full
            )
            read_bytes["full_qkv_weight"] = self._to_int(
                D * (q_factor_full + 2.0 * kv_full) * d * self.weight_byte_size * l_full
            )
            attn_in = 0.0
            if t_prefill > 0:
                attn_in += (
                    (t_prefill * q_full + 2.0 * c_prefill * kv_full)
                    * d
                    * self.activation_byte_size
                    * l_full
                )
            if t_decode > 0:
                attn_in += (
                    t_decode * q_full * d * self.activation_byte_size * l_full
                    + 2.0 * c_decode * kv_full * d * self.cache_byte_size * l_full
                )
            read_bytes["full_attn_input"] = self._to_int(attn_in)
            read_bytes["full_out_input"] = self._to_int(
                T * q_full * d * self.activation_byte_size * l_full
            )
            read_bytes["full_out_weight"] = self._to_int(
                q_full * d * D * self.weight_byte_size * l_full
            )

        if l_linear > 0:
            state_elems = T * v_linear * dv_linear * dk_linear * l_linear
            read_bytes["linear_in_proj_input"] = self._to_int(
                T * D * self.activation_byte_size * l_linear
            )
            read_bytes["linear_in_proj_qkvz_weight"] = self._to_int(
                D
                * (2.0 * key_dim_linear + 2.0 * value_dim_linear)
                * self.weight_byte_size
                * l_linear
            )
            read_bytes["linear_in_proj_ba_weight"] = self._to_int(
                D * (2.0 * v_linear) * self.weight_byte_size * l_linear
            )
            read_bytes["linear_conv_input_state"] = self._to_int(
                T
                * conv_dim_linear
                * conv_kernel
                * self.linear_conv_state_byte_size
                * l_linear
            )
            read_bytes["linear_conv_weight"] = self._to_int(
                conv_dim_linear * conv_kernel * self.weight_byte_size * l_linear
            )
            read_bytes["linear_recurrent_state"] = self._to_int(
                state_elems * self.linear_ssm_state_byte_size
            )
            read_bytes["linear_out_input"] = self._to_int(
                T * value_dim_linear * self.activation_byte_size * l_linear
            )
            read_bytes["linear_out_weight"] = self._to_int(
                value_dim_linear * D * self.weight_byte_size * l_linear
            )

        return read_bytes

    def get_write_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        D = float(self.hidden_size)
        d = float(self.head_dim)
        T = float(ctx.total_num_tokens())

        l_full, l_linear = self._resolve_layer_counts(per_gpu)
        q_full = self._split_query_heads(self.num_attention_heads, per_gpu)
        kv_full = self._split_kv_heads(self.num_key_value_heads, per_gpu)
        q_factor_full = (2.0 * q_full) if self.attn_output_gate else q_full

        k_linear = self._split_kv_heads(self.linear_num_key_heads, per_gpu)
        v_linear = self._split_kv_heads(self.linear_num_value_heads, per_gpu)
        dk_linear = float(max(1, self.linear_key_head_dim))
        dv_linear = float(max(1, self.linear_value_head_dim))
        conv_kernel = float(max(1, self.linear_conv_kernel_dim))
        key_dim_linear = k_linear * dk_linear
        value_dim_linear = v_linear * dv_linear
        conv_dim_linear = 2.0 * key_dim_linear + value_dim_linear
        state_elems = T * v_linear * dv_linear * dk_linear * l_linear

        write_bytes: dict[str, int] = {}

        if l_full > 0:
            write_bytes["full_qkv_output"] = self._to_int(
                T * (q_factor_full + 2.0 * kv_full) * d * self.activation_byte_size * l_full
            )
            write_bytes["full_kv_cache"] = self._to_int(
                2.0 * T * kv_full * d * self.cache_byte_size * l_full
            )
            write_bytes["full_out_output"] = self._to_int(
                T * D * self.activation_byte_size * l_full
            )

        if l_linear > 0:
            write_bytes["linear_proj_output"] = self._to_int(
                T
                * (2.0 * key_dim_linear + 2.0 * value_dim_linear + 2.0 * v_linear)
                * self.activation_byte_size
                * l_linear
            )
            write_bytes["linear_conv_output"] = self._to_int(
                T * conv_dim_linear * self.activation_byte_size * l_linear
            )
            write_bytes["linear_recurrent_state"] = self._to_int(
                state_elems * self.linear_ssm_state_byte_size
            )
            write_bytes["linear_out_output"] = self._to_int(
                T * D * self.activation_byte_size * l_linear
            )
            # Decode/prefill both update convolution state cache.
            write_bytes["linear_conv_state"] = self._to_int(
                T
                * conv_dim_linear
                * conv_kernel
                * self.linear_conv_state_byte_size
                * l_linear
            )

        return write_bytes


#### Vision Encoder ####


class VisionEncoderConfigParser(Parser):
    """Parses multimodal vision-encoder configuration (if available)."""

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        cfg = vllm_config.model_config.hf_config
        if not hasattr(cfg, "vision_config") or cfg.vision_config is None:
            raise InvalidComponent("Model has no vision_config")

        vision_cfg = cfg.vision_config
        args.vision_depth = int(get_required(vision_cfg, "depth"))
        args.vision_hidden_size = int(get_required(vision_cfg, "hidden_size"))
        args.vision_num_heads = int(get_required(vision_cfg, "num_heads"))
        args.vision_intermediate_size = int(
            getattr(vision_cfg, "intermediate_size", args.vision_hidden_size * 4)
        )
        args.vision_patch_size = int(getattr(vision_cfg, "patch_size", 14))
        args.vision_temporal_patch_size = int(
            getattr(vision_cfg, "temporal_patch_size", 2)
        )
        args.vision_in_channels = int(getattr(vision_cfg, "in_channels", 3))
        args.vision_spatial_merge_size = int(getattr(vision_cfg, "spatial_merge_size", 2))
        args.vision_out_hidden_size = int(
            getattr(vision_cfg, "out_hidden_size", args.hidden_size)
        )
        deepstack = getattr(vision_cfg, "deepstack_visual_indexes", [])
        args.vision_num_deepstack_mergers = int(len(deepstack) if deepstack else 0)
        return args


class VisionEncoderMetrics(ComponentMetrics):
    # From BaseConfigParser
    hidden_size: int = Field(..., gt=0)
    weight_byte_size: int | float = Field(..., gt=0)
    activation_byte_size: int = Field(..., gt=0)
    tp_size: int = Field(..., gt=0)

    # From VisionEncoderConfigParser
    vision_depth: int = Field(..., gt=0)
    vision_hidden_size: int = Field(..., gt=0)
    vision_num_heads: int = Field(..., gt=0)
    vision_intermediate_size: int = Field(..., gt=0)
    vision_patch_size: int = Field(..., gt=0)
    vision_temporal_patch_size: int = Field(..., gt=0)
    vision_in_channels: int = Field(..., gt=0)
    vision_spatial_merge_size: int = Field(..., gt=0)
    vision_out_hidden_size: int = Field(..., gt=0)
    vision_num_deepstack_mergers: int = Field(0, ge=0)

    @classmethod
    def component_type(cls) -> str:
        return "vision_encoder"

    @classmethod
    def get_parser(cls) -> ParserChain:
        return ParserChain(
            BaseConfigParser(),
            VisionEncoderConfigParser(),
        )

    @staticmethod
    def _to_int(x: float) -> int:
        return max(0, int(round(float(x))))

    def _vision_workload(
        self, ctx: ExecutionContext
    ) -> tuple[float, float, float]:
        """Return (N_out_sum, N_pre_sum, N_pre_sq_sum)."""
        n_out = float(ctx.encoder_num_embeds)
        if n_out <= 0:
            return 0.0, 0.0, 0.0

        merge_unit = float(max(1, self.vision_spatial_merge_size) ** 2)
        per_item = ctx.encoder_embeds_per_item
        if per_item:
            n_pre_sum = float(sum(max(0, x) for x in per_item)) * merge_unit
            n_pre_sq_sum = float(
                sum((max(0, x) * merge_unit) ** 2 for x in per_item)
            )
        else:
            n_pre_sum = n_out * merge_unit
            n_pre_sq_sum = n_pre_sum * n_pre_sum
        return n_out, n_pre_sum, n_pre_sq_sum

    def get_num_flops_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        n_out, n_pre_sum, n_pre_sq_sum = self._vision_workload(ctx)
        if n_out <= 0:
            return {}

        d = float(self.vision_hidden_size)
        h = float(self.vision_num_heads)
        hd = d / max(1.0, h)
        di = float(self.vision_intermediate_size)
        l = float(self.vision_depth)
        p = float(self.vision_patch_size)
        pt = float(self.vision_temporal_patch_size)
        c_in = float(self.vision_in_channels)
        merge_hidden = d * float(max(1, self.vision_spatial_merge_size) ** 2)
        d_out = float(self.vision_out_hidden_size)
        deepstack = float(self.vision_num_deepstack_mergers)
        tp = float(max(1, self.tp_size)) if per_gpu else 1.0

        d_local = d / tp
        h_local = h / tp
        di_local = di / tp
        merge_hidden_local = merge_hidden / tp

        flops: dict[str, int] = {}
        flops["patch_embed"] = self._to_int(2.0 * n_pre_sum * c_in * pt * p * p * d)
        flops["block_qkv_proj"] = self._to_int(2.0 * n_pre_sum * d * (3.0 * d_local) * l)
        flops["block_attn_qk"] = self._to_int(2.0 * n_pre_sq_sum * h_local * hd * l)
        flops["block_attn_av"] = self._to_int(2.0 * n_pre_sq_sum * h_local * hd * l)
        flops["block_out_proj"] = self._to_int(2.0 * n_pre_sum * d_local * d * l)
        flops["block_mlp"] = self._to_int(4.0 * n_pre_sum * d * di_local * l)
        flops["merger_fc1"] = self._to_int(
            2.0 * n_out * merge_hidden * merge_hidden_local * (1.0 + deepstack)
        )
        flops["merger_fc2"] = self._to_int(
            2.0 * n_out * merge_hidden_local * d_out * (1.0 + deepstack)
        )
        return flops

    def get_read_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        n_out, n_pre_sum, _ = self._vision_workload(ctx)
        if n_out <= 0:
            return {}

        d = float(self.vision_hidden_size)
        di = float(self.vision_intermediate_size)
        l = float(self.vision_depth)
        p = float(self.vision_patch_size)
        pt = float(self.vision_temporal_patch_size)
        c_in = float(self.vision_in_channels)
        merge_hidden = d * float(max(1, self.vision_spatial_merge_size) ** 2)
        d_out = float(self.vision_out_hidden_size)
        deepstack = float(self.vision_num_deepstack_mergers)
        tp = float(max(1, self.tp_size)) if per_gpu else 1.0

        d_local = d / tp
        di_local = di / tp
        merge_hidden_local = merge_hidden / tp

        rb: dict[str, int] = {}
        rb["patch_input"] = self._to_int(
            n_pre_sum * c_in * pt * p * p * self.activation_byte_size
        )
        rb["patch_weight"] = self._to_int(
            c_in * pt * p * p * d * self.weight_byte_size
        )
        rb["block_qkv_input"] = self._to_int(n_pre_sum * d * self.activation_byte_size * l)
        rb["block_qkv_weight"] = self._to_int(
            d * (3.0 * d_local) * self.weight_byte_size * l
        )
        rb["block_out_weight"] = self._to_int(d_local * d * self.weight_byte_size * l)
        rb["block_mlp_weight"] = self._to_int(
            (d * di_local + di_local * d) * self.weight_byte_size * l
        )
        rb["block_mlp_input"] = self._to_int(n_pre_sum * d * self.activation_byte_size * l)
        rb["merger_input"] = self._to_int(n_out * merge_hidden * self.activation_byte_size)
        rb["merger_weight"] = self._to_int(
            (
                merge_hidden * merge_hidden_local
                + merge_hidden_local * d_out
            )
            * self.weight_byte_size
            * (1.0 + deepstack)
        )
        return rb

    def get_write_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        n_out, n_pre_sum, _ = self._vision_workload(ctx)
        if n_out <= 0:
            return {}

        d = float(self.vision_hidden_size)
        di = float(self.vision_intermediate_size)
        l = float(self.vision_depth)
        merge_hidden = d * float(max(1, self.vision_spatial_merge_size) ** 2)
        d_out = float(self.vision_out_hidden_size)
        deepstack = float(self.vision_num_deepstack_mergers)
        tp = float(max(1, self.tp_size)) if per_gpu else 1.0

        d_local = d / tp
        di_local = di / tp
        merge_hidden_local = merge_hidden / tp

        wb: dict[str, int] = {}
        wb["patch_output"] = self._to_int(n_pre_sum * d * self.activation_byte_size)
        wb["block_qkv_output"] = self._to_int(
            n_pre_sum * (3.0 * d_local) * self.activation_byte_size * l
        )
        wb["block_attn_output"] = self._to_int(n_pre_sum * d_local * self.activation_byte_size * l)
        wb["block_mlp_output"] = self._to_int(
            n_pre_sum * (di_local + d) * self.activation_byte_size * l
        )
        wb["merger_output"] = self._to_int(
            n_out * (merge_hidden_local + d_out) * self.activation_byte_size * (1.0 + deepstack)
        )
        return wb


#### Ffn ####


class BaseFfnConfigParser(Parser):
    """
    Parses FFN and MoE configuration.
    Provides: intermediate_size, num_experts, num_experts_per_tok,
    moe_intermediate_size, num_shared_experts, num_moe_layers
    """

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        cfg = vllm_config.model_config.hf_config
        if hasattr(cfg, "text_config") and cfg.text_config is not None:
            cfg = cfg.text_config

        args.intermediate_size = getattr(cfg, "intermediate_size", args.hidden_size * 4)

        # Try different naming conventions.
        args.num_experts = vllm_config.model_config.get_num_experts()
        args.num_experts_per_tok = getattr_from_list(
            cfg, ["num_experts_per_tok", "moe_topk"], 0
        )
        args.moe_intermediate_size = getattr_from_list(
            cfg, ["moe_intermediate_size", "intermediate_size"], 0
        )
        args.shared_expert_intermediate_size = int(
            getattr(cfg, "shared_expert_intermediate_size", args.moe_intermediate_size)
        )
        args.num_shared_experts = getattr_from_list(
            cfg, ["n_shared_experts", "num_shared_experts"], 0
        )
        if args.num_shared_experts == 0 and getattr(
            cfg, "shared_expert_intermediate_size", 0
        ) > 0:
            # Qwen3.5-MoE style configs may expose only shared_expert_intermediate_size.
            args.num_shared_experts = 1
        args.norm_topk_prob = bool(getattr(cfg, "norm_topk_prob", True))

        is_moe = args.num_experts != 0
        # Assume all MoE layers by default
        args.num_moe_layers = args.num_hidden_layers if is_moe else 0

        return args


class FfnParallelParser(Parser):
    """
    Parses FFN parallelism configuration.

    Provides: ffn_tp_size, ffn_ep_size
    """

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        # NOTE: ffn tp_size does not equal the tp_size parameter directly.
        # e.g.) If we use DP2TP4, ffn will use TP8 (or EP8 if EP is enabled.)
        if args.enable_ep:
            ffn_tp_size, ffn_ep_size = 1, args.dp_size * args.tp_size
        else:
            ffn_tp_size, ffn_ep_size = args.dp_size * args.tp_size, 1

        args.ffn_tp_size = ffn_tp_size
        args.ffn_ep_size = ffn_ep_size
        args.is_sequence_parallel_moe = bool(
            vllm_config.parallel_config.use_sequence_parallel_moe
        )

        return args


class InterleaveMoeLayerStepParser(Parser):
    """
    Parses interleave_moe_layer_step field for models like Llama4.

    Overrides: num_moe_layers
    """

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        cfg = vllm_config.model_config.hf_config
        if hasattr(cfg, "text_config") and cfg.text_config is not None:
            cfg = cfg.text_config

        if (
            hasattr(cfg, "interleave_moe_layer_step")
            and cfg.interleave_moe_layer_step > 0
        ):
            args.num_moe_layers = len(
                [
                    layer
                    for layer in range(args.num_hidden_layers)
                    if (layer + 1) % cfg.interleave_moe_layer_step == 0
                ]
            )

        return args


class MoeLayerFreqParser(Parser):
    """
    Parses moe_layer_freq and first_k_dense_replace fields for models like Deepseek.

    Overrides: num_moe_layers
    """

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        cfg = vllm_config.model_config.hf_config
        if hasattr(cfg, "text_config") and cfg.text_config is not None:
            cfg = cfg.text_config

        if hasattr(cfg, "moe_layer_freq") and hasattr(cfg, "first_k_dense_replace"):
            args.num_moe_layers = len(
                [
                    layer
                    for layer in range(args.num_hidden_layers)
                    if layer >= cfg.first_k_dense_replace
                    and layer % cfg.moe_layer_freq == 0
                ]
            )

        return args


class FfnQuantizationConfigParser(Parser):
    """
    Parses quantization configuration for FFN layers.

    Overrides: weight_byte_size
    """

    def parse(self, args: ParsedArgs, vllm_config: VllmConfig) -> ParsedArgs:
        cfg = vllm_config.quant_config

        if cfg is None:
            return args

        quant_method = cfg.get_name()
        if quant_method in ["fp8", "fbgemm_fp8"]:
            # FIXME: This is a hacky coarse-grained fp8 quantization detection.
            # (there might be more quantization methods for fp8).
            # FIXME: These configs also have concept of "ignored layers" and we
            # need to solve the same problem as above.
            args.weight_byte_size = 1
            pass
        elif quant_method == "mxfp4":
            # FIXME: Also has "ignored layers" issue above
            args.weight_byte_size = 0.5
        else:
            # FIXME: Add more parsing logic for different quant methods.
            raise InvalidComponent

        return args


class FfnMetrics(ComponentMetrics):
    # From BaseConfigParser
    num_hidden_layers: int = Field(..., gt=0)
    hidden_size: int = Field(..., gt=0)
    activation_byte_size: int = Field(..., gt=0)
    tp_size: int = Field(..., gt=0)
    pp_size: int = Field(..., gt=0)

    # From FfnParallelParser
    ffn_tp_size: int = Field(..., gt=0)
    ffn_ep_size: int = Field(..., gt=0)

    # From BaseFfnConfigParser
    intermediate_size: int = Field(..., gt=0)
    num_experts: int = Field(0)
    num_experts_per_tok: int = Field(1)
    moe_intermediate_size: int = Field(0)
    num_shared_experts: int = Field(0)
    shared_expert_intermediate_size: int = Field(0)
    norm_topk_prob: bool = Field(True)

    # From BaseConfigParser, can be overridden InterleaveMoeLayerStep or MoeLayerFreq
    num_moe_layers: int = Field(..., ge=0)
    is_sequence_parallel_moe: bool = Field(False)

    # FIXME: might have to make this more granular
    # (i.e. dense_weight_byte_size, moe_routed_weight_byte_size,
    # moe_shared_weight_byte_size)
    # since it can differ from byte size of other components (e.g. attn)
    # and can differ even from each other.

    # From BaseConfigParser, can be overridden by FfnQuantizationConfigParser
    weight_byte_size: int | float = Field(..., gt=0)

    @model_validator(mode="after")
    def validate_moe_fields(self) -> Self:
        """Validate that MoE-related fields are properly set when num_moe_layers > 0."""
        if self.num_moe_layers > 0:
            assert self.num_experts, f"{self.num_experts=}"
            assert self.num_experts_per_tok, f"{self.num_experts_per_tok=}"
            assert self.moe_intermediate_size, f"{self.moe_intermediate_size=}"
        return self

    @classmethod
    def component_type(cls) -> str:
        return "ffn"

    @classmethod
    def get_parser(cls) -> ParserChain:
        return ParserChain(
            BaseConfigParser(),
            FfnParallelParser(),
            BaseFfnConfigParser(),
            InterleaveMoeLayerStepParser(),
            MoeLayerFreqParser(),
            FfnQuantizationConfigParser(),
        )

    def get_num_flops_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        """Calculate flops breakdown for FFN layers."""
        L = float(self.num_hidden_layers)
        D = float(self.hidden_size)
        DI = float(self.intermediate_size)
        Lm = float(self.num_moe_layers)
        E = float(self.num_experts_per_tok)
        MI = float(self.moe_intermediate_size)
        S = float(self.num_shared_experts)
        SI = float(
            self.shared_expert_intermediate_size
            if self.shared_expert_intermediate_size > 0
            else self.moe_intermediate_size
        )
        T = float(ctx.total_num_tokens())
        num_experts = float(self.num_experts)
        router_tokens = T

        Ld = max(0.0, L - Lm)
        num_activated_tokens = T * E if E else 0.0

        if per_gpu:
            Ld /= max(1, self.pp_size)
            Lm /= max(1, self.pp_size)

            DI /= max(1, self.ffn_tp_size)
            MI /= max(1, self.ffn_tp_size)
            SI /= max(1, self.ffn_tp_size)
            if E:
                num_activated_tokens /= max(1, self.ffn_ep_size)
            if num_experts:
                num_experts /= max(1, self.ffn_ep_size)

            if self.is_sequence_parallel_moe and self.tp_size > 1:
                router_tokens /= float(self.tp_size)

        flops: dict[str, int] = {}

        # Dense FFN layers (SwiGLU: 3 linear layers: up, gate, down)
        if Ld:
            flops["dense_ffn"] = int(round(2.0 * D * 3.0 * DI * T * Ld))
            # Elementwise SiLU + gate multiplication.
            flops["dense_swiglu_pointwise"] = int(round(9.0 * T * DI * Ld))

        # MoE routed experts (each token activates E experts)
        if Lm and E:
            flops["routed_ffn"] = int(
                round(2.0 * D * 3.0 * MI * num_activated_tokens * Lm)
            )
            flops["routed_swiglu_pointwise"] = int(
                round(9.0 * num_activated_tokens * MI * Lm)
            )

        # MoE shared experts (all S shared experts run for every token)
        if Lm and S:
            flops["shared_ffn"] = int(round(2.0 * D * 3.0 * SI * S * T * Lm))
            flops["shared_swiglu_pointwise"] = int(round(9.0 * T * SI * S * Lm))

        # Router and shared-expert gate overhead in sparse MoE.
        if Lm and num_experts > 0:
            flops["moe_router_linear"] = int(
                round(2.0 * router_tokens * D * num_experts * Lm)
            )
            # Approximate top-k selection cost over router logits.
            flops["moe_router_topk"] = int(round(router_tokens * num_experts * Lm))
            if self.norm_topk_prob and E > 0:
                # Softmax+renorm over selected experts.
                flops["moe_router_renorm"] = int(round(6.0 * router_tokens * E * Lm))
        if Lm and S:
            flops["moe_shared_gate"] = int(round(2.0 * router_tokens * D * Lm))

        return flops

    def get_read_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        """Calculate read memory traffic for FFN layers."""
        L = float(self.num_hidden_layers)
        D = float(self.hidden_size)
        DI = float(self.intermediate_size)
        Lm = float(self.num_moe_layers)
        E = float(self.num_experts_per_tok)
        MI = float(self.moe_intermediate_size)
        S = float(self.num_shared_experts)
        SI = float(
            self.shared_expert_intermediate_size
            if self.shared_expert_intermediate_size > 0
            else self.moe_intermediate_size
        )
        T = float(ctx.total_num_tokens())
        num_experts = float(self.num_experts)
        router_tokens = T

        Ld = max(0.0, L - Lm)
        num_activated_tokens = T * E if E else 0.0

        if per_gpu:
            Ld /= max(1, self.pp_size)
            Lm /= max(1, self.pp_size)

            DI /= max(1, self.ffn_tp_size)
            MI /= max(1, self.ffn_tp_size)
            SI /= max(1, self.ffn_tp_size)
            if E:
                num_activated_tokens /= max(1, self.ffn_ep_size)
            if num_experts:
                num_experts /= max(1, self.ffn_ep_size)

            if self.is_sequence_parallel_moe and self.tp_size > 1:
                router_tokens /= float(self.tp_size)

        read_bytes: dict[str, int] = {}

        # Dense FFN layers (3 GEMMs: up, gate, down projections + SiLU activation)
        if Ld:
            read_bytes["dense_up_gate_input"] = int(
                round(T * D * self.activation_byte_size * Ld)
            )
            read_bytes["dense_up_gate_weights"] = int(
                round(2.0 * D * DI * self.weight_byte_size * Ld)
            )
            read_bytes["dense_silu_input"] = int(
                round(2.0 * T * DI * self.activation_byte_size * Ld)
            )
            read_bytes["dense_down_input"] = int(
                round(T * DI * self.activation_byte_size * Ld)
            )
            read_bytes["dense_down_weights"] = int(
                round(D * DI * self.weight_byte_size * Ld)
            )

        if Lm:
            # MoE routed expert reads
            if E:
                # FIXME: Assume perfect load balancing for now.
                num_activated_experts = min(num_activated_tokens, num_experts)

                read_bytes["routed_up_gate_input"] = int(
                    round(num_activated_tokens * D * self.activation_byte_size * Lm)
                )
                read_bytes["routed_up_gate_weights"] = int(
                    round(
                        2.0
                        * D
                        * MI
                        * num_activated_experts
                        * self.weight_byte_size
                        * Lm
                    )
                )
                read_bytes["routed_silu_input"] = int(
                    round(
                        2.0 * num_activated_tokens * MI * self.activation_byte_size * Lm
                    )
                )
                read_bytes["routed_down_input"] = int(
                    round(num_activated_tokens * MI * self.activation_byte_size * Lm)
                )
                read_bytes["routed_down_weights"] = int(
                    round(
                        D
                        * MI
                        * num_activated_experts
                        * self.weight_byte_size
                        * Lm
                    )
                )

            # MoE shared expert reads
            if S:
                read_bytes["shared_up_gate_input"] = int(
                    round(T * D * self.activation_byte_size * Lm)
                )
                read_bytes["shared_up_gate_weights"] = int(
                    round(2.0 * D * SI * S * self.weight_byte_size * Lm)
                )
                read_bytes["shared_silu_input"] = int(
                    round(2.0 * T * SI * S * self.activation_byte_size * Lm)
                )
                read_bytes["shared_down_input"] = int(
                    round(T * SI * self.activation_byte_size * Lm)
                )
                read_bytes["shared_down_weights"] = int(
                    round(D * SI * S * self.weight_byte_size * Lm)
                )

            if num_experts > 0:
                read_bytes["moe_router_input"] = int(
                    round(router_tokens * D * self.activation_byte_size * Lm)
                )
                read_bytes["moe_router_weight"] = int(
                    round(D * num_experts * self.weight_byte_size * Lm)
                )
                read_bytes["moe_router_logits"] = int(
                    round(router_tokens * num_experts * self.activation_byte_size * Lm)
                )
            if S:
                read_bytes["moe_shared_gate_input"] = int(
                    round(router_tokens * D * self.activation_byte_size * Lm)
                )
                read_bytes["moe_shared_gate_weight"] = int(
                    round(D * self.weight_byte_size * Lm)
                )

        return read_bytes

    def get_write_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        """Calculate write memory traffic for FFN layers."""
        L = float(self.num_hidden_layers)
        D = float(self.hidden_size)
        DI = float(self.intermediate_size)
        Lm = float(self.num_moe_layers)
        E = float(self.num_experts_per_tok)
        MI = float(self.moe_intermediate_size)
        S = float(self.num_shared_experts)
        SI = float(
            self.shared_expert_intermediate_size
            if self.shared_expert_intermediate_size > 0
            else self.moe_intermediate_size
        )
        T = float(ctx.total_num_tokens())
        num_experts = float(self.num_experts)
        router_tokens = T

        Ld = max(0.0, L - Lm)
        num_activated_tokens = T * E if E else 0.0

        if per_gpu:
            Ld /= max(1, self.pp_size)
            Lm /= max(1, self.pp_size)

            DI /= max(1, self.ffn_tp_size)
            MI /= max(1, self.ffn_tp_size)
            SI /= max(1, self.ffn_tp_size)
            if E:
                num_activated_tokens /= max(1, self.ffn_ep_size)
            if num_experts:
                num_experts /= max(1, self.ffn_ep_size)

            if self.is_sequence_parallel_moe and self.tp_size > 1:
                router_tokens /= float(self.tp_size)

        write_bytes: dict[str, int] = {}

        # Dense FFN layers
        if Ld:
            write_bytes["dense_up_gate_output"] = int(
                round(2.0 * T * DI * self.activation_byte_size * Ld)
            )
            write_bytes["dense_silu_output"] = int(
                round(T * DI * self.activation_byte_size * Ld)
            )
            write_bytes["dense_down_output"] = int(
                round(T * D * self.activation_byte_size * Ld)
            )

        # MoE outputs
        if Lm:
            if E:
                write_bytes["routed_up_gate_output"] = int(
                    round(
                        2.0 * num_activated_tokens * MI * self.activation_byte_size * Lm
                    )
                )
                write_bytes["routed_silu_output"] = int(
                    round(num_activated_tokens * MI * self.activation_byte_size * Lm)
                )
                write_bytes["routed_down_output"] = int(
                    round(num_activated_tokens * D * self.activation_byte_size * Lm)
                )
            if S:
                write_bytes["shared_up_gate_output"] = int(
                    round(2.0 * T * S * SI * self.activation_byte_size * Lm)
                )
                write_bytes["shared_silu_output"] = int(
                    round(T * S * SI * self.activation_byte_size * Lm)
                )
                write_bytes["shared_down_output"] = int(
                    round(T * S * D * self.activation_byte_size * Lm)
                )
            if num_experts > 0:
                write_bytes["moe_router_logits"] = int(
                    round(router_tokens * num_experts * self.activation_byte_size * Lm)
                )
                if E:
                    write_bytes["moe_router_topk"] = int(
                        round(
                            router_tokens
                            * E
                            * (4.0 + float(self.activation_byte_size))
                            * Lm
                        )
                    )
            if S:
                write_bytes["moe_shared_gate_output"] = int(
                    round(router_tokens * self.activation_byte_size * Lm)
                )

        return write_bytes


#### Unembed ####


class UnembedMetrics(ComponentMetrics):
    # From BaseConfigParser
    hidden_size: int = Field(..., gt=0)
    vocab_size: int = Field(..., gt=0)
    weight_byte_size: int = Field(..., gt=0)
    activation_byte_size: int = Field(..., gt=0)

    tp_size: int

    @classmethod
    def component_type(cls) -> str:
        return "unembed"

    @classmethod
    def get_parser(cls) -> ParserChain:
        return ParserChain(
            BaseConfigParser(),
        )

    def get_num_flops_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        """Calculate flops breakdown for unembedding layer."""
        D, V = self.hidden_size, self.vocab_size
        T = ctx.num_logits_tokens()

        if per_gpu:
            V //= self.tp_size

        return {
            "unembed": 2 * T * D * V,
        }

    def get_read_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        """Calculate read memory traffic for unembedding layer."""
        D, V = self.hidden_size, self.vocab_size
        T = ctx.num_logits_tokens()

        if per_gpu:
            V //= self.tp_size

        return {
            "input": T * D * self.activation_byte_size,
            "weight": D * V * self.weight_byte_size,
        }

    def get_write_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        """Calculate write memory traffic for unembedding layer."""
        V = self.vocab_size
        T = ctx.num_logits_tokens()

        if per_gpu:
            V //= self.tp_size

        return {
            "output": T * V * self.activation_byte_size,
        }


#### ModelMetrics ####


class ModelMetrics:
    def __init__(self, vllm_config: VllmConfig) -> None:
        """
        Parse vllm_config to instantiate metrics for each component.
        is_enabled() will return False if no component metrics could be instantiated.
        """

        self.vllm_config = vllm_config

        self.metrics: list[ComponentMetrics] = []
        for metric_cls in ComponentMetrics.registered_metrics():
            try:
                metric = metric_cls.from_vllm_config(vllm_config)
                self.metrics.append(metric)
                logger.info(
                    "Instantiated ComponentMetrics [%s] with (%s)",
                    metric.component_type(),
                    str(metric),
                )
            except InvalidComponent as e:
                logger.debug(
                    "Failed to instantiate %s from %s",
                    metric_cls.component_type(),
                    str(e),
                )

    def is_enabled(self) -> bool:
        return len(self.metrics) > 0

    def get_num_flops(self, ctx: ExecutionContext, per_gpu: bool = True) -> int:
        return sum(metric.get_num_flops(ctx, per_gpu) for metric in self.metrics)

    def get_read_bytes(self, ctx: ExecutionContext, per_gpu: bool = True) -> int:
        return sum(metric.get_read_bytes(ctx, per_gpu) for metric in self.metrics)

    def get_write_bytes(self, ctx: ExecutionContext, per_gpu: bool = True) -> int:
        return sum(metric.get_write_bytes(ctx, per_gpu) for metric in self.metrics)

    def get_num_flops_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        total = {}
        for metric in self.metrics:
            breakdown = metric.get_num_flops_breakdown(ctx, per_gpu)
            component = metric.component_type()
            prefixed = {f"{component}.{key}": val for key, val in breakdown.items()}
            total.update(prefixed)
        return total

    def get_read_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        total = {}
        for metric in self.metrics:
            breakdown = metric.get_read_bytes_breakdown(ctx, per_gpu)
            component = metric.component_type()
            prefixed = {f"{component}.{key}": val for key, val in breakdown.items()}
            total.update(prefixed)
        return total

    def get_write_bytes_breakdown(
        self, ctx: ExecutionContext, per_gpu: bool = True
    ) -> dict[str, int]:
        total = {}
        for metric in self.metrics:
            breakdown = metric.get_write_bytes_breakdown(ctx, per_gpu)
            component = metric.component_type()
            prefixed = {f"{component}.{key}": val for key, val in breakdown.items()}
            total.update(prefixed)
        return total

    def get_step_perf_stats_per_gpu(
        self, scheduler_output: SchedulerOutput
    ) -> PerfStats:
        """
        Calculate perf stats for the current step based on scheduled tokens.
        """

        t0 = time.monotonic()

        # Build a single batch context
        ctx = ExecutionContext()

        # Process new requests (these are in prefill phase)
        for new_req in scheduler_output.scheduled_new_reqs:
            req_id = new_req.req_id
            num_tokens = scheduler_output.num_scheduled_tokens.get(req_id, 0)
            if num_tokens == 0:
                continue

            # For new requests, context_len = num_computed_tokens + num_tokens
            # num_computed_tokens represents previously computed tokens in the sequence
            context_len = new_req.num_computed_tokens + num_tokens
            ctx.add(num_tokens, context_len, is_prefill=True)

        # Process cached requests (continuing requests)
        cached_reqs = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached_reqs.req_ids):
            num_tokens = scheduler_output.num_scheduled_tokens.get(req_id, 0)
            if num_tokens == 0:
                continue

            # For cached requests, we have the current num_computed_tokens
            num_computed_tokens = cached_reqs.num_computed_tokens[i]
            context_len = num_computed_tokens + num_tokens

            # Cached requests are typically in decode phase (num_tokens == 1)
            # unless they're doing chunked prefill (num_tokens > 1)
            is_prefill = num_tokens > 1
            ctx.add(num_tokens, context_len, is_prefill)

        # Process scheduled multimodal encoder work.
        # Prefer scheduler-provided per-item embed counts when available.
        encoder_num_embeds = getattr(scheduler_output, "scheduled_encoder_num_embeds", None)
        new_req_by_id = {req.req_id: req for req in scheduler_output.scheduled_new_reqs}
        for req_id, input_indices in scheduler_output.scheduled_encoder_inputs.items():
            if not input_indices:
                continue

            used_explicit_counts = False
            if isinstance(encoder_num_embeds, dict):
                per_item_embeds = encoder_num_embeds.get(req_id)
                if per_item_embeds:
                    for n_embeds in per_item_embeds:
                        ctx.add_encoder(int(n_embeds), 1)
                    used_explicit_counts = True

            if used_explicit_counts:
                continue

            # Fallback path for versions that do not provide explicit embed counts.
            new_req = new_req_by_id.get(req_id)
            if new_req is None:
                continue

            mm_features = getattr(new_req, "mm_features", None)
            if not mm_features:
                continue

            for idx in input_indices:
                if idx < 0 or idx >= len(mm_features):
                    continue
                mm_pos = getattr(mm_features[idx], "mm_position", None)
                if mm_pos is None:
                    continue
                try:
                    if hasattr(mm_pos, "get_num_embeds"):
                        n_embeds = int(mm_pos.get_num_embeds())
                    else:
                        n_embeds = int(getattr(mm_pos, "length", 0))
                except Exception:
                    n_embeds = int(getattr(mm_pos, "length", 0))
                ctx.add_encoder(n_embeds, 1)

        num_flops_breakdown = self.get_num_flops_breakdown(ctx, True)
        read_bytes_breakdown = self.get_read_bytes_breakdown(ctx, True)
        write_bytes_breakdown = self.get_write_bytes_breakdown(ctx, True)
        perf_stats = PerfStats(
            sum(num_flops_breakdown.values()),
            sum(read_bytes_breakdown.values()),
            sum(write_bytes_breakdown.values()),
        )

        if envs.VLLM_DEBUG_MFU_METRICS:
            perf_stats.debug_stats = DebugPerfStats(
                time.monotonic() - t0,
                ctx.num_prefill_requests,
                ctx.num_decode_requests,
                asdict(ctx),
                num_flops_breakdown,
                read_bytes_breakdown,
                write_bytes_breakdown,
            )

        return perf_stats


#### Logging ####


class PerfMetricsDebugLogging:
    def __init__(self):
        self.reset()

    def reset(self):
        self.total_calc_duration: float = 0.0
        self.total_num_prefill_requests: int = 0
        self.total_num_decode_requests: int = 0
        self.total_num_batches: int = 0
        self.total_context_breakdown: dict[str, int] = {}
        self.total_num_flops_per_gpu_breakdown: dict[str, int] = {}
        self.total_read_bytes_per_gpu_breakdown: dict[str, int] = {}
        self.total_write_bytes_per_gpu_breakdown: dict[str, int] = {}

    def observe(self, debug_stats: DebugPerfStats) -> None:
        self.total_calc_duration += debug_stats.calc_duration
        self.total_num_prefill_requests += debug_stats.num_prefill_requests
        self.total_num_decode_requests += debug_stats.num_decode_requests
        self.total_num_batches += 1

        for dst, src in zip(
            [
                self.total_context_breakdown,
                self.total_num_flops_per_gpu_breakdown,
                self.total_read_bytes_per_gpu_breakdown,
                self.total_write_bytes_per_gpu_breakdown,
            ],
            [
                debug_stats.context_breakdown,
                debug_stats.num_flops_per_gpu_breakdown,
                debug_stats.num_read_bytes_per_gpu_breakdown,
                debug_stats.num_write_bytes_per_gpu_breakdown,
            ],
        ):
            assert isinstance(src, dict)
            for key, val in src.items():
                dst[key] = dst.get(key, 0) + val

    def log(self, log_fn, log_prefix: str, delta_time: float):
        # pretty print breakdowns
        total_num_flops_per_gpu_breakdown = {
            k: f"{v / 1e12:.1f}TF"
            for k, v in self.total_num_flops_per_gpu_breakdown.items()
        }
        total_read_bytes_per_gpu_breakdown = {
            k: f"{v / 1e9:.1f}GB"
            for k, v in self.total_read_bytes_per_gpu_breakdown.items()
        }
        total_write_bytes_per_gpu_breakdown = {
            k: f"{v / 1e9:.1f}GB"
            for k, v in self.total_write_bytes_per_gpu_breakdown.items()
        }

        logger.debug(
            "%sMFU details: %s",
            log_prefix,
            json.dumps(
                {
                    "prefill_reqs": self.total_num_prefill_requests,
                    "decode_reqs": self.total_num_decode_requests,
                    "num_batches": self.total_num_batches,
                    "context_breakdown": self.total_context_breakdown,
                    "flops_breakdown": total_num_flops_per_gpu_breakdown,
                    "num_read_bytes_breakdown": total_read_bytes_per_gpu_breakdown,
                    "num_write_bytes_breakdown": (total_write_bytes_per_gpu_breakdown),
                    "duration": f"{delta_time:.1f}s",
                    "mfu_calc_overhead": (
                        f"{self.total_calc_duration / delta_time:.1%}"
                    ),
                },
                indent=2,
            ),
        )


class PerfMetricsLogging:
    def __init__(self, vllm_config: VllmConfig):
        self.vllm_config = vllm_config
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size

        self.debug_logging: PerfMetricsDebugLogging | None = None
        if envs.VLLM_DEBUG_MFU_METRICS:
            self.debug_logging = PerfMetricsDebugLogging()

        self.reset()

    def reset(self):
        self.last_log_time = time.monotonic()

        self.total_num_flops_per_gpu: int = 0
        self.total_read_bytes_per_gpu: int = 0
        self.total_write_bytes_per_gpu: int = 0

        if self.debug_logging:
            self.debug_logging.reset()

    def observe(self, perf_stats: PerfStats) -> None:
        self.total_num_flops_per_gpu += perf_stats.num_flops_per_gpu
        self.total_read_bytes_per_gpu += perf_stats.num_read_bytes_per_gpu
        self.total_write_bytes_per_gpu += perf_stats.num_write_bytes_per_gpu

        if self.debug_logging:
            assert perf_stats.debug_stats is not None
            self.debug_logging.observe(perf_stats.debug_stats)

    def log(self, log_fn=logger.info, log_prefix: str = "") -> None:
        if not (
            self.total_num_flops_per_gpu
            or self.total_read_bytes_per_gpu
            or self.total_write_bytes_per_gpu
        ):
            return

        now = time.monotonic()
        delta_time = now - self.last_log_time

        if delta_time <= 0.0:
            avg_tflops_per_gpu = 0.0
            avg_gbps_per_gpu = 0.0
        else:
            avg_tflops_per_gpu = self.total_num_flops_per_gpu / delta_time / 1e12
            avg_gbps_per_gpu = (
                (self.total_read_bytes_per_gpu + self.total_write_bytes_per_gpu)
                / delta_time
                / 1e9
            )

        log_fn(
            "%sMFU: %.1f TF/s/GPU %.1f GB/s/GPU",
            log_prefix,
            avg_tflops_per_gpu,
            avg_gbps_per_gpu,
        )

        if self.debug_logging:
            self.debug_logging.log(log_fn, log_prefix, delta_time)

        self.reset()


#### Prometheus Integration ####


class PerfMetricsProm:
    """Record performance metrics in Prometheus.

    Average TFLOPS (tera floating-point operations per second) can be
    calculated using a PromQL query:

      rate(vllm:estimated_flops_per_gpu_total[1m]) / 1e12

    Average memory bandwidth in GB/s can be calculated using:

      (rate(vllm:estimated_read_bytes_per_gpu_total[1m]) +
       rate(vllm:estimated_write_bytes_per_gpu_total[1m])) / 1e9
    """

    _counter_cls = prometheus_client.Counter

    def __init__(
        self,
        vllm_config: VllmConfig,
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        counter_flops = self._counter_cls(
            name="vllm:estimated_flops_per_gpu_total",
            documentation=(
                "Estimated number of floating point operations per GPU "
                "(for Model Flops Utilization calculations)."
            ),
            labelnames=labelnames,
        )
        self.counter_flops = make_per_engine(counter_flops, per_engine_labelvalues)

        counter_read_bytes = self._counter_cls(
            name="vllm:estimated_read_bytes_per_gpu_total",
            documentation=(
                "Estimated number of bytes read from memory per GPU "
                "(for Model Flops Utilization calculations)."
            ),
            labelnames=labelnames,
        )
        self.counter_read_bytes = make_per_engine(
            counter_read_bytes, per_engine_labelvalues
        )

        counter_write_bytes = self._counter_cls(
            name="vllm:estimated_write_bytes_per_gpu_total",
            documentation=(
                "Estimated number of bytes written to memory per GPU "
                "(for Model Flops Utilization calculations)."
            ),
            labelnames=labelnames,
        )
        self.counter_write_bytes = make_per_engine(
            counter_write_bytes, per_engine_labelvalues
        )

    def observe(self, perf_stats: PerfStats, engine_idx: int = 0):
        if not (
            perf_stats.num_flops_per_gpu
            or perf_stats.num_read_bytes_per_gpu
            or perf_stats.num_write_bytes_per_gpu
        ):
            return
        self.counter_flops[engine_idx].inc(perf_stats.num_flops_per_gpu)
        self.counter_read_bytes[engine_idx].inc(perf_stats.num_read_bytes_per_gpu)
        self.counter_write_bytes[engine_idx].inc(perf_stats.num_write_bytes_per_gpu)


def make_per_engine(
    counter: prometheus_client.Counter, per_engine_labelvalues: dict[int, list[object]]
):
    """Create a counter for each label value."""
    return {
        idx: counter.labels(*labelvalues)
        for idx, labelvalues in per_engine_labelvalues.items()
    }


## util functions


def get_required(obj: object, attr: str):
    """Get an attr from an object, or throw a InvalidComponentError if it's not set."""
    if not hasattr(obj, attr):
        raise InvalidComponent(f"Missing required attr {attr} in config")
    return getattr(obj, attr)


def getattr_from_list(obj: object, attrs: list[str], default: object = None):
    """Try to get the first attr that exists in the object
    from a list of attrs. Otherwise return None."""
    for attr in attrs:
        if hasattr(obj, attr):
            return getattr(obj, attr)
    return default
