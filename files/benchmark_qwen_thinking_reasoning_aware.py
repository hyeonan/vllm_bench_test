#!/usr/bin/env python3
"""Reasoning-aware online benchmark for Qwen3.5 on vLLM OpenAI chat serving.

This script is similar to `vllm bench serve` for the `openai-chat` backend, but
it additionally captures streaming `delta.reasoning` and reports token metrics
that include reasoning tokens.
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import contextlib
import csv
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
from transformers import AutoTokenizer
from vllm.benchmarks.datasets import ShareGPTDataset


@dataclass
class RequestResult:
    # Per-request raw measurements and decoded text chunks.
    request_id: str
    success: bool
    error: str = ""
    prompt_len: int = 0
    expected_output_len: int = 0
    start_time: float = 0.0
    latency: float = 0.0
    ttft: float = 0.0
    ttft_reasoning: float | None = None
    ttft_answering: float | None = None
    itl: list[float] = field(default_factory=list)
    completion_tokens_usage: int = 0
    reasoning_tokens_usage: int = 0
    content_text: str = ""
    reasoning_text: str = ""
    content_tokens_est: int = 0
    reasoning_tokens_est: int = 0
    output_tokens_est: int = 0
    finish_reason: str | None = None
    # Per-stage timings (seconds).
    stage_encoding_prefill_s: float = 0.0
    stage_prefill_s: float = 0.0
    stage_encoding_est_s: float = 0.0
    stage_reasoning_s: float = 0.0
    stage_answering_s: float = 0.0
    has_reasoning_stage: bool = False
    has_answering_stage: bool = False
    # Optional per-request stage/timeline details for token-step analysis.
    encoder_forward_s_actual: float = 0.0
    first_reasoning_offset_s: float | None = None
    last_reasoning_offset_s: float | None = None
    first_answering_offset_s: float | None = None
    last_answering_offset_s: float | None = None
    last_token_offset_s: float = 0.0
    reasoning_token_time_offsets_s: list[float] = field(default_factory=list)
    answering_token_time_offsets_s: list[float] = field(default_factory=list)


@dataclass
class RunSummary:
    # Aggregated metrics across all successful requests in one mode (on/off).
    mode: str
    date: str
    base_url: str
    endpoint: str
    model: str
    dataset_path: str
    num_prompts: int
    request_rate: float
    burstiness: float
    duration: float
    completed: int
    failed: int
    total_input_tokens: int
    total_content_tokens_est: int
    total_reasoning_tokens_est: int
    total_output_tokens_est: int
    total_output_tokens_usage: int
    total_reasoning_tokens_usage: int
    request_throughput: float
    content_token_throughput: float
    reasoning_token_throughput: float
    output_token_throughput_est: float
    output_token_throughput_usage: float
    total_token_throughput_est: float
    mean_ttft_ms: float
    median_ttft_ms: float
    p99_ttft_ms: float
    mean_ttft_reasoning_ms: float
    median_ttft_reasoning_ms: float
    p99_ttft_reasoning_ms: float
    mean_ttft_answering_ms: float
    median_ttft_answering_ms: float
    p99_ttft_answering_ms: float
    ttft_reasoning_count: int
    ttft_answering_count: int
    mean_ttft_legacy_minus_reasoning_ms: float
    mean_ttft_answering_minus_legacy_ms: float
    mean_ttft_answering_minus_reasoning_ms: float
    mean_tpot_ms: float
    median_tpot_ms: float
    p99_tpot_ms: float
    mean_itl_ms: float
    median_itl_ms: float
    p99_itl_ms: float
    mean_e2el_ms: float
    median_e2el_ms: float
    p99_e2el_ms: float
    reasoning_token_share_est: float
    reasoning_token_share_usage: float
    content_nonempty_count: int
    reasoning_nonempty_count: int
    finish_reason_counts: dict[str, int]
    # Stage breakdown stats (all in milliseconds).
    mean_stage_encoding_prefill_ms: float
    median_stage_encoding_prefill_ms: float
    p99_stage_encoding_prefill_ms: float
    mean_stage_prefill_ms: float
    median_stage_prefill_ms: float
    p99_stage_prefill_ms: float
    mean_stage_encoding_est_ms: float
    median_stage_encoding_est_ms: float
    p99_stage_encoding_est_ms: float
    mean_stage_reasoning_ms: float
    median_stage_reasoning_ms: float
    p99_stage_reasoning_ms: float
    mean_stage_answering_ms: float
    median_stage_answering_ms: float
    p99_stage_answering_ms: float
    reasoning_stage_count: int
    answering_stage_count: int
    # EP load-balance stats from server logs (mode-scoped segment).
    eplb_samples: int
    eplb_mean_avg_tokens: float
    eplb_mean_max_tokens: float
    eplb_mean_balancedness: float
    eplb_median_balancedness: float
    eplb_p05_balancedness: float
    eplb_min_balancedness: float
    eplb_mean_imbalance_ratio: float
    eplb_p95_imbalance_ratio: float
    eplb_max_imbalance_ratio: float
    eplb_rank_samples: int
    eplb_rank_tokens_mean: list[float]
    eplb_rank_imbalance_mean_pct: list[float]
    eplb_rank_imbalance_abs_p95_pct: list[float]
    eplb_rank_wait_tokens_mean: list[float]
    eplb_rank_wait_tokens_p95: list[float]
    eplb_rank_wait_ratio_mean_pct: list[float]
    eplb_rank_wait_ratio_p95_pct: list[float]
    eplb_rank_bottleneck_share_pct: list[float]
    eplb_rank_wait_time_step_mean_ms_est: list[float]
    eplb_rank_wait_time_step_p95_ms_est: list[float]
    eplb_rank_wait_time_decode_mean_ms_est: list[float]
    eplb_rank_wait_time_decode_p95_ms_est: list[float]
    # Server-side stage timings from /metrics (queue excluded model phases).
    server_stage_metrics_available: bool
    server_stage_request_count: int
    mean_server_queue_ms: float
    mean_server_mm_preprocess_ms: float
    mean_server_prefill_ms: float
    mean_server_decode_ms: float
    mean_server_inference_ms: float
    encoder_forward_metrics_available: bool
    encoder_forward_request_count: int
    mean_encoder_forward_ms: float
    mean_stage_encoding_prefill_model_ms: float
    mean_stage_prefill_model_ms: float
    mean_stage_encoding_est_model_ms: float
    mean_stage_reasoning_model_ms: float
    mean_stage_answering_model_ms: float
    model_stage_actual_metrics_available: bool
    model_reasoning_actual_count: int
    model_answering_actual_count: int
    mean_stage_reasoning_model_actual_ms: float
    mean_stage_answering_model_actual_ms: float
    model_mm_preprocess_actual_count: int
    mean_stage_mm_preprocess_model_actual_ms: float
    mean_stage_reasoning_model_est_minus_actual_ms: float
    mean_stage_answering_model_est_minus_actual_ms: float
    # Stage-share and stage-throughput/TFLOPS estimates (actual-only path).
    stage_actual_share_encode_pct: float
    stage_actual_share_prefill_pct: float
    stage_actual_share_reasoning_pct: float
    stage_actual_share_answering_pct: float
    stage_encode_actual_request_rate: float
    stage_prefill_actual_token_rate: float
    stage_reasoning_actual_token_rate: float
    stage_answering_actual_token_rate: float
    stage_encode_tflops_est: float
    stage_prefill_tflops_est: float
    stage_reasoning_tflops_est: float
    stage_answering_tflops_est: float
    step_stage_share_encode_pct: float
    step_stage_share_prefill_pct: float
    step_stage_share_reasoning_pct: float
    step_stage_share_answering_pct: float
    tflops_measured_available: bool
    tflops_step_source: str
    mean_total_tflops_per_gpu_measured: float
    p95_total_tflops_per_gpu_measured: float
    mean_stage_encode_tflops_per_gpu_measured: float
    mean_stage_prefill_tflops_per_gpu_measured: float
    mean_stage_reasoning_tflops_per_gpu_measured: float
    mean_stage_answering_tflops_per_gpu_measured: float
    arch_ops_available: bool
    mean_total_tflops_per_gpu_arch_est: float
    p95_total_tflops_per_gpu_arch_est: float
    mean_stage_encode_tflops_per_gpu_arch_est: float
    mean_stage_prefill_tflops_per_gpu_arch_est: float
    mean_stage_reasoning_tflops_per_gpu_arch_est: float
    mean_stage_answering_tflops_per_gpu_arch_est: float
    calibration_used: bool
    calibration_num_samples: int
    calibration_mean_encoding_est_ms: float
    # Counter-delta rates from vLLM estimated_* counters.
    mean_counter_tflops_per_gpu: float = 0.0
    mean_counter_read_gbps_per_gpu: float = 0.0
    mean_counter_write_gbps_per_gpu: float = 0.0
    mean_counter_mem_gbps_per_gpu: float = 0.0
    mean_counter_tflops_per_gpu_raw: float = 0.0
    mean_counter_tflops_per_gpu_steady: float = 0.0
    counter_tflops_rate_source: str = "delta"
    counter_tflops_window_sec: float = 0.0
    mean_total_read_gbps_per_gpu_measured: float = 0.0
    p95_total_read_gbps_per_gpu_measured: float = 0.0
    mean_total_write_gbps_per_gpu_measured: float = 0.0
    p95_total_write_gbps_per_gpu_measured: float = 0.0
    mean_total_mem_gbps_per_gpu_measured: float = 0.0
    p95_total_mem_gbps_per_gpu_measured: float = 0.0
    mean_stage_encode_read_gbps_per_gpu_measured: float = 0.0
    mean_stage_prefill_read_gbps_per_gpu_measured: float = 0.0
    mean_stage_reasoning_read_gbps_per_gpu_measured: float = 0.0
    mean_stage_answering_read_gbps_per_gpu_measured: float = 0.0
    mean_stage_encode_write_gbps_per_gpu_measured: float = 0.0
    mean_stage_prefill_write_gbps_per_gpu_measured: float = 0.0
    mean_stage_reasoning_write_gbps_per_gpu_measured: float = 0.0
    mean_stage_answering_write_gbps_per_gpu_measured: float = 0.0
    mean_stage_encode_mem_gbps_per_gpu_measured: float = 0.0
    mean_stage_prefill_mem_gbps_per_gpu_measured: float = 0.0
    mean_stage_reasoning_mem_gbps_per_gpu_measured: float = 0.0
    mean_stage_answering_mem_gbps_per_gpu_measured: float = 0.0


@dataclass
class StageCalibration:
    num_samples: int
    mean_encoding_est_s: float


@dataclass
class EplbStats:
    # EP load-balance stats parsed from vLLM server logs for one mode window.
    samples: int = 0
    mean_avg_tokens: float = 0.0
    mean_max_tokens: float = 0.0
    mean_balancedness: float = 0.0
    median_balancedness: float = 0.0
    p05_balancedness: float = 0.0
    min_balancedness: float = 0.0
    mean_imbalance_ratio: float = 0.0
    p95_imbalance_ratio: float = 0.0
    max_imbalance_ratio: float = 0.0
    rank_samples: int = 0
    rank_tokens_mean: list[float] = field(default_factory=list)
    rank_imbalance_mean_pct: list[float] = field(default_factory=list)
    rank_imbalance_abs_p95_pct: list[float] = field(default_factory=list)
    rank_wait_tokens_mean: list[float] = field(default_factory=list)
    rank_wait_tokens_p95: list[float] = field(default_factory=list)
    rank_wait_ratio_mean_pct: list[float] = field(default_factory=list)
    rank_wait_ratio_p95_pct: list[float] = field(default_factory=list)
    rank_bottleneck_share_pct: list[float] = field(default_factory=list)


@dataclass
class ServerStageStats:
    # Request-phase timings from vLLM /metrics histogram deltas.
    available: bool = False
    request_count: int = 0
    queue_mean_s: float = 0.0
    mm_preprocess_mean_s: float = 0.0
    prefill_mean_s: float = 0.0
    decode_mean_s: float = 0.0
    inference_mean_s: float = 0.0
    reasoning_mean_s: float = 0.0
    answering_mean_s: float = 0.0
    mm_preprocess_count: int = 0
    reasoning_count: int = 0
    answering_count: int = 0


@dataclass
class EncoderForwardStats:
    # Encoder forward timing collected from vLLM dev RPC.
    available: bool = False
    request_count: int = 0
    mean_encoder_forward_s: float = 0.0


@dataclass
class ArchFlopsProfile:
    # Model-structure profile used for architecture-based FLOPs estimation.
    hidden_size: int
    num_hidden_layers: int
    num_full_attention_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    num_experts_per_tok: int
    num_moe_layers: int
    num_shared_experts: int
    tp_size: int
    pp_size: int
    ffn_tp_size: int
    ffn_ep_size: int
    include_unembed: bool


PROM_HIST_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)_(?P<kind>sum|count)"
    r"(?:\{[^}]*\})?\s+(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)$"
)
FLOPS_COUNTER_RE = re.compile(
    r"^vllm:estimated_flops_per_gpu_total(?:\{[^}]*\})?\s+"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)$"
)
READ_BYTES_COUNTER_RE = re.compile(
    r"^vllm:estimated_read_bytes_per_gpu_total(?:\{[^}]*\})?\s+"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)$"
)
WRITE_BYTES_COUNTER_RE = re.compile(
    r"^vllm:estimated_write_bytes_per_gpu_total(?:\{[^}]*\})?\s+"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)$"
)

SERVER_STAGE_HISTOGRAMS = {
    "queue": "vllm:request_queue_time_seconds",
    "prefill": "vllm:request_prefill_time_seconds",
    "decode": "vllm:request_decode_time_seconds",
    "inference": "vllm:request_inference_time_seconds",
    "reasoning": "vllm:request_reasoning_stage_time_seconds",
    "answering": "vllm:request_answering_stage_time_seconds",
}


EPLB_LINE_RE = re.compile(
    r"EPLB step:\s*(?P<step>\d+).*avg_tokens=(?P<avg>\d+(?:\.\d+)?),\s*"
    r"max_tokens=(?P<max>\d+(?:\.\d+)?),\s*balancedness=(?P<bal>\d+(?:\.\d+)?)"
    r"(?:,\s*rank_tokens=\[(?P<rank_tokens>[^\]]*)\])?"
)


class StreamedResponseHandler:
    """Accumulate raw SSE chunks and emit complete `data: ...` messages.

    A single network read may contain partial SSE payloads, so we buffer until
    an event boundary (`\\n\\n`) is available.
    """

    def __init__(self) -> None:
        self.buffer = ""

    def add_chunk(self, chunk_bytes: bytes) -> list[str]:
        chunk_str = chunk_bytes.decode("utf-8")
        self.buffer += chunk_str
        messages: list[str] = []

        while "\n\n" in self.buffer:
            message, self.buffer = self.buffer.split("\n\n", 1)
            message = message.strip()
            if message:
                messages.append(message)

        if self.buffer.startswith("data: "):
            message_content = self.buffer.removeprefix("data: ").strip()
            if message_content == "[DONE]":
                messages.append(self.buffer.strip())
                self.buffer = ""
            elif message_content:
                try:
                    json.loads(message_content)
                    messages.append(self.buffer.strip())
                    self.buffer = ""
                except json.JSONDecodeError:
                    pass

        return messages


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reasoning-aware online benchmark for Qwen3.5 via vLLM serve."
    )
    parser.add_argument(
        "--model",
        default="/mnt/hdd0/home/hyeonan/found_models/Qwen3.5-35B-A3B",
    )
    parser.add_argument(
        "--dataset-path",
        default="/mnt/hdd0/home/hyeonan/sharegpt4v/sharegpt4v_instruct_gpt4-vision_cap100k_existing_only.json",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--endpoint", default="/v1/chat/completions")
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--request-rate", type=float, default=5.0)
    parser.add_argument("--burstiness", type=float, default=1.0)
    parser.add_argument(
        "--modes",
        default="on,off",
        help="Comma-separated list of modes: on,off (default: on,off)",
    )
    parser.add_argument("--result-dir", default="~/vllm_benchmark_results")
    parser.add_argument("--label-prefix", default="thinking-reasoning-aware")
    parser.add_argument("--timeout-sec", type=float, default=6 * 60 * 60)
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=None,
        help="If set, use this fixed max_completion_tokens for both modes.",
    )
    parser.add_argument(
        "--on-token-multiplier",
        type=float,
        default=1.0,
        help="Multiplier applied to ON mode max_completion_tokens.",
    )
    parser.add_argument(
        "--on-extra-tokens",
        type=int,
        default=0,
        help="Extra tokens added to ON mode max_completion_tokens after multiplier.",
    )
    parser.add_argument(
        "--save-detailed",
        action="store_true",
        help="Save per-request details including content/reasoning text.",
    )
    parser.add_argument(
        "--calibrate-encoding",
        action="store_true",
        help=(
            "Estimate encoding time via multimodal cache warm/cold probe and "
            "split stage_encoding_prefill into stage_encoding + stage_prefill."
        ),
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=20,
        help="Number of prompts used for encoding calibration probe.",
    )
    parser.add_argument(
        "--calibration-max-completion-tokens",
        type=int,
        default=2,
        help="max_completion_tokens used in calibration probe requests.",
    )
    parser.add_argument(
        "--eplb-log-path",
        default=None,
        help=(
            "Path to vLLM serve log file (stdout/stderr tee output). "
            "If set, parse `EPLB step` lines and report EP imbalance per mode."
        ),
    )
    parser.add_argument(
        "--server-metrics-endpoint",
        default="/metrics",
        help=(
            "Endpoint for Prometheus metrics. Used to extract server-side "
            "queue/prefill/decode/inference timings (default: /metrics)."
        ),
    )
    parser.add_argument(
        "--mm-preprocess-endpoint",
        default="/mm_preprocess_stats",
        help=(
            "Dev endpoint for multimodal preprocess cumulative stats "
            "(default: /mm_preprocess_stats)."
        ),
    )
    parser.add_argument(
        "--disable-server-stage-metrics",
        action="store_true",
        help="Disable /metrics-based server-side stage timing collection.",
    )
    parser.add_argument(
        "--rpc-endpoint",
        default="/collective_rpc",
        help=(
            "vLLM dev RPC endpoint path used to fetch encoder_forward timing "
            "(default: /collective_rpc)."
        ),
    )
    parser.add_argument(
        "--disable-encoder-forward-rpc",
        action="store_true",
        help="Disable dev-RPC-based encoder_forward stage collection.",
    )
    parser.add_argument(
        "--reset-caches-before-mode",
        action="store_true",
        help=(
            "Reset vLLM caches before each mode run via server endpoints. "
            "Useful to reduce run-to-run state differences."
        ),
    )
    parser.add_argument(
        "--cache-reset-endpoints",
        default="/reset_prefix_cache,/reset_mm_cache,/reset_encoder_cache",
        help=(
            "Comma-separated cache reset endpoints to call before each mode "
            "(default: /reset_prefix_cache,/reset_mm_cache,/reset_encoder_cache)."
        ),
    )
    parser.add_argument(
        "--cache-reset-sleep-sec",
        type=float,
        default=0.5,
        help="Sleep time after cache reset before starting a mode (seconds).",
    )
    parser.add_argument(
        "--strict-cache-reset",
        action="store_true",
        help="Fail the run if any cache reset endpoint call fails.",
    )
    parser.add_argument(
        "--ttft-report-mode",
        choices=["both", "legacy", "split"],
        default="both",
        help=(
            "TTFT print mode: both (legacy+split+comparison), "
            "legacy (legacy only), split (split only)."
        ),
    )
    parser.add_argument(
        "--stage-report-mode",
        choices=["all", "actual-only"],
        default="all",
        help=(
            "Stage print mode: all (default, includes est+actual), "
            "actual-only (hides estimated stage lines)."
        ),
    )
    parser.add_argument(
        "--min-on-content-requests",
        type=int,
        default=1,
        help=(
            "Minimum number of ON-mode successful requests that must contain "
            "content tokens. If unmet, run exits with error. Set 0 to disable."
        ),
    )
    parser.add_argument(
        "--min-on-content-ratio",
        type=float,
        default=0.0,
        help=(
            "Minimum ON-mode fraction of successful requests with content>0. "
            "If unmet, run exits with error. Set 0 to disable."
        ),
    )
    parser.add_argument(
        "--save-step-stage-csv",
        action="store_true",
        help=(
            "Save per-token-step stage occupancy CSV for each mode "
            "(encode/prefill/reasoning/answering share among active requests)."
        ),
    )
    parser.add_argument(
        "--step-stage-max-rows",
        type=int,
        default=0,
        help=(
            "Cap rows written in step-stage CSV (0 means all rows). "
            "Useful to reduce file size."
        ),
    )
    parser.add_argument(
        "--active-decode-params-b",
        type=float,
        default=3.0,
        help=(
            "Active model params (billions) used for decode-stage TFLOPS estimate "
            "(reasoning/answering). Default 3.0 for Qwen3.5-35B-A3B."
        ),
    )
    parser.add_argument(
        "--active-prefill-params-b",
        type=float,
        default=3.0,
        help=(
            "Active model params (billions) used for prefill-stage TFLOPS estimate."
        ),
    )
    parser.add_argument(
        "--encoder-flops-per-request",
        type=float,
        default=0.0,
        help=(
            "Optional encoder FLOPs per request for encode-stage TFLOPS estimate. "
            "Set >0 to enable encode TFLOPS estimate."
        ),
    )
    parser.add_argument(
        "--flops-poll-interval-sec",
        type=float,
        default=0.2,
        help=(
            "Polling interval for vLLM estimated_flops counter during run. "
            "Set 0 to disable step-wise measured TFLOPS attachment."
        ),
    )
    parser.add_argument(
        "--warmup-requests-per-mode",
        type=int,
        default=0,
        help=(
            "Number of warmup requests to run before timed measurement in each mode. "
            "Warmup is excluded from summary metrics."
        ),
    )
    parser.add_argument(
        "--warmup-max-completion-tokens",
        type=int,
        default=256,
        help=(
            "max_completion_tokens used for warmup requests. "
            "Smaller value reduces warmup time."
        ),
    )
    parser.add_argument(
        "--warmup-reset-caches-after",
        action="store_true",
        help=(
            "Reset caches again after warmup and before timed run. "
            "Useful to remove warmup prefix/MM cache bias while keeping kernels warm."
        ),
    )
    parser.add_argument(
        "--counter-steady-skip-initial-sec",
        type=float,
        default=0.0,
        help=(
            "Ignore the first N seconds of the timed run when computing "
            "counter-based TFLOPS from polled series."
        ),
    )
    parser.add_argument(
        "--counter-steady-skip-final-sec",
        type=float,
        default=0.0,
        help=(
            "Ignore the final N seconds of the timed run when computing "
            "counter-based TFLOPS from polled series."
        ),
    )
    parser.add_argument(
        "--perf-tp-size",
        type=int,
        default=1,
        help="TP size for architecture-based FLOPs estimation.",
    )
    parser.add_argument(
        "--perf-pp-size",
        type=int,
        default=1,
        help="PP size for architecture-based FLOPs estimation.",
    )
    parser.add_argument(
        "--perf-ffn-tp-size",
        type=int,
        default=0,
        help=(
            "FFN TP size for architecture-based FLOPs estimation. "
            "0 means auto (max(1, perf-tp-size // perf-ffn-ep-size))."
        ),
    )
    parser.add_argument(
        "--perf-ffn-ep-size",
        type=int,
        default=1,
        help="FFN EP size for architecture-based FLOPs estimation.",
    )
    parser.add_argument(
        "--perf-include-unembed",
        action="store_true",
        help="Include unembedding FLOPs in architecture-based FLOPs estimation.",
    )
    return parser.parse_args()


def compute_percentiles(values: list[float]) -> tuple[float, float, float]:
    # Return (mean, median, p99). Empty list returns zeros.
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.array(values, dtype=float)
    return float(np.mean(arr)), float(np.median(arr)), float(np.percentile(arr, 99))


def _infer_stage_at_time(
    *,
    rel_s: float,
    encode_end_s: float,
    prefill_end_s: float,
    reasoning_start_s: float | None,
    reasoning_end_s: float | None,
    answering_start_s: float | None,
    answering_end_s: float | None,
) -> str:
    if rel_s < encode_end_s:
        return "encode"
    if rel_s < prefill_end_s:
        return "prefill"
    if (
        reasoning_start_s is not None
        and reasoning_end_s is not None
        and reasoning_start_s <= rel_s <= reasoning_end_s
    ):
        return "reasoning"
    if (
        answering_start_s is not None
        and answering_end_s is not None
        and answering_start_s <= rel_s <= answering_end_s
    ):
        return "answering"
    # Fallback for tiny boundary gaps from chunk-level timestamps.
    if rel_s >= prefill_end_s:
        if answering_start_s is not None and rel_s >= answering_start_s:
            return "answering"
        if reasoning_start_s is not None and rel_s >= reasoning_start_s:
            return "reasoning"
    return "prefill"


def build_token_step_stage_mix(
    *,
    results: list[RequestResult],
    mode_start_s: float,
    fallback_encode_s: float,
    max_rows: int,
    flops_tflops_series: list[tuple[float, float]] | None = None,
    read_gbps_series: list[tuple[float, float]] | None = None,
    write_gbps_series: list[tuple[float, float]] | None = None,
    fallback_total_tflops_per_gpu: float = 0.0,
    arch_profile: ArchFlopsProfile | None = None,
    fallback_step_dt_s: float = 0.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # Token-step stage occupancy + per-step ops/tflops estimation.
    def _empty_summary() -> dict[str, Any]:
        return {
            "available": False,
            "num_steps": 0,
            "mean_active_requests": 0.0,
            "p95_active_requests": 0.0,
            "mean_stage_share_pct": {
                "encode": 0.0,
                "prefill": 0.0,
                "reasoning": 0.0,
                "answering": 0.0,
            },
            "p95_stage_share_pct": {
                "encode": 0.0,
                "prefill": 0.0,
                "reasoning": 0.0,
                "answering": 0.0,
            },
            "measured_tflops_available": False,
            "tflops_source": "none",
            "mean_total_tflops_per_gpu_measured": 0.0,
            "p95_total_tflops_per_gpu_measured": 0.0,
            "mean_stage_tflops_per_gpu_measured": {
                "encode": 0.0,
                "prefill": 0.0,
                "reasoning": 0.0,
                "answering": 0.0,
            },
            "mean_total_read_gbps_per_gpu_measured": 0.0,
            "p95_total_read_gbps_per_gpu_measured": 0.0,
            "mean_total_write_gbps_per_gpu_measured": 0.0,
            "p95_total_write_gbps_per_gpu_measured": 0.0,
            "mean_total_mem_gbps_per_gpu_measured": 0.0,
            "p95_total_mem_gbps_per_gpu_measured": 0.0,
            "mean_stage_read_gbps_per_gpu_measured": {
                "encode": 0.0,
                "prefill": 0.0,
                "reasoning": 0.0,
                "answering": 0.0,
            },
            "mean_stage_write_gbps_per_gpu_measured": {
                "encode": 0.0,
                "prefill": 0.0,
                "reasoning": 0.0,
                "answering": 0.0,
            },
            "mean_stage_mem_gbps_per_gpu_measured": {
                "encode": 0.0,
                "prefill": 0.0,
                "reasoning": 0.0,
                "answering": 0.0,
            },
            "arch_ops_available": False,
            "mean_total_tflops_per_gpu_arch_est": 0.0,
            "p95_total_tflops_per_gpu_arch_est": 0.0,
            "mean_stage_tflops_per_gpu_arch_est": {
                "encode": 0.0,
                "prefill": 0.0,
                "reasoning": 0.0,
                "answering": 0.0,
            },
        }

    completed = [r for r in results if r.success]
    if not completed:
        return _empty_summary(), []

    req_infos: list[dict[str, Any]] = []
    token_event_abs_times: list[float] = []
    row_dt_default = max(1e-3, fallback_step_dt_s if fallback_step_dt_s > 0 else 1e-3)
    for r in completed:
        req_end_s = max(
            0.0,
            r.last_token_offset_s if r.last_token_offset_s > 0 else r.latency,
        )
        if req_end_s <= 0:
            continue
        encode_s = (
            r.encoder_forward_s_actual
            if r.encoder_forward_s_actual > 0
            else fallback_encode_s
        )
        encode_end_s = min(max(0.0, encode_s), max(0.0, r.ttft))
        prefill_end_s = max(encode_end_s, max(0.0, r.ttft))
        prefill_dur_s = max(0.0, prefill_end_s - encode_end_s)
        prefill_flops_total = (
            compute_prefill_request_flops_per_gpu(
                arch_profile,
                max(1, int(r.prompt_len)),
            )
            if arch_profile is not None
            else 0.0
        )
        encode_flops_total = (
            prefill_flops_total * (encode_end_s / prefill_dur_s)
            if prefill_flops_total > 0.0 and prefill_dur_s > 0.0 and encode_end_s > 0.0
            else 0.0
        )
        reason_offsets = sorted(r.reasoning_token_time_offsets_s)
        answer_offsets = sorted(r.answering_token_time_offsets_s)
        req_infos.append(
            {
                "start_abs_s": r.start_time,
                "end_rel_s": req_end_s,
                "prompt_len": max(1, int(r.prompt_len)),
                "encode_end_s": encode_end_s,
                "prefill_end_s": prefill_end_s,
                "prefill_dur_s": prefill_dur_s,
                "prefill_flops_total": prefill_flops_total,
                "encode_flops_total": encode_flops_total,
                "reasoning_start_s": r.first_reasoning_offset_s,
                "reasoning_end_s": (
                    r.first_answering_offset_s
                    if r.first_answering_offset_s is not None
                    else r.last_reasoning_offset_s
                ),
                "answering_start_s": r.first_answering_offset_s,
                "answering_end_s": r.last_answering_offset_s,
                "reason_offsets": reason_offsets,
                "answer_offsets": answer_offsets,
            }
        )
        # Request-start anchor for encode/prefill visibility.
        token_event_abs_times.append(r.start_time)
        token_event_abs_times.extend((r.start_time + x) for x in reason_offsets)
        token_event_abs_times.extend((r.start_time + x) for x in answer_offsets)

    if not req_infos or not token_event_abs_times:
        return _empty_summary(), []

    token_event_abs_times.sort()

    share_encode: list[float] = []
    share_prefill: list[float] = []
    share_reasoning: list[float] = []
    share_answering: list[float] = []
    stage_encode_req_counts: list[int] = []
    stage_prefill_req_counts: list[int] = []
    stage_reasoning_req_counts: list[int] = []
    stage_answering_req_counts: list[int] = []
    active_counts: list[float] = []
    step_abs_times: list[float] = []
    arch_total_tflops_all: list[float] = []
    arch_encode_tflops_all: list[float] = []
    arch_prefill_tflops_all: list[float] = []
    arch_reason_tflops_all: list[float] = []
    arch_answer_tflops_all: list[float] = []
    rows: list[dict[str, Any]] = []

    prev_abs_t = token_event_abs_times[0]
    for step_idx, abs_t in enumerate(token_event_abs_times, start=1):
        dt_s = row_dt_default if step_idx == 1 else max(row_dt_default, abs_t - prev_abs_t)
        prev_abs_t = abs_t
        encode_n = 0
        prefill_n = 0
        reasoning_n = 0
        answering_n = 0
        active_n = 0
        ops_encode = 0.0
        ops_prefill = 0.0
        ops_reasoning = 0.0
        ops_answering = 0.0
        for info in req_infos:
            rel_s = abs_t - float(info["start_abs_s"] or 0.0)
            if rel_s < 0.0 or rel_s > float(info["end_rel_s"] or 0.0):
                continue
            active_n += 1
            stage = _infer_stage_at_time(
                rel_s=rel_s,
                encode_end_s=float(info["encode_end_s"] or 0.0),
                prefill_end_s=float(info["prefill_end_s"] or 0.0),
                reasoning_start_s=(
                    float(info["reasoning_start_s"])
                    if info["reasoning_start_s"] is not None
                    else None
                ),
                reasoning_end_s=(
                    float(info["reasoning_end_s"])
                    if info["reasoning_end_s"] is not None
                    else None
                ),
                answering_start_s=(
                    float(info["answering_start_s"])
                    if info["answering_start_s"] is not None
                    else None
                ),
                answering_end_s=(
                    float(info["answering_end_s"])
                    if info["answering_end_s"] is not None
                    else None
                ),
            )
            if stage == "encode":
                encode_n += 1
                enc_end = float(info["encode_end_s"] or 0.0)
                if enc_end > 0.0 and float(info["encode_flops_total"] or 0.0) > 0.0:
                    ops_encode += float(info["encode_flops_total"]) * min(1.0, dt_s / enc_end)
            elif stage == "prefill":
                prefill_n += 1
                prefill_dur_s = float(info["prefill_dur_s"] or 0.0)
                if prefill_dur_s > 0.0 and float(info["prefill_flops_total"] or 0.0) > 0.0:
                    ops_prefill += float(info["prefill_flops_total"]) * min(
                        1.0, dt_s / prefill_dur_s
                    )
            elif stage == "reasoning":
                reasoning_n += 1
                if arch_profile is not None:
                    reason_offsets = info["reason_offsets"] or []
                    answer_offsets = info["answer_offsets"] or []
                    gen_so_far = bisect.bisect_right(reason_offsets, rel_s) + bisect.bisect_right(
                        answer_offsets, rel_s
                    )
                    context_len = int(info["prompt_len"]) + int(gen_so_far)
                    ops_reasoning += compute_decode_token_flops_per_gpu(
                        arch_profile,
                        context_len,
                    )
            else:
                answering_n += 1
                if arch_profile is not None:
                    reason_offsets = info["reason_offsets"] or []
                    answer_offsets = info["answer_offsets"] or []
                    gen_so_far = bisect.bisect_right(reason_offsets, rel_s) + bisect.bisect_right(
                        answer_offsets, rel_s
                    )
                    context_len = int(info["prompt_len"]) + int(gen_so_far)
                    ops_answering += compute_decode_token_flops_per_gpu(
                        arch_profile,
                        context_len,
                    )
        if active_n <= 0:
            continue
        enc_pct = (encode_n * 100.0) / active_n
        pre_pct = (prefill_n * 100.0) / active_n
        rea_pct = (reasoning_n * 100.0) / active_n
        ans_pct = (answering_n * 100.0) / active_n
        share_encode.append(enc_pct)
        share_prefill.append(pre_pct)
        share_reasoning.append(rea_pct)
        share_answering.append(ans_pct)
        stage_encode_req_counts.append(int(encode_n))
        stage_prefill_req_counts.append(int(prefill_n))
        stage_reasoning_req_counts.append(int(reasoning_n))
        stage_answering_req_counts.append(int(answering_n))
        active_counts.append(float(active_n))
        step_abs_times.append(abs_t)

        ops_total = ops_encode + ops_prefill + ops_reasoning + ops_answering
        tflops_total_arch = ops_total / dt_s / 1e12 if dt_s > 0 else 0.0
        tflops_encode_arch = ops_encode / dt_s / 1e12 if dt_s > 0 else 0.0
        tflops_prefill_arch = ops_prefill / dt_s / 1e12 if dt_s > 0 else 0.0
        tflops_reason_arch = ops_reasoning / dt_s / 1e12 if dt_s > 0 else 0.0
        tflops_answer_arch = ops_answering / dt_s / 1e12 if dt_s > 0 else 0.0
        arch_total_tflops_all.append(tflops_total_arch)
        arch_encode_tflops_all.append(tflops_encode_arch)
        arch_prefill_tflops_all.append(tflops_prefill_arch)
        arch_reason_tflops_all.append(tflops_reason_arch)
        arch_answer_tflops_all.append(tflops_answer_arch)

        if max_rows == 0 or len(rows) < max_rows:
            rows.append(
                {
                    "step_idx": step_idx,
                    "step_dt_ms": dt_s * 1000.0,
                    "token_time_from_mode_start_ms": (abs_t - mode_start_s) * 1000.0,
                    "active_requests": active_n,
                    "encode_active_requests": encode_n,
                    "prefill_active_requests": prefill_n,
                    "reasoning_active_requests": reasoning_n,
                    "answering_active_requests": answering_n,
                    "encode_share_pct": enc_pct,
                    "prefill_share_pct": pre_pct,
                    "reasoning_share_pct": rea_pct,
                    "answering_share_pct": ans_pct,
                    "encode_ops_arch_est": ops_encode,
                    "prefill_ops_arch_est": ops_prefill,
                    "reasoning_ops_arch_est": ops_reasoning,
                    "answering_ops_arch_est": ops_answering,
                    "total_ops_arch_est": ops_total,
                    "total_tflops_per_gpu_arch_est": tflops_total_arch,
                    "encode_tflops_per_gpu_arch_est": tflops_encode_arch,
                    "prefill_tflops_per_gpu_arch_est": tflops_prefill_arch,
                    "reasoning_tflops_per_gpu_arch_est": tflops_reason_arch,
                    "answering_tflops_per_gpu_arch_est": tflops_answer_arch,
                }
            )

    if not active_counts:
        return _empty_summary(), rows

    summary: dict[str, Any] = {
        "available": True,
        "num_steps": len(active_counts),
        "mean_active_requests": float(np.mean(np.array(active_counts, dtype=float))),
        "p95_active_requests": float(
            np.percentile(np.array(active_counts, dtype=float), 95)
        ),
        "mean_stage_share_pct": {
            "encode": float(np.mean(np.array(share_encode, dtype=float))),
            "prefill": float(np.mean(np.array(share_prefill, dtype=float))),
            "reasoning": float(np.mean(np.array(share_reasoning, dtype=float))),
            "answering": float(np.mean(np.array(share_answering, dtype=float))),
        },
        "p95_stage_share_pct": {
            "encode": float(np.percentile(np.array(share_encode, dtype=float), 95)),
            "prefill": float(np.percentile(np.array(share_prefill, dtype=float), 95)),
            "reasoning": float(np.percentile(np.array(share_reasoning, dtype=float), 95)),
            "answering": float(np.percentile(np.array(share_answering, dtype=float), 95)),
        },
        "measured_tflops_available": False,
        "tflops_source": "none",
        "mean_total_tflops_per_gpu_measured": 0.0,
        "p95_total_tflops_per_gpu_measured": 0.0,
        "mean_stage_tflops_per_gpu_measured": {
            "encode": 0.0,
            "prefill": 0.0,
            "reasoning": 0.0,
            "answering": 0.0,
        },
        "mean_total_read_gbps_per_gpu_measured": 0.0,
        "p95_total_read_gbps_per_gpu_measured": 0.0,
        "mean_total_write_gbps_per_gpu_measured": 0.0,
        "p95_total_write_gbps_per_gpu_measured": 0.0,
        "mean_total_mem_gbps_per_gpu_measured": 0.0,
        "p95_total_mem_gbps_per_gpu_measured": 0.0,
        "mean_stage_read_gbps_per_gpu_measured": {
            "encode": 0.0,
            "prefill": 0.0,
            "reasoning": 0.0,
            "answering": 0.0,
        },
        "mean_stage_write_gbps_per_gpu_measured": {
            "encode": 0.0,
            "prefill": 0.0,
            "reasoning": 0.0,
            "answering": 0.0,
        },
        "mean_stage_mem_gbps_per_gpu_measured": {
            "encode": 0.0,
            "prefill": 0.0,
            "reasoning": 0.0,
            "answering": 0.0,
        },
        "arch_ops_available": bool(arch_total_tflops_all),
        "mean_total_tflops_per_gpu_arch_est": (
            float(np.mean(np.array(arch_total_tflops_all, dtype=float)))
            if arch_total_tflops_all
            else 0.0
        ),
        "p95_total_tflops_per_gpu_arch_est": (
            float(np.percentile(np.array(arch_total_tflops_all, dtype=float), 95))
            if arch_total_tflops_all
            else 0.0
        ),
        "mean_stage_tflops_per_gpu_arch_est": {
            "encode": (
                float(np.mean(np.array(arch_encode_tflops_all, dtype=float)))
                if arch_encode_tflops_all
                else 0.0
            ),
            "prefill": (
                float(np.mean(np.array(arch_prefill_tflops_all, dtype=float)))
                if arch_prefill_tflops_all
                else 0.0
            ),
            "reasoning": (
                float(np.mean(np.array(arch_reason_tflops_all, dtype=float)))
                if arch_reason_tflops_all
                else 0.0
            ),
            "answering": (
                float(np.mean(np.array(arch_answer_tflops_all, dtype=float)))
                if arch_answer_tflops_all
                else 0.0
            ),
        },
    }

    # Optional measured counter-based stage metrics.
    def _counts_at(step_i: int) -> tuple[float, float, float, float]:
        enc_n = (
            float(stage_encode_req_counts[step_i]) if step_i < len(stage_encode_req_counts) else 0.0
        )
        pre_n = (
            float(stage_prefill_req_counts[step_i]) if step_i < len(stage_prefill_req_counts) else 0.0
        )
        rea_n = (
            float(stage_reasoning_req_counts[step_i])
            if step_i < len(stage_reasoning_req_counts)
            else 0.0
        )
        ans_n = (
            float(stage_answering_req_counts[step_i])
            if step_i < len(stage_answering_req_counts)
            else 0.0
        )
        return enc_n, pre_n, rea_n, ans_n

    def _aggregate_stage_metric(
        value_at_time_fn: Any,
    ) -> tuple[float, float, dict[str, float]] | None:
        if not step_abs_times:
            return None
        totals: list[float] = []
        stage_slots = {"encode": 0.0, "prefill": 0.0, "reasoning": 0.0, "answering": 0.0}
        stage_sums = {"encode": 0.0, "prefill": 0.0, "reasoning": 0.0, "answering": 0.0}
        for i, abs_t in enumerate(step_abs_times):
            value = float(value_at_time_fn(abs_t))
            totals.append(value)
            enc_n, pre_n, rea_n, ans_n = _counts_at(i)
            for stage_name, req_count in (
                ("encode", enc_n),
                ("prefill", pre_n),
                ("reasoning", rea_n),
                ("answering", ans_n),
            ):
                if req_count <= 0.0:
                    continue
                stage_slots[stage_name] += req_count
                stage_sums[stage_name] += value * req_count
        if not totals:
            return None
        mean_total = float(np.mean(np.array(totals, dtype=float)))
        p95_total = float(np.percentile(np.array(totals, dtype=float), 95))
        stage_mean = {
            stage_name: (
                float(stage_sums[stage_name] / stage_slots[stage_name])
                if stage_slots[stage_name] > 0.0
                else 0.0
            )
            for stage_name in ("encode", "prefill", "reasoning", "answering")
        }
        return mean_total, p95_total, stage_mean

    def _fill_rows_stage_metric(
        *,
        value_at_time_fn: Any,
        total_key: str,
        encode_key: str,
        prefill_key: str,
        reasoning_key: str,
        answering_key: str,
    ) -> None:
        for row in rows:
            abs_t = mode_start_s + (float(row["token_time_from_mode_start_ms"]) / 1000.0)
            value = float(value_at_time_fn(abs_t))
            row_idx = max(0, int(row.get("step_idx", 1)) - 1)
            enc_n, pre_n, rea_n, ans_n = _counts_at(row_idx)
            row[total_key] = value
            row[encode_key] = value if enc_n > 0 else 0.0
            row[prefill_key] = value if pre_n > 0 else 0.0
            row[reasoning_key] = value if rea_n > 0 else 0.0
            row[answering_key] = value if ans_n > 0 else 0.0

    if flops_tflops_series:
        flops_times = [x[0] for x in flops_tflops_series]
        flops_vals = [x[1] for x in flops_tflops_series]

        def _tflops_at_time(abs_t: float) -> float:
            return nearest_tflops_value(
                target_time_s=abs_t,
                series_times_s=flops_times,
                series_values=flops_vals,
            )

        tflops_agg = _aggregate_stage_metric(_tflops_at_time)
        if tflops_agg is not None:
            mean_total, p95_total, stage_mean = tflops_agg
            if mean_total > 0.0:
                summary["measured_tflops_available"] = True
                summary["tflops_source"] = "measured_counter_request_stage"
                summary["mean_total_tflops_per_gpu_measured"] = mean_total
                summary["p95_total_tflops_per_gpu_measured"] = p95_total
                summary["mean_stage_tflops_per_gpu_measured"] = stage_mean
        _fill_rows_stage_metric(
            value_at_time_fn=_tflops_at_time,
            total_key="total_tflops_per_gpu_measured",
            encode_key="encode_tflops_per_gpu_measured",
            prefill_key="prefill_tflops_per_gpu_measured",
            reasoning_key="reasoning_tflops_per_gpu_measured",
            answering_key="answering_tflops_per_gpu_measured",
        )

    read_times = [x[0] for x in (read_gbps_series or [])]
    read_vals = [x[1] for x in (read_gbps_series or [])]
    write_times = [x[0] for x in (write_gbps_series or [])]
    write_vals = [x[1] for x in (write_gbps_series or [])]

    def _read_at_time(abs_t: float) -> float:
        if not read_times:
            return 0.0
        return nearest_tflops_value(
            target_time_s=abs_t,
            series_times_s=read_times,
            series_values=read_vals,
        )

    def _write_at_time(abs_t: float) -> float:
        if not write_times:
            return 0.0
        return nearest_tflops_value(
            target_time_s=abs_t,
            series_times_s=write_times,
            series_values=write_vals,
        )

    def _mem_at_time(abs_t: float) -> float:
        return _read_at_time(abs_t) + _write_at_time(abs_t)

    read_agg = _aggregate_stage_metric(_read_at_time) if read_times else None
    if read_agg is not None:
        mean_total, p95_total, stage_mean = read_agg
        summary["mean_total_read_gbps_per_gpu_measured"] = mean_total
        summary["p95_total_read_gbps_per_gpu_measured"] = p95_total
        summary["mean_stage_read_gbps_per_gpu_measured"] = stage_mean
        _fill_rows_stage_metric(
            value_at_time_fn=_read_at_time,
            total_key="total_read_gbps_per_gpu_measured",
            encode_key="encode_read_gbps_per_gpu_measured",
            prefill_key="prefill_read_gbps_per_gpu_measured",
            reasoning_key="reasoning_read_gbps_per_gpu_measured",
            answering_key="answering_read_gbps_per_gpu_measured",
        )

    write_agg = _aggregate_stage_metric(_write_at_time) if write_times else None
    if write_agg is not None:
        mean_total, p95_total, stage_mean = write_agg
        summary["mean_total_write_gbps_per_gpu_measured"] = mean_total
        summary["p95_total_write_gbps_per_gpu_measured"] = p95_total
        summary["mean_stage_write_gbps_per_gpu_measured"] = stage_mean
        _fill_rows_stage_metric(
            value_at_time_fn=_write_at_time,
            total_key="total_write_gbps_per_gpu_measured",
            encode_key="encode_write_gbps_per_gpu_measured",
            prefill_key="prefill_write_gbps_per_gpu_measured",
            reasoning_key="reasoning_write_gbps_per_gpu_measured",
            answering_key="answering_write_gbps_per_gpu_measured",
        )

    if read_times or write_times:
        mem_agg = _aggregate_stage_metric(_mem_at_time)
        if mem_agg is not None:
            mean_total, p95_total, stage_mean = mem_agg
            summary["mean_total_mem_gbps_per_gpu_measured"] = mean_total
            summary["p95_total_mem_gbps_per_gpu_measured"] = p95_total
            summary["mean_stage_mem_gbps_per_gpu_measured"] = stage_mean
            _fill_rows_stage_metric(
                value_at_time_fn=_mem_at_time,
                total_key="total_mem_gbps_per_gpu_measured",
                encode_key="encode_mem_gbps_per_gpu_measured",
                prefill_key="prefill_mem_gbps_per_gpu_measured",
                reasoning_key="reasoning_mem_gbps_per_gpu_measured",
                answering_key="answering_mem_gbps_per_gpu_measured",
            )

    # Fallback when measured counter is unavailable.
    if (
        not summary["measured_tflops_available"]
        and fallback_total_tflops_per_gpu > 0.0
        and active_counts
    ):
        summary["tflops_source"] = "derived_fallback"
        summary["mean_total_tflops_per_gpu_measured"] = float(fallback_total_tflops_per_gpu)
        summary["p95_total_tflops_per_gpu_measured"] = float(fallback_total_tflops_per_gpu)
        summary["mean_stage_tflops_per_gpu_measured"] = {
            "encode": float(
                fallback_total_tflops_per_gpu
                * (summary["mean_stage_share_pct"]["encode"] / 100.0)
            ),
            "prefill": float(
                fallback_total_tflops_per_gpu
                * (summary["mean_stage_share_pct"]["prefill"] / 100.0)
            ),
            "reasoning": float(
                fallback_total_tflops_per_gpu
                * (summary["mean_stage_share_pct"]["reasoning"] / 100.0)
            ),
            "answering": float(
                fallback_total_tflops_per_gpu
                * (summary["mean_stage_share_pct"]["answering"] / 100.0)
            ),
        }
        for row in rows:
            total_t = float(fallback_total_tflops_per_gpu)
            row["total_tflops_per_gpu_measured"] = total_t
            row["encode_tflops_per_gpu_measured"] = total_t * (
                float(row["encode_share_pct"]) / 100.0
            )
            row["prefill_tflops_per_gpu_measured"] = total_t * (
                float(row["prefill_share_pct"]) / 100.0
            )
            row["reasoning_tflops_per_gpu_measured"] = total_t * (
                float(row["reasoning_share_pct"]) / 100.0
            )
            row["answering_tflops_per_gpu_measured"] = total_t * (
                float(row["answering_share_pct"]) / 100.0
            )

    for row in rows:
        row["tflops_source"] = summary["tflops_source"]

    return summary, rows


def file_size_bytes(path: Path | None) -> int:
    # Return current file size (0 when unavailable).
    if path is None:
        return 0
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def parse_eplb_stats_segment(
    *,
    log_path: Path | None,
    start_offset: int,
    end_offset: int,
) -> EplbStats:
    # Parse one mode's log segment and aggregate EP imbalance metrics.
    if log_path is None or end_offset <= 0:
        return EplbStats()
    if not log_path.exists():
        return EplbStats()
    if end_offset < start_offset:
        # Log was truncated/rotated; fall back to parsing from file start.
        start_offset = 0
    if end_offset <= start_offset:
        return EplbStats()

    with log_path.open("rb") as f:
        f.seek(start_offset)
        raw = f.read(end_offset - start_offset)
    text = raw.decode("utf-8", errors="ignore")

    avg_tokens: list[float] = []
    max_tokens: list[float] = []
    balancedness: list[float] = []
    rank_tokens_rows: list[list[float]] = []
    for line in text.splitlines():
        match = EPLB_LINE_RE.search(line)
        if match is None:
            continue
        avg_tokens.append(float(match.group("avg")))
        max_tokens.append(float(match.group("max")))
        balancedness.append(float(match.group("bal")))
        rank_tokens_raw = match.group("rank_tokens")
        if rank_tokens_raw:
            parts = [x.strip() for x in rank_tokens_raw.split(",") if x.strip()]
            if parts:
                try:
                    row = [float(x) for x in parts]
                except ValueError:
                    row = []
                if row:
                    if not rank_tokens_rows or len(row) == len(rank_tokens_rows[0]):
                        rank_tokens_rows.append(row)

    if not balancedness:
        return EplbStats()

    bal_arr = np.array(balancedness, dtype=float)
    imbalance_arr = np.clip(1.0 - bal_arr, a_min=0.0, a_max=None)
    rank_samples = 0
    rank_tokens_mean: list[float] = []
    rank_imbalance_mean_pct: list[float] = []
    rank_imbalance_abs_p95_pct: list[float] = []
    rank_wait_tokens_mean: list[float] = []
    rank_wait_tokens_p95: list[float] = []
    rank_wait_ratio_mean_pct: list[float] = []
    rank_wait_ratio_p95_pct: list[float] = []
    rank_bottleneck_share_pct: list[float] = []
    if rank_tokens_rows:
        rank_arr = np.array(rank_tokens_rows, dtype=float)
        step_mean = rank_arr.mean(axis=1, keepdims=True)
        step_max = rank_arr.max(axis=1, keepdims=True)
        # Per-GPU imbalance against per-step average load.
        with np.errstate(divide="ignore", invalid="ignore"):
            imbalance_pct = np.where(
                step_mean > 0,
                (rank_arr / step_mean - 1.0) * 100.0,
                0.0,
            )
            wait_tokens = np.clip(step_max - rank_arr, a_min=0.0, a_max=None)
            wait_ratio_pct = np.where(
                step_max > 0,
                (wait_tokens / step_max) * 100.0,
                0.0,
            )
        bottleneck_flags = np.isclose(rank_arr, step_max, rtol=0.0, atol=1e-9)
        rank_samples = int(rank_arr.shape[0])
        rank_tokens_mean = [float(x) for x in rank_arr.mean(axis=0).tolist()]
        rank_imbalance_mean_pct = [
            float(x) for x in imbalance_pct.mean(axis=0).tolist()
        ]
        rank_imbalance_abs_p95_pct = [
            float(x) for x in np.percentile(np.abs(imbalance_pct), 95, axis=0).tolist()
        ]
        rank_wait_tokens_mean = [float(x) for x in wait_tokens.mean(axis=0).tolist()]
        rank_wait_tokens_p95 = [
            float(x) for x in np.percentile(wait_tokens, 95, axis=0).tolist()
        ]
        rank_wait_ratio_mean_pct = [
            float(x) for x in wait_ratio_pct.mean(axis=0).tolist()
        ]
        rank_wait_ratio_p95_pct = [
            float(x) for x in np.percentile(wait_ratio_pct, 95, axis=0).tolist()
        ]
        rank_bottleneck_share_pct = [
            float(x) for x in (bottleneck_flags.mean(axis=0) * 100.0).tolist()
        ]

    return EplbStats(
        samples=len(balancedness),
        mean_avg_tokens=float(np.mean(np.array(avg_tokens, dtype=float))),
        mean_max_tokens=float(np.mean(np.array(max_tokens, dtype=float))),
        mean_balancedness=float(np.mean(bal_arr)),
        median_balancedness=float(np.median(bal_arr)),
        p05_balancedness=float(np.percentile(bal_arr, 5)),
        min_balancedness=float(np.min(bal_arr)),
        mean_imbalance_ratio=float(np.mean(imbalance_arr)),
        p95_imbalance_ratio=float(np.percentile(imbalance_arr, 95)),
        max_imbalance_ratio=float(np.max(imbalance_arr)),
        rank_samples=rank_samples,
        rank_tokens_mean=rank_tokens_mean,
        rank_imbalance_mean_pct=rank_imbalance_mean_pct,
        rank_imbalance_abs_p95_pct=rank_imbalance_abs_p95_pct,
        rank_wait_tokens_mean=rank_wait_tokens_mean,
        rank_wait_tokens_p95=rank_wait_tokens_p95,
        rank_wait_ratio_mean_pct=rank_wait_ratio_mean_pct,
        rank_wait_ratio_p95_pct=rank_wait_ratio_p95_pct,
        rank_bottleneck_share_pct=rank_bottleneck_share_pct,
    )


def attach_eplb_stats(summary: RunSummary, eplb_stats: EplbStats) -> None:
    summary.eplb_samples = eplb_stats.samples
    summary.eplb_mean_avg_tokens = eplb_stats.mean_avg_tokens
    summary.eplb_mean_max_tokens = eplb_stats.mean_max_tokens
    summary.eplb_mean_balancedness = eplb_stats.mean_balancedness
    summary.eplb_median_balancedness = eplb_stats.median_balancedness
    summary.eplb_p05_balancedness = eplb_stats.p05_balancedness
    summary.eplb_min_balancedness = eplb_stats.min_balancedness
    summary.eplb_mean_imbalance_ratio = eplb_stats.mean_imbalance_ratio
    summary.eplb_p95_imbalance_ratio = eplb_stats.p95_imbalance_ratio
    summary.eplb_max_imbalance_ratio = eplb_stats.max_imbalance_ratio
    summary.eplb_rank_samples = eplb_stats.rank_samples
    summary.eplb_rank_tokens_mean = eplb_stats.rank_tokens_mean
    summary.eplb_rank_imbalance_mean_pct = eplb_stats.rank_imbalance_mean_pct
    summary.eplb_rank_imbalance_abs_p95_pct = eplb_stats.rank_imbalance_abs_p95_pct
    summary.eplb_rank_wait_tokens_mean = eplb_stats.rank_wait_tokens_mean
    summary.eplb_rank_wait_tokens_p95 = eplb_stats.rank_wait_tokens_p95
    summary.eplb_rank_wait_ratio_mean_pct = eplb_stats.rank_wait_ratio_mean_pct
    summary.eplb_rank_wait_ratio_p95_pct = eplb_stats.rank_wait_ratio_p95_pct
    summary.eplb_rank_bottleneck_share_pct = eplb_stats.rank_bottleneck_share_pct
    # Time-based wait estimates derived from wait-ratio.
    # - Per-step wait(ms): scaled by mean/p99 ITL.
    # - Per-request decode wait(ms): scaled by mean decode stage time.
    summary.eplb_rank_wait_time_step_mean_ms_est = [
        float(summary.mean_itl_ms * (x / 100.0))
        for x in summary.eplb_rank_wait_ratio_mean_pct
    ]
    summary.eplb_rank_wait_time_step_p95_ms_est = [
        float(summary.p99_itl_ms * (x / 100.0))
        for x in summary.eplb_rank_wait_ratio_p95_pct
    ]
    summary.eplb_rank_wait_time_decode_mean_ms_est = [
        float(summary.mean_server_decode_ms * (x / 100.0))
        for x in summary.eplb_rank_wait_ratio_mean_pct
    ]
    summary.eplb_rank_wait_time_decode_p95_ms_est = [
        float(summary.mean_server_decode_ms * (x / 100.0))
        for x in summary.eplb_rank_wait_ratio_p95_pct
    ]


def attach_step_stage_metrics(summary: RunSummary, step_stage_summary: dict[str, Any]) -> None:
    mean_share = step_stage_summary.get("mean_stage_share_pct", {})
    summary.step_stage_share_encode_pct = float(mean_share.get("encode", 0.0))
    summary.step_stage_share_prefill_pct = float(mean_share.get("prefill", 0.0))
    summary.step_stage_share_reasoning_pct = float(mean_share.get("reasoning", 0.0))
    summary.step_stage_share_answering_pct = float(mean_share.get("answering", 0.0))
    summary.tflops_step_source = str(step_stage_summary.get("tflops_source") or "none")
    measured = bool(step_stage_summary.get("measured_tflops_available"))
    summary.tflops_measured_available = measured
    summary.mean_total_tflops_per_gpu_measured = float(
        step_stage_summary.get("mean_total_tflops_per_gpu_measured", 0.0)
    )
    summary.p95_total_tflops_per_gpu_measured = float(
        step_stage_summary.get("p95_total_tflops_per_gpu_measured", 0.0)
    )
    mean_stage_tflops = step_stage_summary.get("mean_stage_tflops_per_gpu_measured", {})
    summary.mean_stage_encode_tflops_per_gpu_measured = float(
        mean_stage_tflops.get("encode", 0.0)
    )
    summary.mean_stage_prefill_tflops_per_gpu_measured = float(
        mean_stage_tflops.get("prefill", 0.0)
    )
    summary.mean_stage_reasoning_tflops_per_gpu_measured = float(
        mean_stage_tflops.get("reasoning", 0.0)
    )
    summary.mean_stage_answering_tflops_per_gpu_measured = float(
        mean_stage_tflops.get("answering", 0.0)
    )
    summary.mean_total_read_gbps_per_gpu_measured = float(
        step_stage_summary.get("mean_total_read_gbps_per_gpu_measured", 0.0)
    )
    summary.p95_total_read_gbps_per_gpu_measured = float(
        step_stage_summary.get("p95_total_read_gbps_per_gpu_measured", 0.0)
    )
    summary.mean_total_write_gbps_per_gpu_measured = float(
        step_stage_summary.get("mean_total_write_gbps_per_gpu_measured", 0.0)
    )
    summary.p95_total_write_gbps_per_gpu_measured = float(
        step_stage_summary.get("p95_total_write_gbps_per_gpu_measured", 0.0)
    )
    summary.mean_total_mem_gbps_per_gpu_measured = float(
        step_stage_summary.get("mean_total_mem_gbps_per_gpu_measured", 0.0)
    )
    summary.p95_total_mem_gbps_per_gpu_measured = float(
        step_stage_summary.get("p95_total_mem_gbps_per_gpu_measured", 0.0)
    )
    mean_stage_read = step_stage_summary.get("mean_stage_read_gbps_per_gpu_measured", {})
    summary.mean_stage_encode_read_gbps_per_gpu_measured = float(
        mean_stage_read.get("encode", 0.0)
    )
    summary.mean_stage_prefill_read_gbps_per_gpu_measured = float(
        mean_stage_read.get("prefill", 0.0)
    )
    summary.mean_stage_reasoning_read_gbps_per_gpu_measured = float(
        mean_stage_read.get("reasoning", 0.0)
    )
    summary.mean_stage_answering_read_gbps_per_gpu_measured = float(
        mean_stage_read.get("answering", 0.0)
    )
    mean_stage_write = step_stage_summary.get(
        "mean_stage_write_gbps_per_gpu_measured", {}
    )
    summary.mean_stage_encode_write_gbps_per_gpu_measured = float(
        mean_stage_write.get("encode", 0.0)
    )
    summary.mean_stage_prefill_write_gbps_per_gpu_measured = float(
        mean_stage_write.get("prefill", 0.0)
    )
    summary.mean_stage_reasoning_write_gbps_per_gpu_measured = float(
        mean_stage_write.get("reasoning", 0.0)
    )
    summary.mean_stage_answering_write_gbps_per_gpu_measured = float(
        mean_stage_write.get("answering", 0.0)
    )
    mean_stage_mem = step_stage_summary.get("mean_stage_mem_gbps_per_gpu_measured", {})
    summary.mean_stage_encode_mem_gbps_per_gpu_measured = float(
        mean_stage_mem.get("encode", 0.0)
    )
    summary.mean_stage_prefill_mem_gbps_per_gpu_measured = float(
        mean_stage_mem.get("prefill", 0.0)
    )
    summary.mean_stage_reasoning_mem_gbps_per_gpu_measured = float(
        mean_stage_mem.get("reasoning", 0.0)
    )
    summary.mean_stage_answering_mem_gbps_per_gpu_measured = float(
        mean_stage_mem.get("answering", 0.0)
    )
    if (
        summary.stage_encode_tflops_est <= 0.0
        and summary.mean_stage_encode_tflops_per_gpu_measured > 0.0
    ):
        summary.stage_encode_tflops_est = summary.mean_stage_encode_tflops_per_gpu_measured
    if (
        summary.stage_reasoning_tflops_est <= 0.0
        and summary.mean_stage_reasoning_tflops_per_gpu_measured > 0.0
    ):
        summary.stage_reasoning_tflops_est = (
            summary.mean_stage_reasoning_tflops_per_gpu_measured
        )
    summary.arch_ops_available = bool(step_stage_summary.get("arch_ops_available", False))
    summary.mean_total_tflops_per_gpu_arch_est = float(
        step_stage_summary.get("mean_total_tflops_per_gpu_arch_est", 0.0)
    )
    summary.p95_total_tflops_per_gpu_arch_est = float(
        step_stage_summary.get("p95_total_tflops_per_gpu_arch_est", 0.0)
    )
    mean_stage_arch = step_stage_summary.get("mean_stage_tflops_per_gpu_arch_est", {})
    summary.mean_stage_encode_tflops_per_gpu_arch_est = float(
        mean_stage_arch.get("encode", 0.0)
    )
    summary.mean_stage_prefill_tflops_per_gpu_arch_est = float(
        mean_stage_arch.get("prefill", 0.0)
    )
    summary.mean_stage_reasoning_tflops_per_gpu_arch_est = float(
        mean_stage_arch.get("reasoning", 0.0)
    )
    summary.mean_stage_answering_tflops_per_gpu_arch_est = float(
        mean_stage_arch.get("answering", 0.0)
    )
    if (
        summary.stage_encode_tflops_est <= 0.0
        and summary.mean_stage_encode_tflops_per_gpu_arch_est > 0.0
    ):
        summary.stage_encode_tflops_est = summary.mean_stage_encode_tflops_per_gpu_arch_est
    if (
        summary.stage_reasoning_tflops_est <= 0.0
        and summary.mean_stage_reasoning_tflops_per_gpu_arch_est > 0.0
    ):
        summary.stage_reasoning_tflops_est = (
            summary.mean_stage_reasoning_tflops_per_gpu_arch_est
        )


def parse_prometheus_histogram_sums_and_counts(text: str) -> dict[str, tuple[float, float]]:
    # Parse histogram `_sum` and `_count` values from Prometheus exposition text.
    # Returned mapping: metric_base_name -> (sum, count), aggregated across labels.
    sum_by_name: dict[str, float] = {}
    count_by_name: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = PROM_HIST_RE.match(line)
        if match is None:
            continue
        base_name = match.group("name")
        kind = match.group("kind")
        value = float(match.group("value"))
        if kind == "sum":
            sum_by_name[base_name] = sum_by_name.get(base_name, 0.0) + value
        elif kind == "count":
            count_by_name[base_name] = count_by_name.get(base_name, 0.0) + value

    all_names = set(sum_by_name) | set(count_by_name)
    return {
        name: (sum_by_name.get(name, 0.0), count_by_name.get(name, 0.0))
        for name in all_names
    }


def parse_estimated_counter(text: str, pattern: re.Pattern[str]) -> float | None:
    # Sum matching `vllm:estimated_*_per_gpu_total` counters across labels.
    total = 0.0
    found = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = pattern.match(line)
        if match is None:
            continue
        total += float(match.group("value"))
        found = True
    return total if found else None


def parse_estimated_flops_counter(text: str) -> float | None:
    return parse_estimated_counter(text, FLOPS_COUNTER_RE)


def parse_estimated_read_bytes_counter(text: str) -> float | None:
    return parse_estimated_counter(text, READ_BYTES_COUNTER_RE)


def parse_estimated_write_bytes_counter(text: str) -> float | None:
    return parse_estimated_counter(text, WRITE_BYTES_COUNTER_RE)


async def fetch_estimated_perf_counters_snapshot(
    session: aiohttp.ClientSession,
    metrics_url: str,
) -> tuple[float, float | None, float | None, float | None] | None:
    # Return (timestamp, flops, read_bytes, write_bytes) from /metrics.
    try:
        async with session.get(metrics_url) as response:
            if response.status != 200:
                return None
            text = await response.text()
    except Exception:
        return None
    flops = parse_estimated_flops_counter(text)
    read_bytes = parse_estimated_read_bytes_counter(text)
    write_bytes = parse_estimated_write_bytes_counter(text)
    if flops is None and read_bytes is None and write_bytes is None:
        return None
    return time.perf_counter(), flops, read_bytes, write_bytes


async def fetch_estimated_flops_counter_snapshot(
    session: aiohttp.ClientSession,
    metrics_url: str,
) -> tuple[float, float] | None:
    # Return (timestamp, counter_value) for flops counter.
    snap = await fetch_estimated_perf_counters_snapshot(session, metrics_url)
    if snap is None:
        return None
    ts, flops, _, _ = snap
    if flops is None:
        return None
    return ts, float(flops)


async def poll_estimated_perf_counters(
    *,
    session: aiohttp.ClientSession,
    metrics_url: str,
    interval_sec: float,
    sink: list[tuple[float, float | None, float | None, float | None]],
) -> None:
    # Poll FLOPs/read/write cumulative counters while requests are running.
    if interval_sec <= 0:
        return
    while True:
        snap = await fetch_estimated_perf_counters_snapshot(session, metrics_url)
        if snap is not None:
            sink.append(snap)
        await asyncio.sleep(interval_sec)


async def poll_estimated_flops_counter(
    *,
    session: aiohttp.ClientSession,
    metrics_url: str,
    interval_sec: float,
    sink: list[tuple[float, float]],
) -> None:
    # Poll flops counter periodically while requests are running.
    if interval_sec <= 0:
        return
    while True:
        snap = await fetch_estimated_flops_counter_snapshot(session, metrics_url)
        if snap is not None:
            sink.append(snap)
        await asyncio.sleep(interval_sec)


def build_rate_series_from_counter_samples(
    samples: list[tuple[float, float]],
    divisor: float,
) -> list[tuple[float, float]]:
    # Convert cumulative counter samples into instantaneous rate series.
    if len(samples) < 2 or divisor <= 0:
        return []
    samples_sorted = sorted(samples, key=lambda x: x[0])
    series: list[tuple[float, float]] = []
    prev_t, prev_c = samples_sorted[0]
    for cur_t, cur_c in samples_sorted[1:]:
        dt = cur_t - prev_t
        if dt <= 0:
            prev_t, prev_c = cur_t, cur_c
            continue
        dc = max(0.0, cur_c - prev_c)
        rate = dc / dt / divisor
        series.append(((prev_t + cur_t) * 0.5, rate))
        prev_t, prev_c = cur_t, cur_c
    return series


def build_tflops_series_from_counter_samples(
    samples: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    # Convert cumulative FLOPs counter samples into instantaneous TFLOPS series.
    return build_rate_series_from_counter_samples(samples, 1e12)


def compute_counter_delta_rate(
    before: tuple[float, float | None, float | None, float | None] | None,
    after: tuple[float, float | None, float | None, float | None] | None,
) -> tuple[float, float, float, float]:
    # Return mean rates (TFLOPS, read GB/s, write GB/s, total memory GB/s).
    if before is None or after is None:
        return 0.0, 0.0, 0.0, 0.0
    t0, f0, r0, w0 = before
    t1, f1, r1, w1 = after
    dt = t1 - t0
    if dt <= 0:
        return 0.0, 0.0, 0.0, 0.0
    tflops = (
        max(0.0, float(f1) - float(f0)) / dt / 1e12
        if f0 is not None and f1 is not None
        else 0.0
    )
    read_gbps = (
        max(0.0, float(r1) - float(r0)) / dt / 1e9
        if r0 is not None and r1 is not None
        else 0.0
    )
    write_gbps = (
        max(0.0, float(w1) - float(w0)) / dt / 1e9
        if w0 is not None and w1 is not None
        else 0.0
    )
    return tflops, read_gbps, write_gbps, read_gbps + write_gbps


def _counter_value_at(
    samples: list[tuple[float, float]], target_time_s: float
) -> float | None:
    # Linear interpolation of cumulative counter at target_time_s.
    if not samples:
        return None
    samples_sorted = sorted(samples, key=lambda x: x[0])
    if target_time_s <= samples_sorted[0][0]:
        return float(samples_sorted[0][1])
    if target_time_s >= samples_sorted[-1][0]:
        return float(samples_sorted[-1][1])
    times = [t for t, _ in samples_sorted]
    idx = bisect.bisect_left(times, target_time_s)
    if idx <= 0:
        return float(samples_sorted[0][1])
    if idx >= len(samples_sorted):
        return float(samples_sorted[-1][1])
    t0, v0 = samples_sorted[idx - 1]
    t1, v1 = samples_sorted[idx]
    dt = t1 - t0
    if dt <= 0:
        return float(v0)
    alpha = (target_time_s - t0) / dt
    return float(v0 + (v1 - v0) * alpha)


def compute_counter_tflops_steady_window(
    *,
    samples: list[tuple[float, float]],
    run_start_time_s: float,
    run_duration_s: float,
    skip_initial_s: float,
    skip_final_s: float,
) -> tuple[float | None, float]:
    # Return (tflops, effective_window_sec) for a trimmed timed-run window.
    if not samples or run_duration_s <= 0:
        return None, 0.0
    skip_initial_s = max(0.0, float(skip_initial_s))
    skip_final_s = max(0.0, float(skip_final_s))
    win_start = run_start_time_s + skip_initial_s
    win_end = run_start_time_s + run_duration_s - skip_final_s
    if win_end <= win_start:
        return None, 0.0
    c0 = _counter_value_at(samples, win_start)
    c1 = _counter_value_at(samples, win_end)
    if c0 is None or c1 is None:
        return None, 0.0
    dt = win_end - win_start
    if dt <= 0:
        return None, 0.0
    tflops = max(0.0, c1 - c0) / dt / 1e12
    return float(tflops), float(dt)


async def run_warmup_requests(
    *,
    session: aiohttp.ClientSession,
    url: str,
    args: argparse.Namespace,
    mode: str,
    tokenizer: Any,
    requests: list[Any],
    enable_thinking: bool,
) -> None:
    # Warm up kernels/graphs with short requests. Results are discarded.
    n = min(max(0, args.warmup_requests_per_mode), len(requests))
    if n <= 0:
        return
    max_tokens = max(1, int(args.warmup_max_completion_tokens))
    print(f"[{mode}] warmup starting: {n} requests (max_completion_tokens={max_tokens})")
    ok = 0
    for i, sample in enumerate(requests[:n]):
        payload = build_request_payload(
            sample_prompt=sample.prompt,
            sample_mm_content=sample.multi_modal_data,
            model=args.model,
            max_completion_tokens=max_tokens,
            enable_thinking=enable_thinking,
            request_id=f"{mode}-warmup-{i}",
        )
        res = await _send_and_parse_stream(
            session=session,
            url=url,
            payload=payload,
            tokenizer=tokenizer,
            request_id=f"{mode}-warmup-{i}",
            prompt_len=sample.prompt_len,
            expected_output_len=max_tokens,
        )
        if res.success:
            ok += 1
    print(f"[{mode}] warmup done: {ok}/{n} succeeded")


def nearest_tflops_value(
    *,
    target_time_s: float,
    series_times_s: list[float],
    series_values: list[float],
) -> float:
    # Pick nearest TFLOPS sample in time.
    if not series_times_s:
        return 0.0
    idx = bisect.bisect_left(series_times_s, target_time_s)
    if idx <= 0:
        return series_values[0]
    if idx >= len(series_times_s):
        return series_values[-1]
    left_dt = abs(target_time_s - series_times_s[idx - 1])
    right_dt = abs(series_times_s[idx] - target_time_s)
    if left_dt <= right_dt:
        return series_values[idx - 1]
    return series_values[idx]


def load_arch_flops_profile(
    *,
    model_path: str,
    tp_size: int,
    pp_size: int,
    ffn_tp_size: int,
    ffn_ep_size: int,
    include_unembed: bool,
) -> ArchFlopsProfile | None:
    # Parse model config and derive FLOPs profile.
    config_path = Path(model_path).expanduser() / "config.json"
    if not config_path.exists():
        return None
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    text_cfg = raw.get("text_config", raw)
    if not isinstance(text_cfg, dict):
        return None
    try:
        hidden_size = int(text_cfg.get("hidden_size"))
        num_hidden_layers = int(text_cfg.get("num_hidden_layers"))
        num_attention_heads = int(text_cfg.get("num_attention_heads"))
    except Exception:
        return None

    layer_types = text_cfg.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        num_full_attention_layers = sum(
            1 for x in layer_types if str(x).lower() == "full_attention"
        )
    else:
        num_full_attention_layers = num_hidden_layers
    if num_full_attention_layers <= 0:
        num_full_attention_layers = num_hidden_layers

    num_key_value_heads = int(
        text_cfg.get("num_key_value_heads", num_attention_heads)
    )
    head_dim = int(
        text_cfg.get("head_dim", max(1, hidden_size // max(1, num_attention_heads)))
    )
    vocab_size = int(text_cfg.get("vocab_size", 0))
    moe_intermediate_size = int(text_cfg.get("moe_intermediate_size", 0))
    shared_expert_intermediate_size = int(
        text_cfg.get("shared_expert_intermediate_size", 0)
    )
    num_experts_per_tok = int(text_cfg.get("num_experts_per_tok", 0))
    num_moe_layers = int(text_cfg.get("num_moe_layers", num_hidden_layers))
    num_shared_experts = int(
        text_cfg.get(
            "num_shared_experts",
            1 if shared_expert_intermediate_size > 0 else 0,
        )
    )
    return ArchFlopsProfile(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_full_attention_layers=num_full_attention_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        moe_intermediate_size=moe_intermediate_size,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        num_experts_per_tok=num_experts_per_tok,
        num_moe_layers=num_moe_layers,
        num_shared_experts=num_shared_experts,
        tp_size=max(1, tp_size),
        pp_size=max(1, pp_size),
        ffn_tp_size=max(1, ffn_tp_size),
        ffn_ep_size=max(1, ffn_ep_size),
        include_unembed=include_unembed,
    )


def compute_decode_token_flops_per_gpu(
    profile: ArchFlopsProfile,
    context_len: int,
) -> float:
    # Architecture-based per-GPU FLOPs for one decode token at a given context length.
    D = float(profile.hidden_size)
    L = float(profile.num_hidden_layers) / float(profile.pp_size)
    L_full = float(profile.num_full_attention_layers) / float(profile.pp_size)
    L_moe = float(profile.num_moe_layers) / float(profile.pp_size)
    q = float(max(1, profile.num_attention_heads // profile.tp_size))
    kv = float(max(1, profile.num_key_value_heads // profile.tp_size))
    d = float(profile.head_dim)
    c = float(max(1, context_len))
    # Attention (vLLM perf-style).
    qkv_proj = 2.0 * 1.0 * D * (q + 2.0 * kv) * d * L
    attn_qk = 2.0 * q * c * d * L_full
    attn_av = 2.0 * q * c * d * L_full
    out_proj = 2.0 * 1.0 * D * q * d * L
    # FFN MoE routed/shared (vLLM perf-style).
    MI = float(max(0, profile.moe_intermediate_size)) / float(profile.ffn_tp_size)
    E = float(max(0, profile.num_experts_per_tok)) / float(profile.ffn_ep_size)
    routed_ffn = 2.0 * D * 3.0 * MI * E * L_moe if MI > 0 and E > 0 and L_moe > 0 else 0.0
    S = float(max(0, profile.num_shared_experts))
    MI_shared = float(max(0, profile.shared_expert_intermediate_size)) / float(
        profile.ffn_tp_size
    )
    shared_ffn = (
        2.0 * D * 3.0 * MI_shared * S * L_moe
        if MI_shared > 0 and S > 0 and L_moe > 0
        else 0.0
    )
    # Unembedding for one logits token.
    unembed = 0.0
    if profile.include_unembed and profile.vocab_size > 0:
        V = float(max(1, profile.vocab_size // profile.tp_size))
        unembed = 2.0 * 1.0 * D * V
    return float(qkv_proj + attn_qk + attn_av + out_proj + routed_ffn + shared_ffn + unembed)


def compute_prefill_request_flops_per_gpu(
    profile: ArchFlopsProfile,
    prompt_len: int,
) -> float:
    # Architecture-based per-GPU FLOPs for full prefill of one request.
    p = float(max(1, prompt_len))
    D = float(profile.hidden_size)
    L = float(profile.num_hidden_layers) / float(profile.pp_size)
    L_full = float(profile.num_full_attention_layers) / float(profile.pp_size)
    L_moe = float(profile.num_moe_layers) / float(profile.pp_size)
    q = float(max(1, profile.num_attention_heads // profile.tp_size))
    kv = float(max(1, profile.num_key_value_heads // profile.tp_size))
    d = float(profile.head_dim)
    T = p
    TC = p * p
    qkv_proj = 2.0 * T * D * (q + 2.0 * kv) * d * L
    attn_qk = 2.0 * q * TC * d * L_full
    attn_av = 2.0 * q * TC * d * L_full
    out_proj = 2.0 * T * D * q * d * L
    MI = float(max(0, profile.moe_intermediate_size)) / float(profile.ffn_tp_size)
    E = float(max(0, profile.num_experts_per_tok)) / float(profile.ffn_ep_size)
    routed_ffn = (
        2.0 * D * 3.0 * MI * (T * E) * L_moe
        if MI > 0 and E > 0 and L_moe > 0
        else 0.0
    )
    S = float(max(0, profile.num_shared_experts))
    MI_shared = float(max(0, profile.shared_expert_intermediate_size)) / float(
        profile.ffn_tp_size
    )
    shared_ffn = (
        2.0 * D * 3.0 * MI_shared * S * T * L_moe
        if MI_shared > 0 and S > 0 and L_moe > 0
        else 0.0
    )
    unembed = 0.0
    if profile.include_unembed and profile.vocab_size > 0:
        V = float(max(1, profile.vocab_size // profile.tp_size))
        # Prefill logits for one token per request (vLLM perf context).
        unembed = 2.0 * 1.0 * D * V
    return float(qkv_proj + attn_qk + attn_av + out_proj + routed_ffn + shared_ffn + unembed)


def parse_csv_endpoints(raw: str) -> list[str]:
    # Normalize comma-separated endpoint list.
    endpoints = [x.strip() for x in raw.split(",") if x.strip()]
    normalized: list[str] = []
    for endpoint in endpoints:
        normalized.append(endpoint if endpoint.startswith("/") else f"/{endpoint}")
    return normalized


async def reset_server_caches(
    *,
    session: aiohttp.ClientSession,
    base_url: str,
    endpoints: list[str],
    mode: str,
    strict: bool,
    sleep_sec: float,
) -> None:
    # Reset server caches through configured endpoints before each mode.
    failed: list[str] = []
    for endpoint in endpoints:
        url = base_url.rstrip("/") + endpoint
        try:
            async with session.post(url) as response:
                if response.status == 200:
                    print(f"[{mode}] cache reset OK: {endpoint}")
                else:
                    msg = f"{endpoint}: HTTP {response.status}"
                    failed.append(msg)
                    print(f"[{mode}] cache reset FAILED: {msg}")
        except Exception as exc:
            msg = f"{endpoint}: {exc}"
            failed.append(msg)
            print(f"[{mode}] cache reset FAILED: {msg}")

    if failed and strict:
        raise RuntimeError(
            "Cache reset failed for one or more endpoints: " + ", ".join(failed)
        )

    if sleep_sec > 0:
        await asyncio.sleep(sleep_sec)


async def fetch_server_stage_metrics_snapshot(
    session: aiohttp.ClientSession, metrics_url: str
) -> dict[str, tuple[float, float]] | None:
    # Fetch /metrics and keep only histogram sum/count for stage timing metrics.
    try:
        async with session.get(metrics_url) as response:
            if response.status != 200:
                return None
            text = await response.text()
    except Exception:
        return None

    parsed = parse_prometheus_histogram_sums_and_counts(text)
    snapshot: dict[str, tuple[float, float]] = {}
    for metric_name in SERVER_STAGE_HISTOGRAMS.values():
        if metric_name in parsed:
            snapshot[metric_name] = parsed[metric_name]
        else:
            snapshot[metric_name] = (0.0, 0.0)
    return snapshot


async def fetch_mm_preprocess_snapshot(
    session: aiohttp.ClientSession,
    stats_url: str,
) -> tuple[float, float] | None:
    # Fetch cumulative MM preprocess totals from dev endpoint.
    try:
        async with session.get(stats_url) as response:
            if response.status != 200:
                return None
            data = await response.json()
    except Exception:
        return None

    if not isinstance(data, dict):
        return None
    total_seconds = float(data.get("total_seconds") or 0.0)
    count = float(data.get("count") or 0.0)
    return total_seconds, count


def _mean_from_hist_delta(
    before: tuple[float, float],
    after: tuple[float, float],
) -> tuple[float, int]:
    # Convert histogram (sum,count) delta to mean seconds and integer sample count.
    delta_sum = after[0] - before[0]
    delta_count = after[1] - before[1]
    if delta_count <= 0:
        return 0.0, 0
    mean = max(0.0, delta_sum / delta_count)
    return mean, int(round(delta_count))


def compute_server_stage_stats(
    *,
    before: dict[str, tuple[float, float]] | None,
    after: dict[str, tuple[float, float]] | None,
    mm_preprocess_before: tuple[float, float] | None,
    mm_preprocess_after: tuple[float, float] | None,
) -> ServerStageStats:
    # Compute mode-scoped queue/prefill/decode/inference means from snapshots.
    if before is None or after is None:
        return ServerStageStats()

    queue_mean_s, queue_count = _mean_from_hist_delta(
        before.get(SERVER_STAGE_HISTOGRAMS["queue"], (0.0, 0.0)),
        after.get(SERVER_STAGE_HISTOGRAMS["queue"], (0.0, 0.0)),
    )
    mm_preprocess_mean_s = 0.0
    mm_preprocess_count = 0
    if mm_preprocess_before is not None and mm_preprocess_after is not None:
        mm_preprocess_mean_s, mm_preprocess_count = _mean_from_hist_delta(
            mm_preprocess_before,
            mm_preprocess_after,
        )
    prefill_mean_s, prefill_count = _mean_from_hist_delta(
        before.get(SERVER_STAGE_HISTOGRAMS["prefill"], (0.0, 0.0)),
        after.get(SERVER_STAGE_HISTOGRAMS["prefill"], (0.0, 0.0)),
    )
    decode_mean_s, decode_count = _mean_from_hist_delta(
        before.get(SERVER_STAGE_HISTOGRAMS["decode"], (0.0, 0.0)),
        after.get(SERVER_STAGE_HISTOGRAMS["decode"], (0.0, 0.0)),
    )
    inference_mean_s, inference_count = _mean_from_hist_delta(
        before.get(SERVER_STAGE_HISTOGRAMS["inference"], (0.0, 0.0)),
        after.get(SERVER_STAGE_HISTOGRAMS["inference"], (0.0, 0.0)),
    )
    reasoning_mean_s, reasoning_count = _mean_from_hist_delta(
        before.get(SERVER_STAGE_HISTOGRAMS["reasoning"], (0.0, 0.0)),
        after.get(SERVER_STAGE_HISTOGRAMS["reasoning"], (0.0, 0.0)),
    )
    answering_mean_s, answering_count = _mean_from_hist_delta(
        before.get(SERVER_STAGE_HISTOGRAMS["answering"], (0.0, 0.0)),
        after.get(SERVER_STAGE_HISTOGRAMS["answering"], (0.0, 0.0)),
    )

    request_count = min(
        c
        for c in [queue_count, prefill_count, decode_count, inference_count]
        if c > 0
    ) if any(c > 0 for c in [queue_count, prefill_count, decode_count, inference_count]) else 0

    available = request_count > 0
    return ServerStageStats(
        available=available,
        request_count=request_count,
        queue_mean_s=queue_mean_s,
        mm_preprocess_mean_s=mm_preprocess_mean_s,
        prefill_mean_s=prefill_mean_s,
        decode_mean_s=decode_mean_s,
        inference_mean_s=inference_mean_s,
        reasoning_mean_s=reasoning_mean_s,
        answering_mean_s=answering_mean_s,
        mm_preprocess_count=mm_preprocess_count,
        reasoning_count=reasoning_count,
        answering_count=answering_count,
    )


def _merge_encoder_timing_from_workers(
    results: list[Any],
) -> dict[str, dict[str, float | int]]:
    # Merge per-worker encoder timing dicts by request_id.
    merged: dict[str, dict[str, float | int]] = {}
    for worker_stats in results:
        if not isinstance(worker_stats, dict):
            continue
        for request_id, raw_stats in worker_stats.items():
            if not isinstance(raw_stats, dict):
                continue
            enc_s = float(raw_stats.get("encoder_forward_secs") or 0.0)
            calls = int(raw_stats.get("num_encoder_calls") or 0)
            if request_id not in merged:
                merged[request_id] = {
                    "encoder_forward_secs": enc_s,
                    "num_encoder_calls": calls,
                }
            else:
                merged[request_id]["encoder_forward_secs"] = max(
                    float(merged[request_id].get("encoder_forward_secs") or 0.0), enc_s
                )
                merged[request_id]["num_encoder_calls"] = max(
                    int(merged[request_id].get("num_encoder_calls") or 0), calls
                )
    return merged


async def fetch_encoder_timing_stats_via_rpc(
    session: aiohttp.ClientSession,
    rpc_url: str,
) -> dict[str, dict[str, float | int]] | None:
    # Fetch and clear encoder timing stats from vLLM dev RPC.
    # Requires:
    # - VLLM_SERVER_DEV_MODE=1 on server
    # - server started with --enable-mm-processor-stats
    payload = {"method": "get_encoder_timing_stats", "args": [], "kwargs": {}}
    try:
        async with session.post(rpc_url, json=payload) as response:
            if response.status != 200:
                return None
            data = await response.json()
    except Exception:
        return None

    results = data.get("results")
    if not isinstance(results, list):
        return None
    return _merge_encoder_timing_from_workers(results)


def summarize_encoder_forward_stats(
    raw_stats: dict[str, dict[str, float | int]] | None,
) -> EncoderForwardStats:
    # Convert request-wise encoder timing dict to aggregate stats.
    if not raw_stats:
        return EncoderForwardStats()
    values: list[float] = []
    for item in raw_stats.values():
        val = float(item.get("encoder_forward_secs") or 0.0)
        if val > 0:
            values.append(val)
    if not values:
        return EncoderForwardStats()
    arr = np.array(values, dtype=float)
    return EncoderForwardStats(
        available=True,
        request_count=len(values),
        mean_encoder_forward_s=float(np.mean(arr)),
    )


def estimate_tpot_seconds(result: RequestResult) -> float:
    # Approximate per-output-token decode time excluding the first token.
    if result.output_tokens_est > 1:
        return (result.latency - result.ttft) / (result.output_tokens_est - 1)
    return 0.0


def generate_cumulative_delays(
    num_requests: int,
    request_rate: float,
    burstiness: float,
    seed: int,
) -> list[float]:
    # Build cumulative send timestamps from a gamma process controlled by
    # request_rate and burstiness, then normalize to the target rate.
    if num_requests <= 0:
        return []
    if request_rate <= 0 and request_rate != float("inf"):
        raise ValueError("--request-rate must be > 0 or inf")
    if burstiness <= 0:
        raise ValueError("--burstiness must be > 0")

    np.random.seed(seed)
    delays: list[float] = []
    for _ in range(num_requests):
        if request_rate == float("inf"):
            delays.append(0.0)
        elif burstiness == float("inf"):
            delays.append(1.0 / request_rate)
        else:
            theta = 1.0 / (request_rate * burstiness)
            delays.append(float(np.random.gamma(shape=burstiness, scale=theta)))

    for i in range(1, len(delays)):
        delays[i] += delays[i - 1]

    if request_rate != float("inf") and delays[-1] > 0:
        target_total_delay = num_requests / request_rate
        normalize = target_total_delay / delays[-1]
        delays = [d * normalize for d in delays]
    return delays


def build_request_payload(
    *,
    sample_prompt: str,
    sample_mm_content: dict[str, Any] | list[dict[str, Any]] | None,
    model: str,
    max_completion_tokens: int,
    enable_thinking: bool,
    request_id: str | None = None,
) -> dict[str, Any]:
    # Build OpenAI-chat compatible payload for vLLM server.
    # We always request reasoning fields so ON/OFF can be parsed uniformly.
    content: list[dict[str, Any]] = [{"type": "text", "text": sample_prompt}]
    if sample_mm_content is not None:
        if isinstance(sample_mm_content, list):
            content.extend(sample_mm_content)
        elif isinstance(sample_mm_content, dict):
            content.append(sample_mm_content)
        else:
            raise TypeError("Unexpected multimodal content type.")

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": max_completion_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "include_reasoning": True,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if request_id is not None:
        payload["request_id"] = request_id
    return payload


async def send_one_request(
    *,
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    tokenizer: Any,
    request_id: str,
    prompt_len: int,
    expected_output_len: int,
    start_benchmark_time: float,
    send_after_sec: float,
    semaphore: asyncio.Semaphore | None,
) -> RequestResult:
    # Wait until scheduled send time to honor the target request pattern.
    now = time.perf_counter()
    sleep_sec = start_benchmark_time + send_after_sec - now
    if sleep_sec > 0:
        await asyncio.sleep(sleep_sec)

    if semaphore is None:
        return await _send_and_parse_stream(
            session=session,
            url=url,
            payload=payload,
            tokenizer=tokenizer,
            request_id=request_id,
            prompt_len=prompt_len,
            expected_output_len=expected_output_len,
        )
    async with semaphore:
        return await _send_and_parse_stream(
            session=session,
            url=url,
            payload=payload,
            tokenizer=tokenizer,
            request_id=request_id,
            prompt_len=prompt_len,
            expected_output_len=expected_output_len,
        )


async def _send_and_parse_stream(
    *,
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    tokenizer: Any,
    request_id: str,
    prompt_len: int,
    expected_output_len: int,
) -> RequestResult:
    result = RequestResult(
        request_id=request_id,
        success=False,
        prompt_len=prompt_len,
        expected_output_len=expected_output_len,
    )

    handler = StreamedResponseHandler()
    content_text = ""
    reasoning_text = ""
    usage_completion_tokens = 0
    usage_reasoning_tokens = 0
    finish_reason: str | None = None
    first_reasoning_time: float | None = None
    last_reasoning_time: float | None = None
    first_content_time: float | None = None
    last_content_time: float | None = None

    # `st` is the request start timestamp used by TTFT/E2EL metrics.
    st = time.perf_counter()
    result.start_time = st
    first_token_time: float | None = None
    last_token_time: float | None = None

    try:
        async with session.post(url=url, json=payload) as response:
            if response.status != 200:
                result.error = f"HTTP {response.status}: {response.reason}"
                return result

            # Parse streaming SSE chunks from the OpenAI-compatible endpoint.
            async for chunk_bytes in response.content.iter_any():
                chunk_bytes = chunk_bytes.strip()
                if not chunk_bytes:
                    continue

                messages = handler.add_chunk(chunk_bytes)
                for message in messages:
                    if message.startswith(":"):
                        continue
                    chunk = message.removeprefix("data: ")
                    if chunk == "[DONE]":
                        continue

                    data = json.loads(chunk)
                    timestamp = time.perf_counter()

                    if choices := data.get("choices"):
                        delta = choices[0].get("delta", {})
                        piece_content = delta.get("content") or ""
                        piece_reasoning = delta.get("reasoning") or ""
                        chunk_finish_reason = choices[0].get("finish_reason")
                        if chunk_finish_reason is not None:
                            finish_reason = str(chunk_finish_reason)
                        # First generated token can come from either reasoning
                        # or content channel.
                        if piece_content or piece_reasoning:
                            if first_token_time is None:
                                # TTFT = first token timestamp - request start.
                                first_token_time = timestamp
                                result.ttft = first_token_time - st
                            elif last_token_time is not None:
                                # ITL = gap between consecutive generated tokens.
                                result.itl.append(timestamp - last_token_time)
                            last_token_time = timestamp
                            content_text += piece_content
                            reasoning_text += piece_reasoning
                            if piece_reasoning:
                                reasoning_piece_tokens = len(
                                    tokenizer(
                                        piece_reasoning,
                                        add_special_tokens=False,
                                    ).input_ids
                                )
                                if reasoning_piece_tokens <= 0:
                                    reasoning_piece_tokens = 1
                                result.reasoning_token_time_offsets_s.extend(
                                    [timestamp - st] * reasoning_piece_tokens
                                )
                                if first_reasoning_time is None:
                                    first_reasoning_time = timestamp
                                    result.ttft_reasoning = first_reasoning_time - st
                                    result.first_reasoning_offset_s = (
                                        first_reasoning_time - st
                                    )
                                last_reasoning_time = timestamp
                                result.last_reasoning_offset_s = last_reasoning_time - st
                            if piece_content:
                                answering_piece_tokens = len(
                                    tokenizer(
                                        piece_content,
                                        add_special_tokens=False,
                                    ).input_ids
                                )
                                if answering_piece_tokens <= 0:
                                    answering_piece_tokens = 1
                                result.answering_token_time_offsets_s.extend(
                                    [timestamp - st] * answering_piece_tokens
                                )
                                if first_content_time is None:
                                    first_content_time = timestamp
                                    result.ttft_answering = first_content_time - st
                                    result.first_answering_offset_s = first_content_time - st
                                last_content_time = timestamp
                                result.last_answering_offset_s = last_content_time - st
                    elif usage := data.get("usage"):
                        # Final usage block if stream_options(include_usage=True).
                        usage_completion_tokens = int(
                            usage.get("completion_tokens") or 0
                        )
                        details = usage.get("completion_tokens_details") or {}
                        usage_reasoning_tokens = int(details.get("reasoning_tokens") or 0)

            if first_token_time is None:
                result.error = "No generated token observed in stream."
                return result

            result.success = True
            # E2EL latency is measured until the last observed generated token.
            result.latency = (
                (last_token_time if last_token_time is not None else time.perf_counter())
                - st
            )
            result.last_token_offset_s = result.latency
            result.content_text = content_text
            result.reasoning_text = reasoning_text
            result.completion_tokens_usage = usage_completion_tokens
            result.reasoning_tokens_usage = usage_reasoning_tokens
            result.finish_reason = finish_reason
            result.stage_encoding_prefill_s = result.ttft

            # Re-tokenize text to estimate per-channel token counts. This is
            # needed because usage often only exposes completion total.
            result.content_tokens_est = len(
                tokenizer(content_text, add_special_tokens=False).input_ids
            )
            result.reasoning_tokens_est = len(
                tokenizer(reasoning_text, add_special_tokens=False).input_ids
            )
            result.output_tokens_est = (
                result.content_tokens_est + result.reasoning_tokens_est
            )

            # Stage split for generated part:
            # - Reasoning: first reasoning token -> first content token (if exists),
            #   otherwise -> last reasoning token.
            # - Answering: first content token -> last content token.
            if first_reasoning_time is not None:
                reasoning_end = (
                    first_content_time
                    if first_content_time is not None
                    else last_reasoning_time
                )
                if reasoning_end is not None:
                    result.stage_reasoning_s = max(
                        0.0, reasoning_end - first_reasoning_time
                    )
                    result.has_reasoning_stage = True
            if first_content_time is not None and last_content_time is not None:
                result.stage_answering_s = max(0.0, last_content_time - first_content_time)
                result.has_answering_stage = True

            # Default split before optional calibration:
            # keep full pre-first-token latency in prefill.
            result.stage_prefill_s = result.stage_encoding_prefill_s
            result.stage_encoding_est_s = 0.0
            return result
    except Exception as exc:  # pragma: no cover - runtime dependent
        result.error = str(exc)
        return result


async def run_encoding_calibration(
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    requests: list[Any],
) -> StageCalibration:
    # Estimate modality-encoder time by comparing two identical multimodal
    # probes: first request (cold) vs immediate repeat (warm).
    # With MM cache, warm TTFT is expected to exclude most encoder work.
    if args.calibration_samples <= 0 or not requests:
        return StageCalibration(num_samples=0, mean_encoding_est_s=0.0)

    url = args.base_url.rstrip("/") + args.endpoint
    timeout = aiohttp.ClientTimeout(total=args.timeout_sec)
    connector = aiohttp.TCPConnector(limit=1)
    encoding_ests: list[float] = []

    max_tokens = max(2, args.calibration_max_completion_tokens)
    target = min(args.calibration_samples, len(requests))

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        for idx, sample in enumerate(requests[:target]):
            payload = build_request_payload(
                sample_prompt=sample.prompt,
                sample_mm_content=sample.multi_modal_data,
                model=args.model,
                max_completion_tokens=max_tokens,
                enable_thinking=False,
            )

            cold = await _send_and_parse_stream(
                session=session,
                url=url,
                payload=payload,
                tokenizer=tokenizer,
                request_id=f"calib-cold-{idx}",
                prompt_len=sample.prompt_len,
                expected_output_len=max_tokens,
            )
            warm = await _send_and_parse_stream(
                session=session,
                url=url,
                payload=payload,
                tokenizer=tokenizer,
                request_id=f"calib-warm-{idx}",
                prompt_len=sample.prompt_len,
                expected_output_len=max_tokens,
            )
            if not cold.success or not warm.success:
                continue

            # Remove one decode step from TTFT to better isolate pre-first-token
            # compute. The warm run is used as "no encoder" baseline.
            cold_prefillish = max(0.0, cold.ttft - estimate_tpot_seconds(cold))
            warm_prefillish = max(0.0, warm.ttft - estimate_tpot_seconds(warm))
            encoding_ests.append(max(0.0, cold_prefillish - warm_prefillish))

    if not encoding_ests:
        return StageCalibration(num_samples=0, mean_encoding_est_s=0.0)
    return StageCalibration(
        num_samples=len(encoding_ests),
        mean_encoding_est_s=float(np.mean(np.array(encoding_ests, dtype=float))),
    )


def build_summary(
    *,
    mode: str,
    args: argparse.Namespace,
    duration: float,
    results: list[RequestResult],
    calibration: StageCalibration | None,
    server_stage_stats: ServerStageStats | None,
    encoder_forward_stats: EncoderForwardStats | None,
) -> RunSummary:
    completed = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    ttfts = [r.ttft for r in completed]
    ttft_reasoning = [r.ttft_reasoning for r in completed if r.ttft_reasoning is not None]
    ttft_answering = [r.ttft_answering for r in completed if r.ttft_answering is not None]
    itls = [x for r in completed for x in r.itl]
    e2els = [r.latency for r in completed]
    # Per-request TPOT (excluding first token):
    # (latency - ttft) / (output_tokens - 1)
    tpots: list[float] = []
    for r in completed:
        output_len = r.output_tokens_est
        if output_len > 1:
            tpots.append((r.latency - r.ttft) / (output_len - 1))

    # Apply global encoding estimate (if calibrated), then derive stage stats.
    if calibration and calibration.num_samples > 0:
        for r in completed:
            r.stage_encoding_est_s = min(
                calibration.mean_encoding_est_s, r.stage_encoding_prefill_s
            )
            r.stage_prefill_s = max(
                0.0, r.stage_encoding_prefill_s - r.stage_encoding_est_s
            )
    else:
        for r in completed:
            r.stage_encoding_est_s = 0.0
            r.stage_prefill_s = r.stage_encoding_prefill_s

    stage_encoding_prefill = [r.stage_encoding_prefill_s for r in completed]
    stage_prefill = [r.stage_prefill_s for r in completed]
    stage_encoding_est = [r.stage_encoding_est_s for r in completed]
    stage_reasoning = [r.stage_reasoning_s for r in completed if r.has_reasoning_stage]
    stage_answering = [r.stage_answering_s for r in completed if r.has_answering_stage]

    # Aggregate token totals for throughput and ON/OFF comparison.
    total_input = sum(r.prompt_len for r in completed)
    total_content_tokens_est = sum(r.content_tokens_est for r in completed)
    total_reasoning_tokens_est = sum(r.reasoning_tokens_est for r in completed)
    total_output_tokens_est = total_content_tokens_est + total_reasoning_tokens_est
    total_output_tokens_usage = sum(r.completion_tokens_usage for r in completed)
    total_reasoning_tokens_usage = sum(r.reasoning_tokens_usage for r in completed)
    content_nonempty_count = sum(1 for r in completed if r.content_tokens_est > 0)
    reasoning_nonempty_count = sum(1 for r in completed if r.reasoning_tokens_est > 0)
    finish_reason_counts: dict[str, int] = {}
    for r in completed:
        key = r.finish_reason or "unknown"
        finish_reason_counts[key] = finish_reason_counts.get(key, 0) + 1

    # Compute distribution stats in seconds, then convert to ms for reporting.
    mean_ttft_ms, median_ttft_ms, p99_ttft_ms = compute_percentiles(ttfts)
    mean_ttft_reasoning_ms, median_ttft_reasoning_ms, p99_ttft_reasoning_ms = (
        compute_percentiles(ttft_reasoning)
    )
    mean_ttft_answering_ms, median_ttft_answering_ms, p99_ttft_answering_ms = (
        compute_percentiles(ttft_answering)
    )
    mean_tpot_ms, median_tpot_ms, p99_tpot_ms = compute_percentiles(tpots)
    mean_itl_ms, median_itl_ms, p99_itl_ms = compute_percentiles(itls)
    mean_e2el_ms, median_e2el_ms, p99_e2el_ms = compute_percentiles(e2els)
    mean_stage_encoding_prefill_ms, median_stage_encoding_prefill_ms, p99_stage_encoding_prefill_ms = compute_percentiles(stage_encoding_prefill)
    mean_stage_prefill_ms, median_stage_prefill_ms, p99_stage_prefill_ms = compute_percentiles(stage_prefill)
    mean_stage_encoding_est_ms, median_stage_encoding_est_ms, p99_stage_encoding_est_ms = compute_percentiles(stage_encoding_est)
    mean_stage_reasoning_ms, median_stage_reasoning_ms, p99_stage_reasoning_ms = compute_percentiles(stage_reasoning)
    mean_stage_answering_ms, median_stage_answering_ms, p99_stage_answering_ms = compute_percentiles(stage_answering)

    # Preserve second-scale means for queue-excluded server-side stage splitting.
    mean_stage_reasoning_s = mean_stage_reasoning_ms
    mean_stage_answering_s = mean_stage_answering_ms

    mean_ttft_ms *= 1000
    median_ttft_ms *= 1000
    p99_ttft_ms *= 1000
    mean_ttft_reasoning_ms *= 1000
    median_ttft_reasoning_ms *= 1000
    p99_ttft_reasoning_ms *= 1000
    mean_ttft_answering_ms *= 1000
    median_ttft_answering_ms *= 1000
    p99_ttft_answering_ms *= 1000
    mean_tpot_ms *= 1000
    median_tpot_ms *= 1000
    p99_tpot_ms *= 1000
    mean_itl_ms *= 1000
    median_itl_ms *= 1000
    p99_itl_ms *= 1000
    mean_e2el_ms *= 1000
    median_e2el_ms *= 1000
    p99_e2el_ms *= 1000
    mean_stage_encoding_prefill_ms *= 1000
    median_stage_encoding_prefill_ms *= 1000
    p99_stage_encoding_prefill_ms *= 1000
    mean_stage_prefill_ms *= 1000
    median_stage_prefill_ms *= 1000
    p99_stage_prefill_ms *= 1000
    mean_stage_encoding_est_ms *= 1000
    median_stage_encoding_est_ms *= 1000
    p99_stage_encoding_est_ms *= 1000
    mean_stage_reasoning_ms *= 1000
    median_stage_reasoning_ms *= 1000
    p99_stage_reasoning_ms *= 1000
    mean_stage_answering_ms *= 1000
    median_stage_answering_ms *= 1000
    p99_stage_answering_ms *= 1000

    mean_ttft_legacy_minus_reasoning_ms = (
        (mean_ttft_ms - mean_ttft_reasoning_ms) if ttft_reasoning else 0.0
    )
    mean_ttft_answering_minus_legacy_ms = (
        (mean_ttft_answering_ms - mean_ttft_ms) if ttft_answering else 0.0
    )
    mean_ttft_answering_minus_reasoning_ms = (
        (mean_ttft_answering_ms - mean_ttft_reasoning_ms)
        if (ttft_reasoning and ttft_answering)
        else 0.0
    )

    completed_n = len(completed)
    req_tp = completed_n / duration if duration > 0 else 0.0
    content_tp = total_content_tokens_est / duration if duration > 0 else 0.0
    reasoning_tp = total_reasoning_tokens_est / duration if duration > 0 else 0.0
    out_est_tp = total_output_tokens_est / duration if duration > 0 else 0.0
    out_usage_tp = total_output_tokens_usage / duration if duration > 0 else 0.0
    total_est_tp = (total_input + total_output_tokens_est) / duration if duration > 0 else 0.0

    share_est = (
        total_reasoning_tokens_est / total_output_tokens_est
        if total_output_tokens_est > 0
        else 0.0
    )
    share_usage = (
        total_reasoning_tokens_usage / total_output_tokens_usage
        if total_output_tokens_usage > 0
        else 0.0
    )

    server_available = bool(server_stage_stats and server_stage_stats.available)
    server_count = (
        server_stage_stats.request_count
        if server_stage_stats is not None
        else 0
    )
    mean_server_queue_ms = (
        (server_stage_stats.queue_mean_s * 1000.0)
        if server_stage_stats is not None
        else 0.0
    )
    mean_server_mm_preprocess_ms = (
        (server_stage_stats.mm_preprocess_mean_s * 1000.0)
        if server_stage_stats is not None
        else 0.0
    )
    mean_server_prefill_ms = (
        (server_stage_stats.prefill_mean_s * 1000.0)
        if server_stage_stats is not None
        else 0.0
    )
    mean_server_decode_ms = (
        (server_stage_stats.decode_mean_s * 1000.0)
        if server_stage_stats is not None
        else 0.0
    )
    mean_server_inference_ms = (
        (server_stage_stats.inference_mean_s * 1000.0)
        if server_stage_stats is not None
        else 0.0
    )
    model_reasoning_actual_count = (
        server_stage_stats.reasoning_count if server_stage_stats is not None else 0
    )
    model_answering_actual_count = (
        server_stage_stats.answering_count if server_stage_stats is not None else 0
    )
    model_mm_preprocess_actual_count = (
        server_stage_stats.mm_preprocess_count if server_stage_stats is not None else 0
    )
    model_stage_actual_available = (
        server_available
        and (
            model_mm_preprocess_actual_count > 0
            or model_reasoning_actual_count > 0
            or model_answering_actual_count > 0
        )
    )

    encoder_available = bool(encoder_forward_stats and encoder_forward_stats.available)
    encoder_count = (
        encoder_forward_stats.request_count
        if encoder_forward_stats is not None
        else 0
    )
    mean_encoder_forward_ms = (
        (encoder_forward_stats.mean_encoder_forward_s * 1000.0)
        if encoder_forward_stats is not None
        else 0.0
    )

    # Queue-excluded model-phase stage estimates:
    # - Encoding+Prefill model stage is based on vLLM request_prefill_time.
    # - Encoding/Prefill split optionally reuses calibration mean.
    # - Reasoning/Answering split partitions server decode time by observed
    #   reasoning vs answering duration ratio from the stream timeline.
    model_mm_preprocess_actual_s = 0.0
    model_reasoning_actual_s = 0.0
    model_answering_actual_s = 0.0
    if server_available and server_stage_stats is not None:
        model_encoding_prefill_s = max(0.0, server_stage_stats.prefill_mean_s)
        if encoder_available and encoder_forward_stats is not None:
            model_encoding_est_s = min(
                encoder_forward_stats.mean_encoder_forward_s, model_encoding_prefill_s
            )
            model_prefill_s = max(0.0, model_encoding_prefill_s - model_encoding_est_s)
        elif calibration and calibration.num_samples > 0:
            model_encoding_est_s = min(
                calibration.mean_encoding_est_s, model_encoding_prefill_s
            )
            model_prefill_s = max(0.0, model_encoding_prefill_s - model_encoding_est_s)
        else:
            model_encoding_est_s = 0.0
            model_prefill_s = model_encoding_prefill_s

        decode_partition_tokens = total_reasoning_tokens_est + total_content_tokens_est
        if decode_partition_tokens > 0:
            reasoning_ratio = total_reasoning_tokens_est / decode_partition_tokens
            answering_ratio = total_content_tokens_est / decode_partition_tokens
            model_reasoning_s = max(0.0, server_stage_stats.decode_mean_s * reasoning_ratio)
            model_answering_s = max(0.0, server_stage_stats.decode_mean_s * answering_ratio)
        else:
            decode_partition = max(0.0, mean_stage_reasoning_s + mean_stage_answering_s)
            if decode_partition > 0:
                reasoning_ratio = mean_stage_reasoning_s / decode_partition
                answering_ratio = mean_stage_answering_s / decode_partition
                model_reasoning_s = max(0.0, server_stage_stats.decode_mean_s * reasoning_ratio)
                model_answering_s = max(0.0, server_stage_stats.decode_mean_s * answering_ratio)
            else:
                model_reasoning_s = 0.0
                model_answering_s = 0.0

        model_mm_preprocess_actual_s = max(0.0, server_stage_stats.mm_preprocess_mean_s)
        model_reasoning_actual_s = max(0.0, server_stage_stats.reasoning_mean_s)
        model_answering_actual_s = max(0.0, server_stage_stats.answering_mean_s)
    else:
        model_encoding_prefill_s = 0.0
        model_prefill_s = 0.0
        model_encoding_est_s = 0.0
        model_reasoning_s = 0.0
        model_answering_s = 0.0

    reasoning_est_minus_actual_ms = (
        (model_reasoning_s - model_reasoning_actual_s) * 1000.0
        if model_reasoning_actual_count > 0
        else 0.0
    )
    answering_est_minus_actual_ms = (
        (model_answering_s - model_answering_actual_s) * 1000.0
        if model_answering_actual_count > 0
        else 0.0
    )

    # Stage share over actual model execution time (queue excluded where available).
    encode_total_s_actual = (
        (mean_encoder_forward_ms / 1000.0) * encoder_count
        if encoder_available and encoder_count > 0
        else 0.0
    )
    prefill_mean_ms_actual = max(
        0.0,
        mean_server_prefill_ms - mean_encoder_forward_ms
        if encoder_available
        else mean_server_prefill_ms,
    )
    prefill_total_s_actual = (
        (prefill_mean_ms_actual / 1000.0) * server_count if server_count > 0 else 0.0
    )
    reasoning_total_s_actual = (
        (model_reasoning_actual_s * model_reasoning_actual_count)
        if model_reasoning_actual_count > 0
        else 0.0
    )
    answering_total_s_actual = (
        (model_answering_actual_s * model_answering_actual_count)
        if model_answering_actual_count > 0
        else 0.0
    )
    stage_total_s_actual = (
        encode_total_s_actual
        + prefill_total_s_actual
        + reasoning_total_s_actual
        + answering_total_s_actual
    )
    stage_actual_share_encode_pct = (
        (encode_total_s_actual / stage_total_s_actual) * 100.0
        if stage_total_s_actual > 0
        else 0.0
    )
    stage_actual_share_prefill_pct = (
        (prefill_total_s_actual / stage_total_s_actual) * 100.0
        if stage_total_s_actual > 0
        else 0.0
    )
    stage_actual_share_reasoning_pct = (
        (reasoning_total_s_actual / stage_total_s_actual) * 100.0
        if stage_total_s_actual > 0
        else 0.0
    )
    stage_actual_share_answering_pct = (
        (answering_total_s_actual / stage_total_s_actual) * 100.0
        if stage_total_s_actual > 0
        else 0.0
    )

    # Stage-local throughput (token/s) and TFLOPS estimates.
    stage_encode_actual_request_rate = (
        encoder_count / encode_total_s_actual if encode_total_s_actual > 0 else 0.0
    )
    stage_prefill_actual_token_rate = (
        total_input / prefill_total_s_actual if prefill_total_s_actual > 0 else 0.0
    )
    stage_reasoning_actual_token_rate = (
        total_reasoning_tokens_est / reasoning_total_s_actual
        if reasoning_total_s_actual > 0
        else 0.0
    )
    stage_answering_actual_token_rate = (
        total_content_tokens_est / answering_total_s_actual
        if answering_total_s_actual > 0
        else 0.0
    )

    prefill_flops_per_token = max(0.0, args.active_prefill_params_b) * 2.0 * 1e9
    decode_flops_per_token = max(0.0, args.active_decode_params_b) * 2.0 * 1e9
    encode_flops_per_request = max(0.0, args.encoder_flops_per_request)
    stage_encode_tflops_est = (
        (stage_encode_actual_request_rate * encode_flops_per_request) / 1e12
        if encode_flops_per_request > 0
        else 0.0
    )
    stage_prefill_tflops_est = (
        (stage_prefill_actual_token_rate * prefill_flops_per_token) / 1e12
        if prefill_flops_per_token > 0
        else 0.0
    )
    stage_reasoning_tflops_est = (
        (stage_reasoning_actual_token_rate * decode_flops_per_token) / 1e12
        if decode_flops_per_token > 0
        else 0.0
    )
    stage_answering_tflops_est = (
        (stage_answering_actual_token_rate * decode_flops_per_token) / 1e12
        if decode_flops_per_token > 0
        else 0.0
    )

    return RunSummary(
        mode=mode,
        date=datetime.now().strftime("%Y%m%d-%H%M%S"),
        base_url=args.base_url,
        endpoint=args.endpoint,
        model=args.model,
        dataset_path=args.dataset_path,
        num_prompts=args.num_prompts,
        request_rate=args.request_rate,
        burstiness=args.burstiness,
        duration=duration,
        completed=completed_n,
        failed=len(failed),
        total_input_tokens=total_input,
        total_content_tokens_est=total_content_tokens_est,
        total_reasoning_tokens_est=total_reasoning_tokens_est,
        total_output_tokens_est=total_output_tokens_est,
        total_output_tokens_usage=total_output_tokens_usage,
        total_reasoning_tokens_usage=total_reasoning_tokens_usage,
        request_throughput=req_tp,
        content_token_throughput=content_tp,
        reasoning_token_throughput=reasoning_tp,
        output_token_throughput_est=out_est_tp,
        output_token_throughput_usage=out_usage_tp,
        total_token_throughput_est=total_est_tp,
        mean_ttft_ms=mean_ttft_ms,
        median_ttft_ms=median_ttft_ms,
        p99_ttft_ms=p99_ttft_ms,
        mean_ttft_reasoning_ms=mean_ttft_reasoning_ms,
        median_ttft_reasoning_ms=median_ttft_reasoning_ms,
        p99_ttft_reasoning_ms=p99_ttft_reasoning_ms,
        mean_ttft_answering_ms=mean_ttft_answering_ms,
        median_ttft_answering_ms=median_ttft_answering_ms,
        p99_ttft_answering_ms=p99_ttft_answering_ms,
        ttft_reasoning_count=len(ttft_reasoning),
        ttft_answering_count=len(ttft_answering),
        mean_ttft_legacy_minus_reasoning_ms=mean_ttft_legacy_minus_reasoning_ms,
        mean_ttft_answering_minus_legacy_ms=mean_ttft_answering_minus_legacy_ms,
        mean_ttft_answering_minus_reasoning_ms=mean_ttft_answering_minus_reasoning_ms,
        mean_tpot_ms=mean_tpot_ms,
        median_tpot_ms=median_tpot_ms,
        p99_tpot_ms=p99_tpot_ms,
        mean_itl_ms=mean_itl_ms,
        median_itl_ms=median_itl_ms,
        p99_itl_ms=p99_itl_ms,
        mean_e2el_ms=mean_e2el_ms,
        median_e2el_ms=median_e2el_ms,
        p99_e2el_ms=p99_e2el_ms,
        reasoning_token_share_est=share_est,
        reasoning_token_share_usage=share_usage,
        content_nonempty_count=content_nonempty_count,
        reasoning_nonempty_count=reasoning_nonempty_count,
        finish_reason_counts=finish_reason_counts,
        mean_stage_encoding_prefill_ms=mean_stage_encoding_prefill_ms,
        median_stage_encoding_prefill_ms=median_stage_encoding_prefill_ms,
        p99_stage_encoding_prefill_ms=p99_stage_encoding_prefill_ms,
        mean_stage_prefill_ms=mean_stage_prefill_ms,
        median_stage_prefill_ms=median_stage_prefill_ms,
        p99_stage_prefill_ms=p99_stage_prefill_ms,
        mean_stage_encoding_est_ms=mean_stage_encoding_est_ms,
        median_stage_encoding_est_ms=median_stage_encoding_est_ms,
        p99_stage_encoding_est_ms=p99_stage_encoding_est_ms,
        mean_stage_reasoning_ms=mean_stage_reasoning_ms,
        median_stage_reasoning_ms=median_stage_reasoning_ms,
        p99_stage_reasoning_ms=p99_stage_reasoning_ms,
        mean_stage_answering_ms=mean_stage_answering_ms,
        median_stage_answering_ms=median_stage_answering_ms,
        p99_stage_answering_ms=p99_stage_answering_ms,
        reasoning_stage_count=len(stage_reasoning),
        answering_stage_count=len(stage_answering),
        eplb_samples=0,
        eplb_mean_avg_tokens=0.0,
        eplb_mean_max_tokens=0.0,
        eplb_mean_balancedness=0.0,
        eplb_median_balancedness=0.0,
        eplb_p05_balancedness=0.0,
        eplb_min_balancedness=0.0,
        eplb_mean_imbalance_ratio=0.0,
        eplb_p95_imbalance_ratio=0.0,
        eplb_max_imbalance_ratio=0.0,
        eplb_rank_samples=0,
        eplb_rank_tokens_mean=[],
        eplb_rank_imbalance_mean_pct=[],
        eplb_rank_imbalance_abs_p95_pct=[],
        eplb_rank_wait_tokens_mean=[],
        eplb_rank_wait_tokens_p95=[],
        eplb_rank_wait_ratio_mean_pct=[],
        eplb_rank_wait_ratio_p95_pct=[],
        eplb_rank_bottleneck_share_pct=[],
        eplb_rank_wait_time_step_mean_ms_est=[],
        eplb_rank_wait_time_step_p95_ms_est=[],
        eplb_rank_wait_time_decode_mean_ms_est=[],
        eplb_rank_wait_time_decode_p95_ms_est=[],
        server_stage_metrics_available=server_available,
        server_stage_request_count=server_count,
        mean_server_queue_ms=mean_server_queue_ms,
        mean_server_mm_preprocess_ms=mean_server_mm_preprocess_ms,
        mean_server_prefill_ms=mean_server_prefill_ms,
        mean_server_decode_ms=mean_server_decode_ms,
        mean_server_inference_ms=mean_server_inference_ms,
        encoder_forward_metrics_available=encoder_available,
        encoder_forward_request_count=encoder_count,
        mean_encoder_forward_ms=mean_encoder_forward_ms,
        mean_stage_encoding_prefill_model_ms=(model_encoding_prefill_s * 1000.0),
        mean_stage_prefill_model_ms=(model_prefill_s * 1000.0),
        mean_stage_encoding_est_model_ms=(model_encoding_est_s * 1000.0),
        mean_stage_reasoning_model_ms=(model_reasoning_s * 1000.0),
        mean_stage_answering_model_ms=(model_answering_s * 1000.0),
        model_stage_actual_metrics_available=model_stage_actual_available,
        model_reasoning_actual_count=model_reasoning_actual_count,
        model_answering_actual_count=model_answering_actual_count,
        model_mm_preprocess_actual_count=model_mm_preprocess_actual_count,
        mean_stage_mm_preprocess_model_actual_ms=(
            model_mm_preprocess_actual_s * 1000.0
        ),
        mean_stage_reasoning_model_actual_ms=(model_reasoning_actual_s * 1000.0),
        mean_stage_answering_model_actual_ms=(model_answering_actual_s * 1000.0),
        mean_stage_reasoning_model_est_minus_actual_ms=reasoning_est_minus_actual_ms,
        mean_stage_answering_model_est_minus_actual_ms=answering_est_minus_actual_ms,
        stage_actual_share_encode_pct=stage_actual_share_encode_pct,
        stage_actual_share_prefill_pct=stage_actual_share_prefill_pct,
        stage_actual_share_reasoning_pct=stage_actual_share_reasoning_pct,
        stage_actual_share_answering_pct=stage_actual_share_answering_pct,
        stage_encode_actual_request_rate=stage_encode_actual_request_rate,
        stage_prefill_actual_token_rate=stage_prefill_actual_token_rate,
        stage_reasoning_actual_token_rate=stage_reasoning_actual_token_rate,
        stage_answering_actual_token_rate=stage_answering_actual_token_rate,
        stage_encode_tflops_est=stage_encode_tflops_est,
        stage_prefill_tflops_est=stage_prefill_tflops_est,
        stage_reasoning_tflops_est=stage_reasoning_tflops_est,
        stage_answering_tflops_est=stage_answering_tflops_est,
        step_stage_share_encode_pct=0.0,
        step_stage_share_prefill_pct=0.0,
        step_stage_share_reasoning_pct=0.0,
        step_stage_share_answering_pct=0.0,
        tflops_measured_available=False,
        tflops_step_source="none",
        mean_total_tflops_per_gpu_measured=0.0,
        p95_total_tflops_per_gpu_measured=0.0,
        mean_stage_encode_tflops_per_gpu_measured=0.0,
        mean_stage_prefill_tflops_per_gpu_measured=0.0,
        mean_stage_reasoning_tflops_per_gpu_measured=0.0,
        mean_stage_answering_tflops_per_gpu_measured=0.0,
        arch_ops_available=False,
        mean_total_tflops_per_gpu_arch_est=0.0,
        p95_total_tflops_per_gpu_arch_est=0.0,
        mean_stage_encode_tflops_per_gpu_arch_est=0.0,
        mean_stage_prefill_tflops_per_gpu_arch_est=0.0,
        mean_stage_reasoning_tflops_per_gpu_arch_est=0.0,
        mean_stage_answering_tflops_per_gpu_arch_est=0.0,
        calibration_used=bool(calibration and calibration.num_samples > 0),
        calibration_num_samples=(calibration.num_samples if calibration else 0),
        calibration_mean_encoding_est_ms=(
            (calibration.mean_encoding_est_s * 1000.0) if calibration else 0.0
        ),
    )


async def run_mode(
    *,
    args: argparse.Namespace,
    mode: str,
    tokenizer: Any,
    requests: list[Any],
    calibration: StageCalibration | None,
) -> tuple[
    RunSummary,
    list[RequestResult],
    list[tuple[float, float | None, float | None, float | None]],
]:
    enable_thinking = mode == "on"
    url = args.base_url.rstrip("/") + args.endpoint
    delays = generate_cumulative_delays(
        num_requests=len(requests),
        request_rate=args.request_rate,
        burstiness=args.burstiness,
        seed=args.seed,
    )
    semaphore = (
        asyncio.Semaphore(args.max_concurrency)
        if args.max_concurrency and args.max_concurrency > 0
        else None
    )

    timeout = aiohttp.ClientTimeout(total=args.timeout_sec)
    connector = aiohttp.TCPConnector(limit=args.max_concurrency or 0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        if args.reset_caches_before_mode:
            endpoints = parse_csv_endpoints(args.cache_reset_endpoints)
            if endpoints:
                await reset_server_caches(
                    session=session,
                    base_url=args.base_url,
                    endpoints=endpoints,
                    mode=mode,
                    strict=args.strict_cache_reset,
                    sleep_sec=args.cache_reset_sleep_sec,
                )
        if args.warmup_requests_per_mode > 0:
            await run_warmup_requests(
                session=session,
                url=url,
                args=args,
                mode=mode,
                tokenizer=tokenizer,
                requests=requests,
                enable_thinking=enable_thinking,
            )
            if args.warmup_reset_caches_after and args.reset_caches_before_mode:
                endpoints = parse_csv_endpoints(args.cache_reset_endpoints)
                if endpoints:
                    await reset_server_caches(
                        session=session,
                        base_url=args.base_url,
                        endpoints=endpoints,
                        mode=mode,
                        strict=args.strict_cache_reset,
                        sleep_sec=args.cache_reset_sleep_sec,
                    )
        metrics_url = args.base_url.rstrip("/") + args.server_metrics_endpoint
        mm_preprocess_url = args.base_url.rstrip("/") + args.mm_preprocess_endpoint
        rpc_url = args.base_url.rstrip("/") + args.rpc_endpoint
        stage_before: dict[str, tuple[float, float]] | None = None
        stage_after: dict[str, tuple[float, float]] | None = None
        mm_preprocess_before: tuple[float, float] | None = None
        mm_preprocess_after: tuple[float, float] | None = None
        perf_counter_before: tuple[float, float | None, float | None, float | None] | None = None
        perf_counter_after: tuple[float, float | None, float | None, float | None] | None = None
        encoder_after: dict[str, dict[str, float | int]] | None = None
        perf_counter_samples: list[
            tuple[float, float | None, float | None, float | None]
        ] = []
        perf_poll_task: asyncio.Task[None] | None = None
        if not args.disable_server_stage_metrics:
            stage_before = await fetch_server_stage_metrics_snapshot(session, metrics_url)
            mm_preprocess_before = await fetch_mm_preprocess_snapshot(
                session, mm_preprocess_url
            )
        if not args.disable_encoder_forward_rpc:
            # Flush any stale encoder timings before this mode starts.
            await fetch_encoder_timing_stats_via_rpc(session, rpc_url)
        perf_counter_before = await fetch_estimated_perf_counters_snapshot(
            session, metrics_url
        )
        if args.flops_poll_interval_sec > 0:
            snap = await fetch_estimated_perf_counters_snapshot(session, metrics_url)
            if snap is not None:
                perf_counter_samples.append(snap)
            perf_poll_task = asyncio.create_task(
                poll_estimated_perf_counters(
                    session=session,
                    metrics_url=metrics_url,
                    interval_sec=args.flops_poll_interval_sec,
                    sink=perf_counter_samples,
                )
            )

        start = time.perf_counter()
        tasks: list[asyncio.Task[RequestResult]] = []
        for idx, sample in enumerate(requests):
            request_id = f"{mode}-{idx}"
            max_completion_tokens = (
                args.max_completion_tokens
                if args.max_completion_tokens is not None
                else sample.expected_output_len
            )
            if mode == "on":
                # Optional ON-token budget expansion so reasoning can finish
                # before content gets cut off by length limits.
                max_completion_tokens = int(
                    max_completion_tokens * args.on_token_multiplier
                ) + args.on_extra_tokens
            max_completion_tokens = max(1, max_completion_tokens)
            payload = build_request_payload(
                sample_prompt=sample.prompt,
                sample_mm_content=sample.multi_modal_data,
                model=args.model,
                max_completion_tokens=max_completion_tokens,
                enable_thinking=enable_thinking,
                request_id=request_id,
            )
            task = asyncio.create_task(
                send_one_request(
                    session=session,
                    url=url,
                    payload=payload,
                    tokenizer=tokenizer,
                    request_id=request_id,
                    prompt_len=sample.prompt_len,
                    expected_output_len=max_completion_tokens,
                    start_benchmark_time=start,
                    send_after_sec=delays[idx],
                    semaphore=semaphore,
                )
            )
            tasks.append(task)

        results: list[RequestResult] = []
        completed = 0
        for coro in asyncio.as_completed(tasks):
            res = await coro
            results.append(res)
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                print(f"[{mode}] completed {completed}/{len(tasks)}")

        duration = time.perf_counter() - start
        if perf_poll_task is not None:
            perf_poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await perf_poll_task
            snap = await fetch_estimated_perf_counters_snapshot(session, metrics_url)
            if snap is not None:
                perf_counter_samples.append(snap)
        if not args.disable_server_stage_metrics:
            stage_after = await fetch_server_stage_metrics_snapshot(session, metrics_url)
            mm_preprocess_after = await fetch_mm_preprocess_snapshot(
                session, mm_preprocess_url
            )
        if not args.disable_encoder_forward_rpc:
            encoder_after = await fetch_encoder_timing_stats_via_rpc(session, rpc_url)
            if encoder_after:
                for r in results:
                    raw = encoder_after.get(r.request_id)
                    if isinstance(raw, dict):
                        r.encoder_forward_s_actual = float(
                            raw.get("encoder_forward_secs") or 0.0
                        )
        perf_counter_after = await fetch_estimated_perf_counters_snapshot(
            session, metrics_url
        )
        server_stage_stats = compute_server_stage_stats(
            before=stage_before,
            after=stage_after,
            mm_preprocess_before=mm_preprocess_before,
            mm_preprocess_after=mm_preprocess_after,
        )
        encoder_forward_stats = summarize_encoder_forward_stats(encoder_after)
        summary = build_summary(
            mode=mode,
            args=args,
            duration=duration,
            results=results,
            calibration=calibration,
            server_stage_stats=server_stage_stats,
            encoder_forward_stats=encoder_forward_stats,
        )
        (
            summary.mean_counter_tflops_per_gpu,
            summary.mean_counter_read_gbps_per_gpu,
            summary.mean_counter_write_gbps_per_gpu,
            summary.mean_counter_mem_gbps_per_gpu,
        ) = compute_counter_delta_rate(perf_counter_before, perf_counter_after)
        summary.mean_counter_tflops_per_gpu_raw = summary.mean_counter_tflops_per_gpu
        summary.counter_tflops_rate_source = "delta"
        summary.mean_counter_tflops_per_gpu_steady = summary.mean_counter_tflops_per_gpu
        if (
            args.flops_poll_interval_sec > 0
            and perf_counter_samples
            and (
                args.counter_steady_skip_initial_sec > 0
                or args.counter_steady_skip_final_sec > 0
            )
        ):
            flops_counter_samples = [
                (ts, float(flops))
                for ts, flops, _, _ in perf_counter_samples
                if flops is not None
            ]
            steady_tflops, steady_window = compute_counter_tflops_steady_window(
                samples=flops_counter_samples,
                run_start_time_s=start,
                run_duration_s=duration,
                skip_initial_s=args.counter_steady_skip_initial_sec,
                skip_final_s=args.counter_steady_skip_final_sec,
            )
            if steady_tflops is not None and steady_window > 0:
                summary.mean_counter_tflops_per_gpu = steady_tflops
                summary.mean_counter_tflops_per_gpu_steady = steady_tflops
                summary.counter_tflops_rate_source = "steady_window_series"
                summary.counter_tflops_window_sec = steady_window
        return summary, results, perf_counter_samples


def print_summary(
    summary: RunSummary,
    ttft_report_mode: str = "both",
    stage_report_mode: str = "all",
) -> None:
    print()
    print(f"============ Reasoning-aware Benchmark ({summary.mode.upper()}) ============")
    print(f"Successful requests:                     {summary.completed}")
    print(f"Failed requests:                         {summary.failed}")
    print(f"Benchmark duration (s):                  {summary.duration:.2f}")
    print(f"Total input tokens:                      {summary.total_input_tokens}")
    print(f"Total output tokens (usage):             {summary.total_output_tokens_usage}")
    print(f"Total reasoning tokens (usage):          {summary.total_reasoning_tokens_usage}")
    print(f"Request throughput (req/s):              {summary.request_throughput:.4f}")
    print(
        f"Content token throughput (tok/s):        {summary.content_token_throughput:.4f}"
    )
    print(
        f"Reasoning token throughput (tok/s):      {summary.reasoning_token_throughput:.4f}"
    )
    print(
        f"Output token throughput usage (tok/s):   {summary.output_token_throughput_usage:.4f}"
    )
    print(
        f"Counter mean TFLOPS per GPU:             {summary.mean_counter_tflops_per_gpu:.4f}"
    )
    print(
        f"Counter TFLOPS source/window(s):         {summary.counter_tflops_rate_source}/{summary.counter_tflops_window_sec:.2f}"
    )
    print(
        f"Counter mean read/write GB/s per GPU:    {summary.mean_counter_read_gbps_per_gpu:.4f}/{summary.mean_counter_write_gbps_per_gpu:.4f}"
    )
    print(
        f"Counter mean memory GB/s per GPU:        {summary.mean_counter_mem_gbps_per_gpu:.4f}"
    )
    print(
        f"Reasoning share usage:                   {summary.reasoning_token_share_usage:.4f}"
    )
    print(f"Requests with content>0:                 {summary.content_nonempty_count}")
    print(f"Requests with reasoning>0:               {summary.reasoning_nonempty_count}")
    if summary.mode == "on" and summary.content_nonempty_count == 0:
        print(
            "WARNING: ON mode produced zero content tokens "
            "(all output was reasoning or cut by length)."
        )
    print(f"Finish reasons:                          {summary.finish_reason_counts}")
    if stage_report_mode == "all":
        print("---------------Stage Breakdown----------------")
        print(
            f"Mean Encoding+Prefill (ms):              {summary.mean_stage_encoding_prefill_ms:.2f}"
        )
        print(f"Mean Prefill (ms):                       {summary.mean_stage_prefill_ms:.2f}")
        print(
            f"Mean Reasoning stage (ms):               {summary.mean_stage_reasoning_ms:.2f}"
        )
        print(
            f"Mean Answering stage (ms):               {summary.mean_stage_answering_ms:.2f}"
        )
        print(
            f"Reasoning/Answering stage counts:        {summary.reasoning_stage_count}/{summary.answering_stage_count}"
        )
        print("--------Server-side Stage (Queue Excluded)--------")
    else:
        print("--------Stage Breakdown (Actual Only)--------")
    print(
        f"Server stage metrics available:          {summary.server_stage_metrics_available}"
    )
    if summary.server_stage_metrics_available:
        print(
            f"Server request samples:                  {summary.server_stage_request_count}"
        )
        print(
            f"Mean server queue time (ms):            {summary.mean_server_queue_ms:.2f}"
        )
        print(
            f"Mean server MM preprocess (ms):         {summary.mean_server_mm_preprocess_ms:.2f}"
        )
        print(
            f"Mean server prefill time (ms):          {summary.mean_server_prefill_ms:.2f}"
        )
        print(
            f"Mean server decode time (ms):           {summary.mean_server_decode_ms:.2f}"
        )
        print(
            f"Mean server inference time (ms):        {summary.mean_server_inference_ms:.2f}"
        )
        print(
            f"Encoder forward metrics available:      {summary.encoder_forward_metrics_available}"
        )
        if summary.encoder_forward_metrics_available:
            print(
                f"Encoder forward request samples:        {summary.encoder_forward_request_count}"
            )
            print(
                f"Mean encoder forward (ms):              {summary.mean_encoder_forward_ms:.2f}"
            )
        prefill_actual_ms = summary.mean_server_prefill_ms
        if summary.encoder_forward_metrics_available:
            prefill_actual_ms = max(
                0.0,
                summary.mean_server_prefill_ms - summary.mean_encoder_forward_ms,
            )
        print(
            f"Model Encoding actual (ms):             {summary.mean_encoder_forward_ms:.2f}"
        )
        print(
            f"Model Prefill actual (ms):              {prefill_actual_ms:.2f}"
        )
        print(
            f"Model stage actual metrics available:   {summary.model_stage_actual_metrics_available}"
        )
        if summary.model_stage_actual_metrics_available:
            print(
                f"Model MM preprocess samples:            {summary.model_mm_preprocess_actual_count}"
            )
            print(
                f"Model Reasoning actual samples:         {summary.model_reasoning_actual_count}"
            )
            print(
                f"Model Answering actual samples:         {summary.model_answering_actual_count}"
            )
            print(
                f"Model MM preprocess actual (ms):        {summary.mean_stage_mm_preprocess_model_actual_ms:.2f}"
            )
            print(
                f"Model Reasoning actual (ms):            {summary.mean_stage_reasoning_model_actual_ms:.2f}"
            )
            print(
                f"Model Answering actual (ms):            {summary.mean_stage_answering_model_actual_ms:.2f}"
            )
        print(
            "Model stage share actual (%) "
            "(encode/prefill/reasoning/answering): "
            f"{summary.stage_actual_share_encode_pct:.2f}/"
            f"{summary.stage_actual_share_prefill_pct:.2f}/"
            f"{summary.stage_actual_share_reasoning_pct:.2f}/"
            f"{summary.stage_actual_share_answering_pct:.2f}"
        )
        print(
            "Model stage throughput actual "
            "(encode req/s, prefill tok/s, reasoning tok/s, answering tok/s): "
            f"{summary.stage_encode_actual_request_rate:.4f}, "
            f"{summary.stage_prefill_actual_token_rate:.4f}, "
            f"{summary.stage_reasoning_actual_token_rate:.4f}, "
            f"{summary.stage_answering_actual_token_rate:.4f}"
        )
        print(
            "Token-step stage share mean (%) "
            "(encode/prefill/reasoning/answering): "
            f"{summary.step_stage_share_encode_pct:.2f}/"
            f"{summary.step_stage_share_prefill_pct:.2f}/"
            f"{summary.step_stage_share_reasoning_pct:.2f}/"
            f"{summary.step_stage_share_answering_pct:.2f}"
        )
        print(
            f"Measured TFLOPS available:               {summary.tflops_measured_available}"
        )
        print(
            f"Step TFLOPS source:                      {summary.tflops_step_source}"
        )
        if summary.tflops_step_source != "none":
            print(
                f"Mean/P95 total TFLOPS per GPU:          {summary.mean_total_tflops_per_gpu_measured:.4f}/{summary.p95_total_tflops_per_gpu_measured:.4f}"
            )
            print(
                "Mean stage TFLOPS per GPU (step-source, "
                "encode/prefill/reasoning/answering): "
                f"{summary.mean_stage_encode_tflops_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_prefill_tflops_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_reasoning_tflops_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_answering_tflops_per_gpu_measured:.4f}"
            )
            print(
                f"Mean/P95 total read GB/s per GPU:       {summary.mean_total_read_gbps_per_gpu_measured:.4f}/{summary.p95_total_read_gbps_per_gpu_measured:.4f}"
            )
            print(
                "Mean stage read GB/s per GPU (step-source, "
                "encode/prefill/reasoning/answering): "
                f"{summary.mean_stage_encode_read_gbps_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_prefill_read_gbps_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_reasoning_read_gbps_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_answering_read_gbps_per_gpu_measured:.4f}"
            )
            print(
                f"Mean/P95 total write GB/s per GPU:      {summary.mean_total_write_gbps_per_gpu_measured:.4f}/{summary.p95_total_write_gbps_per_gpu_measured:.4f}"
            )
            print(
                "Mean stage write GB/s per GPU (step-source, "
                "encode/prefill/reasoning/answering): "
                f"{summary.mean_stage_encode_write_gbps_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_prefill_write_gbps_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_reasoning_write_gbps_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_answering_write_gbps_per_gpu_measured:.4f}"
            )
            print(
                f"Mean/P95 total memory GB/s per GPU:     {summary.mean_total_mem_gbps_per_gpu_measured:.4f}/{summary.p95_total_mem_gbps_per_gpu_measured:.4f}"
            )
            print(
                "Mean stage memory GB/s per GPU (step-source, "
                "encode/prefill/reasoning/answering): "
                f"{summary.mean_stage_encode_mem_gbps_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_prefill_mem_gbps_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_reasoning_mem_gbps_per_gpu_measured:.4f}/"
                f"{summary.mean_stage_answering_mem_gbps_per_gpu_measured:.4f}"
            )
    print("----------------EP Load Imbalance----------------")
    print(f"EPLB samples in this mode:               {summary.eplb_samples}")
    if summary.eplb_samples > 0:
        print(
            f"Mean balancedness (avg/max):             {summary.eplb_mean_balancedness:.4f}"
        )
        print(
            f"P05/min balancedness:                    {summary.eplb_p05_balancedness:.4f}/{summary.eplb_min_balancedness:.4f}"
        )
        print(
            f"Mean imbalance ratio (1-bal):            {summary.eplb_mean_imbalance_ratio:.4f}"
        )
        print(
            f"P95/max imbalance ratio:                 {summary.eplb_p95_imbalance_ratio:.4f}/{summary.eplb_max_imbalance_ratio:.4f}"
        )
        print(
            f"Mean avg/max tokens (sum over layers):   {summary.eplb_mean_avg_tokens:.2f}/{summary.eplb_mean_max_tokens:.2f}"
        )
    if summary.eplb_rank_samples > 0 and summary.eplb_rank_tokens_mean:
        print(
            f"EPLB per-rank samples:                   {summary.eplb_rank_samples}"
        )
        for rank_idx, mean_tokens in enumerate(summary.eplb_rank_tokens_mean):
            mean_imb_pct = (
                summary.eplb_rank_imbalance_mean_pct[rank_idx]
                if rank_idx < len(summary.eplb_rank_imbalance_mean_pct)
                else 0.0
            )
            p95_abs_imb_pct = (
                summary.eplb_rank_imbalance_abs_p95_pct[rank_idx]
                if rank_idx < len(summary.eplb_rank_imbalance_abs_p95_pct)
                else 0.0
            )
            mean_wait_tokens = (
                summary.eplb_rank_wait_tokens_mean[rank_idx]
                if rank_idx < len(summary.eplb_rank_wait_tokens_mean)
                else 0.0
            )
            p95_wait_tokens = (
                summary.eplb_rank_wait_tokens_p95[rank_idx]
                if rank_idx < len(summary.eplb_rank_wait_tokens_p95)
                else 0.0
            )
            mean_wait_ratio_pct = (
                summary.eplb_rank_wait_ratio_mean_pct[rank_idx]
                if rank_idx < len(summary.eplb_rank_wait_ratio_mean_pct)
                else 0.0
            )
            p95_wait_ratio_pct = (
                summary.eplb_rank_wait_ratio_p95_pct[rank_idx]
                if rank_idx < len(summary.eplb_rank_wait_ratio_p95_pct)
                else 0.0
            )
            bottleneck_share_pct = (
                summary.eplb_rank_bottleneck_share_pct[rank_idx]
                if rank_idx < len(summary.eplb_rank_bottleneck_share_pct)
                else 0.0
            )
            wait_step_mean_ms_est = (
                summary.eplb_rank_wait_time_step_mean_ms_est[rank_idx]
                if rank_idx < len(summary.eplb_rank_wait_time_step_mean_ms_est)
                else 0.0
            )
            wait_step_p95_ms_est = (
                summary.eplb_rank_wait_time_step_p95_ms_est[rank_idx]
                if rank_idx < len(summary.eplb_rank_wait_time_step_p95_ms_est)
                else 0.0
            )
            wait_decode_mean_ms_est = (
                summary.eplb_rank_wait_time_decode_mean_ms_est[rank_idx]
                if rank_idx < len(summary.eplb_rank_wait_time_decode_mean_ms_est)
                else 0.0
            )
            wait_decode_p95_ms_est = (
                summary.eplb_rank_wait_time_decode_p95_ms_est[rank_idx]
                if rank_idx < len(summary.eplb_rank_wait_time_decode_p95_ms_est)
                else 0.0
            )
            print(
                f"GPU{rank_idx} mean tokens / mean imbalance / p95|imb| (%): "
                f"{mean_tokens:.2f} / {mean_imb_pct:+.2f} / {p95_abs_imb_pct:.2f}"
            )
            print(
                "GPU"
                f"{rank_idx} wait vs bottleneck (mean/p95 tokens, "
                f"mean/p95 ratio %, bottleneck share %): "
                f"{mean_wait_tokens:.2f}/{p95_wait_tokens:.2f}, "
                f"{mean_wait_ratio_pct:.2f}/{p95_wait_ratio_pct:.2f}, "
                f"{bottleneck_share_pct:.2f}"
            )
            print(
                "GPU"
                f"{rank_idx} wait time est (mean/p95 ms per step, "
                f"mean/p95 ms over decode stage): "
                f"{wait_step_mean_ms_est:.2f}/{wait_step_p95_ms_est:.2f}, "
                f"{wait_decode_mean_ms_est:.2f}/{wait_decode_p95_ms_est:.2f}"
            )
    print(f"Encoding calibration used:               {summary.calibration_used}")
    if summary.calibration_used:
        print(
            f"Calibration samples / mean enc (ms):     {summary.calibration_num_samples}/{summary.calibration_mean_encoding_est_ms:.2f}"
        )
    if ttft_report_mode in ("both", "legacy"):
        print("----------------Time to First Token----------------")
        print(f"Mean TTFT (ms):                          {summary.mean_ttft_ms:.2f}")
        print(f"Median TTFT (ms):                        {summary.median_ttft_ms:.2f}")
        print(f"P99 TTFT (ms):                           {summary.p99_ttft_ms:.2f}")
    if ttft_report_mode in ("both", "split"):
        print("-------------TTFT (Reasoning/Answering)-------------")
        print(
            f"Mean TTFT 1st reasoning token (ms):      {summary.mean_ttft_reasoning_ms:.2f}"
        )
        print(
            f"Median TTFT 1st reasoning token (ms):    {summary.median_ttft_reasoning_ms:.2f}"
        )
        print(
            f"P99 TTFT 1st reasoning token (ms):       {summary.p99_ttft_reasoning_ms:.2f}"
        )
        print(
            f"Mean TTFT 1st answering token (ms):      {summary.mean_ttft_answering_ms:.2f}"
        )
        print(
            f"Median TTFT 1st answering token (ms):    {summary.median_ttft_answering_ms:.2f}"
        )
        print(
            f"P99 TTFT 1st answering token (ms):       {summary.p99_ttft_answering_ms:.2f}"
        )
        print(
            f"Reasoning/Answering TTFT samples:        {summary.ttft_reasoning_count}/{summary.ttft_answering_count}"
        )
    if ttft_report_mode == "both":
        print("---------TTFT Comparison (Legacy vs Split)---------")
        print(
            f"Mean (legacy - reasoning) (ms):          {summary.mean_ttft_legacy_minus_reasoning_ms:.2f}"
        )
        print(
            f"Mean (answering - legacy) (ms):          {summary.mean_ttft_answering_minus_legacy_ms:.2f}"
        )
        print(
            f"Mean (answering - reasoning) (ms):       {summary.mean_ttft_answering_minus_reasoning_ms:.2f}"
        )
    print("-----Time per Output Token (excl. 1st token)------")
    print(f"Mean TPOT (ms):                          {summary.mean_tpot_ms:.2f}")
    print(f"Median TPOT (ms):                        {summary.median_tpot_ms:.2f}")
    print(f"P99 TPOT (ms):                           {summary.p99_tpot_ms:.2f}")
    print("---------------Inter-token Latency----------------")
    print(f"Mean ITL (ms):                           {summary.mean_itl_ms:.2f}")
    print(f"Median ITL (ms):                         {summary.median_itl_ms:.2f}")
    print(f"P99 ITL (ms):                            {summary.p99_itl_ms:.2f}")
    print("----------------End-to-end Latency----------------")
    print(f"Mean E2EL (ms):                          {summary.mean_e2el_ms:.2f}")
    print(f"Median E2EL (ms):                        {summary.median_e2el_ms:.2f}")
    print(f"P99 E2EL (ms):                           {summary.p99_e2el_ms:.2f}")
    print("==================================================")


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def should_drop_estimated_key(key: str) -> bool:
    # Hide all estimated/derived-estimate fields from persisted outputs.
    key_l = key.lower()
    if "_est" in key_l:
        return True
    if key_l == "arch_ops_available":
        return True
    return False


def remove_estimated_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        filtered: dict[str, Any] = {}
        for key, value in obj.items():
            if should_drop_estimated_key(str(key)):
                continue
            filtered[key] = remove_estimated_fields(value)
        return filtered
    if isinstance(obj, list):
        return [remove_estimated_fields(x) for x in obj]
    return obj


def save_step_stage_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "step_idx",
        "step_dt_ms",
        "token_time_from_mode_start_ms",
        "active_requests",
        "encode_active_requests",
        "prefill_active_requests",
        "reasoning_active_requests",
        "answering_active_requests",
        "encode_share_pct",
        "prefill_share_pct",
        "reasoning_share_pct",
        "answering_share_pct",
        "total_tflops_per_gpu_measured",
        "encode_tflops_per_gpu_measured",
        "prefill_tflops_per_gpu_measured",
        "reasoning_tflops_per_gpu_measured",
        "answering_tflops_per_gpu_measured",
        "total_read_gbps_per_gpu_measured",
        "encode_read_gbps_per_gpu_measured",
        "prefill_read_gbps_per_gpu_measured",
        "reasoning_read_gbps_per_gpu_measured",
        "answering_read_gbps_per_gpu_measured",
        "total_write_gbps_per_gpu_measured",
        "encode_write_gbps_per_gpu_measured",
        "prefill_write_gbps_per_gpu_measured",
        "reasoning_write_gbps_per_gpu_measured",
        "answering_write_gbps_per_gpu_measured",
        "total_mem_gbps_per_gpu_measured",
        "encode_mem_gbps_per_gpu_measured",
        "prefill_mem_gbps_per_gpu_measured",
        "reasoning_mem_gbps_per_gpu_measured",
        "answering_mem_gbps_per_gpu_measured",
        "tflops_source",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def mode_list(raw_modes: str) -> list[str]:
    modes = [m.strip().lower() for m in raw_modes.split(",") if m.strip()]
    valid = {"on", "off"}
    if not modes:
        raise ValueError("--modes must include at least one of: on,off")
    if not set(modes).issubset(valid):
        raise ValueError("--modes only supports: on,off")
    return modes


async def amain() -> int:
    args = parse_args()
    modes = mode_list(args.modes)
    if args.min_on_content_requests < 0:
        raise ValueError("--min-on-content-requests must be >= 0")
    if not (0.0 <= args.min_on_content_ratio <= 1.0):
        raise ValueError("--min-on-content-ratio must be in [0, 1]")
    if args.cache_reset_sleep_sec < 0:
        raise ValueError("--cache-reset-sleep-sec must be >= 0")
    if args.step_stage_max_rows < 0:
        raise ValueError("--step-stage-max-rows must be >= 0")
    if args.active_decode_params_b < 0:
        raise ValueError("--active-decode-params-b must be >= 0")
    if args.active_prefill_params_b < 0:
        raise ValueError("--active-prefill-params-b must be >= 0")
    if args.encoder_flops_per_request < 0:
        raise ValueError("--encoder-flops-per-request must be >= 0")
    if args.flops_poll_interval_sec < 0:
        raise ValueError("--flops-poll-interval-sec must be >= 0")
    if args.perf_tp_size <= 0:
        raise ValueError("--perf-tp-size must be > 0")
    if args.perf_pp_size <= 0:
        raise ValueError("--perf-pp-size must be > 0")
    if args.perf_ffn_ep_size <= 0:
        raise ValueError("--perf-ffn-ep-size must be > 0")
    if args.perf_ffn_tp_size < 0:
        raise ValueError("--perf-ffn-tp-size must be >= 0")
    result_dir = Path(args.result_dir).expanduser().resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    eplb_log_path = (
        Path(args.eplb_log_path).expanduser().resolve()
        if args.eplb_log_path
        else None
    )

    print("Loading tokenizer and ShareGPT dataset sample...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dataset = ShareGPTDataset(random_seed=args.seed, dataset_path=args.dataset_path)
    random.seed(args.seed)
    # Sample once and reuse for ON/OFF to keep comparisons fair.
    samples = dataset.sample(
        tokenizer=tokenizer,
        num_requests=args.num_prompts,
        output_len=None,
        enable_multimodal_chat=False,
        request_id_prefix="thinking-aware-",
        no_oversample=False,
    )
    if not samples:
        raise RuntimeError("No samples loaded from dataset.")

    ffn_tp_size = (
        args.perf_ffn_tp_size
        if args.perf_ffn_tp_size > 0
        else max(1, args.perf_tp_size // max(1, args.perf_ffn_ep_size))
    )
    arch_profile = load_arch_flops_profile(
        model_path=args.model,
        tp_size=args.perf_tp_size,
        pp_size=args.perf_pp_size,
        ffn_tp_size=ffn_tp_size,
        ffn_ep_size=args.perf_ffn_ep_size,
        include_unembed=args.perf_include_unembed,
    )
    if arch_profile is not None:
        print(
            "Arch FLOPs profile loaded: "
            f"L={arch_profile.num_hidden_layers}, "
            f"L_full={arch_profile.num_full_attention_layers}, "
            f"H={arch_profile.hidden_size}, "
            f"q/kv={arch_profile.num_attention_heads}/{arch_profile.num_key_value_heads}, "
            f"tp/pp={arch_profile.tp_size}/{arch_profile.pp_size}, "
            f"ffn_tp/ffn_ep={arch_profile.ffn_tp_size}/{arch_profile.ffn_ep_size}"
        )
    else:
        print("Arch FLOPs profile unavailable (config parse failed).")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = result_dir / f"{args.label_prefix}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"RUN_DIR={run_dir}")
    if eplb_log_path is not None:
        print(f"EPLB log parsing enabled from: {eplb_log_path}")
    if not args.disable_encoder_forward_rpc:
        print(
            "Encoder forward RPC collection enabled "
            f"(endpoint={args.rpc_endpoint})."
        )
        print(
            "  Note: requires server with VLLM_SERVER_DEV_MODE=1 and "
            "--enable-mm-processor-stats."
        )

    calibration: StageCalibration | None = None
    if args.calibrate_encoding:
        print("\nRunning multimodal encoding calibration probe...")
        calibration = await run_encoding_calibration(
            args=args,
            tokenizer=tokenizer,
            requests=samples,
        )
        print(
            "Calibration done: "
            f"samples={calibration.num_samples}, "
            f"mean_encoding_est_ms={calibration.mean_encoding_est_s * 1000.0:.2f}"
        )

    summaries: dict[str, RunSummary] = {}
    for mode in modes:
        print(f"\nStarting mode={mode} (enable_thinking={mode == 'on'})...")
        segment_start = file_size_bytes(eplb_log_path)
        summary, details, perf_counter_samples = await run_mode(
            args=args,
            mode=mode,
            tokenizer=tokenizer,
            requests=samples,
            calibration=calibration,
        )
        segment_end = file_size_bytes(eplb_log_path)
        if eplb_log_path is not None:
            eplb_stats = parse_eplb_stats_segment(
                log_path=eplb_log_path,
                start_offset=segment_start,
                end_offset=segment_end,
            )
            attach_eplb_stats(summary, eplb_stats)
        mode_start_s = min((d.start_time for d in details if d.success), default=0.0)
        fallback_encode_s = summary.mean_encoder_forward_ms / 1000.0
        if fallback_encode_s <= 0.0:
            # When encoder-forward RPC is unavailable, use MM preprocess mean as
            # a conservative proxy to avoid collapsing encode stage to zero.
            fallback_encode_s = summary.mean_server_mm_preprocess_ms / 1000.0
        flops_counter_samples = [
            (ts, float(flops))
            for ts, flops, _, _ in perf_counter_samples
            if flops is not None
        ]
        read_counter_samples = [
            (ts, float(read_bytes))
            for ts, _, read_bytes, _ in perf_counter_samples
            if read_bytes is not None
        ]
        write_counter_samples = [
            (ts, float(write_bytes))
            for ts, _, _, write_bytes in perf_counter_samples
            if write_bytes is not None
        ]
        flops_tflops_series = build_tflops_series_from_counter_samples(flops_counter_samples)
        read_gbps_series = build_rate_series_from_counter_samples(
            read_counter_samples, 1e9
        )
        write_gbps_series = build_rate_series_from_counter_samples(
            write_counter_samples, 1e9
        )
        step_stage_summary, step_stage_rows = build_token_step_stage_mix(
            results=details,
            mode_start_s=mode_start_s,
            fallback_encode_s=fallback_encode_s,
            max_rows=args.step_stage_max_rows,
            flops_tflops_series=flops_tflops_series,
            read_gbps_series=read_gbps_series,
            write_gbps_series=write_gbps_series,
            fallback_total_tflops_per_gpu=(
                summary.stage_encode_tflops_est
                + summary.stage_prefill_tflops_est
                + summary.stage_reasoning_tflops_est
                + summary.stage_answering_tflops_est
            ),
            arch_profile=arch_profile,
            fallback_step_dt_s=max(1e-3, summary.mean_itl_ms / 1000.0),
        )
        attach_step_stage_metrics(summary, step_stage_summary)
        if step_stage_summary.get("available"):
            mean_share = step_stage_summary.get("mean_stage_share_pct", {})
            print(
                f"[{mode}] token-step stage share mean "
                f"(encode/prefill/reason/answer %): "
                f"{float(mean_share.get('encode', 0.0)):.2f}/"
                f"{float(mean_share.get('prefill', 0.0)):.2f}/"
                f"{float(mean_share.get('reasoning', 0.0)):.2f}/"
                f"{float(mean_share.get('answering', 0.0)):.2f}"
            )
            if str(step_stage_summary.get("tflops_source") or "none") != "none":
                print(
                    f"[{mode}] step-source mean total TFLOPS per GPU: "
                    f"{float(step_stage_summary.get('mean_total_tflops_per_gpu_measured', 0.0)):.4f}"
                )
        step_stage_summary_path = run_dir / f"{mode}.step_stage.summary.json"
        save_json(step_stage_summary_path, remove_estimated_fields(step_stage_summary))
        print(f"Wrote {step_stage_summary_path}")
        if args.save_step_stage_csv and step_stage_rows:
            step_stage_csv_path = run_dir / f"{mode}.step_stage.csv"
            save_step_stage_csv(step_stage_csv_path, step_stage_rows)
            print(f"Wrote {step_stage_csv_path}")
        summaries[mode] = summary
        print_summary(
            summary,
            ttft_report_mode=args.ttft_report_mode,
            stage_report_mode=args.stage_report_mode,
        )

        summary_path = run_dir / f"{mode}.summary.json"
        save_json(summary_path, remove_estimated_fields(asdict(summary)))
        print(f"Wrote {summary_path}")

        if args.save_detailed:
            detail_path = run_dir / f"{mode}.detailed.json"
            save_json(detail_path, remove_estimated_fields([asdict(d) for d in details]))
            print(f"Wrote {detail_path}")

        if mode == "on":
            content_ratio = (
                summary.content_nonempty_count / summary.completed
                if summary.completed > 0
                else 0.0
            )
            if (
                args.min_on_content_requests > 0
                and summary.content_nonempty_count < args.min_on_content_requests
            ):
                raise RuntimeError(
                    "ON mode content-bearing requests are too few: "
                    f"{summary.content_nonempty_count} < "
                    f"{args.min_on_content_requests}. "
                    "Increase ON token budget "
                    "(e.g. --on-token-multiplier 4 --on-extra-tokens 256) "
                    "or raise --max-completion-tokens."
                )
            if (
                args.min_on_content_ratio > 0.0
                and content_ratio < args.min_on_content_ratio
            ):
                raise RuntimeError(
                    "ON mode content-bearing request ratio is too low: "
                    f"{content_ratio:.4f} < {args.min_on_content_ratio:.4f}. "
                    "Increase ON token budget "
                    "(e.g. --on-token-multiplier 4 --on-extra-tokens 256) "
                    "or raise --max-completion-tokens."
                )

    if "on" in summaries and "off" in summaries:
        on = summaries["on"]
        off = summaries["off"]
        comparison = {
            "run_dir": str(run_dir),
            "on_summary": str(run_dir / "on.summary.json"),
            "off_summary": str(run_dir / "off.summary.json"),
            "off_minus_on": {
                "request_throughput": off.request_throughput - on.request_throughput,
                "content_token_throughput": off.content_token_throughput
                - on.content_token_throughput,
                "reasoning_token_throughput": off.reasoning_token_throughput
                - on.reasoning_token_throughput,
                "output_token_throughput_est": off.output_token_throughput_est
                - on.output_token_throughput_est,
                "output_token_throughput_usage": off.output_token_throughput_usage
                - on.output_token_throughput_usage,
                "mean_ttft_ms": off.mean_ttft_ms - on.mean_ttft_ms,
                "p99_ttft_ms": off.p99_ttft_ms - on.p99_ttft_ms,
                "mean_ttft_reasoning_ms": off.mean_ttft_reasoning_ms
                - on.mean_ttft_reasoning_ms,
                "p99_ttft_reasoning_ms": off.p99_ttft_reasoning_ms
                - on.p99_ttft_reasoning_ms,
                "mean_ttft_answering_ms": off.mean_ttft_answering_ms
                - on.mean_ttft_answering_ms,
                "p99_ttft_answering_ms": off.p99_ttft_answering_ms
                - on.p99_ttft_answering_ms,
                "ttft_reasoning_count": off.ttft_reasoning_count
                - on.ttft_reasoning_count,
                "ttft_answering_count": off.ttft_answering_count
                - on.ttft_answering_count,
                "mean_ttft_legacy_minus_reasoning_ms": off.mean_ttft_legacy_minus_reasoning_ms
                - on.mean_ttft_legacy_minus_reasoning_ms,
                "mean_ttft_answering_minus_legacy_ms": off.mean_ttft_answering_minus_legacy_ms
                - on.mean_ttft_answering_minus_legacy_ms,
                "mean_ttft_answering_minus_reasoning_ms": off.mean_ttft_answering_minus_reasoning_ms
                - on.mean_ttft_answering_minus_reasoning_ms,
                "mean_tpot_ms": off.mean_tpot_ms - on.mean_tpot_ms,
                "mean_itl_ms": off.mean_itl_ms - on.mean_itl_ms,
                "mean_e2el_ms": off.mean_e2el_ms - on.mean_e2el_ms,
                "mean_stage_encoding_prefill_ms": off.mean_stage_encoding_prefill_ms
                - on.mean_stage_encoding_prefill_ms,
                "mean_stage_prefill_ms": off.mean_stage_prefill_ms
                - on.mean_stage_prefill_ms,
                "mean_stage_encoding_est_ms": off.mean_stage_encoding_est_ms
                - on.mean_stage_encoding_est_ms,
                "mean_stage_reasoning_ms": off.mean_stage_reasoning_ms
                - on.mean_stage_reasoning_ms,
                "mean_stage_answering_ms": off.mean_stage_answering_ms
                - on.mean_stage_answering_ms,
                "eplb_samples": off.eplb_samples - on.eplb_samples,
                "eplb_mean_balancedness": off.eplb_mean_balancedness
                - on.eplb_mean_balancedness,
                "eplb_min_balancedness": off.eplb_min_balancedness
                - on.eplb_min_balancedness,
                "eplb_mean_imbalance_ratio": off.eplb_mean_imbalance_ratio
                - on.eplb_mean_imbalance_ratio,
                "eplb_max_imbalance_ratio": off.eplb_max_imbalance_ratio
                - on.eplb_max_imbalance_ratio,
                "mean_server_prefill_ms": off.mean_server_prefill_ms
                - on.mean_server_prefill_ms,
                "mean_server_mm_preprocess_ms": off.mean_server_mm_preprocess_ms
                - on.mean_server_mm_preprocess_ms,
                "mean_server_decode_ms": off.mean_server_decode_ms
                - on.mean_server_decode_ms,
                "mean_server_inference_ms": off.mean_server_inference_ms
                - on.mean_server_inference_ms,
                "mean_encoder_forward_ms": off.mean_encoder_forward_ms
                - on.mean_encoder_forward_ms,
                "mean_stage_encoding_prefill_model_ms": off.mean_stage_encoding_prefill_model_ms
                - on.mean_stage_encoding_prefill_model_ms,
                "mean_stage_encoding_est_model_ms": off.mean_stage_encoding_est_model_ms
                - on.mean_stage_encoding_est_model_ms,
                "mean_stage_prefill_model_ms": off.mean_stage_prefill_model_ms
                - on.mean_stage_prefill_model_ms,
                "mean_stage_reasoning_model_ms": off.mean_stage_reasoning_model_ms
                - on.mean_stage_reasoning_model_ms,
                "mean_stage_answering_model_ms": off.mean_stage_answering_model_ms
                - on.mean_stage_answering_model_ms,
                "mean_stage_reasoning_model_actual_ms": off.mean_stage_reasoning_model_actual_ms
                - on.mean_stage_reasoning_model_actual_ms,
                "mean_stage_answering_model_actual_ms": off.mean_stage_answering_model_actual_ms
                - on.mean_stage_answering_model_actual_ms,
                "mean_stage_mm_preprocess_model_actual_ms": off.mean_stage_mm_preprocess_model_actual_ms
                - on.mean_stage_mm_preprocess_model_actual_ms,
                "mean_stage_reasoning_model_est_minus_actual_ms": off.mean_stage_reasoning_model_est_minus_actual_ms
                - on.mean_stage_reasoning_model_est_minus_actual_ms,
                "mean_stage_answering_model_est_minus_actual_ms": off.mean_stage_answering_model_est_minus_actual_ms
                - on.mean_stage_answering_model_est_minus_actual_ms,
                "model_mm_preprocess_actual_count": off.model_mm_preprocess_actual_count
                - on.model_mm_preprocess_actual_count,
                "model_reasoning_actual_count": off.model_reasoning_actual_count
                - on.model_reasoning_actual_count,
                "model_answering_actual_count": off.model_answering_actual_count
                - on.model_answering_actual_count,
                "total_content_tokens_est": off.total_content_tokens_est
                - on.total_content_tokens_est,
                "total_reasoning_tokens_est": off.total_reasoning_tokens_est
                - on.total_reasoning_tokens_est,
                "total_output_tokens_est": off.total_output_tokens_est
                - on.total_output_tokens_est,
                "total_output_tokens_usage": off.total_output_tokens_usage
                - on.total_output_tokens_usage,
                "total_reasoning_tokens_usage": off.total_reasoning_tokens_usage
                - on.total_reasoning_tokens_usage,
            },
        }
        comparison_path = run_dir / "on_off_comparison.json"
        save_json(comparison_path, remove_estimated_fields(comparison))
        print(f"Wrote {comparison_path}")

    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
