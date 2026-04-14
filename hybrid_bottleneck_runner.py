#!/usr/bin/env python3
"""Hybrid bottleneck experiment runner for vLLM serve + bench serve.

Implements a two-phase workflow focused on:
1) Immediate collection of estimated TFLOPS/s and memory access rate (GB/s)
   from vLLM MFU logging.
2) Optional follow-up guidance for hardware-counter validation with Nsight
   Compute (NCU), when GPU performance-counter permissions are available.

This script does not modify vLLM source code. It orchestrates runtime commands.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


MFU_RE = re.compile(
    r"MFU:\s*([0-9]+(?:\.[0-9]+)?)\s*TF/s/GPU\s*([0-9]+(?:\.[0-9]+)?)\s*GB/s/GPU"
)
TENSOR_CORE_KERNEL_RE = re.compile(
    r"(xmma|wgmma|hmma|s1688gemm|s16816gemm|tensorcore)",
    re.IGNORECASE,
)

STARTUP_FATAL_MARKERS = [
    "engine core initialization failed",
    "enginecore failed to start",
    "failed core proc(s)",
    "runtimeerror: cancelled",
    "failed to write termination status to file",
]

BENCH_METRIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "request_throughput": re.compile(
        r"Request throughput \(req/s\):\s*([0-9]+(?:\.[0-9]+)?)"
    ),
    "output_throughput": re.compile(
        r"Output token throughput \(tok/s\):\s*([0-9]+(?:\.[0-9]+)?)"
    ),
    "total_token_throughput": re.compile(
        r"Total token throughput \(tok/s\):\s*([0-9]+(?:\.[0-9]+)?)"
    ),
    "mean_ttft_ms": re.compile(r"Mean TTFT \(ms\):\s*([0-9]+(?:\.[0-9]+)?)"),
    "mean_tpot_ms": re.compile(r"Mean TPOT \(ms\):\s*([0-9]+(?:\.[0-9]+)?)"),
    "mean_itl_ms": re.compile(r"Mean ITL \(ms\):\s*([0-9]+(?:\.[0-9]+)?)"),
    "completed": re.compile(r"Successful requests:\s*([0-9]+)"),
    "failed": re.compile(r"Failed requests:\s*([0-9]+)"),
}


@dataclass
class WorkloadSpec:
    name: str
    dataset_name: str
    input_len: int
    output_len: int
    request_rate: float
    burstiness: float = 1.0
    notes: str = ""


@dataclass
class WorkloadResult:
    name: str
    status: str
    error: str
    mfu_samples: int
    median_tflops_per_gpu: float | None
    median_mem_gbps_per_gpu: float | None
    ai_observed_flop_per_byte: float | None
    ai_roof_flop_per_byte: float | None
    compute_efficiency: float | None
    memory_efficiency: float | None
    bottleneck_final: str
    bench_request_throughput: float | None
    bench_output_throughput: float | None
    bench_total_token_throughput: float | None
    bench_mean_ttft_ms: float | None
    bench_mean_tpot_ms: float | None
    bench_mean_itl_ms: float | None
    nsys_nccl_detected: bool
    nsys_tensor_core_detected: bool
    paths: dict[str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TFLOPS+memory-rate bottleneck experiments for vLLM."
    )
    parser.add_argument("--model", required=True, help="Model path or HF id for vLLM.")
    parser.add_argument(
        "--experiment-root",
        default="~/vllm_benchmark_results",
        help="Directory under which run outputs will be created.",
    )
    parser.add_argument(
        "--experiment-name",
        default="hybrid-bottleneck",
        help="Name prefix for this experiment run directory.",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of vLLM server to benchmark.",
    )
    parser.add_argument(
        "--bench-backend",
        default="openai-chat",
        help="vllm bench serve backend (e.g., openai, openai-chat).",
    )
    parser.add_argument(
        "--endpoint",
        default="/v1/chat/completions",
        help="vllm bench serve endpoint path.",
    )
    parser.add_argument(
        "--serve-command-template",
        default="",
        help=(
            "Optional full serve command template. Use {model} placeholder "
            "to inject --model value. Example: "
            "'vllm serve {model} --dtype bfloat16 --tensor-parallel-size 4'"
        ),
    )
    parser.add_argument(
        "--serve-binary",
        default="vllm serve",
        help="Serve command to use when no template is provided.",
    )
    parser.add_argument(
        "--serve-extra-args",
        default="",
        help="Extra args appended to serve command when no template is provided.",
    )
    parser.add_argument(
        "--bench-command",
        default="vllm bench serve",
        help="Bench command prefix.",
    )
    parser.add_argument(
        "--bench-extra-args",
        default="",
        help="Extra args appended to every bench invocation.",
    )
    parser.add_argument("--num-prompts", type=int, default=1000)
    parser.add_argument("--num-warmups", type=int, default=100)
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=0,
        help="If > 0, pass --max-concurrency to bench.",
    )
    parser.add_argument(
        "--mixed-rps",
        default="2,4,8,12,16",
        help="Comma-separated request-rate sweep for mixed workloads.",
    )
    parser.add_argument(
        "--workload-filter",
        default="",
        help=(
            "Optional comma-separated workload names to run "
            "(e.g., isolated_prefill,isolated_decode)."
        ),
    )
    parser.add_argument(
        "--skip-mm",
        action="store_true",
        help="Skip isolated multimodal workload.",
    )
    parser.add_argument(
        "--skip-moe",
        action="store_true",
        help="Skip isolated MoE-heavy workload.",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        default="0,1,6,7",
        help="CUDA_VISIBLE_DEVICES value.",
    )
    parser.add_argument(
        "--log-stats-interval",
        type=float,
        default=2.0,
        help="VLLM_LOG_STATS_INTERVAL (seconds).",
    )
    parser.add_argument(
        "--wait-ready-timeout-sec",
        type=int,
        default=300,
        help="Timeout waiting for /v1/models readiness.",
    )
    parser.add_argument(
        "--serve-shutdown-timeout-sec",
        type=int,
        default=900,
        help=(
            "Timeout used when stopping nsys-wrapped vLLM server to allow "
            "profile flush/finalization."
        ),
    )
    parser.add_argument(
        "--nsys-trace",
        default="cuda,nvtx,osrt,cublas,cudnn",
        help="Trace modules passed to nsys profile -t.",
    )
    parser.add_argument(
        "--nsys-wait",
        default="primary",
        choices=["primary", "all"],
        help="nsys --wait mode.",
    )
    parser.add_argument(
        "--nsys-trace-fork-before-exec",
        default="true",
        choices=["true", "false"],
        help="nsys --trace-fork-before-exec flag.",
    )
    parser.add_argument(
        "--nsys-stop-on-exit",
        default="true",
        choices=["true", "false"],
        help="nsys --stop-on-exit flag.",
    )
    parser.add_argument(
        "--nsys-sample-mode",
        default="none",
        choices=["none", "process-tree", "system-wide"],
        help="nsys --sample mode.",
    )
    parser.add_argument(
        "--nsys-cuda-graph-trace",
        default="node",
        help=(
            "nsys --cuda-graph-trace value. Set empty string to disable. "
            "vLLM profiling guide recommends 'node'."
        ),
    )
    parser.add_argument(
        "--nsys-capture-range",
        default="cudaProfilerApi",
        help=(
            "nsys --capture-range value. Set empty string to disable. "
            "Use cudaProfilerApi for dynamic capture with bench --profile."
        ),
    )
    parser.add_argument(
        "--nsys-capture-range-end",
        default="repeat",
        help=(
            "nsys --capture-range-end value. Set empty string to disable. "
            "vLLM profiling guide recommends 'repeat'."
        ),
    )
    parser.add_argument(
        "--enable-cuda-profiler-flow",
        default="true",
        choices=["true", "false"],
        help=(
            "If true, enforce OpenAI-server profiling flow from vLLM docs: "
            "serve with cuda profiler config and bench with --profile."
        ),
    )
    parser.add_argument(
        "--worker-multiproc-method",
        default="spawn",
        help=(
            "VLLM_WORKER_MULTIPROC_METHOD value. vLLM profiling guide "
            "recommends 'spawn' for nsys."
        ),
    )
    parser.add_argument(
        "--peak-tflops-per-gpu",
        type=float,
        default=0.0,
        help="Peak TFLOPS/GPU used for compute efficiency (0 disables).",
    )
    parser.add_argument(
        "--peak-gbps-per-gpu",
        type=float,
        default=0.0,
        help="Peak memory GB/s/GPU used for memory efficiency (0 disables).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without running workloads.",
    )
    parser.add_argument(
        "--ncu-check-python",
        default=sys.executable,
        help=(
            "Python executable used by the NCU permission probe. "
            "Use your vLLM-env python for reliable torch+cuda checks."
        ),
    )
    return parser.parse_args()


def q(text: str) -> str:
    return shlex.quote(text)


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (len(sorted_vals) - 1) * p
    low = int(rank)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = rank - low
    return sorted_vals[low] * (1.0 - frac) + sorted_vals[high] * frac


def stat_block(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0}
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": percentile(values, 0.95),
    }


def parse_mfu_samples(server_log_path: Path) -> dict[str, Any]:
    tflops: list[float] = []
    gbps: list[float] = []
    if not server_log_path.exists():
        return {"tflops": stat_block([]), "gbps": stat_block([])}

    with server_log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = MFU_RE.search(line)
            if not match:
                continue
            tflops.append(float(match.group(1)))
            gbps.append(float(match.group(2)))

    return {"tflops": stat_block(tflops), "gbps": stat_block(gbps)}


def parse_bench_metrics_from_log(bench_log_path: Path) -> dict[str, float]:
    if not bench_log_path.exists():
        return {}
    text = bench_log_path.read_text(encoding="utf-8", errors="ignore")
    out: dict[str, float] = {}
    for key, pattern in BENCH_METRIC_PATTERNS.items():
        match = pattern.search(text)
        if match:
            out[key] = float(match.group(1))
    return out


def run_command(
    command: str,
    log_path: Path,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> int:
    with log_path.open("w", encoding="utf-8") as f:
        process = subprocess.run(
            command,
            shell=True,
            executable="/bin/bash",
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(cwd) if cwd else None,
            check=False,
        )
        return process.returncode


def start_background_server(
    command: str | list[str],
    log_path: Path,
    env: dict[str, str],
) -> tuple[subprocess.Popen[str], Any]:
    log_f = log_path.open("w", encoding="utf-8")
    if isinstance(command, str):
        proc: subprocess.Popen[str] = subprocess.Popen(
            command,
            shell=True,
            executable="/bin/bash",
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            text=True,
        )
    else:
        proc = subprocess.Popen(
            command,
            shell=False,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            text=True,
        )
    return proc, log_f


def _read_direct_child_pids(pid: int) -> list[int]:
    path = Path(f"/proc/{pid}/task/{pid}/children")
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return []
    if not text:
        return []
    out: list[int] = []
    for tok in text.split():
        try:
            out.append(int(tok))
        except ValueError:
            continue
    return out


def _proc_state(pid: int) -> str | None:
    path = Path(f"/proc/{pid}/stat")
    if not path.exists():
        return None
    try:
        stat_text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    fields = stat_text.split()
    if len(fields) < 3:
        return None
    return fields[2]


def _has_live_descendants(root_pid: int) -> bool:
    queue = _read_direct_child_pids(root_pid)
    seen: set[int] = set()
    while queue:
        pid = queue.pop()
        if pid in seen:
            continue
        seen.add(pid)
        state = _proc_state(pid)
        if state is not None and state != "Z":
            return True
        queue.extend(_read_direct_child_pids(pid))
    return False


def _descendant_pids(root_pid: int) -> list[int]:
    queue = _read_direct_child_pids(root_pid)
    seen: set[int] = set()
    out: list[int] = []
    while queue:
        pid = queue.pop()
        if pid in seen:
            continue
        seen.add(pid)
        out.append(pid)
        queue.extend(_read_direct_child_pids(pid))
    return out


def stop_background_server(proc: subprocess.Popen[str], timeout_sec: int = 900) -> None:
    if proc.poll() is not None:
        return
    # If target descendants are already gone, let nsys finalize reports first.
    if not _has_live_descendants(proc.pid):
        try:
            proc.wait(timeout=max(1, int(timeout_sec * 0.8)))
            return
        except subprocess.TimeoutExpired:
            pass
    # For nsys-wrapped runs, ask the whole target tree to stop first so
    # profiler can flush .nsys-rep instead of leaving only .qdstrm.
    descendants = _descendant_pids(proc.pid)
    for child_pid in descendants:
        try:
            os.kill(child_pid, signal.SIGINT)
        except ProcessLookupError:
            pass

    stage_deadline = time.time() + timeout_sec * 0.5
    while time.time() < stage_deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.5)

    descendants = _descendant_pids(proc.pid)
    for child_pid in descendants:
        try:
            os.kill(child_pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    stage_deadline = time.time() + timeout_sec * 0.2
    while time.time() < stage_deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.5)

    try:
        os.kill(proc.pid, signal.SIGINT)
    except ProcessLookupError:
        return

    stage_deadline = time.time() + timeout_sec * 0.2
    while time.time() < stage_deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.5)

    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    stage_deadline = time.time() + timeout_sec * 0.05
    while time.time() < stage_deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.5)

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def _tail_text(path: Path, max_chars: int = 2000) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="ignore")
    return text[-max_chars:]


def wait_for_server_ready(
    base_url: str,
    timeout_sec: int,
    server_proc: subprocess.Popen[str] | None = None,
    server_log_path: Path | None = None,
) -> tuple[bool, str]:
    ready_url = base_url.rstrip("/") + "/v1/models"
    deadline = time.time() + timeout_sec
    started_at = time.time()
    saw_live_descendants = False

    while time.time() < deadline:
        if server_log_path is not None:
            tail = _tail_text(server_log_path, max_chars=6000).lower()
            if any(marker in tail for marker in STARTUP_FATAL_MARKERS):
                return (
                    False,
                    "Detected fatal server startup error before readiness.\n"
                    f"--- server.log tail ---\n{_tail_text(server_log_path, max_chars=3000)}",
                )
        if server_proc is not None and server_proc.poll() is None:
            has_live_desc = _has_live_descendants(server_proc.pid)
            if has_live_desc:
                saw_live_descendants = True
            elif saw_live_descendants and time.time() - started_at > 20:
                msg = (
                    "Profiler wrapper is alive, but target server process tree "
                    "already exited."
                )
                if server_log_path is not None:
                    tail = _tail_text(server_log_path, max_chars=3000).strip()
                    if tail:
                        msg += f"\n--- server.log tail ---\n{tail}"
                return False, msg
        if server_proc is not None and server_proc.poll() is not None:
            msg = f"Server process exited early with code {server_proc.returncode}."
            if server_log_path is not None:
                tail = _tail_text(server_log_path, max_chars=3000).strip()
                if tail:
                    msg += f"\n--- server.log tail ---\n{tail}"
            return False, msg
        try:
            req = urllib.request.Request(ready_url, method="GET")
            with urllib.request.urlopen(req, timeout=3) as resp:
                if 200 <= resp.status < 500:
                    return True, ""
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2)

    msg = f"Server not ready within {timeout_sec}s."
    if server_log_path is not None:
        tail = _tail_text(server_log_path, max_chars=3000).strip()
        if tail:
            msg += f"\n--- server.log tail ---\n{tail}"
    return False, msg


def parse_rps_sweep(raw: str) -> list[float]:
    rates: list[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        rates.append(float(token))
    return rates


def ensure_mfu_enabled(serve_cmd: str) -> str:
    if "--enable-mfu-metrics" in serve_cmd or "--no-enable-mfu-metrics" in serve_cmd:
        return serve_cmd
    return serve_cmd + " --enable-mfu-metrics"


def ensure_cuda_profiler_enabled(serve_cmd: str, enabled: bool) -> str:
    if not enabled:
        return serve_cmd
    if "--profiler-config.profiler" in serve_cmd or "--profiler-config" in serve_cmd:
        return serve_cmd
    return serve_cmd + " --profiler-config.profiler cuda"


def build_serve_command(args: argparse.Namespace) -> str:
    if args.serve_command_template.strip():
        cmd = args.serve_command_template.replace("{model}", args.model)
    else:
        cmd = f"{args.serve_binary} {q(args.model)}"
        if args.serve_extra_args.strip():
            cmd += " " + args.serve_extra_args.strip()
    cmd = ensure_mfu_enabled(cmd.strip())
    use_cuda_profiler_flow = args.enable_cuda_profiler_flow == "true"
    cmd = ensure_cuda_profiler_enabled(cmd, use_cuda_profiler_flow)
    return cmd


def build_workloads(args: argparse.Namespace) -> list[WorkloadSpec]:
    workloads: list[WorkloadSpec] = [
        WorkloadSpec(
            name="isolated_prefill",
            dataset_name="random",
            input_len=4096,
            output_len=1,
            request_rate=float("inf"),
            notes="Prefill-heavy isolated workload.",
        ),
        WorkloadSpec(
            name="isolated_decode",
            dataset_name="random",
            input_len=32,
            output_len=512,
            request_rate=float("inf"),
            notes="Decode-heavy isolated workload.",
        ),
    ]

    if not args.skip_mm:
        workloads.append(
            WorkloadSpec(
                name="isolated_multimodal",
                dataset_name="random-mm",
                input_len=512,
                output_len=128,
                request_rate=float("inf"),
                notes="Multimodal-heavy isolated workload (N/A if unsupported).",
            )
        )

    if not args.skip_moe:
        workloads.append(
            WorkloadSpec(
                name="isolated_moe",
                dataset_name="random",
                input_len=2048,
                output_len=256,
                request_rate=float("inf"),
                notes="MoE-heavy proxy workload (N/A if model is dense).",
            )
        )

    for rps in parse_rps_sweep(args.mixed_rps):
        workloads.append(
            WorkloadSpec(
                name=f"mixed_rps_{str(rps).replace('.', '_')}",
                dataset_name="random",
                input_len=1024,
                output_len=256,
                request_rate=rps,
                notes="Mixed serving workload with request-rate sweep.",
            )
        )
    if args.workload_filter.strip():
        selected = {name.strip() for name in args.workload_filter.split(",") if name.strip()}
        workloads = [w for w in workloads if w.name in selected]
    return workloads


def build_bench_command(
    args: argparse.Namespace,
    workload: WorkloadSpec,
    result_dir: Path,
    result_filename: str,
) -> str:
    is_random_family = workload.dataset_name in {"random", "random-mm"}
    parts = [
        args.bench_command,
        "--backend",
        q(args.bench_backend),
        "--base-url",
        q(args.base_url),
        "--model",
        q(args.model),
        "--dataset-name",
        q(workload.dataset_name),
        "--request-rate",
        "inf" if workload.request_rate == float("inf") else str(workload.request_rate),
        "--burstiness",
        str(workload.burstiness),
        "--num-prompts",
        str(args.num_prompts),
        "--num-warmups",
        str(args.num_warmups),
        "--endpoint",
        q(args.endpoint),
        "--save-result",
        "--result-dir",
        q(str(result_dir)),
        "--result-filename",
        q(result_filename),
        "--disable-tqdm",
    ]
    if is_random_family:
        parts.extend(
            [
                "--random-input-len",
                str(workload.input_len),
                "--random-output-len",
                str(workload.output_len),
            ]
        )
    else:
        parts.extend(
            [
                "--input-len",
                str(workload.input_len),
                "--output-len",
                str(workload.output_len),
            ]
        )
    if args.max_concurrency > 0:
        parts.extend(["--max-concurrency", str(args.max_concurrency)])
    use_cuda_profiler_flow = args.enable_cuda_profiler_flow == "true"
    if use_cuda_profiler_flow:
        parts.append("--profile")
    if args.bench_extra_args.strip():
        parts.append(args.bench_extra_args.strip())
    return " ".join(parts)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def nsys_stats_text(profile_path: Path, out_path: Path) -> tuple[int, bool, bool]:
    cmd = (
        "nsys stats "
        "--report nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum "
        + q(str(profile_path))
    )
    rc = run_command(cmd, out_path)
    text = ""
    if out_path.exists():
        text = out_path.read_text(encoding="utf-8", errors="ignore").lower()
    return rc, ("nccl" in text), bool(TENSOR_CORE_KERNEL_RE.search(text))


def python_has_module(
    python_exe: str, module_name: str, env: dict[str, str] | None = None
) -> bool:
    cmd = (
        q(python_exe)
        + " -c "
        + q(
            "import importlib.util, sys; "
            f"sys.exit(0 if importlib.util.find_spec('{module_name}') else 1)"
        )
    )
    proc = subprocess.run(
        cmd,
        shell=True,
        executable="/bin/bash",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        check=False,
    )
    return proc.returncode == 0


def _prepend_env_var(env: dict[str, str], key: str, prefix_value: str) -> None:
    if not prefix_value:
        return
    existing = env.get(key, "")
    if not existing:
        env[key] = prefix_value
        return
    parts = [p for p in existing.split(":") if p]
    if prefix_value in parts:
        return
    env[key] = prefix_value + ":" + existing


def infer_python_runtime_paths(python_exe: str) -> dict[str, str]:
    py = Path(python_exe).expanduser()
    if not py.exists():
        return {}
    py = py.resolve()
    if py.parent.name != "bin":
        return {}
    env_root = py.parent.parent
    out = {"python_bin_dir": str(py.parent)}
    lib_dir = env_root / "lib"
    if lib_dir.exists():
        out["python_lib_dir"] = str(lib_dir)
    return out


def check_ncu_permission(
    python_exe: str, env: dict[str, str] | None = None
) -> dict[str, Any]:
    cmd = (
        "ncu --target-processes all --set full --profile-from-start off "
        "--force-overwrite --export /tmp/ncu_perm_check "
        + q(python_exe)
        + " -c "
        + q(
            "import torch, torch.cuda.profiler as cp; "
            "cp.start(); "
            "x=torch.randn(64,64,device='cuda'); y=x@x; "
            "torch.cuda.synchronize(); cp.stop()"
        )
    )
    proc = subprocess.run(
        cmd,
        shell=True,
        executable="/bin/bash",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        check=False,
    )
    output = proc.stdout or ""
    denied = "ERR_NVGPUCTRPERM" in output
    missing_torch = "No module named 'torch'" in output
    return {
        "allowed": (proc.returncode == 0 and not denied),
        "return_code": proc.returncode,
        "denied_by_permission": denied,
        "missing_torch_in_probe_env": missing_torch,
        "probe_python": python_exe,
        "output_excerpt": output[-4000:],
    }


def compute_bottleneck(
    median_tflops: float | None,
    median_mem_gbps: float | None,
    peak_tflops: float,
    peak_gbps: float,
) -> dict[str, Any]:
    ai_observed = None
    ai_roof = None
    compute_eff = None
    memory_eff = None
    bottleneck = "unknown"

    if median_tflops is not None and median_mem_gbps is not None and median_mem_gbps > 0:
        ai_observed = (median_tflops * 1e12) / (median_mem_gbps * 1e9)

    if peak_tflops > 0 and peak_gbps > 0:
        ai_roof = (peak_tflops * 1e12) / (peak_gbps * 1e9)
        if ai_observed is not None:
            bottleneck = "memory-bound" if ai_observed < ai_roof else "compute-bound"

    if peak_tflops > 0 and median_tflops is not None:
        compute_eff = median_tflops / peak_tflops
    if peak_gbps > 0 and median_mem_gbps is not None:
        memory_eff = median_mem_gbps / peak_gbps

    if compute_eff is not None and memory_eff is not None:
        if memory_eff > compute_eff + 0.02:
            bottleneck = "memory-bound"
        elif compute_eff > memory_eff + 0.02:
            bottleneck = "compute-bound"
        else:
            bottleneck = "near-balance"

    return {
        "ai_observed_flop_per_byte": ai_observed,
        "ai_roof_flop_per_byte": ai_roof,
        "compute_efficiency": compute_eff,
        "memory_efficiency": memory_eff,
        "bottleneck_final": bottleneck,
    }


def write_phase2_ncu_guide(out_path: Path, args: argparse.Namespace) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Phase-2 (hardware-counter) guide",
        "# Requires GPU performance-counter permission for current user.",
        f"export CUDA_DEVICE_ORDER=PCI_BUS_ID",
        f"export CUDA_VISIBLE_DEVICES={args.cuda_visible_devices}",
        f"export VLLM_WORKER_MULTIPROC_METHOD={args.worker_multiproc_method}",
        "",
        "# 1) Start server with CUDA-profiler flow (vLLM profiling docs style).",
        "echo \"nsys profile --trace-fork-before-exec=true --cuda-graph-trace=node \\\"",
        "echo \"  --capture-range=cudaProfilerApi --capture-range-end=repeat \\\"",
        "echo \"  vllm serve ... --profiler-config.profiler cuda\"",
        "",
        "# 2) Trigger start/stop profile window from bench with --profile.",
        "#    Example command template:",
        "echo \"vllm bench serve ... --profile ...\"",
        "",
        "# 3) Collect DRAM metrics with Nsight Compute (example):",
        "echo \"ncu --target-processes all --set full --profile-from-start off \\\"",
        "echo \"  --metrics dram__bytes_read.sum,dram__bytes_write.sum \\\"",
        "echo \"  --export phase2_dram_metrics <your_command>\"",
        "",
        "# 4) Compute HW_GBps:",
        "echo \"HW_GBps = (dram_read_bytes + dram_write_bytes) / kernel_time_sec / 1e9\"",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_path.chmod(0o755)


def maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_nsys_serve_argv(
    args: argparse.Namespace, serve_cmd: str, nsys_prefix: Path
) -> list[str]:
    argv = [
        "nsys",
        "profile",
        "-t",
        args.nsys_trace,
        "--sample",
        args.nsys_sample_mode,
        "--wait",
        args.nsys_wait,
        "--trace-fork-before-exec",
        args.nsys_trace_fork_before_exec,
        "--stop-on-exit",
        args.nsys_stop_on_exit,
        "--force-overwrite",
        "true",
        "-o",
        str(nsys_prefix),
    ]
    if args.nsys_cuda_graph_trace.strip():
        argv.extend(["--cuda-graph-trace", args.nsys_cuda_graph_trace.strip()])
    if args.nsys_capture_range.strip():
        argv.extend(["--capture-range", args.nsys_capture_range.strip()])
    if args.nsys_capture_range_end.strip():
        argv.extend(["--capture-range-end", args.nsys_capture_range_end.strip()])
    argv.extend(shlex.split(serve_cmd))
    return argv


def main() -> int:
    args = parse_args()

    root = Path(args.experiment_root).expanduser().resolve()
    run_dir = root / f"{args.experiment_name}_{now_stamp()}"
    run_dir.mkdir(parents=True, exist_ok=False)

    serve_cmd = build_serve_command(args)
    workloads = build_workloads(args)

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env["VLLM_LOG_STATS_INTERVAL"] = str(args.log_stats_interval)
    env["VLLM_WORKER_MULTIPROC_METHOD"] = args.worker_multiproc_method
    runtime_paths = infer_python_runtime_paths(args.ncu_check_python)
    _prepend_env_var(env, "PATH", runtime_paths.get("python_bin_dir", ""))
    _prepend_env_var(env, "LD_LIBRARY_PATH", runtime_paths.get("python_lib_dir", ""))
    has_nvtx_python_pkg = python_has_module(args.ncu_check_python, "nvtx", env=env)
    env["VLLM_NVTX_SCOPES_FOR_PROFILING"] = "1" if has_nvtx_python_pkg else "0"

    ncu_perm = check_ncu_permission(args.ncu_check_python, env=env)

    manifest = {
        "created_at": datetime.now().isoformat(),
        "model": args.model,
        "base_url": args.base_url,
        "serve_command": serve_cmd,
        "bench_command": args.bench_command,
        "bench_backend": args.bench_backend,
        "endpoint": args.endpoint,
        "workload_count": len(workloads),
        "ncu_permission_check": ncu_perm,
        "environment": {
            "CUDA_DEVICE_ORDER": env["CUDA_DEVICE_ORDER"],
            "CUDA_VISIBLE_DEVICES": env["CUDA_VISIBLE_DEVICES"],
            "VLLM_LOG_STATS_INTERVAL": env["VLLM_LOG_STATS_INTERVAL"],
            "VLLM_WORKER_MULTIPROC_METHOD": env["VLLM_WORKER_MULTIPROC_METHOD"],
            "VLLM_NVTX_SCOPES_FOR_PROFILING": env["VLLM_NVTX_SCOPES_FOR_PROFILING"],
            "NVTX_PYTHON_PACKAGE_FOUND": str(has_nvtx_python_pkg),
            "PATH_HEAD": env.get("PATH", "").split(":")[0],
            "LD_LIBRARY_PATH_HEAD": env.get("LD_LIBRARY_PATH", "").split(":")[0]
            if env.get("LD_LIBRARY_PATH")
            else "",
        },
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    write_phase2_ncu_guide(run_dir / "phase2_ncu_guide.sh", args)

    all_results: list[WorkloadResult] = []

    for workload in workloads:
        workload_dir = run_dir / "workloads" / workload.name
        logs_dir = workload_dir / "logs"
        results_dir = workload_dir / "results"
        profile_dir = workload_dir / "profiles"
        nsys_dir = workload_dir / "nsys"
        for p in [logs_dir, results_dir, profile_dir, nsys_dir]:
            p.mkdir(parents=True, exist_ok=True)

        server_log = logs_dir / "server.log"
        bench_log = logs_dir / "bench.log"
        nsys_prefix = profile_dir / workload.name
        bench_result_filename = f"{workload.name}.json"
        bench_result_path = results_dir / bench_result_filename
        nsys_stats_path = nsys_dir / "stats.txt"

        wrapped_serve_argv = build_nsys_serve_argv(args, serve_cmd, nsys_prefix)
        wrapped_serve_cmd_for_log = " ".join(q(tok) for tok in wrapped_serve_argv)
        bench_cmd = build_bench_command(
            args=args,
            workload=workload,
            result_dir=results_dir,
            result_filename=bench_result_filename,
        )

        print(f"[workload={workload.name}] serve: {wrapped_serve_cmd_for_log}")
        print(f"[workload={workload.name}] bench: {bench_cmd}")

        if args.dry_run:
            all_results.append(
                WorkloadResult(
                    name=workload.name,
                    status="dry_run",
                    error="",
                    mfu_samples=0,
                    median_tflops_per_gpu=None,
                    median_mem_gbps_per_gpu=None,
                    ai_observed_flop_per_byte=None,
                    ai_roof_flop_per_byte=None,
                    compute_efficiency=None,
                    memory_efficiency=None,
                    bottleneck_final="unknown",
                    bench_request_throughput=None,
                    bench_output_throughput=None,
                    bench_total_token_throughput=None,
                    bench_mean_ttft_ms=None,
                    bench_mean_tpot_ms=None,
                    bench_mean_itl_ms=None,
                    nsys_nccl_detected=False,
                    nsys_tensor_core_detected=False,
                    paths={
                        "workload_dir": str(workload_dir),
                        "server_log": str(server_log),
                        "bench_log": str(bench_log),
                    },
                )
            )
            continue

        proc = None
        log_f = None
        error_msg = ""
        status = "ok"
        nsys_nccl_detected = False
        nsys_tensor_core_detected = False

        try:
            proc, log_f = start_background_server(wrapped_serve_argv, server_log, env)
            ready, ready_error = wait_for_server_ready(
                args.base_url,
                args.wait_ready_timeout_sec,
                server_proc=proc,
                server_log_path=server_log,
            )
            if not ready:
                raise RuntimeError(ready_error)

            bench_rc = run_command(bench_cmd, bench_log, env=env)
            if bench_rc != 0:
                raise RuntimeError(f"bench command failed with return code {bench_rc}")
        except Exception as exc:
            status = "failed"
            error_msg = str(exc)
        finally:
            if proc is not None:
                stop_background_server(proc, timeout_sec=args.serve_shutdown_timeout_sec)
            if log_f is not None:
                log_f.close()

        rep_path = nsys_prefix.with_suffix(".nsys-rep")
        qdstrm_path = nsys_prefix.with_suffix(".qdstrm")
        stats_src_path: Path | None = None
        if rep_path.exists():
            stats_src_path = rep_path
        elif qdstrm_path.exists():
            # Fallback: some environments fail rep finalization but can still
            # produce summaries directly from qdstrm.
            stats_src_path = qdstrm_path

        if stats_src_path is not None:
            (
                _,
                nsys_nccl_detected,
                nsys_tensor_core_detected,
            ) = nsys_stats_text(stats_src_path, nsys_stats_path)
            if stats_src_path == qdstrm_path and status == "ok" and not rep_path.exists():
                if not error_msg:
                    error_msg = (
                        "nsys report finalization incomplete (.qdstrm only). "
                        "Used qdstrm fallback for stats; inspect stats/logs."
                    )
                status = "failed"

        mfu = parse_mfu_samples(server_log)
        median_tflops = (
            maybe_float(mfu["tflops"]["median"]) if mfu["tflops"]["count"] > 0 else None
        )
        median_mem_gbps = (
            maybe_float(mfu["gbps"]["median"]) if mfu["gbps"]["count"] > 0 else None
        )
        bottleneck = compute_bottleneck(
            median_tflops=median_tflops,
            median_mem_gbps=median_mem_gbps,
            peak_tflops=args.peak_tflops_per_gpu,
            peak_gbps=args.peak_gbps_per_gpu,
        )

        bench_data: dict[str, Any] = {}
        if bench_result_path.exists():
            try:
                bench_data = read_json(bench_result_path)
            except Exception as exc:
                if not error_msg:
                    error_msg = f"failed to parse bench JSON: {exc}"
                status = "failed"
        bench_log_data = parse_bench_metrics_from_log(bench_log)
        if not bench_data and bench_log_data:
            bench_data = bench_log_data
        elif bench_data and bench_log_data:
            for k, v in bench_log_data.items():
                bench_data.setdefault(k, v)

        # N/A handling for unsupported workloads:
        # if workload ran but produced neither bench json nor MFU samples, mark n/a.
        if status == "failed" and not bench_result_path.exists() and mfu["tflops"]["count"] == 0:
            status = "n/a"

        result = WorkloadResult(
            name=workload.name,
            status=status,
            error=error_msg,
            mfu_samples=int(mfu["tflops"]["count"]),
            median_tflops_per_gpu=median_tflops,
            median_mem_gbps_per_gpu=median_mem_gbps,
            ai_observed_flop_per_byte=bottleneck["ai_observed_flop_per_byte"],
            ai_roof_flop_per_byte=bottleneck["ai_roof_flop_per_byte"],
            compute_efficiency=bottleneck["compute_efficiency"],
            memory_efficiency=bottleneck["memory_efficiency"],
            bottleneck_final=bottleneck["bottleneck_final"],
            bench_request_throughput=maybe_float(bench_data.get("request_throughput")),
            bench_output_throughput=maybe_float(bench_data.get("output_throughput")),
            bench_total_token_throughput=maybe_float(
                bench_data.get("total_token_throughput")
            ),
            bench_mean_ttft_ms=maybe_float(bench_data.get("mean_ttft_ms")),
            bench_mean_tpot_ms=maybe_float(bench_data.get("mean_tpot_ms")),
            bench_mean_itl_ms=maybe_float(bench_data.get("mean_itl_ms")),
            nsys_nccl_detected=nsys_nccl_detected,
            nsys_tensor_core_detected=nsys_tensor_core_detected,
            paths={
                "workload_dir": str(workload_dir),
                "server_log": str(server_log),
                "bench_log": str(bench_log),
                "bench_result_json": str(bench_result_path),
                "nsys_rep": str(rep_path),
                "nsys_qdstrm": str(qdstrm_path),
                "nsys_stats": str(nsys_stats_path),
            },
        )
        all_results.append(result)

    summary_json = {
        "experiment_dir": str(run_dir),
        "model": args.model,
        "base_url": args.base_url,
        "serve_command": serve_cmd,
        "bench_command": args.bench_command,
        "workloads": [dataclasses.asdict(r) for r in all_results],
        "ncu_permission_check": ncu_perm,
        "phase2_note": (
            "Use phase2_ncu_guide.sh after GPU counter permission is enabled."
        ),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    csv_path = run_dir / "summary.csv"
    fieldnames = [
        "name",
        "status",
        "bottleneck_final",
        "mfu_samples",
        "median_tflops_per_gpu",
        "median_mem_gbps_per_gpu",
        "ai_observed_flop_per_byte",
        "ai_roof_flop_per_byte",
        "compute_efficiency",
        "memory_efficiency",
        "bench_request_throughput",
        "bench_output_throughput",
        "bench_total_token_throughput",
        "bench_mean_ttft_ms",
        "bench_mean_tpot_ms",
        "bench_mean_itl_ms",
        "nsys_nccl_detected",
        "nsys_tensor_core_detected",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_results:
            row_dict = dataclasses.asdict(row)
            writer.writerow({k: row_dict.get(k) for k in fieldnames})

    print(f"[done] summary json: {summary_path}")
    print(f"[done] summary csv : {csv_path}")
    print(f"[done] run dir     : {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
