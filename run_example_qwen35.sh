#!/usr/bin/env bash
set -euo pipefail

# Example runner for Qwen3.5-35B-A3B.
# Edit MODEL / serve args / peak numbers to match your exact hardware setup.

MODEL="/mnt/hdd0/home/hyeonan/found_models/Qwen3.5-35B-A3B"

python /home/hyeonan/vllm_benchmark_results/hybrid_bottleneck_tools/hybrid_bottleneck_runner.py \
  --model "${MODEL}" \
  --serve-command-template "vllm serve {model} --dtype bfloat16 --tensor-parallel-size 4 --data-parallel-size 1 --enable-expert-parallel --max-model-len 262144 --reasoning-parser qwen3" \
  --bench-backend openai-chat \
  --endpoint /v1/chat/completions \
  --peak-tflops-per-gpu 91 \
  --peak-gbps-per-gpu 960

