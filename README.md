# Hybrid Bottleneck Runner

`hybrid_bottleneck_runner.py` automates the plan:
- Primary throughput metric: `TFLOPS/s`
- Memory access metric: `GB/s`
- Workloads: isolated prefill / decode / multimodal / moe + mixed RPS sweep
- Collection: vLLM MFU logs + `vllm bench serve` JSON + `nsys` reports
- Decision: compute-bound vs memory-bound using AI and efficiency

## What It Produces

For each workload:
- `workloads/<name>/logs/server.log`
- `workloads/<name>/logs/bench.log`
- `workloads/<name>/results/<name>.json`
- `workloads/<name>/profiles/<name>.nsys-rep`
- `workloads/<name>/nsys/stats.txt`

For the full run:
- `run_manifest.json`
- `summary.json`
- `summary.csv`
- `phase2_ncu_guide.sh`

## Defaults Embedded

- `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- `CUDA_VISIBLE_DEVICES=0,1,6,7`
- `VLLM_LOG_STATS_INTERVAL=2`
- `VLLM_NVTX_SCOPES_FOR_PROFILING=1`
- `--enable-mfu-metrics` forced into serve command if missing

## Quick Start

Activate the vLLM env, then run:

```bash
python /home/hyeonan/vllm_benchmark_results/hybrid_bottleneck_tools/hybrid_bottleneck_runner.py \
  --model /mnt/hdd0/home/hyeonan/found_models/Qwen3.5-35B-A3B \
  --serve-command-template "vllm serve {model} --dtype bfloat16 --tensor-parallel-size 4 --data-parallel-size 1 --enable-expert-parallel --max-model-len 262144 --reasoning-parser qwen3" \
  --bench-backend openai-chat \
  --endpoint /v1/chat/completions \
  --peak-tflops-per-gpu 91 \
  --peak-gbps-per-gpu 960
```

## Notes

- If multimodal or MoE is unsupported by your model/run config, the corresponding isolated workload can end up as `status=n/a` or `status=failed` and the rest continue.
- The runner checks NCU permission and records whether `ERR_NVGPUCTRPERM` blocks phase-2 hardware counters.
- If you are not using the vLLM python, set `--ncu-check-python /home/hyeonan/miniforge3/envs/vllm/bin/python`.
- For phase-2 DRAM validation, use the generated `phase2_ncu_guide.sh`.
