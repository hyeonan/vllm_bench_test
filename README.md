# Qwen3.5 vLLM Benchmark Porting Bundle

This bundle contains the current custom code for:
- Reasoning-aware benchmark runner
- Patched vLLM `perf.py` (MFU/FLOPs/read/write behavior customizations)

## Included Files

- `files/benchmark_qwen_thinking_reasoning_aware.py`
- `files/perf.py`
- `scripts/install_on_dgx.sh`

## 1) Push This Bundle to GitHub

On your current machine:

```bash
cd /home/hyeonan/qwen35_dgx_portable
git init
git add .
git commit -m "Add Qwen3.5 benchmark + vLLM perf patch bundle"
git branch -M main
git remote add origin git@github.com:<YOUR_ID>/<YOUR_REPO>.git
git push -u origin main
```

If remote already exists:

```bash
git remote set-url origin git@github.com:<YOUR_ID>/<YOUR_REPO>.git
git push -u origin main
```

## 2) Install on DGX Node

On DGX:

```bash
git clone git@github.com:<YOUR_ID>/<YOUR_REPO>.git
cd <YOUR_REPO>

source /home/hyeonan/miniforge3/etc/profile.d/conda.sh
conda activate vllm

bash scripts/install_on_dgx.sh ~/vllm_qwen35_sharegpt4o
```

What this does:
- Copies benchmark script to `~/vllm_qwen35_sharegpt4o/benchmark_qwen_thinking_reasoning_aware.py`
- Replaces installed vLLM `v1/metrics/perf.py`
- Creates backup: `.../perf.py.bak.<timestamp>`

Rollback:

```bash
cp <backup_path_printed_by_installer> <vllm_site_packages>/v1/metrics/perf.py
```

## 3) Run Server + Benchmark

### Terminal 1 (server)

```bash
source /home/hyeonan/miniforge3/etc/profile.d/conda.sh
conda activate vllm
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,6,7
export VLLM_SERVER_DEV_MODE=1

vllm serve /mnt/hdd0/home/hyeonan/found_models/Qwen3.5-35B-A3B \
  --dtype bfloat16 \
  --allowed-local-media-path /mnt/hdd0/home/hyeonan/sharegpt4v \
  --data-parallel-size 1 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --max-model-len 262144 \
  --reasoning-parser qwen3 \
  --enable-mm-processor-stats \
  --enable-mfu-metrics
```

### Terminal 2 (benchmark)

```bash
source /home/hyeonan/miniforge3/etc/profile.d/conda.sh
conda activate vllm

python ~/vllm_qwen35_sharegpt4o/benchmark_qwen_thinking_reasoning_aware.py \
  --model /mnt/hdd0/home/hyeonan/found_models/Qwen3.5-35B-A3B \
  --dataset-path /mnt/hdd0/home/hyeonan/sharegpt4v/sharegpt4v_instruct_gpt4-vision_cap100k_existing_only.json \
  --num-prompts 100 \
  --request-rate 5 \
  --burstiness 1 \
  --seed 0 \
  --modes on,off \
  --max-completion-tokens 32768 \
  --on-token-multiplier 1 \
  --on-extra-tokens 0 \
  --reset-caches-before-mode \
  --cache-reset-sleep-sec 0.5 \
  --warmup-requests-per-mode 8 \
  --warmup-max-completion-tokens 512 \
  --warmup-reset-caches-after \
  --ttft-report-mode both \
  --stage-report-mode actual-only \
  --counter-steady-skip-initial-sec 20 \
  --counter-steady-skip-final-sec 10 \
  --result-dir ~/vllm_benchmark_results \
  --label-prefix mfu-stage-mem \
  --save-detailed \
  --save-step-stage-csv
```

## Notes

- `summary.json` and `step_stage.summary.json` are saved with estimated (`*_est`) keys removed.
- Stage TFLOPS/read/write/memory are measured with request-stage-aware aggregation.
- Confirm DGX uses the same vLLM major/minor version as your source env for best compatibility.
# vllm_bench_test
