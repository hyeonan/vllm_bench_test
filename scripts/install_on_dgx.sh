#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/install_on_dgx.sh [BENCH_DIR]
# Example:
#   bash scripts/install_on_dgx.sh ~/vllm_qwen35_sharegpt4o

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BENCH_DIR="${1:-$HOME/vllm_qwen35_sharegpt4o}"

if ! command -v python >/dev/null 2>&1; then
  echo "[ERROR] python not found in PATH. Activate your vllm conda env first." >&2
  exit 1
fi

# Find installed vLLM package directory in current Python env.
VLLM_PKG_DIR="$(python - <<'PY'
import inspect
import os
import vllm
print(os.path.dirname(inspect.getfile(vllm)))
PY
)"

if [[ -z "$VLLM_PKG_DIR" || ! -d "$VLLM_PKG_DIR" ]]; then
  echo "[ERROR] Could not resolve vLLM package path. Is vLLM installed in this env?" >&2
  exit 1
fi

TARGET_PERF="$VLLM_PKG_DIR/v1/metrics/perf.py"
SOURCE_PERF="$ROOT_DIR/files/perf.py"
SOURCE_BENCH="$ROOT_DIR/files/benchmark_qwen_thinking_reasoning_aware.py"

if [[ ! -f "$SOURCE_PERF" || ! -f "$SOURCE_BENCH" ]]; then
  echo "[ERROR] Source files not found in bundle: $ROOT_DIR/files" >&2
  exit 1
fi

if [[ ! -f "$TARGET_PERF" ]]; then
  echo "[ERROR] Target perf.py not found: $TARGET_PERF" >&2
  exit 1
fi

mkdir -p "$BENCH_DIR"
cp "$SOURCE_BENCH" "$BENCH_DIR/benchmark_qwen_thinking_reasoning_aware.py"

BACKUP="$TARGET_PERF.bak.$(date +%Y%m%d_%H%M%S)"
cp "$TARGET_PERF" "$BACKUP"
cp "$SOURCE_PERF" "$TARGET_PERF"

cat <<MSG
[OK] Installed benchmark script:
  $BENCH_DIR/benchmark_qwen_thinking_reasoning_aware.py

[OK] Patched vLLM perf.py:
  $TARGET_PERF
[OK] Backup saved:
  $BACKUP

If needed, rollback with:
  cp "$BACKUP" "$TARGET_PERF"
MSG
