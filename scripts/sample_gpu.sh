#!/usr/bin/env bash
# Sample GPU utilization and VRAM usage via rocm-smi while a benchmark runs.
# Usage: bash scripts/sample_gpu.sh [interval_seconds] [output_csv]
set -euo pipefail

INTERVAL="${1:-2}"
OUT="${2:-results/gpu_samples.csv}"

if ! command -v rocm-smi >/dev/null 2>&1; then
  echo "rocm-smi not found. This script is meant to run on a ROCm host." >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")"
echo "timestamp,gpu_use_pct,vram_used_mb,temp_c" > "$OUT"
echo "Sampling every ${INTERVAL}s -> $OUT (Ctrl-C to stop)"

while true; do
  TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  # rocm-smi --showuse --showmemuse --showtemp emits parseable lines;
  # we pull the first GPU's figures with a tolerant grep/awk pass.
  USE=$(rocm-smi --showuse  2>/dev/null | grep -oE 'GPU use \(%\): *[0-9]+' | grep -oE '[0-9]+$' | head -1)
  MEM=$(rocm-smi --showmemuse 2>/dev/null | grep -oE '[0-9]+ *MB' | grep -oE '[0-9]+' | head -1)
  TMP=$(rocm-smi --showtemp 2>/dev/null | grep -oE '[0-9]+\.[0-9]+c' | grep -oE '[0-9]+\.[0-9]+' | head -1)
  echo "${TS},${USE:-NA},${MEM:-NA},${TMP:-NA}" >> "$OUT"
  sleep "$INTERVAL"
done
