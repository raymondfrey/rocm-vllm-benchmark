#!/usr/bin/env bash
# Launch a vLLM OpenAI-compatible server on a ROCm GPU.
# Usage: bash scripts/serve_vllm.sh <model> [tensor_parallel_size]
set -euo pipefail

MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
TP="${2:-1}"
PORT="${PORT:-8000}"

echo "Starting vLLM server"
echo "  model = $MODEL"
echo "  tensor-parallel = $TP"
echo "  port = $PORT"

# On ROCm, vLLM uses the HIP backend automatically when built with ROCm support.
# HIP_VISIBLE_DEVICES controls which GPUs are exposed (ROCm equivalent of CUDA_VISIBLE_DEVICES).
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --tensor-parallel-size "$TP" \
  --port "$PORT" \
  --dtype auto \
  --gpu-memory-utilization 0.90
