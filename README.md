# rocm-vllm-benchmark

A small toolkit for benchmarking LLM inference throughput and latency on AMD GPUs
(MI300X / MI250) using [vLLM](https://github.com/vllm-project/vllm) on the ROCm stack.

I built this while evaluating ROCm as a deployment target for serving open-weight
models. The goal is to get apples-to-apples numbers — tokens/sec, time-to-first-token,
and p50/p99 latency — without hand-waving, so I can decide whether MI300X is worth it
for my inference pipeline.

## What it measures

- **Throughput** — output tokens/sec under configurable concurrency
- **TTFT** — time to first token (streaming)
- **Latency percentiles** — p50 / p90 / p99 end-to-end
- **GPU utilization** — sampled via `rocm-smi` during the run

## Requirements

- AMD GPU with ROCm 6.x (tested target: MI300X)
- Python 3.10+
- vLLM with ROCm support

```bash
# On a ROCm host (e.g. an AMD MI300X droplet):
pip install -r requirements.txt
```

The benchmark client itself only needs `requests` — it talks to a vLLM OpenAI-compatible
server over HTTP, so you can also point it at a remote endpoint.

## Quick start

1. Start a vLLM server on your ROCm box:

```bash
bash scripts/serve_vllm.sh meta-llama/Llama-3.1-8B-Instruct
```

2. Run the benchmark against it:

```bash
python benchmarks/run_benchmark.py \
  --base-url http://localhost:8000 \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --concurrency 16 \
  --requests 200
```

3. Results land in `results/` as JSON + a printed summary.

## Why ROCm

CUDA is the default everyone reaches for, but MI300X has 192GB of HBM3 per GPU —
enough to hold a 70B model in a single card without tensor-parallel overhead. This
repo is my attempt to measure whether the ROCm software path is mature enough to make
that hardware advantage real for production serving.

## Layout

```
benchmarks/   benchmark client + load driver
scripts/      helpers for launching vLLM and sampling GPU stats
results/      output JSON (gitignored except samples)
```

## License

MIT
