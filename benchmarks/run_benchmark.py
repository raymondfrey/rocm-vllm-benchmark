#!/usr/bin/env python3
"""
Benchmark LLM inference throughput and latency against a vLLM OpenAI-compatible
server (typically running on an AMD ROCm GPU such as the MI300X).

Pure stdlib + requests. Talks HTTP, so it works against a local vLLM server or a
remote endpoint.

Usage:
    python run_benchmark.py --base-url http://localhost:8000 \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --concurrency 16 --requests 200
"""
import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install requests")

PROMPT = (
    "Explain the memory bandwidth advantages of HBM3 over GDDR6 for large "
    "language model inference, in about three sentences."
)


def one_request(base_url, model, max_tokens, api_key):
    """Fire a single streaming completion, measure TTFT and total latency."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
    }
    start = time.perf_counter()
    ttft = None
    tokens = 0
    try:
        with requests.post(url, headers=headers, json=payload,
                           stream=True, timeout=120) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = line.decode("utf-8").removeprefix("data: ").strip()
                if chunk == "[DONE]":
                    break
                if ttft is None:
                    ttft = time.perf_counter() - start
                try:
                    data = json.loads(chunk)
                    delta = data["choices"][0]["delta"].get("content")
                    if delta:
                        tokens += 1
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
    except requests.RequestException as e:
        return {"ok": False, "error": str(e)}
    total = time.perf_counter() - start
    return {
        "ok": True,
        "ttft": ttft if ttft is not None else total,
        "total": total,
        "tokens": tokens,
    }


def percentile(values, pct):
    if not values:
        return 0.0
    values = sorted(values)
    k = (len(values) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(values) - 1)
    return values[f] + (values[c] - values[f]) * (k - f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    api_key = os.environ.get("VLLM_API_KEY", "")

    print(f"Benchmarking {args.model} @ {args.base_url}")
    print(f"  concurrency={args.concurrency} requests={args.requests} "
          f"max_tokens={args.max_tokens}\n")

    results = []
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(one_request, args.base_url, args.model,
                        args.max_tokens, api_key)
            for _ in range(args.requests)
        ]
        done = 0
        for fut in as_completed(futures):
            results.append(fut.result())
            done += 1
            if done % max(1, args.requests // 10) == 0:
                print(f"  ...{done}/{args.requests}")
    wall = time.perf_counter() - wall_start

    ok = [r for r in results if r["ok"]]
    failed = len(results) - len(ok)
    if not ok:
        sys.exit("All requests failed. Is the vLLM server up?")

    ttfts = [r["ttft"] for r in ok]
    totals = [r["total"] for r in ok]
    total_tokens = sum(r["tokens"] for r in ok)

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "concurrency": args.concurrency,
        "requests": args.requests,
        "failed": failed,
        "wall_seconds": round(wall, 3),
        "throughput_tok_s": round(total_tokens / wall, 2),
        "ttft_p50": round(percentile(ttfts, 50), 4),
        "ttft_p99": round(percentile(ttfts, 99), 4),
        "latency_p50": round(percentile(totals, 50), 4),
        "latency_p90": round(percentile(totals, 90), 4),
        "latency_p99": round(percentile(totals, 99), 4),
        "latency_mean": round(statistics.mean(totals), 4),
    }

    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k:>18}: {v}")

    os.makedirs(args.out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.out_dir, f"bench_{stamp}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
