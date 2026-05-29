#!/usr/bin/env python3
"""Run throughput benchmark against a SageMaker embedding endpoint.

Usage:
    AWS_PROFILE=<your-profile> python benchmark/run_benchmark.py --endpoint qwen-0p6b-bs1-bench --num-docs 100000
    AWS_PROFILE=<your-profile> python benchmark/run_benchmark.py --endpoint qwen-8b-bs4-bench --batch-size 4 --concurrency 1,2,4,8,16

Results are appended to benchmark/results/<endpoint_name>.json
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from _common import REGION, banner, boto_session

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATA_CACHE = Path(__file__).resolve().parent / "data" / "msmarco_100k.json"


def load_dataset(num_docs: int) -> list:
    """Load MS MARCO passages. Downloads and caches on first run."""
    if DATA_CACHE.exists():
        with open(DATA_CACHE) as f:
            passages = json.load(f)
        if len(passages) >= num_docs:
            return passages[:num_docs]

    banner("Downloading MS MARCO passages")
    DATA_CACHE.parent.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset as hf_load
        ds = hf_load("Tevatron/msmarco-passage-corpus", split="train", streaming=True)
        passages = []
        for i, row in enumerate(ds):
            if i >= 100_000:
                break
            passages.append(row["text"] if "text" in row else row.get("passage", row.get("contents", "")))
    except ImportError:
        # Fallback: use a simple HTTP download of a public passage file
        import urllib.request
        url = "https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz"
        print("  datasets library not available, using urllib fallback...")
        print("  For best results: pip install datasets")
        # Generate synthetic passages as absolute fallback
        print("  Generating synthetic benchmark passages instead")
        random.seed(42)
        words = "the quick brown fox jumps over lazy dog and cat sat on mat with hat bat rat".split()
        passages = [" ".join(random.choices(words, k=random.randint(40, 80))) for _ in range(100_000)]

    random.seed(42)
    random.shuffle(passages)
    passages = passages[:100_000]

    with open(DATA_CACHE, "w") as f:
        json.dump(passages, f)
    print(f"  Cached {len(passages)} passages to {DATA_CACHE}")
    return passages[:num_docs]


def invoke_single(rt, endpoint: str, texts: list) -> float:
    """Send one request, return latency in ms."""
    payload = json.dumps({"inputs": texts})
    t0 = time.perf_counter()
    resp = rt.invoke_endpoint(EndpointName=endpoint, ContentType="application/json", Body=payload)
    resp["Body"].read()  # consume response
    return (time.perf_counter() - t0) * 1000


def run_latency_test(rt, endpoint: str, passages: list, batch_size: int, n: int = 200) -> dict:
    """Sequential requests, measure latency distribution."""
    banner(f"Latency test (n={n}, bs={batch_size})")
    latencies = []
    for i in range(n):
        batch = passages[i * batch_size:(i + 1) * batch_size]
        if not batch:
            break
        latencies.append(invoke_single(rt, endpoint, batch))
    return {
        "n_requests": len(latencies),
        "batch_size": batch_size,
        "p50_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(sorted(latencies)[int(len(latencies) * 0.95)], 2),
        "p99_ms": round(sorted(latencies)[int(len(latencies) * 0.99)], 2),
        "mean_ms": round(statistics.mean(latencies), 2),
        "docs_per_sec": round(batch_size * 1000 / statistics.mean(latencies), 2),
    }


def run_throughput_test(rt_factory, endpoint: str, passages: list,
                        batch_size: int, concurrency: int, duration_sec: int = 60) -> dict:
    """Concurrent workers for fixed duration, measure aggregate throughput."""
    banner(f"Throughput test (concurrency={concurrency}, bs={batch_size}, duration={duration_sec}s)")
    total_docs = 0
    total_requests = 0
    errors = 0
    start = time.perf_counter()
    stop_at = start + duration_sec
    idx = [0]  # mutable counter

    def worker():
        nonlocal total_docs, total_requests, errors
        rt = rt_factory()
        while time.perf_counter() < stop_at:
            i = idx[0]
            idx[0] += batch_size
            batch = passages[i % len(passages):(i % len(passages)) + batch_size]
            if len(batch) < batch_size:
                batch = passages[:batch_size]
            try:
                invoke_single(rt, endpoint, batch)
                total_docs += batch_size
                total_requests += 1
            except Exception:
                errors += 1

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker) for _ in range(concurrency)]
        for f in futures:
            f.result()

    elapsed = time.perf_counter() - start
    docs_per_sec = total_docs / elapsed
    print(f"  {total_docs} docs in {elapsed:.1f}s = {docs_per_sec:.1f} docs/sec ({errors} errors)")
    return {
        "concurrency": concurrency,
        "batch_size": batch_size,
        "duration_sec": round(elapsed, 1),
        "total_docs": total_docs,
        "total_requests": total_requests,
        "errors": errors,
        "docs_per_sec": round(docs_per_sec, 2),
        "requests_per_sec": round(total_requests / elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-docs", type=int, default=100_000)
    parser.add_argument("--concurrency", default="1,2,4,8,16",
                        help="Comma-separated concurrency levels")
    parser.add_argument("--duration", type=int, default=60,
                        help="Seconds per concurrency level")
    parser.add_argument("--latency-requests", type=int, default=200)
    args = parser.parse_args()

    concurrency_levels = [int(x) for x in args.concurrency.split(",")]
    passages = load_dataset(args.num_docs)
    print(f"Loaded {len(passages)} passages (avg {sum(len(p.split()) for p in passages[:1000])/1000:.0f} words)")

    def rt_factory():
        return boto_session().client("sagemaker-runtime")

    rt = rt_factory()

    # Cold start
    banner("Cold-start test")
    cold_ms = invoke_single(rt, args.endpoint, [passages[0]])
    print(f"  Cold-start latency: {cold_ms:.1f} ms")

    # Latency
    latency = run_latency_test(rt, args.endpoint, passages, args.batch_size, args.latency_requests)
    print(f"  p50={latency['p50_ms']}ms  p95={latency['p95_ms']}ms  p99={latency['p99_ms']}ms")
    print(f"  Sequential throughput: {latency['docs_per_sec']} docs/sec")

    # Throughput at various concurrency levels
    throughput_results = []
    for c in concurrency_levels:
        result = run_throughput_test(rt_factory, args.endpoint, passages, args.batch_size, c, args.duration)
        throughput_results.append(result)

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = {
        "endpoint": args.endpoint,
        "batch_size": args.batch_size,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_passages": len(passages),
        "cold_start_ms": round(cold_ms, 2),
        "latency": latency,
        "throughput": throughput_results,
    }
    out_path = RESULTS_DIR / f"{args.endpoint}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    banner(f"Results saved to {out_path}")

    # Print summary table
    banner("Summary")
    print(f"{'Concurrency':<12} {'Docs/sec':<10} {'Req/sec':<10} {'Errors'}")
    print("-" * 44)
    for r in throughput_results:
        print(f"{r['concurrency']:<12} {r['docs_per_sec']:<10} {r['requests_per_sec']:<10} {r['errors']}")


if __name__ == "__main__":
    main()
