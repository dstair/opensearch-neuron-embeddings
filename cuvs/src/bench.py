"""Benchmark: kNN graph build on CPU vs Neuron (traced).

Usage:
    python -m cuvs.src.bench --device cpu --n 10000
    python -m cuvs.src.bench --device neuron --n 10000
    python -m cuvs.src.bench --device neuron --n 100000 --dtype bf16
"""

import argparse
import time
import torch
from .graph_builder import build_knn_graph


def bench(device, n, d, k, query_batch_size, db_chunk_size, dtype_str="fp32"):
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float32
    print(f"Config: N={n}, D={d}, K={k}, device={device}, dtype={dtype_str}")
    data = torch.randn(n, d, dtype=dtype)

    t0 = time.time()
    neighbors, distances = build_knn_graph(
        data, k=k, device=device, dtype=dtype,
        query_batch_size=query_batch_size, db_chunk_size=db_chunk_size,
    )
    elapsed = time.time() - t0
    print(f"\nResults (includes compilation if neuron):")
    print(f"  Time: {elapsed:.2f}s | Throughput: {n/elapsed:.0f} vec/s")

    if device == "neuron":
        print(f"\n  [Cached run - no compilation]...")
        data2 = torch.randn(n, d, dtype=dtype)
        t0 = time.time()
        neighbors, distances = build_knn_graph(
            data2, k=k, device=device, dtype=dtype,
            query_batch_size=query_batch_size, db_chunk_size=db_chunk_size,
        )
        elapsed2 = time.time() - t0
        print(f"  Cached: {elapsed2:.2f}s | Throughput: {n/elapsed2:.0f} vec/s")
        print(f"  Compilation overhead: {elapsed - elapsed2:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "neuron"])
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--d", type=int, default=768)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--query-batch-size", type=int, default=1024)
    parser.add_argument("--db-chunk-size", type=int, default=10000)
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    args = parser.parse_args()
    bench(args.device, args.n, args.d, args.k, args.query_batch_size, args.db_chunk_size, args.dtype)
