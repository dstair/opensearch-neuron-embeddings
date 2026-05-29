# Embedding Throughput Benchmark — Trainium1 (trn1.2xlarge)

## Models Under Test

| Model | Dim | TP | Batch Sizes | Endpoint Names |
|-------|-----|----|----|------|
| Qwen/Qwen3-Embedding-0.6B | 1024 | 1 | 1, 4 | `qwen-0p6b-bs1-bench`, `qwen-0p6b-bs4-bench` |
| Qwen/Qwen3-Embedding-8B | 8B | 4096 | 2 | 1, 4 | `qwen-8b-bs1-bench`, `qwen-8b-bs4-bench` |

## Dataset

**MS MARCO Passage Corpus** — 100k random passages (seeded), ~60 tokens avg.

## Metrics

- Cold-start latency (first request after InService)
- Single-request latency: p50/p95/p99 (ms)
- Throughput at concurrency 1, 2, 4, 8, 16 (docs/sec)
- Batch efficiency: bs=4 vs bs=1 ratio

## Execution (quota=2 endpoints)

1. Deploy stack `embedding-bench-trn`
2. Compile all 4 variants (parallel training jobs)
3. Round 1: Deploy + bench 0.6B-bs1 and 0.6B-bs4
4. Round 2: Deploy + bench 8B-bs1 and 8B-bs4
5. Results → `BENCHMARK_RESULTS.md`

## Cost: ~$10
