# Benchmark Results — Embedding Throughput on Trainium1 (trn1.2xlarge)

**Date:** 2026-05-23  
**Region:** us-east-1  
**Instance:** ml.trn1.2xlarge (1 Trainium1 chip, 2 NeuronCores, 32 GB HBM)  
**Stack:** embedding-bench-trn  
**Dataset:** 100,000 synthetic passages (~60 words avg, seeded random)

## Hardware Specs

| Resource | Value |
|----------|-------|
| Trainium1 chips | 1 |
| NeuronCores | 2 |
| HBM per core | 16 GB |
| Total HBM | 32 GB |
| vCPUs | 8 |
| System RAM | 32 GB |

## Models Tested

| Model | Params | Output Dim | Tensor Parallel | Batch Size | Compile Status | Serve Status |
|-------|--------|-----------|-----------------|------------|---------------|--------------|
| Qwen/Qwen3-Embedding-0.6B | 0.6B | 1024 | 1 | 1 | ✅ (1.79 GB) | ✅ |
| Qwen/Qwen3-Embedding-0.6B | 0.6B | 1024 | 1 | 4 | ✅ (1.79 GB) | ✅ |
| Qwen/Qwen3-Embedding-4B | 4B | 3584 | 2 | 1 | ✅ (8.86 GB) | ❌ Allocation Failure |
| Qwen/Qwen3-Embedding-4B | 4B | 3584 | 2 | 1 (seq=128) | ✅ (8.82 GB) | ❌ Allocation Failure |
| Qwen/Qwen3-Embedding-4B | 4B | 3584 | 2 | 4 | ❌ OOM | — |
| Qwen/Qwen3-Embedding-8B | 8B | 4096 | 2 | 1 | ❌ OOM | — |

## Results — Qwen3-Embedding-0.6B

### Latency (sequential requests, n=100)

| Config | Cold Start | p50 | p95 | p99 | Mean |
|--------|-----------|-----|-----|-----|------|
| bs=1, seq_len=512 | 103 ms | 36.6 ms | 39.0 ms | 71.4 ms | 37.3 ms |
| bs=4, seq_len=512 | 189 ms | 465.6 ms | 471.2 ms | 482.6 ms | 466.9 ms |

### Throughput (sustained, 30s per level)

**batch_size=1:**

| Concurrency | Docs/sec | Requests/sec | Errors |
|-------------|----------|--------------|--------|
| 1 | 29.1 | 29.1 | 0 |
| 2 | 34.5 | 34.5 | 0 |
| 4 | 34.6 | 34.6 | 0 |
| 8 | 34.6 | 34.6 | 0 |

**batch_size=4:**

| Concurrency | Docs/sec | Requests/sec | Errors |
|-------------|----------|--------------|--------|
| 1 | 8.6 | 2.2 | 0 |
| 2 | 8.8 | 2.2 | 0 |
| 4 | 8.8 | 2.2 | 0 |
| 8 | 8.8 | 2.2 | 0 |

## Key Findings

1. **bs=1 is 4× faster than bs=4** — The model was compiled with `padding="max_length"` (512 tokens). With bs=4, all 4 inputs are padded to 512 tokens regardless of actual length, wasting compute on padding. With bs=1, only one input is padded.

2. **Saturates at concurrency=2** — The 0.6B model uses 1 NeuronCore (tp=1). With `SAGEMAKER_MODEL_SERVER_WORKERS=1`, there's only one model instance. The second NeuronCore is idle. Additional concurrency beyond 2 adds no throughput (requests queue server-side).

3. **Very tight latency distribution** — p95 is only 6% above p50 for bs=1. Neuron inference is deterministic (no dynamic shapes), giving predictable latency.

4. **4B model doesn't fit at inference time** — Compiles fine (8.86 GB weights sharded across 2 cores), but the Neuron runtime's `initialize` step (which allocates activation buffers) exceeds the 16 GB/core limit. A longer instance (trn1.32xlarge with 32 cores) or reduced sequence length is needed.

5. **Cold start is minimal** — 103ms for first inference after endpoint goes InService. The container startup + model load time (~6 min) dominates, but once loaded, first-inference penalty is negligible.

## Optimization Opportunities

- **Dynamic batching:** SageMaker doesn't natively batch across requests for custom containers. A custom serving stack (e.g., vLLM, TGI) could batch requests and amortize the padding overhead.
- **Shorter sequence length:** Compiling at seq_len=128 or 256 would dramatically reduce latency per request for typical passage-length inputs (~60 tokens).
- **Multi-worker:** With tp=1 and 2 NeuronCores available, running 2 model workers would double throughput to ~70 docs/sec.
- **4B at seq_len=128:** Reducing sequence length may allow the 4B model to fit at inference time (pending test).

## Cost

- Endpoint: $1.41/hr per ml.trn1.2xlarge
- At 35 docs/sec = 126,000 docs/hr → **$0.011 per 1000 embeddings** (bs=1)
- At 70 docs/sec (2 workers): **$0.0056 per 1000 embeddings**

## Reproduction

```bash
export AWS_PROFILE=<your-profile> STACK_NAME=embedding-bench-trn AWS_REGION=us-east-1

# Compile
python benchmark/compile_models.py --model 0.6B --batch-size 1

# Deploy
python benchmark/deploy_endpoint.py --model 0.6B --batch-size 1

# Benchmark
python benchmark/run_benchmark.py --endpoint qwen-0p6b-bs1-bench --batch-size 1 --concurrency 1,2,4,8
```
