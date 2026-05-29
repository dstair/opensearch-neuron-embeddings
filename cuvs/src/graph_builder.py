"""kNN graph builder: traces kernels once, runs them in a Python loop."""

import time
import torch
from .knn_kernel import KNNKernel, KNNMergeKernel


def _pad_to_multiple(n, multiple):
    return ((n + multiple - 1) // multiple) * multiple


def _trace_kernels(query_batch_size, db_chunk_size, dim, k, metric, dtype):
    import torch_neuronx

    knn = KNNKernel(k=k, metric=metric)
    merge = KNNMergeKernel(k=k)

    q = torch.randn(query_batch_size, dim, dtype=dtype)
    db = torch.randn(db_chunk_size, dim, dtype=dtype)
    q_norms = torch.randn(query_batch_size, 1, dtype=dtype)
    db_norms = torch.randn(1, db_chunk_size, dtype=dtype)
    best_d = torch.randn(query_batch_size, k, dtype=dtype)
    best_i = torch.zeros(query_batch_size, k, dtype=torch.int64)
    chunk_d = torch.randn(query_batch_size, k, dtype=dtype)
    chunk_i = torch.zeros(query_batch_size, k, dtype=torch.int64)

    print(f"  Tracing KNNKernel ({query_batch_size}x{dim}) x ({db_chunk_size}x{dim}) -> topk({k})...")
    t0 = time.time()
    knn_traced = torch_neuronx.trace(knn, (q, db, q_norms, db_norms))
    print(f"  KNNKernel traced in {time.time()-t0:.1f}s")

    print(f"  Tracing KNNMergeKernel...")
    t0 = time.time()
    merge_traced = torch_neuronx.trace(merge, (best_d, best_i, chunk_d, chunk_i))
    print(f"  KNNMergeKernel traced in {time.time()-t0:.1f}s")

    return knn_traced, merge_traced


def build_knn_graph(
    dataset: torch.Tensor,
    k: int = 64,
    metric: str = "l2",
    query_batch_size: int = 1024,
    db_chunk_size: int = 10_000,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    verbose: bool = True,
):
    """Build complete kNN graph. device='neuron' traces once then loops."""
    N, D = dataset.shape
    dataset = dataset.to(dtype=dtype)

    N_padded = _pad_to_multiple(_pad_to_multiple(N, db_chunk_size), query_batch_size)
    if N_padded > N:
        pad = torch.full((N_padded - N, D), 1e6, dtype=dtype)
        dataset_padded = torch.cat([dataset, pad], dim=0)
    else:
        dataset_padded = dataset

    n_db_chunks = N_padded // db_chunk_size
    n_q_batches = N_padded // query_batch_size

    if verbose:
        print(f"kNN graph: N={N}, D={D}, K={k}, padded={N_padded}")
        print(f"  {n_q_batches} query batches x {n_db_chunks} db chunks = {n_q_batches * n_db_chunks} kernel calls")

    all_norms = (dataset_padded * dataset_padded).sum(dim=1, keepdim=True) if metric == "l2" else None

    if device == "neuron":
        knn_fn, merge_fn = _trace_kernels(query_batch_size, db_chunk_size, D, k + 1, metric, dtype)
    else:
        knn_fn = KNNKernel(k=k + 1, metric=metric)
        merge_fn = KNNMergeKernel(k=k + 1)

    all_indices = torch.empty((N, k), dtype=torch.int64)
    all_distances = torch.empty((N, k), dtype=dtype)
    t_start = time.time()

    for q_batch_idx in range(n_q_batches):
        q_start = q_batch_idx * query_batch_size
        q_end = q_start + query_batch_size
        queries = dataset_padded[q_start:q_end]
        q_norms_batch = all_norms[q_start:q_end] if metric == "l2" else torch.zeros(query_batch_size, 1)

        best_dists = torch.full((query_batch_size, k + 1), float("inf"), dtype=dtype)
        best_indices = torch.zeros((query_batch_size, k + 1), dtype=torch.int64)

        for db_chunk_idx in range(n_db_chunks):
            db_start = db_chunk_idx * db_chunk_size
            db_chunk = dataset_padded[db_start:db_start + db_chunk_size]
            db_norms_chunk = all_norms[db_start:db_start + db_chunk_size].T if metric == "l2" else torch.zeros(1, db_chunk_size)

            chunk_dists, chunk_local_idx = knn_fn(queries, db_chunk, q_norms_batch, db_norms_chunk)
            chunk_global_idx = chunk_local_idx + db_start
            best_dists, best_indices = merge_fn(best_dists, best_indices, chunk_dists, chunk_global_idx)

        # Remove self-matches
        real_end = min(q_end, N)
        if q_start < N:
            count = real_end - q_start
            bi = best_indices[:count]
            bd = best_dists[:count]
            self_idx = torch.arange(q_start, real_end).unsqueeze(1)
            mask = bi != self_idx
            bd_masked = bd.clone()
            bd_masked[~mask] = float("inf")
            neg = -bd_masked
            _, reorder = torch.topk(neg, k, dim=1, largest=True)
            all_indices[q_start:real_end] = torch.gather(bi, 1, reorder)
            all_distances[q_start:real_end] = torch.gather(bd, 1, reorder)

        if verbose and (q_batch_idx + 1) % max(1, n_q_batches // 10) == 0:
            print(f"  [{(q_batch_idx+1)/n_q_batches*100:.0f}%] batch {q_batch_idx+1}/{n_q_batches}, {time.time()-t_start:.1f}s")

    if verbose:
        total = time.time() - t_start
        print(f"  Done: {total:.2f}s ({N/total:.0f} vectors/s)")

    return all_indices, all_distances
