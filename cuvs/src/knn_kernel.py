"""Traceable kNN distance + topk kernels for Neuron.

Compiled once via torch_neuronx.trace(), called repeatedly from Python loop.
"""

import torch
import torch.nn as nn


class KNNKernel(nn.Module):
    """Fixed-shape distance + topk kernel."""

    def __init__(self, k: int, metric: str = "l2"):
        super().__init__()
        self.k = k
        self.metric = metric

    def forward(self, queries, db_chunk, q_norms, db_norms):
        # queries: (B, D), db_chunk: (C, D), q_norms: (B, 1), db_norms: (1, C)
        if self.metric == "l2":
            dots = queries @ db_chunk.T
            dists = (q_norms + db_norms - 2.0 * dots).clamp(min=0.0)
        else:
            dists = -(queries @ db_chunk.T)
        neg_dists = -dists
        topk_neg, topk_idx = torch.topk(neg_dists, self.k, dim=1, largest=True)
        return -topk_neg, topk_idx


class KNNMergeKernel(nn.Module):
    """Merge two (B, K) candidate sets into best K."""

    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, best_dists, best_indices, chunk_dists, chunk_indices):
        merged_dists = torch.cat([best_dists, chunk_dists], dim=1)
        merged_indices = torch.cat([best_indices, chunk_indices], dim=1)
        neg = -merged_dists
        _, merge_idx = torch.topk(neg, self.k, dim=1, largest=True)
        return torch.gather(merged_dists, 1, merge_idx), torch.gather(merged_indices, 1, merge_idx)
