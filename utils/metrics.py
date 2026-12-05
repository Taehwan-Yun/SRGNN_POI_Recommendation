"""Top-K ranking metrics of next-POI recommendation (percent). Each test session has one true next item, so:

  Recall@K  share of sessions whose true next item is among the K highest-scored items (the SR-GNN paper's P@K; also
            called HR@K or Acc@K)
  MRR@K     mean reciprocal rank of the true next item, counted 0 when it is not in the top K
  NDCG@K    mean 1 / log2(rank + 1) of the true next item, counted 0 when it is not in the top K (the ideal DCG is 1). Like
            MRR it rewards a higher rank, with a gentler discount
K = 5, 10, 20 are the usual cutoffs in session-based recommendation (--topk).
"""
import math

import torch

METRICS = ("recall", "mrr", "ndcg")


def metric_names(ks):
    """result keys in the order summarize() returns them: recall@k for every k, then mrr@k, then ndcg@k"""
    return [f"{m}@{k}" for m in METRICS for k in ks]


def topk_hits(scores, targets, k):
    """scores [B, n_items] (column j = item id j + 1), targets [B] item ids -> rank of the target in the top k
    (1..k) or 0 when it is outside, as a [B] tensor"""
    top = scores.topk(k, dim=1)[1]                                   # [B, k] column indices
    hit = top == (targets - 1).unsqueeze(1)                          # [B, k]
    pos = hit.float().argmax(1) + 1
    return torch.where(hit.any(1), pos, torch.zeros_like(pos))


def summarize(ranks, ks):
    """[N] ranks from topk_hits with k = max(ks) -> {recall@k, mrr@k, ndcg@k for every k in ks} in percent (float64, so
    recall is exactly hits / N)"""
    ranks = ranks.double()
    out = {}
    for name in metric_names(ks):
        metric, k = name.split("@")
        hit = (ranks > 0) & (ranks <= int(k))
        if metric == "recall":
            value = hit.double()
        elif metric == "mrr":
            value = torch.where(hit, 1.0 / ranks.clamp(min=1), torch.zeros_like(ranks))
        else:
            value = torch.where(hit, math.log(2) / torch.log(ranks + 1), torch.zeros_like(ranks))
        out[name] = 100.0 * value.mean().item()
    return out
