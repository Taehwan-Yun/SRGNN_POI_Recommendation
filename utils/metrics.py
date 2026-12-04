"""Top-K ranking metrics of next-POI recommendation (percent, as in the SR-GNN paper).

  Recall@K  share of test sessions whose true next item is among the K highest-scored items (the paper's P@K / HR@K)
  MRR@K     mean reciprocal rank of the true next item, counted 0 when it is not in the top K
"""
import torch


def topk_hits(scores, targets, k):
    """scores [B, n_items] (column j = item id j + 1), targets [B] item ids -> rank of the target in the top k
    (1..k) or 0 when it is outside, as a [B] tensor"""
    top = scores.topk(k, dim=1)[1]                                   # [B, k] column indices
    hit = top == (targets - 1).unsqueeze(1)                          # [B, k]
    pos = hit.float().argmax(1) + 1
    return torch.where(hit.any(1), pos, torch.zeros_like(pos))


def summarize(ranks, k):
    """[N] ranks from topk_hits -> {recall@k, mrr@k} in percent (float64, so recall is exactly hits / N)"""
    ranks = ranks.double()
    rr = torch.where(ranks > 0, 1.0 / ranks.clamp(min=1), torch.zeros_like(ranks))
    return {f"recall@{k}": 100.0 * (ranks > 0).double().mean().item(), f"mrr@{k}": 100.0 * rr.mean().item()}
