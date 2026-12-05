"""Item-KNN: recommend the POIs most similar to the session's last POI (the Item-KNN baseline of Hidasi et al., ICLR 2016,
also a baseline of the SR-GNN paper). Comparison model without training: the similarities are counted once from the
training sessions when the model is built.

  sim(i, j) = co(i, j) / (n_i ** alpha * n_j ** (1 - alpha) + lambda)    (i != j; sim(i, i) = 0)
  co(i, j)  number of training sequences that contain both i and j, n_i number that contain i
  alpha 0.5 gives the cosine similarity of the items' sequence vectors; lambda shrinks the similarity of rarely visited
  POIs, whose few co-occurrences are mostly chance.

The training split holds (prefix, next item) pairs cut from the visiting sequences (data/README.md), so a sequence of
length n appears n - 1 times. The sequences are rebuilt by dropping every (prefix + next item) that is itself the prefix
of another pair, so each one is counted once. Items with the same similarity, e.g. those that never co-occur with the
last POI, are ordered by their number of training sequences (popularity).
"""
import numpy as np
import torch
from torch import nn


def training_sequences(split):
    """(sessions, targets) pairs -> the distinct visiting sequences they were cut from (list of tuples)"""
    sessions, targets = split
    full = {tuple(s) + (t,) for s, t in zip(sessions, targets)}
    prefixes = {tuple(s) for s in sessions}
    return sorted(f for f in full if f not in prefixes)


class ItemKNN(nn.Module):
    """Scores of an item = its similarity to the session's last item (+ a popularity tie-break below any similarity step).

    n_node  number of item ids including the padding id 0 (max item id + 1)
    train   training split (sessions, targets)
    """

    def __init__(self, n_node, train, lam=50.0, alpha=0.5):
        super().__init__()
        occ = np.zeros((n_node, n_node), dtype=np.float64)        # occ[i, j] = co(i, j), the diagonal = n_i
        for seq in training_sequences(train):
            items = np.unique(seq)
            occ[np.ix_(items, items)] += 1
        n = np.diag(occ).copy()
        sim = occ / (n[:, None] ** alpha * n[None, :] ** (1.0 - alpha) + lam + 1e-12)
        np.fill_diagonal(sim, 0.0)
        pop = n[1:] / max(n.max(), 1.0)                            # in [0, 1]
        self.register_buffer("sim", torch.as_tensor(sim[:, 1:], dtype=torch.float64))   # [n_node, n_node - 1]
        self.register_buffer("pop", torch.as_tensor(pop * 1e-9, dtype=torch.float64))   # [n_node - 1]

    def forward(self, seq, mask):
        """seq, mask [B, L] (models/gru4rec.py) -> scores [B, n_node - 1] (column j = item id j + 1)"""
        last = seq[torch.arange(mask.shape[0], device=mask.device), mask.sum(1) - 1]       # [B]
        return self.sim[last] + self.pop
