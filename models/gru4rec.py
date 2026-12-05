"""GRU4Rec: session-based recommendation with a recurrent neural network (Hidasi et al., ICLR 2016). Comparison model.

The session's POIs are embedded and read in order by a GRU; the hidden state after the last visited POI scores every
item by a dot product with the item embeddings. It is trained like SR-GNN (cross-entropy over all items, the same
batches and optimiser, exp/exp_recommendation.py), the usual form of GRU4Rec in session-based recommendation
comparisons; the original paper used session-parallel mini-batches and a pairwise ranking loss instead.

Shapes (B = batch, L = padded session length, D = hidden_size):
  seq   [B, L]   item ids of the session in visiting order, padded with 0 at the end
  mask  [B, L]   1 = real step, 0 = padding
"""
import math

import torch
from torch import nn


class GRU4Rec(nn.Module):
    """Item embedding -> GRU over the session -> state at the last real step -> a score for every item.

    n_node      number of item ids including the padding id 0 (max item id + 1)
    num_layers  GRU layers; dropout is applied to the input embeddings (and between GRU layers when there are several)
    """

    def __init__(self, n_node, hidden_size=80, num_layers=1, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(n_node, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.reset_parameters()

    def reset_parameters(self):
        """uniform(-1/sqrt(D), 1/sqrt(D)) for every weight, the initialisation of SR-GNN"""
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def forward(self, seq, mask):
        """-> scores [B, n_node - 1] (column j = item id j + 1)"""
        out, _ = self.gru(self.dropout(self.embedding(seq)))                               # [B, L, D]
        # padding comes after the last real step, so the state there has not read any padding
        ht = out[torch.arange(mask.shape[0], device=mask.device), mask.sum(1) - 1]         # [B, D]
        return torch.matmul(ht, self.embedding.weight[1:].transpose(1, 0))
