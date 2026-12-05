"""BPR-MF: matrix-factorisation collaborative filtering trained with the BPR ranking loss (Rendle et al., UAI 2009), a
baseline of the GRU4Rec and SR-GNN papers. Comparison model.

Collaborative filtering factorises the user-item matrix into user and item vectors. The sessions here have no user id
and every test session is new, so, as in the session-based use of BPR-MF (Hidasi et al., ICLR 2016), a session's user
vector is built from its items: the mean of the vectors of the POIs visited so far (the visiting order is ignored). A
POI's score is the user vector times the POI's item vector plus its bias. Items have one vector for describing a session
and another for being recommended (asymmetric factorisation), so a POI is not favoured just for being in the session.

Training uses the same (session, next POI) pairs, batches and optimiser as the other models (exp/exp_recommendation.py),
with the BPR loss in place of cross-entropy: -log sigmoid(score of the next POI - score of another POI), averaged over
all the other POIs (the exact objective rather than one sampled negative, so no sampling randomness).

Shapes (B = batch, L = padded session length, D = hidden_size): seq, mask [B, L] as in models/gru4rec.py.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


class BPRMF(nn.Module):
    """Session user vector (mean of the session's item vectors) . item vector + item bias -> a score for every item.

    n_node  number of item ids including the padding id 0 (max item id + 1)
    """

    def __init__(self, n_node, hidden_size=80):
        super().__init__()
        self.hidden_size = hidden_size
        self.user_item = nn.Embedding(n_node, hidden_size)        # item vectors that make up a session's user vector
        self.item = nn.Embedding(n_node, hidden_size)             # item vectors of the recommended items
        self.bias = nn.Parameter(torch.zeros(n_node))
        self.reset_parameters()

    def reset_parameters(self):
        """uniform(-1/sqrt(D), 1/sqrt(D)) for the vectors (the initialisation of SR-GNN), zero biases"""
        stdv = 1.0 / math.sqrt(self.hidden_size)
        self.user_item.weight.data.uniform_(-stdv, stdv)
        self.item.weight.data.uniform_(-stdv, stdv)
        self.bias.data.zero_()

    def forward(self, seq, mask):
        """-> scores [B, n_node - 1] (column j = item id j + 1)"""
        m = mask.unsqueeze(-1).float()
        user = (self.user_item(seq) * m).sum(1) / m.sum(1)                                  # [B, D]
        return torch.matmul(user, self.item.weight[1:].transpose(1, 0)) + self.bias[1:]

    @staticmethod
    def loss(scores, target_cols):
        """BPR loss of scores [B, n_items] against the true columns [B]: mean over the batch and over every other item
        of -log sigmoid(score of the true item - score of the other item)"""
        pos = scores.gather(1, target_cols.unsqueeze(1))                                     # [B, 1]
        other = torch.ones_like(scores, dtype=torch.bool).scatter_(1, target_cols.unsqueeze(1), False)
        return F.softplus(scores - pos)[other].mean()                                        # -log sigmoid(pos - s)
