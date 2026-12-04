"""SR-GNN: session-based recommendation with a gated graph neural network (Wu et al., AAAI 2019).

Ported from the reference PyTorch code (CRIPAC-DIG/SR-GNN, pytorch_code/model.py). The computation is unchanged; the
optimiser and learning-rate scheduler moved out of the model into exp/exp_recommendation.py.

Shapes (B = batch, L = padded session length, U = padded number of unique items in a session, D = hidden_size):
  items  [B, U]       item ids of each session graph's nodes (0 = padding)
  A      [B, U, 2U]   normalised incoming | outgoing adjacency of each session graph
  alias  [B, L]       position of each session step among the session's nodes
  mask   [B, L]       1 = real step, 0 = padding
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


class GNN(nn.Module):
    """Gated graph layer: `step` rounds of message passing over the session graph, each a GRU-style update."""

    def __init__(self, hidden_size, step=1):
        super().__init__()
        self.step = step
        self.hidden_size = hidden_size
        self.input_size = hidden_size * 2
        self.gate_size = 3 * hidden_size
        self.w_ih = nn.Parameter(torch.Tensor(self.gate_size, self.input_size))
        self.w_hh = nn.Parameter(torch.Tensor(self.gate_size, self.hidden_size))
        self.b_ih = nn.Parameter(torch.Tensor(self.gate_size))
        self.b_hh = nn.Parameter(torch.Tensor(self.gate_size))
        self.b_iah = nn.Parameter(torch.Tensor(self.hidden_size))
        self.b_oah = nn.Parameter(torch.Tensor(self.hidden_size))
        self.linear_edge_in = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.linear_edge_out = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        # Never used in forward (as in the reference code), so it keeps its initial values. Kept on purpose: every layer
        # draws from the torch RNG when it is built, before reset_parameters() redraws all weights, so removing it would
        # change the initial weights of every seed: a seed would no longer give the reference code's initial weights, and
        # every result in README (including which seeds stall) would move.
        self.linear_edge_f = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

    def cell(self, A, hidden):
        n = A.shape[1]
        input_in = torch.matmul(A[:, :, :n], self.linear_edge_in(hidden)) + self.b_iah
        input_out = torch.matmul(A[:, :, n:2 * n], self.linear_edge_out(hidden)) + self.b_oah
        inputs = torch.cat([input_in, input_out], 2)
        gi = F.linear(inputs, self.w_ih, self.b_ih)
        gh = F.linear(hidden, self.w_hh, self.b_hh)
        i_r, i_i, i_n = gi.chunk(3, 2)
        h_r, h_i, h_n = gh.chunk(3, 2)
        resetgate = torch.sigmoid(i_r + h_r)
        inputgate = torch.sigmoid(i_i + h_i)
        newgate = torch.tanh(i_n + resetgate * h_n)
        return newgate + inputgate * (hidden - newgate)

    def forward(self, A, hidden):
        for _ in range(self.step):
            hidden = self.cell(A, hidden)
        return hidden


class SRGNN(nn.Module):
    """Item embedding -> gated GNN over the session graph -> attention readout -> a score for every item.

    n_node     number of item ids including the padding id 0 (max item id + 1)
    nonhybrid  True = session embedding from the attention readout only; False = the readout concatenated with the GNN
               output at the session's last position (ht) and projected by linear_transform (the "hybrid" embedding of
               the paper)
    The defaults are the original notebook's sizes, as in utils/args.py.
    """

    def __init__(self, n_node, hidden_size=80, step=1, nonhybrid=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.nonhybrid = nonhybrid
        self.embedding = nn.Embedding(n_node, hidden_size)
        self.gnn = GNN(hidden_size, step=step)
        self.linear_one = nn.Linear(hidden_size, hidden_size, bias=True)
        self.linear_two = nn.Linear(hidden_size, hidden_size, bias=True)
        self.linear_three = nn.Linear(hidden_size, 1, bias=False)
        self.linear_transform = nn.Linear(hidden_size * 2, hidden_size, bias=True)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def compute_scores(self, seq_hidden, mask):
        """seq_hidden [B, L, D], mask [B, L] -> scores [B, n_node - 1] (column j = item id j + 1)"""
        ht = seq_hidden[torch.arange(mask.shape[0], device=mask.device), mask.sum(1) - 1]   # last real step [B, D]
        q1 = self.linear_one(ht).unsqueeze(1)                                               # [B, 1, D]
        q2 = self.linear_two(seq_hidden)                                                    # [B, L, D]
        alpha = self.linear_three(torch.sigmoid(q1 + q2))                                   # [B, L, 1]
        a = torch.sum(alpha * seq_hidden * mask.unsqueeze(-1).float(), 1)                   # [B, D]
        if not self.nonhybrid:
            a = self.linear_transform(torch.cat([a, ht], 1))
        return torch.matmul(a, self.embedding.weight[1:].transpose(1, 0))

    def forward(self, items, A, alias, mask):
        hidden = self.gnn(A, self.embedding(items))                                         # [B, U, D]
        seq_hidden = torch.gather(hidden, 1, alias.unsqueeze(-1).expand(-1, -1, hidden.shape[2]))   # [B, L, D]
        return self.compute_scores(seq_hidden, mask)
