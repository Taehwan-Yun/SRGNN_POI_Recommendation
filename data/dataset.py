"""Session data: loading, the validation split, and the per-batch model inputs (with the session graphs of SR-GNN).

Files (data/README.md): train.pkl and test.pkl hold a pickled tuple (sessions, targets), where sessions is a list of
item-id lists (the visited POIs so far, ids from 1) and targets the next item id of each session. all_train_seq.pkl holds
the full training sequences before they were cut into (prefix, next item) pairs; training does not read it.
"""
import os
import pickle

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_split(data_dir, name):
    """<data_dir>/<name>.pkl -> (sessions, targets); data_dir relative to the repository root or absolute"""
    path = os.path.join(data_dir if os.path.isabs(data_dir) else os.path.join(ROOT, data_dir), f"{name}.pkl")
    with open(path, "rb") as f:
        sessions, targets = pickle.load(f)
    assert len(sessions) == len(targets), f"{path}: {len(sessions)} sessions but {len(targets)} targets"
    return list(sessions), list(targets)


def count_nodes(*splits):
    """number of item ids including the padding id 0: the largest id (sessions and targets) in the given splits + 1"""
    return 1 + max(max(max(max(s) for s in sessions), max(targets)) for sessions, targets in splits)


def split_validation(split, valid_portion, seed=0):
    """random (train, valid) split of a (sessions, targets) split, drawn from its own RandomState(seed);
    valid_portion 0 -> (split, None)"""
    if valid_portion == 0:
        return split, None
    sessions, targets = split
    assert 0 < valid_portion < 1, f"--valid_portion {valid_portion}: give a share in (0, 1), e.g. 0.1, or 0 (notebook protocol)"
    idx = np.random.RandomState(seed).permutation(len(sessions))
    n_train = int(np.round(len(sessions) * (1.0 - valid_portion)))
    assert 0 < n_train < len(sessions), (
        f"--valid_portion {valid_portion}: give a share in (0, 1), e.g. 0.1, that leaves sessions for both training and "
        f"validation ({len(sessions)} sessions)")
    pick = lambda ids: ([sessions[i] for i in ids], [targets[i] for i in ids])   # noqa: E731
    return pick(idx[:n_train]), pick(idx[n_train:])


class SessionData:
    """Sessions padded to a common length, served in batches of session graphs.

    batches(batch_size, rng) gives index arrays (in order, or shuffled with rng when one is given); batch(idx) builds the
    model inputs of those sessions, all as tensors on `device`: seq (the padded item ids), mask and targets, and with
    graph=True the session graphs of SR-GNN, items, A and alias (models/srgnn.py docstring).
    """

    def __init__(self, split):
        sessions, targets = split
        lens = [len(s) for s in sessions]
        len_max = max(lens)
        self.inputs = np.asarray([s + [0] * (len_max - n) for s, n in zip(sessions, lens)])
        self.mask = np.asarray([[1] * n + [0] * (len_max - n) for n in lens])
        self.targets = np.asarray(targets)

    def __len__(self):
        return len(self.targets)

    def batches(self, batch_size, rng=None):
        order = rng.permutation(len(self)) if rng is not None else np.arange(len(self))
        return [order[i:i + batch_size] for i in range(0, len(self), batch_size)]

    def batch(self, idx, device="cpu", graph=True):
        inputs, mask, targets = self.inputs[idx], self.mask[idx], self.targets[idx]
        as_tensor = lambda x, dtype: torch.as_tensor(np.asarray(x), dtype=dtype, device=device)   # noqa: E731
        out = dict(seq=as_tensor(inputs, torch.long), mask=as_tensor(mask, torch.long),
                   targets=as_tensor(targets, torch.long))
        if not graph:
            return out
        n_unique = max(len(np.unique(u)) for u in inputs)
        items, A, alias = [], [], []
        for u_input in inputs:
            node = np.unique(u_input)                       # sorted ids of the session; includes 0 when padded
            items.append(node.tolist() + [0] * (n_unique - len(node)))
            u_A = np.zeros((n_unique, n_unique))
            for i in range(len(u_input) - 1):
                if u_input[i + 1] == 0:
                    break
                u_A[np.searchsorted(node, u_input[i]), np.searchsorted(node, u_input[i + 1])] = 1
            sum_in = u_A.sum(0)
            sum_in[sum_in == 0] = 1
            sum_out = u_A.sum(1)
            sum_out[sum_out == 0] = 1
            A.append(np.concatenate([u_A / sum_in, u_A.T / sum_out]).T)
            alias.append(np.searchsorted(node, u_input))
        return dict(out, items=as_tensor(items, torch.long), A=as_tensor(A, torch.float32),
                    alias=as_tensor(alias, torch.long))
