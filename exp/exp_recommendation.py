"""Training, validation and test loop of one run of SR-GNN or a comparison model (called by run.py).

Evaluation protocol (--valid_portion):
  > 0  (default 0.1) a random share of the training sessions is held out. Each epoch is scored on it, the epoch with
       the best --select_metric is kept (checkpoint.pth), and the test set is scored once with that checkpoint.
  = 0  the protocol of the original notebook (code/main.ipynb, removed in the restructuring; see the git history): no
       validation set, the test set is scored every epoch and the best value of each metric is reported, possibly from
       different epochs (ties go to the later epoch), and patience counts the epochs without any best of Recall@K or MRR@K
       (the largest K) in total, as the notebook did. The test set then also picks the epoch, so the numbers are optimistic in principle; use it only to
       compare with the notebook, which set no seed (its saved numbers are one unseeded run).

Models (models/__init__.py): SRGNN, GRU4Rec and BPRMF are trained by the loop below (cross-entropy over all items; BPRMF
with its BPR loss). ItemKNN has no weights to train: it is built from the training split (the same sessions the other
models train on), scored once on the validation set (reported only) and once on the test set; its epoch is 0.

Metrics (utils/metrics.py): Recall@K, MRR@K and NDCG@K for every K of --topk; --select_metric is taken at the largest K.

Epochs count from 1. Learning rate: Adam with step decay, lr of epoch e = lr * lr_dc ** (e // lr_dc_step), the schedule
of the notebook, which stepped the scheduler at the start of every epoch. The defaults (utils/args.py) give 0.007 in epochs
1-2, then x0.5 from epoch 3, 6, ...; the notebook used 0.001, then x0.1 (--lr 0.001 --lr_dc 0.1). SRGNN and GRU4Rec
take their own values from config/models/<model>.yaml (SRGNN: 0.015, x0.5 every 3 epochs, with batch size 64).

Run folder <output_dir>/<exp_name>/<model>/run_<seed>/:
  config.json     every argument, plus n_node, the split sizes and the device
  training.csv    epoch, lr, train_loss (mean batch loss), the per-epoch metrics, epoch_time_s (ItemKNN: one row, epoch 0)
  checkpoint.pth  weights of the chosen epoch (state_dict)
  metrics.json    model, exp_name, seed, protocol, the final metrics and epochs, written last: a folder that holds it is
                  a finished run
Experiment folder <output_dir>/<exp_name>/: summary.csv of its finished runs (utils/results.py), rebuilt after every run.
"""
import csv
import os
import time

import numpy as np
import torch
from torch import nn

from data.dataset import SessionData, count_nodes, load_split, split_validation
from models import INPUTS, build_model
from utils.metrics import metric_names, summarize, topk_hits
from utils.results import save_summary, write_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_folder(args):
    out = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(ROOT, args.output_dir)
    return os.path.join(out, args.exp_name, args.model, f"run_{args.seed}")


def _limit(batches, max_batches):
    return batches[:max_batches] if max_batches else batches


def _scores(model, data, idx, args, device):
    """(scores [B, n_items], targets [B]) of the sessions idx of data"""
    keys = INPUTS[args.model]
    b = data.batch(idx, device, graph="A" in keys)
    return model(*(b[key] for key in keys)), b["targets"]


def train_epoch(model, data, optimizer, args, rng, device):
    """one pass over the shuffled training batches -> mean batch loss"""
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total, batches = 0.0, _limit(data.batches(args.batch_size, rng), args.max_batches)
    for j, idx in enumerate(batches):
        optimizer.zero_grad()
        scores, targets = _scores(model, data, idx, args, device)
        # item id t is score column t - 1; a model with its own loss (BPRMF: BPR) uses it instead of cross-entropy
        loss = model.loss(scores, targets - 1) if hasattr(model, "loss") else loss_fn(scores, targets - 1)
        loss.backward()
        optimizer.step()
        total += loss.item()
        if j % (len(batches) // 5 + 1) == 0:
            print(f"  [{j}/{len(batches)}] loss {loss.item():.4f}", flush=True)
    return total / len(batches)


@torch.no_grad()
def evaluate(model, data, args, device):
    """{recall@K, mrr@K, ndcg@K for every K of --topk} in percent over the batches of data, in order"""
    model.eval()
    ranks = []
    for idx in _limit(data.batches(args.batch_size), args.max_batches):
        scores, targets = _scores(model, data, idx, args, device)
        ranks.append(topk_hits(scores, targets, max(args.topk)).cpu())
    return summarize(torch.cat(ranks), args.topk)


def _fmt(res, k):
    """the metrics at cutoff k of a result dict, for the log"""
    return "  ".join(f"{m} {v:.4f}" for m, v in res.items() if m.endswith(f"@{k}"))


def run(args):
    args.topk = sorted(set(args.topk))
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    outdir = run_folder(args)
    if os.path.exists(os.path.join(outdir, "metrics.json")):
        raise SystemExit(f"run.py: {outdir}/metrics.json exists (a finished run). Use another --output_dir / "
                         "--exp_name / --seed. Nothing was written.")

    train_all, test = load_split(args.data_dir, "train"), load_split(args.data_dir, "test")
    n_node = count_nodes(train_all, test)
    train, valid = split_validation(train_all, args.valid_portion, seed=args.seed)
    train_data, test_data = SessionData(train), SessionData(test)
    valid_data = SessionData(valid) if valid else None
    sizes = dict(n_train=len(train_data), n_valid=len(valid_data) if valid_data else 0, n_test=len(test_data))
    print(f"[{args.model}] device {device}, items {n_node - 1}, sessions {sizes}", flush=True)

    model = build_model(args, n_node, train).to(device)
    trainable = any(p.requires_grad for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2) if trainable else None

    os.makedirs(outdir, exist_ok=True)
    write_json(os.path.join(outdir, "config.json"), {**vars(args), "n_node": n_node, **sizes, "device": device})
    ckpt = os.path.join(outdir, "checkpoint.pth")
    k = max(args.topk)
    sel = f"{args.select_metric}@{k}"
    split_name = "valid" if valid_data else "test"
    best = {m: -1.0 for m in metric_names(args.topk)}
    best_epoch = {m: 0 for m in best}
    history, bad, start = [], 0, time.time()

    if not trainable:                                    # ItemKNN: nothing to train, one evaluation, epoch 0
        res = evaluate(model, valid_data or test_data, args, device)
        best, best_epoch = dict(res), {m: 0 for m in res}
        torch.save(model.state_dict(), ckpt)
        history.append({"epoch": 0, **{f"{split_name}_{m}": v for m, v in res.items()},
                        "epoch_time_s": time.time() - start})
        print(f"  no training | {split_name} {_fmt(res, k)}", flush=True)

    for epoch in range(1, args.epochs + 1 if trainable else 1):
        lr = args.lr * args.lr_dc ** (epoch // args.lr_dc_step)
        for g in optimizer.param_groups:
            g["lr"] = lr
        t0 = time.time()
        print(f"epoch {epoch} (lr {lr:g})", flush=True)
        loss = train_epoch(model, train_data, optimizer, args, rng, device)
        res = evaluate(model, valid_data or test_data, args, device)
        history.append({"epoch": epoch, "lr": lr, "train_loss": loss,
                        **{f"{split_name}_{m}": v for m, v in res.items()}, "epoch_time_s": time.time() - t0})

        if valid_data:                                   # one selection metric picks the epoch
            if res[sel] > best[sel]:
                best, best_epoch = dict(res), {m: epoch for m in res}
                torch.save(model.state_dict(), ckpt)
                bad = 0
            else:
                bad += 1
            chosen = f"epoch {best_epoch[sel]}: " + _fmt(best, k)
        else:                                            # notebook protocol: best of each metric on the test set
            improved = False
            for m, v in res.items():
                if v >= best[m]:
                    best[m], best_epoch[m] = v, epoch
                    # the notebook tracked Recall@20 and MRR@20 only: the other metrics do not reset the patience
                    improved |= m in (f"recall@{k}", f"mrr@{k}")
            if best_epoch[sel] == epoch:
                torch.save(model.state_dict(), ckpt)
            bad += not improved                          # the notebook never reset its counter
            chosen = "  ".join(f"{m} {best[m]:.4f} (epoch {best_epoch[m]})" for m in best if m.endswith(f"@{k}"))
        print(f"  loss {loss:.4f} | {split_name} {_fmt(res, k)} | best {chosen}", flush=True)
        if bad >= args.patience:
            print(f"  {bad} epochs without improvement, stop", flush=True)
            break

    with open(os.path.join(outdir, "training.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    metrics = {"model": args.model, "exp_name": args.exp_name, "seed": args.seed,
               "protocol": "validation" if valid_data else "notebook (best test epoch per metric)"}
    if valid_data:
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        test_res = evaluate(model, test_data, args, device)
        metrics.update({f"test_{m}": v for m, v in test_res.items()})
        metrics.update({f"valid_{m}": v for m, v in best.items()})
        metrics["best_epoch"] = best_epoch[sel]
    else:
        metrics.update({f"test_{m}": v for m, v in best.items()})
        metrics.update({f"best_epoch_{m}": e for m, e in best_epoch.items()})
    metrics.update({"total_epochs": sum(h["epoch"] > 0 for h in history), "elapsed_s": time.time() - start,
                    "run_dir": os.path.relpath(outdir, ROOT) if outdir.startswith(ROOT + os.sep) else outdir})
    write_json(os.path.join(outdir, "metrics.json"), metrics)
    print("result: " + "  ".join(f"{m} {v:.4f}" for m, v in metrics.items() if m.startswith("test_"))
          + f"\n  -> {outdir}", flush=True)
    try:
        save_summary(os.path.dirname(os.path.dirname(outdir)), k)
    except OSError as e:                                 # e.g. summary.csv open in Excel; the run itself is finished
        print(f"  summary.csv not updated ({e}); the next finished run rebuilds it", flush=True)
    return metrics
