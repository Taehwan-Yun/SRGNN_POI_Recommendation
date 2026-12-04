"""Training, validation and test loop of one SR-GNN run (called by run.py).

Evaluation protocol (--valid_portion):
  > 0  (default 0.1) a random share of the training sessions is held out. Each epoch is scored on it, the epoch with
       the best --select_metric is kept (checkpoint.pth), and the test set is scored once with that checkpoint.
  = 0  the protocol of the original notebook (code/main.ipynb, removed in the restructuring; see the git history): no validation set, the test set is scored every epoch and
       the best value of each metric is reported, possibly from different epochs. The test set then also picks the
       epoch, so the numbers are optimistic; use it only to compare with the notebook's saved result.

Learning rate: Adam with step decay. lr of epoch e (from 0) = lr * lr_dc ** ((e + 1) // lr_dc_step), the schedule of the
notebook, which stepped the scheduler at the start of every epoch.

Run folder <output_dir>/<exp_name>/<model>/run_<seed>/:
  config.json     every argument, plus n_node and the split sizes
  training.csv    epoch, lr, train_loss, the per-epoch metrics, epoch_time_s
  checkpoint.pth  weights of the chosen epoch (state_dict)
  metrics.json    the final metrics, written last: a folder that holds it is a finished run
"""
import csv
import json
import os
import time

import numpy as np
import torch
from torch import nn

from data.dataset import SessionData, count_nodes, load_split, split_validation
from models import MODELS
from utils.metrics import summarize, topk_hits

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_folder(args):
    out = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(ROOT, args.output_dir)
    return os.path.join(out, args.exp_name, args.model, f"run_{args.seed}")


def _limit(batches, max_batches):
    return batches[:max_batches] if max_batches else batches


def train_epoch(model, data, optimizer, args, rng, device):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total, batches = 0.0, _limit(data.batches(args.batch_size, rng), args.max_batches)
    for j, idx in enumerate(batches):
        b = data.batch(idx, device)
        optimizer.zero_grad()
        scores = model(b["items"], b["A"], b["alias"], b["mask"])
        loss = loss_fn(scores, b["targets"] - 1)                     # item id t is score column t - 1
        loss.backward()
        optimizer.step()
        total += loss.item()
        if j % (len(batches) // 5 + 1) == 0:
            print(f"  [{j}/{len(batches)}] loss {loss.item():.4f}", flush=True)
    return total


@torch.no_grad()
def evaluate(model, data, args, device):
    model.eval()
    ranks = []
    for idx in _limit(data.batches(args.batch_size), args.max_batches):
        b = data.batch(idx, device)
        scores = model(b["items"], b["A"], b["alias"], b["mask"])
        ranks.append(topk_hits(scores, b["targets"], args.topk).cpu())
    return summarize(torch.cat(ranks), args.topk)


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run(args):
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
    train_data, test_data = SessionData(train, shuffle=True), SessionData(test)
    valid_data = SessionData(valid) if valid else None
    sizes = dict(n_train=len(train_data), n_valid=len(valid_data) if valid_data else 0, n_test=len(test_data))
    print(f"[{args.model}] device {device}, items {n_node - 1}, sessions {sizes}", flush=True)

    model = MODELS[args.model](n_node, hidden_size=args.hidden_size, step=args.step, nonhybrid=args.nonhybrid).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)

    os.makedirs(outdir, exist_ok=True)
    _write_json(os.path.join(outdir, "config.json"), {**vars(args), "n_node": n_node, **sizes, "device": device})
    ckpt = os.path.join(outdir, "checkpoint.pth")
    k = args.topk
    sel = f"{args.select_metric}@{k}"
    split_name = "valid" if valid_data else "test"
    best = {f"recall@{k}": -1.0, f"mrr@{k}": -1.0}
    best_epoch = {m: -1 for m in best}
    history, bad, start = [], 0, time.time()

    for epoch in range(args.epochs):
        lr = args.lr * args.lr_dc ** ((epoch + 1) // args.lr_dc_step)
        for g in optimizer.param_groups:
            g["lr"] = lr
        t0 = time.time()
        print(f"epoch {epoch} (lr {lr:g})", flush=True)
        loss = train_epoch(model, train_data, optimizer, args, rng, device)
        res = evaluate(model, valid_data or test_data, args, device)
        history.append({"epoch": epoch, "lr": lr, "train_loss": loss,
                        **{f"{split_name}_{m}": v for m, v in res.items()}, "epoch_time_s": time.time() - t0})

        if valid_data:                                   # one selection metric picks the epoch
            improved = res[sel] > best[sel]
            if improved:
                best, best_epoch = dict(res), {m: epoch for m in res}
                torch.save(model.state_dict(), ckpt)
        else:                                            # notebook protocol: best of each metric on the test set
            improved = False
            for m, v in res.items():
                if v >= best[m]:
                    best[m], best_epoch[m], improved = v, epoch, True
            if best_epoch[sel] == epoch:
                torch.save(model.state_dict(), ckpt)
        print(f"  loss {loss:.3f} | {split_name} " + "  ".join(f"{m} {v:.4f}" for m, v in res.items())
              + f" | best " + "  ".join(f"{m} {best[m]:.4f} (epoch {best_epoch[m]})" for m in best), flush=True)
        bad = 0 if improved else bad + 1
        if bad >= args.patience:
            print(f"  no improvement for {bad} epochs, stop", flush=True)
            break

    with open(os.path.join(outdir, "training.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    metrics = {"protocol": "validation" if valid_data else "notebook (best test epoch per metric)"}
    if valid_data:
        model.load_state_dict(torch.load(ckpt, map_location=device))
        test_res = evaluate(model, test_data, args, device)
        metrics.update({f"test_{m}": v for m, v in test_res.items()})
        metrics.update({f"valid_{m}": v for m, v in best.items()})
        metrics["best_epoch"] = best_epoch[sel]
    else:
        metrics.update({f"test_{m}": v for m, v in best.items()})
        metrics.update({f"best_epoch_{m}": e for m, e in best_epoch.items()})
    metrics.update({"total_epochs": len(history), "elapsed_s": time.time() - start, "run_dir": outdir})
    _write_json(os.path.join(outdir, "metrics.json"), metrics)
    print("result: " + "  ".join(f"{m} {v:.4f}" for m, v in metrics.items() if m.startswith("test_"))
          + f"\n  -> {outdir}", flush=True)
    return metrics
