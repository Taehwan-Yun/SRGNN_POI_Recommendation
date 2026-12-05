"""Table of the learning-rate search (lr_sweep.sh): one row per setting, best first.

  python -B tables/lr_sweep.py [results/lr_sweep] [tables/lr_sweep.csv]

Reads <root>/<setting>/<model>/run_<seed>/{config.json,metrics.json} of the validation-protocol runs and writes the csv
(default tables/lr_sweep.csv) sorted by the selection rule: the seed mean of valid_recall@20 (the validation Recall@20 of
the epoch each run kept), highest first. The test columns are only reported, never used to choose. Prints the top rows.
"""
import csv
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = 20


def collect(root):
    rows = []
    for exp_dir in sorted(glob.glob(os.path.join(glob.escape(root), "*"))):
        runs = []
        for p in sorted(glob.glob(os.path.join(glob.escape(exp_dir), "*", "run_*", "metrics.json"))):
            with open(p, encoding="utf-8") as f:
                m = json.load(f)
            with open(os.path.join(os.path.dirname(p), "config.json"), encoding="utf-8") as f:
                c = json.load(f)
            if "best_epoch" in m:                       # validation protocol only
                runs.append((m, c))
        if not runs:
            continue
        cfg = runs[0][1]
        col = lambda key: [m[key] for m, _ in runs]     # noqa: E731
        rows.append({
            "setting": os.path.basename(exp_dir), "lr": cfg["lr"], "lr_dc": cfg["lr_dc"], "lr_dc_step": cfg["lr_dc_step"],
            "n_seeds": len(runs),
            f"valid_recall@{K}_mean": statistics.mean(col(f"valid_recall@{K}")),
            f"valid_mrr@{K}_mean": statistics.mean(col(f"valid_mrr@{K}")),
            f"valid_recall@{K}_min": min(col(f"valid_recall@{K}")),
            f"test_recall@{K}_mean": statistics.mean(col(f"test_recall@{K}")),
            f"test_recall@{K}_std": statistics.stdev(col(f"test_recall@{K}")) if len(runs) > 1 else 0.0,
            f"test_recall@{K}_median": statistics.median(col(f"test_recall@{K}")),
            f"test_recall@{K}_min": min(col(f"test_recall@{K}")),
            f"test_mrr@{K}_mean": statistics.mean(col(f"test_mrr@{K}")),
            "best_epoch_mean": statistics.mean(col("best_epoch")),
            "total_epochs_max": max(col("total_epochs")),
        })
    rows.sort(key=lambda r: -r[f"valid_recall@{K}_mean"])
    return rows


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "lr_sweep")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "tables", "lr_sweep.csv")
    rows = collect(root)
    if not rows:
        raise SystemExit(f"tables/lr_sweep.py: no finished validation runs under {root}")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f"{len(rows)} settings -> {out} (sorted by the seed mean of the validation Recall@{K})")
    print(f"{'setting':22s} seeds  valid R@{K}  valid MRR  | test R@{K}  test MRR")
    for r in rows[:10]:
        print(f"{r['setting']:22s} {r['n_seeds']:5d}  {r[f'valid_recall@{K}_mean']:10.2f}  {r[f'valid_mrr@{K}_mean']:9.2f}  "
              f"| {r[f'test_recall@{K}_mean']:9.2f}  {r[f'test_mrr@{K}_mean']:8.2f}")
    if any(r["n_seeds"] != rows[0]["n_seeds"] for r in rows):
        print("warning: the settings have different numbers of finished seeds")


if __name__ == "__main__":
    main()
