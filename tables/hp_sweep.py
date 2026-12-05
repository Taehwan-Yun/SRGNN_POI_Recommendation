"""Hyperparameter search of hp_sweep.sh: the table of its settings and the picks between its stages.

  python -B tables/hp_sweep.py table <root> <out.csv>     write the table (one row per setting) and print the choice
  python -B tables/hp_sweep.py best <root> <prefix> <n>   print the n best settings whose names start with one of the
                                                          comma-separated prefixes, as lines "name|run.py options"
                                                          (a setting with the same tuned values as a better one is skipped)
  python -B tables/hp_sweep.py choice <root>              print the final choice as "name|run.py options"

<root> holds one experiment folder per setting (<root>/<setting>/<model>/run_<seed>/, written by run.py). Settings are
ranked by the seed mean of valid_recall@20 (the validation Recall@20 of the epoch each run kept) over seeds 0-9; the final
choice is the setting with the highest mean over seeds 0-19 among those run with all 20 seeds (stage 3 of hp_sweep.sh). The test columns
are only reported, never used to choose.
"""
import csv
import glob
import json
import os
import statistics
import sys

K = 20
TUNED = ("batch_size", "lr", "hidden_size", "l2", "step", "nonhybrid")   # the options hp_sweep.sh varies
SETTINGS = TUNED + ("lr_dc", "lr_dc_step")                              # written unrounded (l2 can be 1e-6)
FIRST, ALL = tuple(range(10)), tuple(range(20))


def _runs(exp_dir):
    """{seed: (metrics, config)} of the finished validation-protocol runs of one setting"""
    runs = {}
    for p in glob.glob(os.path.join(glob.escape(exp_dir), "*", "run_*", "metrics.json")):
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
        with open(os.path.join(os.path.dirname(p), "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        if "best_epoch" in m:
            runs[m["seed"]] = (m, c)
    return runs


def _mean(runs, seeds, key):
    return statistics.mean(runs[s][0][key] for s in seeds) if all(s in runs for s in seeds) else None


def collect(root):
    rows = []
    for exp_dir in sorted(glob.glob(os.path.join(glob.escape(root), "*"))):
        runs = _runs(exp_dir)
        if not all(s in runs for s in FIRST):
            continue
        cfg = runs[0][1]
        first = [runs[s][0] for s in FIRST]
        col = lambda key, ms=first: [m[key] for m in ms]                               # noqa: E731
        name = os.path.basename(exp_dir)
        row = {"setting": name, "stage": name.split("_")[0], "model": cfg["model"]}
        row.update({k: cfg[k] for k in TUNED})
        row.update({"lr_dc": cfg["lr_dc"], "lr_dc_step": cfg["lr_dc_step"], "n_seeds": len(runs),
                    f"valid_recall@{K}_mean_seeds0-9": statistics.mean(col(f"valid_recall@{K}")),
                    f"valid_recall@{K}_min_seeds0-9": min(col(f"valid_recall@{K}")),
                    f"valid_mrr@{K}_mean_seeds0-9": statistics.mean(col(f"valid_mrr@{K}")),
                    f"valid_recall@{K}_mean_seeds0-19": _mean(runs, ALL, f"valid_recall@{K}"),
                    f"test_recall@{K}_mean_seeds0-9": statistics.mean(col(f"test_recall@{K}")),
                    f"test_recall@{K}_std_seeds0-9": statistics.stdev(col(f"test_recall@{K}")),
                    f"test_recall@{K}_min_seeds0-9": min(col(f"test_recall@{K}")),
                    f"test_mrr@{K}_mean_seeds0-9": statistics.mean(col(f"test_mrr@{K}")),
                    f"test_ndcg@{K}_mean_seeds0-9": statistics.mean(col(f"test_ndcg@{K}")),
                    f"test_recall@{K}_mean_seeds0-19": _mean(runs, ALL, f"test_recall@{K}"),
                    "best_epoch_mean_seeds0-9": statistics.mean(col("best_epoch")),
                    "total_epochs_max_seeds0-9": max(col("total_epochs"))})
        rows.append(row)
    rows.sort(key=lambda r: -r[f"valid_recall@{K}_mean_seeds0-9"])
    return rows


def options(row):
    """run.py options that reproduce the tuned values of a setting"""
    opts = [f"--{k} {row[k]}" for k in TUNED if k != "nonhybrid"]
    return " ".join(opts + ([] if row["nonhybrid"] else ["--hybrid"]))


def choice(rows):
    full = [r for r in rows if r[f"valid_recall@{K}_mean_seeds0-19"] is not None]
    return max(full, key=lambda r: r[f"valid_recall@{K}_mean_seeds0-19"]) if full else None


def main():
    cmd, root = sys.argv[1], sys.argv[2]
    rows = collect(root)
    if cmd == "best":
        prefixes, n = tuple(sys.argv[3].split(",")), int(sys.argv[4])
        seen = []
        for r in rows:
            if r["setting"].startswith(prefixes) and options(r) not in seen and len(seen) < n:
                seen.append(options(r))
                print(f"{r['setting']}|{options(r)}")
        return
    if cmd == "choice":
        best = choice(rows)
        assert best, f"tables/hp_sweep.py: no setting under {root} has all of seeds 0-19 (stage 2-3)"
        print(f"{best['setting']}|{options(best)}")
        return
    assert cmd == "table", f"tables/hp_sweep.py: unknown command {cmd} (table, best or choice)"
    out = sys.argv[3]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if v is None else round(v, 4) if isinstance(v, float) and k not in SETTINGS else v
                        for k, v in r.items()})
    print(f"{len(rows)} settings -> {out} (sorted by the mean validation Recall@{K} of seeds 0-9)")
    print(f"{'setting':40s} seeds  valid R@{K} 0-9  0-19  | test R@{K} 0-9 (std)")
    for r in rows[:12]:
        v20 = r[f"valid_recall@{K}_mean_seeds0-19"]
        print(f"{r['setting']:40s} {r['n_seeds']:5d}  {r[f'valid_recall@{K}_mean_seeds0-9']:12.2f}  "
              f"{'' if v20 is None else f'{v20:5.2f}':>5s}  | {r[f'test_recall@{K}_mean_seeds0-9']:8.2f} "
              f"({r[f'test_recall@{K}_std_seeds0-9']:.2f})")
    best = choice(rows)
    if best:
        print(f"choice (highest mean validation Recall@{K} over seeds 0-19): {best['setting']}: {options(best)}")


if __name__ == "__main__":
    main()
