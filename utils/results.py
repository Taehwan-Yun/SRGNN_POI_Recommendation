"""Files that runs write: json written atomically, and summary.csv of an experiment folder.

summary.csv in <output_dir>/<exp_name>/ holds one row per finished run below it (<model>/run_<seed>/metrics.json, in seed
order), then the rows mean, std (sample standard deviation) and median of every numeric column. One exp_name is meant to
be one setting run with several seeds (e.g. experiments.sh), so these rows are the seed statistics of that setting. When
the runs' config.json differ in more than the seed (and the output or device options), the differing settings become
columns, the statistics rows are left out and a warning is printed.
"""
import csv
import glob
import json
import os
import statistics

RUN_ONLY = {"seed", "gpu", "cpu", "device", "output_dir", "exp_name", "config"}   # config.json keys free to vary
STATS = (("mean", statistics.mean), ("std", statistics.stdev), ("median", statistics.median))


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def save_summary(exp_dir, k):
    """rebuild <exp_dir>/summary.csv from the finished runs below it (module docstring) and print the seed mean of
    the test metrics"""
    rows, cfgs = [], []
    for p in glob.glob(os.path.join(glob.escape(exp_dir), "*", "run_*", "metrics.json")):
        with open(p, encoding="utf-8") as f:
            rows.append(json.load(f))
        with open(os.path.join(os.path.dirname(p), "config.json"), encoding="utf-8") as f:
            cfgs.append(json.load(f))
    differ = sorted(k for k in set().union(*cfgs) if k not in RUN_ONLY and len({repr(c.get(k)) for c in cfgs}) > 1)
    for r, c in zip(rows, cfgs):                     # settings that differ between the runs become columns
        r.update({k: c.get(k) for k in differ})
    rows.sort(key=lambda r: (r.get("model", ""), r.get("seed", 0)))
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols and c != "run_dir"]
    numeric = [c for c in cols if c != "seed" and all(isinstance(r.get(c), (int, float)) and not isinstance(r.get(c), bool)
                                                      for r in rows)]
    stats = []
    if differ:
        print(f"warning: the runs in {exp_dir} differ in {', '.join(differ)}, so summary.csv has no mean/std/median "
              "(one exp_name = one setting run with several seeds)", flush=True)
    elif len(rows) >= 2:
        for name, fn in STATS:
            stats.append({cols[0]: name, **{c: fn([r[c] for r in rows]) for c in numeric}})
    path = os.path.join(exp_dir, "summary.csv")
    tmp = f"{path}.{os.getpid()}.tmp"                # runs of one exp folder may finish at the same time
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows + stats)
    os.replace(tmp, path)
    if stats:
        mean, std = stats[0], stats[1]
        print(f"summary of {len(rows)} runs -> {path}\n  " + "  ".join(
            f"{m} {mean[m]:.2f} ± {std[m]:.2f}" for m in (f"test_recall@{k}", f"test_mrr@{k}") if m in mean), flush=True)
