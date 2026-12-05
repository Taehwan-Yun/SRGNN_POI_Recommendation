"""Files that runs write: json written atomically, and summary.csv of an experiment folder.

summary.csv in <output_dir>/<exp_name>/ holds, for each model folder below it, one row per finished run
(<model>/run_<seed>/metrics.json, in seed order), then the rows mean, std (sample standard deviation) and median of every
numeric column (their seed column holds the statistic's name). One exp_name is meant to be one setting run with several
seeds (e.g. experiments.sh), possibly for several models, so these rows are each model's seed statistics of that
setting. When a model's runs' config.json differ in more than the seed (and the output or device options), the differing
settings become columns, that model's statistics rows are left out and a warning is printed.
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


def _model_rows(exp_dir, runs):
    """rows of one model's runs [(metrics, config)]: the runs in seed order, then the statistics rows (or none, with a
    warning, when the runs differ in a setting)"""
    rows, cfgs = [r for r, _ in runs], [c for _, c in runs]
    differ = sorted(k for k in set().union(*cfgs) if k not in RUN_ONLY and len({repr(c.get(k)) for c in cfgs}) > 1)
    for r, c in zip(rows, cfgs):                     # settings that differ between the runs become columns
        r.update({k: c.get(k) for k in differ})
    rows.sort(key=lambda r: r.get("seed", 0))
    if differ:
        print(f"warning: the {rows[0].get('model')} runs in {exp_dir} differ in {', '.join(differ)}, so summary.csv has "
              "no mean/std/median for them (one exp_name = one setting run with several seeds)", flush=True)
        return rows, []
    if len(rows) < 2:
        return rows, []
    numeric = [c for c in rows[0] if c != "seed" and all(isinstance(r.get(c), (int, float)) and
                                                        not isinstance(r.get(c), bool) for r in rows)]
    stats = [{"model": rows[0].get("model"), "seed": name, **{c: fn([r[c] for r in rows]) for c in numeric}}
             for name, fn in STATS]
    return rows, stats


def save_summary(exp_dir, k):
    """rebuild <exp_dir>/summary.csv from the finished runs below it (module docstring) and print each model's seed
    mean of the test metrics at cutoff k"""
    by_model = {}
    for p in sorted(glob.glob(os.path.join(glob.escape(exp_dir), "*", "run_*", "metrics.json"))):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        with open(os.path.join(os.path.dirname(p), "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        by_model.setdefault(r.get("model", ""), []).append((r, c))
    out, means = [], []
    for model in sorted(by_model):
        rows, stats = _model_rows(exp_dir, by_model[model])
        out += rows + stats
        if stats:
            means.append((model, len(rows), stats[0], stats[1]))
    cols = []
    for r in out:
        cols += [c for c in r if c not in cols and c != "run_dir"]
    path = os.path.join(exp_dir, "summary.csv")
    tmp = f"{path}.{os.getpid()}.tmp"                # runs of one exp folder may finish at the same time
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    os.replace(tmp, path)
    for model, n, mean, std in means:
        print(f"summary of {n} {model} runs -> {path}\n  " + "  ".join(
            f"{m} {mean[m]:.2f} ± {std[m]:.2f}" for m in mean if m.startswith("test_") and m.endswith(f"@{k}")),
            flush=True)
