"""SRGNN POI recommendation entry point: train and test ONE run (SR-GNN, or a comparison model with --model).

  python -B run.py                                  # the default settings, validation-based epoch choice
  python -B run.py --valid_portion 0 --batch_size 16 --lr 0.001 --lr_dc 0.1 --l2 1e-5 --exp_name notebook_protocol   # the old notebook
  python -B run.py --epochs 2 --max_batches 5 --output_dir /tmp/srgnn_smoke   # quick check
  python -B run.py --model GRU4Rec                  # a comparison model (GRU4Rec, ItemKNN)

All arguments: python -B run.py --help (utils/args.py). Options not given on the command line come from
config/models/<model>.yaml, then config/config.yaml (utils/setup.py). The run writes to
<output_dir>/<exp_name>/<model>/run_<seed>/ and rebuilds <output_dir>/<exp_name>/summary.csv (exp/exp_recommendation.py).
experiments.sh runs the runs of the README comparison and results tables, lr_sweep.sh and hp_sweep.sh the searches behind
the settings.
"""
import argparse
import os
import sys


def _setup_device():
    """--gpu N / --cpu pin the device before torch starts (CUDA_VISIBLE_DEVICES); without them the environment decides"""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--gpu", type=int, default=None)
    pre.add_argument("--cpu", action="store_true")
    a, _ = pre.parse_known_args()
    if a.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)


_setup_device()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.args import build_parser                      # noqa: E402
from utils.setup import prepare_args                     # noqa: E402
from exp.exp_recommendation import run                   # noqa: E402


def main():
    run(prepare_args(build_parser()))


if __name__ == "__main__":
    main()
