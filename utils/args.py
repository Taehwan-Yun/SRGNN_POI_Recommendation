"""Command-line arguments of run.py. The defaults here are the code defaults; run.py fills the options not given on the
command line from config/config.yaml and config/models/<model>.yaml (utils/setup.py)."""
import argparse


def build_parser():
    ap = argparse.ArgumentParser(description="Train and test SR-GNN for next-POI recommendation (one run).")
    ap.add_argument("--config", default="config/config.yaml",
                    help="settings file (relative to the repo root; none = the code defaults only). Options not given on "
                         "the command line come from its Experiment section, the model sizes from "
                         "<its folder>/models/<model>.yaml")
    ap.add_argument("--model", default="SRGNN", choices=["SRGNN"])
    # data
    ap.add_argument("--data_dir", default="data", help="folder of train.pkl / test.pkl (relative to the repo root)")
    ap.add_argument("--valid_portion", type=float, default=0.1,
                    help="share of the training sessions held out for validation. The epoch is chosen on it and the "
                         "test set is scored once at that epoch. 0 = the old notebook protocol (no validation set; best "
                         "test value of each metric over the epochs, which overstates the result)")
    # training
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=10,
                    help="stop after this many epochs without a better selection metric")
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--lr_dc", type=float, default=0.1, help="learning-rate decay factor")
    ap.add_argument("--lr_dc_step", type=int, default=3, help="epochs between learning-rate decays")
    ap.add_argument("--l2", type=float, default=1e-5, help="weight decay (L2 penalty)")
    ap.add_argument("--topk", type=int, default=20, help="K of Recall@K / MRR@K")
    ap.add_argument("--select_metric", default="recall", choices=["recall", "mrr"],
                    help="validation metric that picks the epoch (with --valid_portion > 0)")
    # model (sizes usually from config/models/<model>.yaml)
    ap.add_argument("--hidden_size", type=int, default=100)
    ap.add_argument("--step", type=int, default=1, help="rounds of GNN message passing")
    ap.add_argument("--nonhybrid", action="store_true",
                    help="session embedding from the attention readout only (no concatenation with the last item)")
    # output and device
    ap.add_argument("--output_dir", default="results", help="experiment root (relative to the repo root or absolute)")
    ap.add_argument("--exp_name", default="basic")
    ap.add_argument("--gpu", type=int, default=None, help="GPU index (sets CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU even when a GPU is available")
    ap.add_argument("--max_batches", type=int, default=None,
                    help="quick check: use only this many batches per epoch for training and evaluation")
    return ap
