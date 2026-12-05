"""Command-line arguments of run.py. The defaults here are the code defaults: the settings of the original notebook,
except the learning-rate schedule (--lr, --lr_dc, --lr_dc_step), which was tuned on the validation set (README, lr_sweep.sh);
run.py fills the options not given on the command line from config/config.yaml (the same values) and
config/models/<model>.yaml (utils/setup.py). Each model's own settings are in its yaml file: SRGNN's tuned batch size,
learning rate and L2 (config/models/SRGNN.yaml, hp_sweep.sh) and the comparison models' (GRU4Rec.yaml, ItemKNN.yaml, BPRMF.yaml), so
--config none gives the code defaults below, for SRGNN the settings before that tuning."""
import argparse


def build_parser():
    ap = argparse.ArgumentParser(description="Train and test SR-GNN or a comparison model for next-POI recommendation "
                                             "(one run).")
    ap.add_argument("--config", default="config/config.yaml",
                    help="settings file (relative to the repo root; none = the code defaults only). Options not given on "
                         "the command line come from its Experiment section, the model sizes from "
                         "<its folder>/models/<model>.yaml")
    ap.add_argument("--model", default="SRGNN", choices=["SRGNN", "GRU4Rec", "ItemKNN", "BPRMF"],
                    help="model (models/__init__.py): SRGNN, or the comparison models GRU4Rec, ItemKNN and BPRMF")
    # data
    ap.add_argument("--data_dir", default="data", help="folder of train.pkl / test.pkl (relative to the repo root)")
    ap.add_argument("--valid_portion", type=float, default=0.1,
                    help="share of the training sessions held out for validation, in (0, 1). The epoch is chosen on it "
                         "and the test set is scored once at that epoch. 0 = the old notebook protocol (no validation "
                         "set; best test value of each metric over the epochs)")
    # training
    ap.add_argument("--seed", type=int, default=0,
                    help="seed of the weight init, the batch order and the validation split")
    ap.add_argument("--batch_size", type=int, default=16,
                    help="sessions per batch (training and evaluation); SRGNN uses 64 (config/models/SRGNN.yaml)")
    ap.add_argument("--epochs", type=int, default=30, help="maximum number of epochs")
    ap.add_argument("--patience", type=int, default=10,
                    help="stop after this many epochs in a row without a better validation --select_metric. With "
                         "--valid_portion 0, as in the notebook: after this many epochs in total in which no test metric "
                         "reached its best so far (ties count as reaching it)")
    ap.add_argument("--lr", type=float, default=0.007,
                    help="initial learning rate (Adam). The shared default was tuned on the validation set with --lr_dc "
                         "and --lr_dc_step (lr_sweep.sh); SRGNN uses 0.015 with batch size 64 (config/models/SRGNN.yaml, "
                         "hp_sweep.sh); the notebook used 0.001")
    ap.add_argument("--lr_dc", type=float, default=0.5, help="learning-rate decay factor (the notebook: 0.1)")
    ap.add_argument("--lr_dc_step", type=int, default=3,
                    help="epochs between learning-rate decays: epoch e (counted from 1) uses lr * lr_dc ** (e // "
                         "lr_dc_step), so the first decay comes at epoch lr_dc_step, as in the notebook")
    ap.add_argument("--l2", type=float, default=1e-5,
                    help="weight decay (L2 penalty); SRGNN uses 0.01 (config/models/SRGNN.yaml)")
    ap.add_argument("--topk", type=int, nargs="+", default=[5, 10, 20],
                    help="cutoffs K of Recall@K / MRR@K / NDCG@K (utils/metrics.py); the largest one is the K of "
                         "--select_metric")
    ap.add_argument("--select_metric", default="recall", choices=["recall", "mrr", "ndcg"],
                    help="metric (at the largest --topk) that picks the epoch kept in checkpoint.pth: on the validation "
                         "set (ties keep the earlier epoch), or with --valid_portion 0 on the test set (the last epoch "
                         "with its best value)")
    # SR-GNN (sizes usually from config/models/SRGNN.yaml; hidden_size is also GRU4Rec's)
    ap.add_argument("--hidden_size", type=int, default=80, help="embedding and hidden state size (SRGNN, GRU4Rec, BPRMF)")
    ap.add_argument("--step", type=int, default=1, help="rounds of GNN message passing")
    ap.add_argument("--nonhybrid", action="store_true", default=True,
                    help="session embedding from the attention readout only (the default; --hybrid turns it off)")
    ap.add_argument("--hybrid", action="store_false", dest="nonhybrid",
                    help="the paper's hybrid session embedding: the readout concatenated with the GNN output at the "
                         "session's last position (the last visited POI), then projected")
    # comparison models (values usually from config/models/GRU4Rec.yaml, ItemKNN.yaml; hidden_size is shared)
    ap.add_argument("--num_layers", type=int, default=1, help="GRU4Rec: number of GRU layers")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="GRU4Rec: dropout on the item embeddings of the session (and between GRU layers)")
    ap.add_argument("--knn_lambda", type=float, default=50.0,
                    help="ItemKNN: similarity shrinkage, damps the similarity of rarely visited POIs")
    ap.add_argument("--knn_alpha", type=float, default=0.5,
                    help="ItemKNN: similarity normaliser n_i ** alpha * n_j ** (1 - alpha); 0.5 = cosine")
    # output and device
    ap.add_argument("--output_dir", default="results", help="experiment root (relative to the repo root or absolute)")
    ap.add_argument("--exp_name", default="basic",
                    help="experiment folder under --output_dir; its runs (one per seed) are summarised in summary.csv")
    ap.add_argument("--gpu", type=int, default=None, help="GPU index (sets CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU even when a GPU is available")
    ap.add_argument("--max_batches", type=int, default=None,
                    help="quick check: use only this many batches per epoch for training and evaluation")
    return ap
