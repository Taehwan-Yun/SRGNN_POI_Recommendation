"""Models of run.py --model: SR-GNN and the comparison models GRU4Rec, Item-KNN and BPR-MF, one file each."""
from models.bprmf import BPRMF
from models.gru4rec import GRU4Rec
from models.itemknn import ItemKNN
from models.srgnn import SRGNN

MODELS = {"SRGNN": SRGNN, "GRU4Rec": GRU4Rec, "ItemKNN": ItemKNN, "BPRMF": BPRMF}

# batch entries (data/dataset.py SessionData.batch) that each model's forward takes, in order
INPUTS = {"SRGNN": ("items", "A", "alias", "mask"), "GRU4Rec": ("seq", "mask"), "ItemKNN": ("seq", "mask"),
          "BPRMF": ("seq", "mask")}


def build_model(args, n_node, train):
    """the model of args.model with its settings from args (utils/args.py); train = the training split (sessions,
    targets), which ItemKNN counts its similarities from"""
    if args.model == "SRGNN":
        return SRGNN(n_node, hidden_size=args.hidden_size, step=args.step, nonhybrid=args.nonhybrid)
    if args.model == "GRU4Rec":
        return GRU4Rec(n_node, hidden_size=args.hidden_size, num_layers=args.num_layers, dropout=args.dropout)
    if args.model == "ItemKNN":
        return ItemKNN(n_node, train, lam=args.knn_lambda, alpha=args.knn_alpha)
    if args.model == "BPRMF":
        return BPRMF(n_node, hidden_size=args.hidden_size)
    raise ValueError(f"unknown model {args.model}; one of {list(MODELS)}")
