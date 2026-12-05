"""Settings of one run before it starts: command line > config/models/<model>.yaml > config/config.yaml > code
defaults (utils/args.py). config.yaml holds the code defaults, shared by all models (the original notebook's settings with
the tuned learning-rate schedule); a model's yaml overrides them for that model (SRGNN.yaml: SRGNN's tuned batch size,
learning rate and L2), so --config none gives the code defaults only.

config/config.yaml (--config; none = the code defaults only)
  Experiment          options taken from here when they are not on the command line (argparse names)
<config folder>/models/<model>.yaml (skipped when absent)
  hyperparameter      model settings (e.g. SRGNN: hidden_size, step, nonhybrid), also argparse names; any option may be
                      set here, e.g. a learning rate for one model only
"""
import argparse
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _cli_keys(parser, argv):
    """dest names of the options given on the command line (any form argparse accepts: --k v, --k=v, a unique prefix)"""
    from utils.args import build_parser
    p = build_parser()
    assert [a.dest for a in p._actions] == [a.dest for a in parser._actions], "_cli_keys needs the parser of utils/args.py"
    for a in p._actions:
        a.default = argparse.SUPPRESS
    given, _ = p.parse_known_args(argv)
    return set(vars(given))


def _value(parser, key, value, where):
    """a yaml value checked and converted as argparse would read it"""
    act = next((a for a in parser._actions if a.dest == key), None)
    assert act is not None and key != "config", f"{where}: {key} is not an option of run.py (utils/args.py)"
    if isinstance(act, argparse._StoreTrueAction):
        assert isinstance(value, bool), f"{where}: {key} takes true or false"
        return value
    if act.nargs in ("+", "*"):                     # a list option such as topk: [5, 10, 20] (a single value is allowed)
        value = list(value) if isinstance(value, (list, tuple)) else [value]
        assert value or act.nargs == "*", f"{where}: {key} needs at least one value"
        return [_value_one(act, v, where) for v in value]
    return _value_one(act, value, where)


def _value_one(act, value, where):
    if act.type is not None and value is not None:
        value = act.type(value)
    assert act.choices is None or value in act.choices, f"{where}: {act.dest} {value} is not one of {list(act.choices)}"
    return value


def prepare_args(parser, argv=None):
    """parse the command line, then fill in config/config.yaml and the model yaml (module docstring)"""
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if str(args.config).lower() == "none":
        return args
    path = args.config if os.path.isabs(args.config) else os.path.join(ROOT, args.config)
    given = _cli_keys(parser, argv)
    cfg = _load(path)
    assert "Experiment" in cfg, f"{path}: no Experiment section (a settings file like config/config.yaml)"
    model_path = os.path.join(os.path.dirname(path), "models", f"{args.model}.yaml")
    layers = [(path, cfg.get("Experiment") or {})]
    if os.path.exists(model_path):
        layers.append((model_path, _load(model_path).get("hyperparameter") or {}))
    for where, values in layers:                     # the model yaml comes second, so it wins over config.yaml
        for k, v in values.items():
            if k not in given:
                setattr(args, k, _value(parser, k, v, where))
    return args
