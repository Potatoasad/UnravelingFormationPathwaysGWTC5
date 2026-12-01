#!/usr/bin/env python
"""Generic gravpop population analysis runner.

This script is never edited. All run configuration lives in the model file.

Usage
-----
python pop_analysis.py --model-file /abs/path/to/model_file.py

Any flag below can override values from get_run_config() in the model file:

python pop_analysis.py \\
    --model-file Runs/models_and_priors/MyModel.py \\
    --num-samples 4000 --seed 42
"""

import argparse
import importlib.util
import json
import os
import shutil
import sys
from datetime import date
from pathlib import Path
import numpy as np
import re
from contextlib import redirect_stdout


# ---------------------------------------------------------------------------
# Cluster-level defaults
# These are infrastructure facts shared across all runs.
# Update here when data products change — all model files inherit automatically.
# ---------------------------------------------------------------------------

_CLUSTER_DEFAULTS = {
    "event_data_file":    None,  # must be set in model file or via CLI
    "selection_fit_file": None,  # must be set in model file or via CLI
    "results_base":       None,  # falls back to REPO_DIR/Results or model file dir
    "num_samples":        2000,
    "num_warmup":         1000,
    "seed":               None,
    "sampler_type":       "nuts",
    "max_tree_depth":     6,
    "target_accept_prob": 0.7,
    "use_forward_mode":   False,
    "just_prior":         False,
}


# ---------------------------------------------------------------------------
# Dynamic import helper
# ---------------------------------------------------------------------------

def _import_from_file(filepath, function_name):
    filepath = Path(filepath).resolve()
    module_name = filepath.stem
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {filepath}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, function_name):
        raise AttributeError(f"{filepath.name} does not define '{function_name}'")
    return getattr(module, function_name)


def _load_module(filepath):
    filepath = Path(filepath).resolve()
    module_name = filepath.stem
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {filepath}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser():
    p = argparse.ArgumentParser(
        description="Generic gravpop population analysis runner.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model-file", required=True, metavar="PATH",
        help="Path to the model-and-prior Python file. Must define "
             "get_hyper_likelihood_and_priors(event_data, selection_data). "
             "Should also define get_run_config().",
    )
    # Identity (required unless in get_run_config)
    p.add_argument("--run-name",       default=None, metavar="NAME")
    p.add_argument("--observing-name", default=None, metavar="NAME")
    # Data paths
    p.add_argument("--event-data",     default=None, metavar="PATH")
    p.add_argument("--selection-data", default=None, metavar="PATH")
    p.add_argument("--results-base",   default=None, metavar="PATH")
    # Sampler
    p.add_argument("--num-samples",    type=int,   default=None, metavar="N")
    p.add_argument("--num-warmup",     type=int,   default=None, metavar="N")
    p.add_argument("--seed",           type=int,   default=None, metavar="INT")
    p.add_argument("--sampler-type",   default=None, choices=["nuts", "nested"])
    p.add_argument("--max-tree-depth", type=int,   default=None, metavar="N")
    p.add_argument("--target-accept-prob", type=float, default=None, metavar="FLOAT")
    p.add_argument("--use-forward-mode", action="store_true", default=None)
    p.add_argument("--just-prior",     action="store_true", default=None)
    p.add_argument(
        "--run-suffix",
        default=None,
        metavar="SUFFIX",
        help="Append '-SUFFIX' to the configured run name.",
    )
    p.add_argument(
        "--subdir",
        default=None,
        metavar="NAME",
        help="Write to RESULTS_BASE/RUN_NAME/NAME instead of RESULTS_BASE/RUN_NAME "
             "(e.g. one folder per seed).",
    )
    return p


def _resolve_config(args, model_run_config):
    """Merge: cluster defaults < model get_run_config() < CLI flags."""
    cfg = dict(_CLUSTER_DEFAULTS)
    cfg.update({k: v for k, v in model_run_config.items() if v is not None})

    cli_map = {
        "run_name":           args.run_name,
        "observing_name":     args.observing_name,
        "event_data_file":    args.event_data,
        "selection_fit_file": args.selection_data,
        "results_base":       args.results_base,
        "num_samples":        args.num_samples,
        "num_warmup":         args.num_warmup,
        "seed":               args.seed,
        "sampler_type":       args.sampler_type,
        "max_tree_depth":     args.max_tree_depth,
        "target_accept_prob": args.target_accept_prob,
        "use_forward_mode":   args.use_forward_mode,
        "just_prior":         args.just_prior,
    }
    for key, val in cli_map.items():
        if val is not None:
            cfg[key] = val

    if args.run_suffix is not None:
        suffix = args.run_suffix.strip().lstrip("-")
        if not suffix:
            raise ValueError("--run-suffix must not be empty")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", suffix):
            raise ValueError(
                "--run-suffix may contain only letters, numbers, '.', '_' and '-'"
            )
        cfg["run_name"] = f"{cfg['run_name']}-{suffix}"

    if args.subdir is not None and not re.fullmatch(r"[A-Za-z0-9._-]+", args.subdir):
        raise ValueError("--subdir may contain only letters, numbers, '.', '_' and '-'")

    for required in ("run_name", "observing_name"):
        if not cfg.get(required):
            raise ValueError(
                f"'{required}' must be set in get_run_config() or via CLI "
                f"(--{required.replace('_', '-')})"
            )
    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import jax
    print(f"JAX devices: {jax.devices()}")

    parser = _build_parser()
    args = parser.parse_args()

    model_file = Path(args.model_file).resolve()
    print(f"\n[pop_analysis] Loading model file: {model_file}")

    # Load the model module once; pull both functions from it
    module = _load_module(model_file)

    model_run_config = {}
    if hasattr(module, "get_run_config"):
        model_run_config = module.get_run_config()
    else:
        print("[pop_analysis] Warning: model file has no get_run_config(); "
              "run_name and observing_name must be supplied via CLI.")

    get_hyper_likelihood_and_priors = getattr(
        module, "get_hyper_likelihood_and_priors",
        None
    )
    if get_hyper_likelihood_and_priors is None:
        raise AttributeError(
            f"{model_file.name} must define get_hyper_likelihood_and_priors()"
        )

    # Resolve final config
    cfg = _resolve_config(args, model_run_config)

    run_name            = cfg["run_name"]
    observing_name      = cfg["observing_name"]
    event_data_file     = cfg["event_data_file"]
    selection_fit_file  = cfg["selection_fit_file"]

    if not event_data_file:
        raise ValueError("event_data_file must be set in get_run_config() or via --event-data")
    if not selection_fit_file:
        raise ValueError("selection_fit_file must be set in get_run_config() or via --selection-data")

    print(f"[pop_analysis] run_name        : {run_name}")
    print(f"[pop_analysis] observing_name  : {observing_name}")
    print(f"[pop_analysis] event_data      : {event_data_file}")
    print(f"[pop_analysis] selection_data  : {selection_fit_file}")
    print(f"[pop_analysis] num_samples     : {cfg['num_samples']}")
    print(f"[pop_analysis] just_prior      : {cfg['just_prior']}")

    # Set up output directory
    today = date.today().isoformat()
    run_folder = run_name

    results_base = cfg.get("results_base")
    if not results_base:
        # Default: next to the model file's REPO_DIR constant, or fall back to model file's dir
        repo_dir = getattr(module, "REPO_DIR", None) or str(model_file.parent.parent.parent)
        results_base = str(Path(repo_dir) / "Runs" / "Results")

    result_dir = Path(results_base) / run_folder
    if args.subdir:
        result_dir = result_dir / args.subdir
    result_dir.mkdir(parents=True, exist_ok=True)
    print(f"[pop_analysis] output dir      : {result_dir}")

    # Load data
    from gravpop.utils.reading_data import load_dict_h5

    print(f"\n[pop_analysis] Loading event data...")
    event_data = load_dict_h5(event_data_file)

    print(f"[pop_analysis] Loading selection data...")
    selection_data = load_dict_h5(selection_fit_file)

    # Build likelihood and priors
    print(f"\n[pop_analysis] Building likelihood and priors...")
    result = get_hyper_likelihood_and_priors(event_data, selection_data)
    HL, priors = result[0], result[1]
    constraints = priors.pop('constraints', [])
    latex_symbols = result[2] if len(result) > 2 else None

    # Copy the model into the result folder
    model_copy = result_dir / "model_and_priors.py"
    shutil.copyfile(model_file, model_copy)
    print(f"[pop_analysis] Saved model copy: {model_copy}")

    # Import before sampling so an environment problem (e.g. an unwritable
    # cache dir) fails in seconds rather than after the run has finished.
    if cfg["sampler_type"] == "nuts":
        import arviz as az

    # Run the sampler
    from gravpop import Sampler

    print(f"\n[pop_analysis] Starting sampler...")
    samp = Sampler(
        priors=priors,
        latex_symbols=latex_symbols,
        likelihood=HL,
        num_samples=cfg["num_samples"],
        num_warmup=cfg["num_warmup"],
        seed=cfg["seed"],
        sampler_type=cfg["sampler_type"],
        max_tree_depth=cfg["max_tree_depth"],
        target_accept_prob=cfg["target_accept_prob"],
        sampler_kwargs=cfg.get("sampler_kwargs", {}),
        use_forward_mode=cfg["use_forward_mode"],
        just_prior=cfg["just_prior"],
        summary=True,
        return_samples=True,
        constraints=constraints
    )
    samp.sample()

    # Save results (overwrites existing files — don't lose a run to stale files)
    result_csv = result_dir / "result.csv"
    samp.samples.to_csv(result_csv, index=False)
    print(f"[pop_analysis] Saved samples: {result_csv}")

    config_json = result_dir / "config.json"
    config_data = dict(
        run_name=run_name,
        observing_name=observing_name,
        date_of_run=today,
        result_dir=str(result_dir),
        result_csv=str(result_csv),
        model_file=str(model_file),
        model_file_copy=str(model_copy),
        event_data_file=event_data_file,
        selection_fit_file=selection_fit_file,
        num_samples=cfg["num_samples"],
        num_warmup=cfg["num_warmup"],
        seed=samp.seed,
        sampler_type=cfg["sampler_type"],
        max_tree_depth=cfg["max_tree_depth"],
        target_accept_prob=cfg["target_accept_prob"],
        use_forward_mode=cfg["use_forward_mode"],
        just_prior=cfg["just_prior"],
    )
    with open(config_json, "w") as f:
        json.dump(config_data, f, indent=4)
    print(f"[pop_analysis] Saved config: {config_json}")

    if cfg["sampler_type"] == "nuts":
    
        # Convert the retained NumPyro MCMC object directly. This preserves
        # chain/draw dimensions and NUTS diagnostics such as divergences.
        # log_likelihood=False: arviz would re-trace the model without a PRNG key,
        # which fails on gravpop's Dirichlet prior (numpyro >= 0.22); the
        # likelihood is already saved as the log_likelihood deterministic.
        idata = az.from_numpyro(samp.mcmc, log_likelihood=False)
    
        chain_samples_path = result_dir / "chain_samples.nc"
        idata.to_netcdf(chain_samples_path)
    
        summary_path = result_dir / "mcmc_summary.txt"
        with summary_path.open("w") as summary_file:
            with redirect_stdout(summary_file):
                samp.mcmc.print_summary()
    
        print(f"[pop_analysis] Saved ArviZ chain data: {chain_samples_path}")
        print(f"[pop_analysis] Saved MCMC summary: {summary_path}")
    
        print(f"[pop_analysis] Saved chain-aware samples and diagnostics to {chain_samples_path}")
        print(f"[pop_analysis] Saved MCMC summary to {summary_path}")

    print(f"\n[pop_analysis] Done. Results in: {result_dir}")

if __name__ == "__main__":
    main()
