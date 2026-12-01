#!/usr/bin/env python
"""Combine the per-seed runs <RAW>/<RUN>/seed<N> into a single result folder.

Usage
-----
python combine_seeds.py results/final/raw/fiducial [--suffix S] [--thin K|auto|K1,K2,...] [--no-relabel]
python combine_seeds.py results/final/raw/fiducial --estimate-thin

Finds every folder results/final/raw/fiducial/seed<N> (as written by
submit_seeds.sh) and writes the combined result to
results/final/processed/<run_name> (or <run_name>-S with --suffix S), where
<run_name> is the seeds' run_name from config.json. Pass --output-base to
write somewhere other than the "processed" sibling of the "raw" folder.

    result.csv           all seeds' samples, concatenated in seed order
    chain_samples.nc     one chain per (seed, chain), with a `seed` coordinate
    mcmc_summary.txt     ArviZ summary of the combined chains
    model_and_priors.py  copied from the seeds (must be identical across them)
    config.json          first seed's config plus the combination details

Each seed is processed independently, in this order:
  1. spin relabelling (on by default): sample by sample, components are
     reordered so a < b < c in 0.5 * (mu_chi_1 + mu_chi_2); see
     src/plotting/relabeling.py
  2. thinning (off by default): keep every K-th draw of each of the seed's
     chains. K can differ between seeds:
       --thin 10           every seed thinned by 10
       --thin 76,1334,344,75   one K per seed, in increasing seed order
                           (brackets are fine too: --thin "[76,1334,344,75]")
       --thin auto         K = ceil(worst integrated autocorrelation time over
                           all scalar posterior parameters) of that seed,
                           measured after relabelling; see src/autocorrelation.py
and only then are the seeds concatenated. --estimate-thin prints the
autocorrelation times and the K that `auto` would pick, and writes nothing.

When seeds are thinned by different amounts their chains have different
lengths, so chain_samples.nc (which needs a rectangular chain x draw array)
keeps only the first min-length draws of every chain; result.csv keeps every
thinned draw. Both are recorded in config.json.
"""

import argparse
import filecmp
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.plotting.relabeling import relabel_by_spin
from src.autocorrelation import MIN_CHAIN_LENGTH_IN_TAU, iat_report

_SPIN_LETTER_RE = re.compile(r"^mu_chi_1_([a-z])$")
_SEED_DIR_RE = re.compile(r"^seed(\d+)$")
# Config keys that are expected to differ between seeds.
_PER_SEED_KEYS = {"date_of_run", "result_dir", "result_csv",
                  "model_file_copy", "seed"}


def _build_parser():
    p = argparse.ArgumentParser(
        description="Combine <RUN_DIR>/seed<N> result folders into one.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("run_dir", metavar="RUN_DIR",
                   help="Folder holding the seed<N> runs, e.g. results/final/raw/fiducial")
    p.add_argument("--output-base", default=None, metavar="PATH",
                   help="Where to create the combined folder. Default: the 'processed' "
                        "folder next to RUN_DIR's parent when that parent is named 'raw'.")
    p.add_argument("--suffix", default=None,
                   help="Write to RUN_NAME-SUFFIX instead of RUN_NAME.")
    p.add_argument("--thin", default="1", metavar="K|auto|K1,K2,...",
                   help="Keep every K-th draw of each chain (after relabelling). One int for "
                        "all seeds, a comma-separated list with one int per seed (increasing "
                        "seed order), or 'auto' to use each seed's autocorrelation time.")
    p.add_argument("--estimate-thin", action="store_true",
                   help="Only print each seed's autocorrelation time and the thinning "
                        "'--thin auto' would use; write nothing.")
    p.add_argument("--no-relabel", dest="relabel", action="store_false",
                   help="Skip the per-sample spin relabelling of components.")
    p.add_argument("--overwrite", action="store_true",
                   help="Allow writing into an output folder that already has a result.csv.")
    return p


def find_seed_dirs(run_dir):
    """Return {seed: folder} for every seed<N> folder in run_dir."""
    seed_dirs = {}
    for folder in run_dir.iterdir():
        match = _SEED_DIR_RE.match(folder.name)
        if match and folder.is_dir():
            seed_dirs[int(match.group(1))] = folder
    return dict(sorted(seed_dirs.items()))


def component_letters(columns):
    return sorted(m.group(1) for c in columns if (m := _SPIN_LETTER_RE.match(c)))



# --- ArviZ compatibility ----------------------------------------------------
# ArviZ >= 1.0 returns an xarray.DataTree from az.from_netcdf; ArviZ 0.x returns
# az.InferenceData. These helpers pick the right API based on the installed
# version, so the rest of the script does not care which one is in use.

def _arviz_is_v1():
    import arviz as az
    return int(az.__version__.split(".")[0]) >= 1


def _group_names(idata):
    return list(idata.children) if _arviz_is_v1() else list(idata.groups())


def _get_group(idata, group):
    """Return one group as a plain xarray.Dataset."""
    return idata[group].to_dataset() if _arviz_is_v1() else getattr(idata, group)


def _set_group(idata, group, dataset):
    if _arviz_is_v1():
        idata[group] = dataset
    else:
        setattr(idata, group, dataset)


def _thin_draws(idata, thin):
    if _arviz_is_v1():
        return idata.isel(draw=slice(None, None, thin))  # every group with a `draw` dim
    return idata.isel(draw=slice(None, None, thin), groups=["posterior", "sample_stats"])


def _build_idata(groups):
    """Build an ArviZ data object from {group name: xarray.Dataset}."""
    import arviz as az
    import xarray as xr
    return xr.DataTree.from_dict(groups) if _arviz_is_v1() else az.InferenceData(**groups)


def load_seed(folder, relabel):
    """Load one seed's samples (and chains, if saved) and relabel them.

    result.csv is the chain-major flattening of the posterior in
    chain_samples.nc, so the relabelled CSV columns are written back into the
    posterior. Returns (df, idata, n_chain, n_draw); idata is None when the
    seed has no chain_samples.nc, in which case result.csv is one chain.
    """
    import arviz as az

    df = pd.read_csv(folder / "result.csv")
    nc_path = folder / "chain_samples.nc"
    idata = az.from_netcdf(nc_path) if nc_path.exists() else None

    if relabel:
        df = relabel_by_spin(df, component_letters(df.columns))

    if idata is None:
        return df, None, 1, len(df)

    posterior = _get_group(idata, "posterior")
    n_chain, n_draw = posterior.sizes["chain"], posterior.sizes["draw"]
    if len(df) != n_chain * n_draw:
        raise ValueError(f"{folder}: result.csv has {len(df)} rows but chain_samples.nc "
                         f"has {n_chain} x {n_draw} draws")
    if relabel:
        posterior = posterior.copy()
        for name in posterior.data_vars:
            if name in df.columns and posterior[name].dims == ("chain", "draw"):
                values = df[name].to_numpy().reshape(n_chain, n_draw)
                posterior[name] = posterior[name].copy(data=values.astype(posterior[name].dtype))
        _set_group(idata, "posterior", posterior)
    return df, idata, n_chain, n_draw


def seed_autocorrelation(df, idata, n_chain, n_draw):
    """Worst integrated autocorrelation time of one (relabelled) seed.

    Uses every scalar posterior parameter (every numeric result.csv column when
    there is no chain_samples.nc), one trace per chain.
    """
    if idata is not None:
        posterior = _get_group(idata, "posterior")
        names = [n for n in posterior.data_vars
                 if n in df.columns and posterior[n].dims == ("chain", "draw")]
    else:
        names = list(df.select_dtypes("number").columns)
    traces = {n: df[n].to_numpy(dtype=float).reshape(n_chain, n_draw) for n in names}
    return iat_report(traces)


def thin_seed(df, idata, n_draw, thin):
    """Keep every thin-th draw of each chain, in both result.csv and the chains."""
    keep_rows = (np.arange(len(df)) % n_draw) % thin == 0
    df = df[keep_rows].reset_index(drop=True)
    if idata is not None:
        idata = _thin_draws(idata, thin)
    return df, idata


def parse_thin(value, seeds):
    """--thin value -> 'auto' or {seed: K}."""
    text = value.strip().strip("[]() ")
    if text.lower() == "auto":
        return "auto"
    try:
        ks = [int(part) for part in text.replace(" ", ",").split(",") if part]
    except ValueError:
        raise ValueError(f"--thin must be an int, a comma-separated list of ints, or 'auto'; "
                         f"got {value!r}") from None
    if len(ks) == 1:
        ks = ks * len(seeds)
    if len(ks) != len(seeds):
        raise ValueError(f"--thin gave {len(ks)} values but there are {len(seeds)} seeds {seeds}")
    if any(k < 1 for k in ks):
        raise ValueError("--thin values must be >= 1")
    return dict(zip(seeds, ks))


def print_autocorrelation_table(reports):
    print("[combine] autocorrelation (worst parameter per seed, after relabelling):")
    print(f"[combine]   {'seed':>5} {'tau':>9} {'auto K':>7} {'draws/chain':>12} "
          f"{'kept/chain':>11}  worst parameter")
    for seed, r in reports.items():
        flag = "" if r["reliable"] else (
            "   <- lower bound: chain too short to measure tau" if not r["window_found"]
            else f"   <- unreliable: chain < {MIN_CHAIN_LENGTH_IN_TAU} tau")
        print(f"[combine]   {seed:>5} {r['tau']:>9.1f} {r['thin']:>7} {r['n_draw']:>12} "
              f"{-(-r['n_draw'] // r['thin']):>11}  {r['parameter']}{flag}")


def combine_chains(idatas, seeds):
    """Stack every seed's chains along `chain`, tagging each with its seed."""
    import xarray as xr

    # chain x draw must be rectangular: when seeds were thinned by different
    # amounts, keep the first min-length draws of every chain.
    n_draw = min(_get_group(idata, "posterior").sizes["draw"] for idata in idatas)

    groups = {}
    for group in _group_names(idatas[0]):
        datasets = [_get_group(idata, group) for idata in idatas]
        # Renumber `draw` 0..n_draw-1: after thinning by different K the original
        # draw indices differ between seeds and xr.concat would outer-join them.
        datasets = [d.isel(draw=slice(None, n_draw)).assign_coords(draw=np.arange(n_draw))
                    if "draw" in d.dims else d for d in datasets]
        if "chain" not in datasets[0].dims:
            groups[group] = datasets[0]  # e.g. observed_data, shared by all seeds
            continue
        relabelled_chains, offset = [], 0
        for dataset, seed in zip(datasets, seeds):
            n_chain = dataset.sizes["chain"]
            relabelled_chains.append(dataset.assign_coords(
                chain=np.arange(offset, offset + n_chain),
                seed=("chain", np.full(n_chain, seed)),
            ))
            offset += n_chain
        groups[group] = xr.concat(relabelled_chains, dim="chain")
    return _build_idata(groups)


def check_consistent(seed_dirs):
    """Seeds must share a model file; warn on any other config differences."""
    seeds = list(seed_dirs)
    first = seed_dirs[seeds[0]]
    for seed in seeds[1:]:
        if not filecmp.cmp(first / "model_and_priors.py", seed_dirs[seed] / "model_and_priors.py",
                           shallow=False):
            raise ValueError(f"model_and_priors.py differs between seed {seeds[0]} and seed {seed}")

    configs = {s: json.loads((d / "config.json").read_text()) for s, d in seed_dirs.items()
               if (d / "config.json").exists()}
    if not configs:
        return {}
    reference_seed, reference = next(iter(configs.items()))
    for seed, config in configs.items():
        for key in sorted((set(reference) | set(config)) - _PER_SEED_KEYS):
            if reference.get(key) != config.get(key):
                print(f"[combine] Warning: '{key}' differs: seed {reference_seed}="
                      f"{reference.get(key)!r}, seed {seed}={config.get(key)!r}")
    return reference


def main():
    args = _build_parser().parse_args()

    run_dir = Path(args.run_dir).resolve()
    seed_dirs = find_seed_dirs(run_dir)
    if not seed_dirs:
        raise FileNotFoundError(f"No seed<N> folders in {run_dir}")
    seeds = list(seed_dirs)
    thin_arg = parse_thin(args.thin, seeds)

    base_config = check_consistent(seed_dirs)
    run_name = base_config.get("run_name") or run_dir.name

    if args.output_base:
        output_base = Path(args.output_base).resolve()
    elif run_dir.parent.name == "raw":
        output_base = run_dir.parent.parent / "processed"
    else:
        raise ValueError(f"{run_dir} is not inside a 'raw' folder; pass --output-base")
    out_name = f"{run_name}-{args.suffix}" if args.suffix else run_name
    out_dir = output_base / out_name
    if (out_dir / "result.csv").exists() and not args.overwrite and not args.estimate_thin:
        raise FileExistsError(f"{out_dir / 'result.csv'} exists; pass --overwrite to replace it")

    print(f"[combine] run     : {run_name}")
    print(f"[combine] seeds   : {seeds}")
    print(f"[combine] relabel : {args.relabel}")
    print(f"[combine] thin    : {args.thin}")
    if not args.estimate_thin:
        print(f"[combine] output  : {out_dir}")

    loaded, reports = {}, {}
    for seed, folder in seed_dirs.items():
        loaded[seed] = load_seed(folder, args.relabel)
        reports[seed] = seed_autocorrelation(*loaded[seed])
    print_autocorrelation_table(reports)

    if args.estimate_thin:
        auto = ",".join(str(r["thin"]) for r in reports.values())
        print(f"[combine] '--thin auto' would use: --thin {auto}")
        return 0

    thin_by_seed = ({seed: r["thin"] for seed, r in reports.items()}
                    if thin_arg == "auto" else thin_arg)
    print(f"[combine] thin by seed: {thin_by_seed}")

    frames, idatas = [], []
    for seed, folder in seed_dirs.items():
        df, idata, n_chain, n_draw = loaded[seed]
        df, idata = thin_seed(df, idata, n_draw, thin_by_seed[seed])
        print(f"[combine]   seed {seed}: {len(df)} samples (thin {thin_by_seed[seed]}) from {folder}")
        frames.append(df)
        idatas.append(idata)

    columns = [set(df.columns) for df in frames]
    if any(c != columns[0] for c in columns):
        raise ValueError("Seeds have different result.csv columns")
    combined = pd.concat(frames, ignore_index=True)

    has_chains = all(idata is not None for idata in idatas)
    if not has_chains and any(idata is not None for idata in idatas):
        print("[combine] Warning: only some seeds have chain_samples.nc; not writing a combined one")

    out_dir.mkdir(parents=True, exist_ok=True)
    result_csv = out_dir / "result.csv"
    combined.to_csv(result_csv, index=False)
    print(f"[combine] Saved samples: {result_csv} ({len(combined)} rows)")

    model_copy = out_dir / "model_and_priors.py"
    shutil.copyfile(seed_dirs[seeds[0]] / "model_and_priors.py", model_copy)

    if has_chains:
        import arviz as az

        n_draws = sorted({_get_group(i, "posterior").sizes["draw"] for i in idatas})
        if len(n_draws) > 1:
            print(f"[combine] Note: chains have {n_draws} draws after thinning; chain_samples.nc "
                  f"keeps the first {n_draws[0]} of each (result.csv keeps all of them)")
        idata = combine_chains(idatas, seeds)
        chain_samples_path = out_dir / "chain_samples.nc"
        idata.to_netcdf(chain_samples_path)
        print(f"[combine] Saved chains: {chain_samples_path} "
              f"({idata.posterior.sizes['chain']} chains x {idata.posterior.sizes['draw']} draws)")
        summary_path = out_dir / "mcmc_summary.txt"
        with pd.option_context("display.max_rows", None, "display.width", 200):
            summary_path.write_text(az.summary(idata).to_string() + "\n")
        print(f"[combine] Saved summary: {summary_path}")

    config = dict(base_config)
    config.update(
        run_name=run_name,
        processed_name=out_name,
        result_dir=str(out_dir),
        result_csv=str(result_csv),
        model_file_copy=str(model_copy),
        seed=None,
        combined_seeds=seeds,
        combined_from=[str(seed_dirs[s]) for s in seeds],
        samples_per_seed=[len(df) for df in frames],
        relabeled_by_spin=args.relabel,
        thin=args.thin,
        thin_by_seed={str(s): k for s, k in thin_by_seed.items()},
        autocorrelation_by_seed={
            str(s): {"tau": r["tau"], "parameter": r["parameter"], "auto_thin": r["thin"],
                     "reliable": r["reliable"]}
            for s, r in reports.items()
        },
    )
    (out_dir / "config.json").write_text(json.dumps(config, indent=4))
    print(f"[combine] Done. Results in: {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
