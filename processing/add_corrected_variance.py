"""Recompute total_log_variance for finished runs and write result_with_var.csv.

The stored total_log_variance was computed with total_detected taken from the
raw injection file (before the m1 < 300 cut), so N_sel != total_detected and
gravpop added the subsampling term var_sub (~= var_farr), roughly doubling the
selection variance. Here total_detected is set to the number of injection rows
actually in the selection file, which switches var_sub off.

Each run directory must contain result.csv, config.json and model_and_priors.py.
The likelihood is rebuilt from the run's own model file and data files (taken
from config.json). --selection-file overrides the selection fit, e.g. to put
runs sampled with different selection fits on a common footing.

Columns written next to result.csv as result_with_var.csv:
    total_log_variance          corrected total (events + selection)
    total_log_variance_old      value stored by the sampler
    event_log_variance          sum over events of Var(log L_e)
    selection_log_variance      E^2 Var(log xi)

Usage:
    uv run python processing/add_corrected_variance.py results/O4b/2026-09-25-FiducialModel-seed10 \
        results/O4b/2026-10-16-LargerQPrior

    # LargerQPrior draws evaluated with the fiducial run's selection fit
    uv run python processing/add_corrected_variance.py results/O4b/2026-10-16-LargerQPrior \
        --selection-file data/selection_data_final_40_all_samples.h5 \
        --output result_with_var_fiducial_selection.csv
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from gravpop.utils.reading_data import load_dict_h5

NON_PARAMETER_COLUMNS = {"log_likelihood", "total_log_variance"}


def load_likelihood(run_dir, selection_file=None):
    config = json.loads((run_dir / "config.json").read_text())
    spec = importlib.util.spec_from_file_location(f"model_{run_dir.name}", run_dir / "model_and_priors.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    event_data = load_dict_h5(config["event_data_file"])
    selection_file = selection_file or config["selection_fit_file"]
    print(f"  selection fit: {selection_file}")
    selection_data = load_dict_h5(selection_file)
    HL, _ = module.get_hyper_likelihood_and_priors(event_data, selection_data)

    # Use the number of injections actually in the file, whatever the file says.
    stored = int(HL.selection_data.total_detected)
    if stored != HL.N_sel:
        print(f"  WARNING: {selection_file} has total_detected={stored} "
              f"but {HL.N_sel} rows; using {HL.N_sel}")
    HL.selection_data.total_detected = HL.N_sel
    return HL


def make_variance_function(HL):
    @jax.jit
    def variances(params):
        event_log_weights = HL.get_event_log_weights(params)
        _, event_var = HL.get_event_total_log_likelihood_and_var(event_log_weights)
        selection_log_weights = HL.get_selection_log_weights(params)
        _, selection_var = HL.get_selection_total_log_likelihood_and_var(selection_log_weights)
        return jnp.sum(event_var), HL.E**2 * selection_var
    return variances


def process_run(run_dir, selection_file=None, output="result_with_var.csv"):
    run_dir = Path(run_dir)
    print(f"\n== {run_dir}")
    df = pd.read_csv(run_dir / "result.csv")
    HL = load_likelihood(run_dir, selection_file)
    variances = make_variance_function(HL)

    parameter_columns = [c for c in df.columns if c not in NON_PARAMETER_COLUMNS]
    values = df[parameter_columns].to_numpy(dtype=np.float32)

    event_var = np.empty(len(df))
    selection_var = np.empty(len(df))
    start = time.time()
    for i, row in enumerate(values):
        params = dict(zip(parameter_columns, map(jnp.asarray, row)))
        params.setdefault("mmax", jnp.asarray(300.0))
        ev, sv = variances(params)
        event_var[i], selection_var[i] = float(ev), float(sv)
        if i == 0:
            print(f"  compiled in {time.time() - start:.0f}s")
        elif i % 1000 == 0:
            print(f"  {i}/{len(df)}  ({time.time() - start:.0f}s)")

    out = df.copy()
    if "total_log_variance" in out:
        out["total_log_variance_old"] = out["total_log_variance"]
    out["event_log_variance"] = event_var
    out["selection_log_variance"] = selection_var
    out["total_log_variance"] = event_var + selection_var
    out.to_csv(run_dir / output, index=False)

    new = out["total_log_variance"]
    print(f"  wrote {run_dir / output}")
    print(f"  new  median {new.median():.3f}  frac>1 {(new > 1).mean():.3f}")
    if "total_log_variance_old" in out:
        old = out["total_log_variance_old"]
        print(f"  old  median {old.median():.3f}  frac>1 {(old > 1).mean():.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--selection-file", default=None,
                        help="selection fit to use instead of the one in each run's config.json")
    parser.add_argument("--output", default="result_with_var.csv",
                        help="output file name, written inside each run directory")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        process_run(run_dir, args.selection_file, args.output)


if __name__ == "__main__":
    main()
