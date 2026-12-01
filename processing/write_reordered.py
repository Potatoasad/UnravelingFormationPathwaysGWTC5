"""Write result_reordered.csv: result.csv relabelled so a < b < c in mean spin.

Uses the same relabelling as processing/plots.py (src.plotting.relabeling.
relabel_by_spin): on every draw, components are reordered by
0.5 * (mu_chi_1 + mu_chi_2), and every per-component column moves with them,
including the eta_spin_comp*_regime* fractions. Correlation columns the run
fixed rather than sampled (rho_chi_*, rho_cos_tilt_*) are appended at their
fixed value 1e-6, as plots.py does for gravpop's PPD sampler.

Usage:
    uv run python processing/write_reordered.py results/<run_dir> [more run dirs ...]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.plotting.relabeling import relabel_by_spin, spin_order  # noqa: E402

FIXED_CORRELATION_VALUE = 1e-6


def write_reordered(run_dir):
    run_dir = Path(run_dir)
    raw = pd.read_csv(run_dir / "result.csv")
    letters = sorted(c.removeprefix("mu_chi_1_") for c in raw.columns if c.startswith("mu_chi_1_"))

    reordered = relabel_by_spin(raw, letters)
    for base in ("rho_chi", "rho_cos_tilt"):
        for letter in letters:
            if f"{base}_{letter}" not in reordered.columns:
                reordered[f"{base}_{letter}"] = FIXED_CORRELATION_VALUE

    out = run_dir / "result_reordered.csv"
    reordered.to_csv(out, index=False)

    # Raw labels in increasing-spin order per draw, e.g. "bca". A chain usually
    # settles on one ordering; draws off the most common one are label switches.
    states = pd.Series(["".join(letters[j] for j in row) for row in spin_order(raw, letters)])
    counts = states.value_counts()
    switched = 100 * (1 - counts.iloc[0] / len(states))
    print(f"{out}: {len(reordered)} draws, label switches on {switched:.1f}% "
          f"({', '.join(f'{s} {n}' for s, n in counts.items())})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    for run_dir in parser.parse_args().run_dirs:
        write_reordered(run_dir)


if __name__ == "__main__":
    main()
