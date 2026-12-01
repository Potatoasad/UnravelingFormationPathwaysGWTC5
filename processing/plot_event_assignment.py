"""
Stacked-bar visualization of per-event component-assignment ratios.

Usage
-----
python processing/plot_event_assignment.py --result results/final/processed/fiducial/result.csv

Takes the same --result CSV as processing/event_assignment.py, reads the
event_component_assignment{TAG}.csv it wrote, and writes paginated
ApJ-friendly figures next to it (event_assignment_ratios_stacked{TAG}.pdf plus
one PNG per page). TAG is empty for result.csv, else "_<csv stem>".
The labels are the limiting factor here: fitting every event on one
page-height figure does not leave enough physical vertical space between tick
labels to avoid overlap, so we split across two pages.
"""

import argparse
import sys
from pathlib import Path

# so 'import src...' works regardless of the cwd
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch

from src.plotting.style import (
    AASTEX_TEXT_WIDTH_IN, LATEX_FONT_SIZES_PT,
    default_component_colors, default_component_labels,
)

parser = argparse.ArgumentParser(
    description="Create paginated stacked event-assignment-ratio plots for one run."
)
parser.add_argument("result", nargs="?", default=None,
                    help="Hyperposterior CSV that event_assignment.py was run on (positional).")
parser.add_argument("--result", dest="result_flag", default=None,
                    help="Hyperposterior CSV that event_assignment.py was run on (named).")
args = parser.parse_args()

result_csv = args.result_flag or args.result
if result_csv is None:
    parser.error("a result CSV is required (--result or positional)")
result_csv = Path(result_csv)
if result_csv.suffix != ".csv":
    parser.error(f"--result must be a .csv file, got {result_csv}")
result_folder = result_csv.parent
# same naming as event_assignment.py
tag = "" if result_csv.stem == "result" else f"_{result_csv.stem}"
assignment_csv = result_folder / f"event_component_assignment{tag}.csv"
if not assignment_csv.is_file():
    parser.error(f"{assignment_csv} not found; run processing/event_assignment.py on {result_csv} first")

N_COLUMNS = 2
N_PAGES = 2
FIGURE_HEIGHT_IN = 9.5
BAR_HEIGHT = 0.72

plt.rcParams.update({
    "font.size": LATEX_FONT_SIZES_PT["footnotesize"],
    "axes.labelsize": LATEX_FONT_SIZES_PT["footnotesize"],
    "xtick.labelsize": LATEX_FONT_SIZES_PT["scriptsize"],
    "ytick.labelsize": 5.4,
    "legend.fontsize": LATEX_FONT_SIZES_PT["footnotesize"],
})


def make_figure(page_df, rows_per_column, component_labels, legend_labels, colors):
    """One page: page_df fills the columns top to bottom, rows_per_column each.

    Every column (on every page) spans the same rows_per_column slots, so bars
    have the same height and line up across columns even when the last column
    is short.
    """
    probs = page_df[[f"p_{lab}" for lab in component_labels]].values
    names = page_df["event"].values
    n_events = len(page_df)
    col_bounds = np.minimum(np.arange(N_COLUMNS + 1) * rows_per_column, n_events)

    fig, axes = plt.subplots(
        1,
        N_COLUMNS,
        figsize=(AASTEX_TEXT_WIDTH_IN, FIGURE_HEIGHT_IN),
        dpi=300,
        sharex=True,
    )
    axes = np.atleast_1d(axes)

    for col, ax in enumerate(axes):
        lo, hi = col_bounds[col], col_bounds[col + 1]
        sub = probs[lo:hi]
        sub_names = names[lo:hi]
        n_rows = len(sub)
        y = np.arange(n_rows)

        left = np.zeros(n_rows)
        for k, color in enumerate(colors):
            widths = sub[:, k]
            ax.barh(
                y,
                widths,
                left=left,
                height=BAR_HEIGHT,
                color=color,
                edgecolor="white",
                linewidth=0.4,
            )
            left = left + widths

        ax.set_ylim(-0.5, rows_per_column - 0.5)
        ax.invert_yaxis()
        ax.set_yticks(y)
        ax.set_yticklabels(sub_names)
        ax.set_xlim(0, 1)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.axvline(0.5, color="white", lw=0.45, alpha=0.7)
        # importing src.plotting turns on a global dotted grid, which would
        # draw a line through the middle of every bar
        ax.grid(False)

        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        ax.tick_params(axis="y", length=0, pad=1.0)
        ax.tick_params(axis="x", pad=1.5)

        if col == 0:
            ax.tick_params(axis="y", labelleft=True, labelright=False)
        else:
            ax.yaxis.tick_right()
            ax.tick_params(axis="y", labelleft=False, labelright=True)
            ax.spines["left"].set_visible(False)

    legend_handles = [Patch(facecolor=colors[k], label=legend_labels[k]) for k in range(len(component_labels))]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=len(component_labels),
        frameon=False,
        bbox_to_anchor=(0.5, 0.992),
        borderaxespad=0.1,
    )
    fig.subplots_adjust(left=0.18, right=0.82, bottom=0.07, top=0.94, wspace=0.10)
    return fig


result_df = pd.read_csv(assignment_csv)
component_labels = [c[2:] for c in result_df.columns if c.startswith("p_") and not c.endswith("_std")]
colors = default_component_colors(len(component_labels))
# Processed results are relabelled by spin, so A/B/C/... are Low/Medium/High/...
try:
    legend_labels = default_component_labels(len(component_labels))
except ValueError:
    legend_labels = component_labels

# Group rows by their most probable component, then alphabetize event names
# within each component group.  The categorical order keeps this aligned with
# the component/legend order rather than relying on incidental string ordering.
result_df["top_component"] = pd.Categorical(
    result_df["top_component"], categories=component_labels, ordered=True
)
result_df = result_df.sort_values(
    ["top_component", "event"], ascending=[True, True], kind="stable"
).reset_index(drop=True)

# Fill columns in order with the same number of rows each, so only the very
# last column can be short (e.g. 259 events -> 65, 65 | 65, 64).
rows_per_column = int(np.ceil(len(result_df) / (N_PAGES * N_COLUMNS)))
rows_per_page = rows_per_column * N_COLUMNS

pdf_path = result_folder / f"event_assignment_ratios_stacked{tag}.pdf"
with PdfPages(pdf_path) as pdf:
    for page_index in range(N_PAGES):
        lo, hi = page_index * rows_per_page, (page_index + 1) * rows_per_page
        fig = make_figure(result_df.iloc[lo:hi].reset_index(drop=True), rows_per_column,
                          component_labels, legend_labels, colors)

        png_path = result_folder / f"event_assignment_ratios_stacked{tag}_page{page_index + 1}.png"
        fig.savefig(png_path, bbox_inches="tight")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {png_path}")

print(f"Wrote {pdf_path}")
