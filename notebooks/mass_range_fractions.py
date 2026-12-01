import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Subpopulation fractions in a primary-mass range

    For one hyperposterior draw, component $k$ contributes
    $f_k(m_1) = p(m_1)\,\eta_k(m_1)$, and $\sum_k \eta_k(m_1) = 1$ at every mass.
    For a range $m_{\rm lo} < m_1 < m_{\rm hi}$:

    - **fraction of all BBHs** in the range and in component $k$:
      $\int_{m_{\rm lo}}^{m_{\rm hi}} f_k\,dm_1 \big/ \int_{m_{\min}}^{m_{\max}} p(m_1)\,dm_1$.
      Summed over $k$, it is the fraction of all BBHs in the range.
    - **fraction of BBHs in the range** that are in component $k$: the same
      vector divided by its sum (a simplex).

    "All BBHs" is the astrophysical population of the model (not
    detection-weighted), over the mass model's range $3$–$300\,M_\odot$.
    Each number is a posterior: median and 90% equal-tailed interval over
    hyperposterior draws. Computed by
    `src/analysis/component_mass.py::ComponentMassContributions`.
    """)
    return


@app.cell(hide_code=True)
def _():
    import sys
    from pathlib import Path

    REPO_ROOT = Path(__file__).resolve().parent.parent
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from src.module_env import load_modules

    # gravpop's model files may pull in Julia-backed packages
    load_modules("gcc", "julia", unless_found=("julia",))
    return Path, REPO_ROOT


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from gravpop import load_run

    from src.analysis.component_mass import ComponentMassContributions
    from src.plotting.relabeling import relabel_by_spin
    from src.plotting.style import (
        APJ_HALF_COLUMN_WIDTH_IN, apply_matplotlib_rcparams, component_letters,
        default_component_colors, default_component_labels,
    )

    apply_matplotlib_rcparams()
    return (
        APJ_HALF_COLUMN_WIDTH_IN,
        ComponentMassContributions,
        component_letters,
        default_component_colors,
        default_component_labels,
        load_run,
        mo,
        np,
        pd,
        plt,
        relabel_by_spin,
    )


@app.cell(hide_code=True)
def _(REPO_ROOT, mo):
    PROCESSED = REPO_ROOT / "results" / "final" / "processed"
    _options = sorted(
        p.name for p in PROCESSED.iterdir()
        if (p / "result.csv").is_file() and (p / "model_and_priors.py").is_file()
    )
    _cli = mo.cli_args().get("result")
    result_choice = mo.ui.dropdown(
        options=_options,
        value=_cli if _cli in _options else ("fiducial" if "fiducial" in _options else _options[0]),
        label="Result in results/final/processed/",
    )
    result_choice
    return PROCESSED, result_choice


@app.cell(hide_code=True)
def _(
    ComponentMassContributions,
    PROCESSED,
    component_letters,
    default_component_colors,
    default_component_labels,
    load_run,
    mo,
    pd,
    relabel_by_spin,
    result_choice,
):
    result_folder = PROCESSED / result_choice.value
    with mo.status.spinner(f"Loading {result_folder.name} ..."):
        run = load_run(str(result_folder / "model_and_priors.py"))
        _df_raw = pd.read_csv(result_folder / "result.csv")
        n_components = next(n for n in (4, 3) if f"mu_chi_1_{'abcd'[n - 1]}" in _df_raw.columns)
        letters = component_letters(n_components)
        labels = default_component_labels(n_components)
        colors = default_component_colors(n_components)
        # same per-draw spin relabelling as the plots, so k = 0, 1, ... is Low, Medium, ... spin
        df = relabel_by_spin(_df_raw, letters)

        _full_model = run["HL"].models[0]
        contributions = ComponentMassContributions(
            mass_model=_full_model.models[0],
            mixing_model=_full_model.models[2].mixing_model,
            m_min=3.0, m_max=300.0,
        )
        # per-draw normaliser: integral of p(m_1) over (m_min, m_max)
        total_full = contributions.probability(df)

    mo.md(
        f"**{result_folder.name}**: {len(df):,} hyperposterior draws, {n_components} components "
        f"({', '.join(labels)}). Evaluated "
        rf"$\int_3^{{300}} p(m_1)\,dm_1$ across draws: "
        f"{total_full.min():.3f}–{total_full.max():.3f} (divided out below)."
    )
    return colors, contributions, df, labels, letters, total_full


@app.cell(hide_code=True)
def _(mo):
    m_lo = mo.ui.number(start=3.0, stop=300.0, step=0.5, value=5.0, label=r"$m_{\rm lo}\,[M_\odot]$")
    m_hi = mo.ui.number(start=3.0, stop=300.0, step=0.5, value=10.0, label=r"$m_{\rm hi}\,[M_\odot]$")
    ranges_text = mo.ui.text_area(
        value="3-10\n10-20\n20-40\n40-100\n100-300",
        label="More ranges (one 'lo-hi' per line), summarised in the table further down",
        rows=6,
    )
    mo.vstack([mo.hstack([m_lo, m_hi], justify="start"), ranges_text])
    return m_hi, m_lo, ranges_text


@app.cell(hide_code=True)
def _(contributions, labels, np, pd, total_full):
    def summarize(values):
        lower, median, upper = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
        return median, lower, upper

    def range_table(params, mass_range):
        """One row per component plus 'All components', for one mass range."""
        absolute = contributions.integral(params, mass_range) / total_full[:, None]  # (D, K)
        in_range = absolute.sum(axis=1)
        relative = absolute / in_range[:, None]
        rows = []
        for k, label in enumerate(labels):
            a, r = summarize(absolute[:, k]), summarize(relative[:, k])
            rows.append({"component": label,
                         "of all BBHs": f"{a[0]:.3f} (+{a[2] - a[0]:.3f} / -{a[0] - a[1]:.3f})",
                         "of BBHs in range": f"{r[0]:.3f} (+{r[2] - r[0]:.3f} / -{r[0] - r[1]:.3f})"})
        t = summarize(in_range)
        rows.append({"component": "All components",
                     "of all BBHs": f"{t[0]:.3f} (+{t[2] - t[0]:.3f} / -{t[0] - t[1]:.3f})",
                     "of BBHs in range": "1"})
        return pd.DataFrame(rows), absolute

    return range_table, summarize


@app.cell(hide_code=True)
def _(df, m_hi, m_lo, mo, range_table):
    mo.stop(not m_lo.value < m_hi.value, mo.md("**Need m_lo < m_hi.**"))
    selected_table, selected_absolute = range_table(df, (m_lo.value, m_hi.value))
    mo.vstack([
        mo.md(rf"### ${m_lo.value:g} < m_1 < {m_hi.value:g}\,M_\odot$ — median (+/- to the 5%/95% quantiles)"),
        selected_table,
    ])
    return (selected_absolute,)


@app.cell(hide_code=True)
def _(
    APJ_HALF_COLUMN_WIDTH_IN,
    colors,
    contributions,
    df,
    labels,
    m_hi,
    m_lo,
    np,
    plt,
    total_full,
):
    # median p(m_1) eta_k(m_1) (each draw scaled by its own normaliser), range shaded
    _rng = np.random.default_rng(0)
    _draws = _rng.choice(len(df), size=min(2000, len(df)), replace=False)
    _f = contributions.evaluate(params=df.iloc[_draws]) / total_full[_draws, None, None]  # (D, K, N)
    _m = np.asarray(contributions.grid["mass_1_source"])
    _fig, _ax = plt.subplots(figsize=(1.6 * APJ_HALF_COLUMN_WIDTH_IN, APJ_HALF_COLUMN_WIDTH_IN), dpi=150)
    for _k, (_label, _color) in enumerate(zip(labels, colors)):
        _ax.plot(_m, np.median(_f[:, _k], axis=0), color=_color, lw=1.5, label=_label)
    _ax.plot(_m, np.median(_f.sum(axis=1), axis=0), color="black", ls=":", lw=1.5, label="Total")
    _ax.axvspan(m_lo.value, m_hi.value, color="0.85", zorder=0)
    _ax.set_xscale("log")
    _ax.set_yscale("log")
    _ax.set_xlim(3, 300)
    _ax.set_ylim(bottom=1e-5)
    _ax.set_xlabel(r"$m_1\,[M_\odot]$")
    _ax.set_ylabel(r"$p(m_1)\,\eta_k(m_1)\,[M_\odot^{-1}]$")
    _ax.legend(loc="upper right", fontsize=8)
    _fig
    return


@app.cell(hide_code=True)
def _(selected_absolute, labels, mo, np, plt):
    # posterior of each component's share of all BBHs in the selected range
    _fig, _ax = plt.subplots(figsize=(5, 2.6), dpi=150)
    _bins = np.linspace(0, max(1e-6, selected_absolute.max()), 50)
    for _k, _label in enumerate(labels):
        _ax.hist(selected_absolute[:, _k], bins=_bins, histtype="step", lw=1.5, label=_label, density=True)
    _ax.hist(selected_absolute.sum(axis=1), bins=_bins, histtype="step", lw=1.5, color="black", ls=":",
             label="All components", density=True)
    _ax.set_xlabel("fraction of all BBHs in the range")
    _ax.legend(fontsize=7)
    mo.vstack([mo.md("Posterior of the selected range's fractions"), _fig])
    return


@app.cell(hide_code=True)
def _(df, mo, pd, range_table, ranges_text):
    def _parse(text):
        ranges = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            lo, hi = (float(x) for x in line.replace(",", "-").split("-"))
            ranges.append((lo, hi))
        return ranges

    try:
        _ranges = _parse(ranges_text.value)
    except ValueError:
        mo.stop(True, mo.md("Could not parse the ranges: use one `lo-hi` per line, e.g. `5-10`."))

    _tables = []
    for _lo, _hi in _ranges:
        _t, _ = range_table(df, (_lo, _hi))
        _tables.append(_t.assign(range=f"{_lo:g}-{_hi:g}").set_index(["range", "component"]))
    all_ranges_table = pd.concat(_tables)
    mo.vstack([mo.md("### All ranges"), all_ranges_table])
    return (all_ranges_table,)


if __name__ == "__main__":
    app.run()
