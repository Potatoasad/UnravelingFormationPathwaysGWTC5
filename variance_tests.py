import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Variance of the log-likelihood estimator

    Compares $\mathrm{Var}(\log L)$ (the `total_log_variance` column saved by
    every run) across the final models in `results/final/processed/`. The
    *Fiducial vs broad q priors* histogram is the right panel of the paper's
    broader-mass-ratio-hyperprior figure.

    ```bash
    .venv/bin/python variance_tests.py                          # thinned folders (default)
    .venv/bin/python variance_tests.py --variant ""             # unthinned where they exist
    .venv/bin/marimo edit variance_tests.py                     # interactively
    .venv/bin/marimo edit variance_tests.py -- --variant ""
    ```

    Writes to `results/final/processed/variance_tests/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    import sys
    from pathlib import Path

    REPO = Path(__file__).resolve().parent
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))

    from src.module_env import load_modules

    load_modules("latex")  # text.usetex below; no-op outside notebooks or if latex is on PATH
    return Path, REPO


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    cs = sns.color_palette("colorblind")
    plt.rcParams["text.usetex"] = True
    return cs, mo, np, pd, plt


@app.cell(hide_code=True)
def _(REPO, mo, pd):
    import argparse

    _parser = argparse.ArgumentParser()
    _parser.add_argument("--variant", default="-thinned",
                         help="'-thinned' (default) or '' for unthinned folders, where they exist")
    _args, _ = _parser.parse_known_args(
        [f"--{k}={v}" for k, v in mo.cli_args().items()] if mo.running_in_notebook() else None
    )
    VARIANT = _args.variant

    PROCESSED = REPO / "results" / "final" / "processed"
    OUTPUT = PROCESSED / "variance_tests"
    OUTPUT.mkdir(parents=True, exist_ok=True)

    MODELS = {
        "fiducial": "Fiducial",
        "broad_q": r"Broad $q$ priors",
        "four_components": "Four subpopulations",
        "four_regimes": "Four flat regions",
        "spin_magnitude_correlations": "Spin-magnitude correlations",
    }

    def result_folder(model):
        preferred = PROCESSED / f"{model}{VARIANT}"
        return preferred if preferred.is_dir() else PROCESSED / f"{model}-thinned"

    folders = {m: result_folder(m) for m in MODELS if (result_folder(m) / "result.csv").is_file()}
    dfs = {m: pd.read_csv(f / "result.csv") for m, f in folders.items()}

    mo.md("Loaded: " + ", ".join(f"`{f.relative_to(REPO)}` ({len(dfs[m]):,} draws)" for m, f in folders.items()))
    return MODELS, OUTPUT, dfs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fiducial vs broad $q$ priors (paper figure, right panel)
    """)
    return


@app.cell
def _(MODELS, OUTPUT, cs, dfs, np, plt):
    fig_var2, ax_var2 = plt.subplots(1)
    for i2, r2 in enumerate(["fiducial", "broad_q"]):
        ax_var2.hist(dfs[r2]["total_log_variance"], color=cs[i2], label=MODELS[r2],
                     alpha=0.5, bins=np.linspace(0, 3, 50), density=True, zorder=0)
        ax_var2.hist(dfs[r2]["total_log_variance"], color=cs[i2], histtype="step",
                     alpha=1, bins=np.linspace(0, 3, 50), density=True, zorder=0)
    ax_var2.axvline(1, label=r"$\textrm{Var}(\log L) = 1$", linestyle="--")
    ax_var2.set_xlabel(r"$\textrm{Var}(\log L)$")
    ax_var2.grid(zorder=-4, linestyle="--")
    ax_var2.set_xlim((0.4, 3.5))
    ax_var2.legend(frameon=True)
    fig_var2.savefig(OUTPUT / "Fiducial_vs_Broadq.png", dpi=200)
    fig_var2
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## All final models
    """)
    return


@app.cell
def _(MODELS, OUTPUT, cs, dfs, np, plt):
    fig_var, ax_var = plt.subplots(1, figsize=(7, 5))
    for i0, r0 in enumerate(dfs):
        ax_var.hist(dfs[r0]["total_log_variance"], color=cs[i0], label=MODELS[r0],
                    alpha=0.5, bins=np.linspace(0, 3, 50), density=True, zorder=0)
        ax_var.hist(dfs[r0]["total_log_variance"], color=cs[i0], histtype="step",
                    alpha=1, bins=np.linspace(0, 3, 50), density=True, zorder=0)
    ax_var.axvline(1, label=r"$\textrm{Var}(\log L) = 1$", linestyle="--", color="black")
    ax_var.set_xlabel(r"$\textrm{Var}(\log L)$")
    ax_var.grid(zorder=-4, linestyle="--")
    ax_var.set_xlim((0.4, 3.5))
    ax_var.legend(frameon=True)
    fig_var.savefig(OUTPUT / "variance_all_models.png", dpi=200)
    fig_var
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How the variance changes with other hyperparameters
    """)
    return


@app.cell
def _(MODELS, OUTPUT, cs, dfs):
    from plot_helper import make_corner_plot, makedict

    _runs = ["fiducial", "broad_q"]
    fig_cor, ax_cor = make_corner_plot(
        all_data=[makedict(dfs[r1]) for r1 in _runs],
        model_labels=[MODELS[r1] for r1 in _runs],
        variables=["sigpp_1", "sigpp_2", "sigma_mass_ratio_b", "total_log_variance"],
        variable_labels=[r"$\sigma_{m_1}^1$", r"$\sigma_{m_1}^2$", r"$\sigma_{q}^B$", r"$\textrm{Var}(\log L)$"],
        colors=cs, linestyles=["-"] * 10, hist_linewidth=1,
        scatter_kwargs=dict(s=1, alpha=0.1),
        figsize=(10, 7),
        label_fontsize=12, legend_fontsize=12, tick_labelsize=10, CI_fontsize=4,
    )
    fig_cor.savefig(OUTPUT / "variance_vs_hyperparameters_corner.png", dpi=200, bbox_inches="tight")
    fig_cor
    return


if __name__ == "__main__":
    app.run()
