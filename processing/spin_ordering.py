import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import argparse
    import importlib.util
    import re
    import sys
    from pathlib import Path
    import gravpop as gp
    from plot_helper import make_corner_plot, makedict, make_2D_comparison2
    import numpy as np
    import pandas as pd

    return Path, argparse, importlib, mo, np, pd, re


@app.cell(hide_code=True)
def _(Path, argparse, importlib, mo):
    MODEL_ATTR_NAMES = [
        "N_COMPONENTS",
        "N_REGIMES",
        "TILT_MIXTURE_OR_GAUSSIAN",
        "MIN_BREAK_MASS",
        "SIGMA_MASS_PEAK_LOW",
        "RUN_NAME",
    ]

    MODEL_FILE_NAME = "model_and_priors.py"


    def load_model_attrs(result_dir):
        model_path = Path(result_dir) / MODEL_FILE_NAME
        attrs = {name: None for name in MODEL_ATTR_NAMES}
        if model_path.exists():
            spec = importlib.util.spec_from_file_location("model_and_priors", model_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for name in MODEL_ATTR_NAMES:
                attrs[name] = getattr(module, name, None)
        return attrs


    def _parse_script_result():
        parser = argparse.ArgumentParser(description="Spin ordering analysis")
        parser.add_argument(
            "result",
            nargs="?",
            default=None,
            help="Path to a result folder (positional)",
        )
        parser.add_argument(
            "--result",
            dest="result_flag",
            default=None,
            help="Path to a result folder (named)",
        )
        parsed, _ = parser.parse_known_args()
        result = parsed.result_flag or parsed.result
        if result is None:
            parser.error("--result is required when running as a script")
        return result


    if mo.running_in_notebook():
        cli_result = mo.cli_args().get("result")
        if cli_result:
            result_picker = None
            confirm_button = None
        else:
            result_picker = mo.ui.file_browser(
                initial_path=Path.cwd(),
                selection_mode="file",
                filetypes=[".py"],
                filter=lambda p: p.name == MODEL_FILE_NAME,
                multiple=False,
                label=f"Navigate to a run folder and select its `{MODEL_FILE_NAME}`",
            )
            confirm_button = mo.ui.run_button(label="Use this folder")
    else:
        cli_result = _parse_script_result()
        result_picker = None
        confirm_button = None

    mo.vstack([result_picker, confirm_button]) if result_picker is not None else None
    return (
        MODEL_ATTR_NAMES,
        MODEL_FILE_NAME,
        cli_result,
        confirm_button,
        load_model_attrs,
        result_picker,
    )


@app.cell(hide_code=True)
def _(
    MODEL_ATTR_NAMES,
    MODEL_FILE_NAME,
    Path,
    cli_result,
    confirm_button,
    load_model_attrs,
    mo,
    result_picker,
):
    if cli_result:
        result_path = cli_result
    elif result_picker is not None:
        mo.stop(
            not result_picker.value,
            mo.md(
                f"Navigate into a run folder and click its **{MODEL_FILE_NAME}** "
                "to select that run."
            ),
        )
        _selected_dir = Path(result_picker.value[0].path).parent
        mo.stop(
            not confirm_button.value,
            mo.md(
                f"Selected **{_selected_dir}**. "
                "Click **Use this folder** to load it."
            ),
        )
        result_path = str(_selected_dir)
    else:
        result_path = None

    ARGS = {"result": result_path}
    if result_path is not None:
        ARGS.update(load_model_attrs(result_path))
    else:
        ARGS.update({name: None for name in MODEL_ATTR_NAMES})

    ARGS
    return (ARGS,)


@app.cell
def _(ARGS, pd):
    df = pd.read_csv(f"{ARGS['result']}/result.csv")
    df
    return (df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Preprocessing

    We will now process the raw samples and reorder the spin subpopulations.
    Let
    $$
    \tilde{\mu}_I = \frac{\mu_{\chi_1}^{I} + \mu_{\chi_2}^{I}}{2}
    $$
    Then we impose $\tilde{\mu}_A < \tilde{\mu}_B < \tilde{\mu}_C < \tilde{\mu}_D$ by relabelling ALL hyperparameters that carry the subpopulation lable $I \in {A,B,C,D}$ to follow the constraint.
    """)
    return


@app.cell
def spin_reorder_fn(np, pd, re):
    # Match names ending in an underscore and a single lowercase letter,
    # e.g. 'sigma_chi_1_a' -> base 'sigma_chi_1', component 'a'
    COMPONENT_SUFFIX_RE = re.compile(r"^(.*)_([a-z])$")
    # Match component-fraction names by index instead of letter,
    # e.g. 'eta_spin_comp0_regime1' -> index 0, suffix '_regime1'
    ETA_COMPONENT_RE = re.compile(r"^eta_spin_comp(\d+)(_.+)$")


    def spin_reorder(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Relabel component-suffixed hyperparameters draw-by-draw.

        At every draw, components are relabelled A/B/C/... in increasing order
        of 0.5 * (mu_chi_1 + mu_chi_2), and every hyperparameter carrying a
        component label (a trailing "_<letter>", or "eta_spin_comp<index>_...")
        moves with it. Returns the relabelled dataframe and, per draw, the raw
        component labels in increasing-score order (e.g. "BACD" means B had
        the lowest score, so B and A were swapped into A's and B's slots).
        """

        # Use mu_chi_..._x to find the component label set
        first = {col.removeprefix("mu_chi_1_") for col in df.columns if col.startswith("mu_chi_1_")}
        second = {col.removeprefix("mu_chi_2_") for col in df.columns if col.startswith("mu_chi_2_")}

        # order them alphabetically
        components = sorted(first & second)

        # compute per sample 'score' (average of primary and secondary spin mag)
        scores = np.column_stack(
            [0.5 * (df[f"mu_chi_1_{c}"] + df[f"mu_chi_2_{c}"]) for c in components]
        )
        # order by axis
        order = np.argsort(scores, axis=1, kind="stable")
        # the raw label that landed in each position, e.g. "BACD"
        relabel_state = pd.Series(
            ["".join(components[i].upper() for i in row) for row in order],
            index=df.index,
            name="relabel_state",
        )

        df_reordered = df.copy()

        # every '<base>_<component>' hyperparameter that shares the component set
        letter_bases = sorted({
            match.group(1)
            for col in df.columns
            if (match := COMPONENT_SUFFIX_RE.match(col)) and match.group(2) in components
        })
        for base in letter_bases:
            block = df[[f"{base}_{c}" for c in components]].to_numpy()
            # move each row's values into their new component slots
            reordered = np.take_along_axis(block, order, axis=1)
            for index, component in enumerate(components):
                df_reordered[f"{base}_{component}"] = reordered[:, index]

        # every distinct 'eta_spin_comp<index>_<suffix>' block, keyed by suffix
        eta_suffixes = sorted({
            match.group(2) for col in df.columns if (match := ETA_COMPONENT_RE.match(col))
        })
        for suffix in eta_suffixes:
            block = df[[f"eta_spin_comp{i}{suffix}" for i in range(len(components))]].to_numpy()
            # same per-row permutation, indexed by component position not letter
            reordered = np.take_along_axis(block, order, axis=1)
            for index in range(len(components)):
                df_reordered[f"eta_spin_comp{index}{suffix}"] = reordered[:, index]

        return df_reordered, relabel_state

    return (spin_reorder,)


@app.cell
def apply_spin_reorder(df, mo, spin_reorder):
    df_reordered, relabel_state = spin_reorder(df)

    # grouped count of every raw-label permutation seen, low-to-high score order
    identity_state = "".join(sorted(relabel_state.iloc[0]))
    relabel_counts = relabel_state.value_counts().rename("count").to_frame()
    relabel_counts["percent"] = 100 * relabel_counts["count"] / len(relabel_state)
    percent_swapped = 100 * (relabel_state != identity_state).mean()

    mo.vstack([
        mo.md(f"**{percent_swapped:.1f}%** of draws needed relabelling."),
        relabel_counts,
    ])
    return (df_reordered,)


@app.cell
def _(df_reordered):
    df_reordered
    return


@app.cell
def save_spin_reordered(ARGS, Path, df_reordered, mo):
    output_path = Path(ARGS["result"]) / "result_spin_reordered.csv"
    df_reordered.to_csv(output_path, index=False)
    mo.md(f"Saved reordered draws to `{output_path}`")
    return


if __name__ == "__main__":
    app.run()
