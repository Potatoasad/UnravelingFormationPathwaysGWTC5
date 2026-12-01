import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Template

    Copy this notebook to start a new processing script. It runs three ways:

    - `python processing/template.py --result results/O4b/<run>`
    - `marimo edit processing/template.py -- --result results/O4b/<run>`
    - `marimo edit processing/template.py`, then pick the run's `model_and_priors.py`
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Preamble
    """)
    return


@app.cell(hide_code=True)
def _():
    import sys as _sys
    from pathlib import Path as _Path

    # so 'import src...' works regardless of the cwd marimo was launched from
    _REPO_ROOT = _Path(__file__).resolve().parent.parent
    if str(_REPO_ROOT) not in _sys.path:
        _sys.path.insert(0, str(_REPO_ROOT))

    from src.module_env import load_modules as _load_modules

    # LaTeX for matplotlib (julia comes along, but truncatedgaussianmixtures can
    # install its own); must run before matplotlib is imported
    module_env = _load_modules("gcc", "julia", "latex")
    return (module_env,)


@app.cell(hide_code=True)
def imports(module_env):
    module_env  # dependency: the module_env cell must run before matplotlib is imported
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from gravpop import load_run

    import marimo_argparse as argparse
    from src.plotting.style import apply_matplotlib_rcparams

    apply_matplotlib_rcparams()
    return Path, argparse, load_run, mo, pd


@app.cell(hide_code=True)
def arguments(Path, argparse, mo):
    REPO_ROOT = Path(__file__).resolve().parent.parent
    MODEL_FILE_NAME = "model_and_priors.py"

    def run_folder(s):
        # absolute, like the file browser returns; must hold a model_and_priors.py
        path = Path(s).resolve()
        if not (path / MODEL_FILE_NAME).is_file():
            raise argparse.ArgumentTypeError(f"no {MODEL_FILE_NAME} in {path}")
        return path

    parser = argparse.ArgumentParser(description="Template processing script")
    parser.add_argument(
        "--result", type=run_folder, default=None,
        help=f"run folder (the one containing {MODEL_FILE_NAME})",
        widget=lambda v: mo.ui.file_browser(
            initial_path=v or REPO_ROOT / "results",
            value=v / MODEL_FILE_NAME if v else None,
            filetypes=[".py"], multiple=False, restrict_navigation=False,
            filter=lambda p: p.is_dir() or p.name == MODEL_FILE_NAME,
            label=f"Select the run's `{MODEL_FILE_NAME}`",
        ),
        from_widget=lambda files: files[0].path.parent if files else None,
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        widget=lambda v: mo.ui.number(value=v, step=1, label="seed"),
    )
    form = parser.ui()
    form
    return MODEL_FILE_NAME, form, parser


@app.cell(hide_code=True)
def resolve_args(form, parser):
    args = parser.parse_args(ui=form)
    if args.result is None:
        parser.error("--result is required")
    args
    return (args,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Processing
    """)
    return


@app.cell
def load(MODEL_FILE_NAME, args, load_run, pd):
    run = load_run(str(args.result / MODEL_FILE_NAME))
    df = pd.read_csv(args.result / "result.csv")
    df.head()
    return df, run


@app.cell
def _(df):
    # analysis goes here
    df.describe()
    return


@app.cell
def _(run):
    run["HL"]
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
