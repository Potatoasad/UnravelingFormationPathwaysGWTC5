"""Pick a gravpop result folder from a marimo notebook, or from the CLI.

Every notebook in this repo that plots or post-processes a run takes a
`--result <folder>` argument pointing at that run's output directory (the one
containing `result.csv`, `chain_samples.nc`, and `model_and_priors.py`).

- Running as a plain script (`python notebook.py ...`): `--result` (or a bare
  positional argument) is required.
- Running under marimo with `--result` already supplied (e.g. `marimo run
  notebook.py -- --result ...`): that value is used, no UI is shown.
- Running under marimo with no `--result`: a file browser is shown instead --
  select the run's `model_and_priors.py` and click "Use this folder" to
  confirm. Nothing downstream computes until you do (see `resolve_result_path`).
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import marimo as mo

MODEL_FILE_NAME = "model_and_priors.py"


def load_model_attrs(result_dir, attr_names):
    """Read attr_names off <result_dir>/model_and_priors.py; None if absent."""
    model_path = Path(result_dir) / MODEL_FILE_NAME
    attrs = {name: None for name in attr_names}
    if model_path.exists():
        spec = importlib.util.spec_from_file_location("model_and_priors", model_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in attr_names:
            attrs[name] = getattr(module, name, None)
    return attrs


def parse_script_result(description: str = "gravpop result folder") -> str:
    """Parse `--result`/positional `result`; required outside marimo."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("result", nargs="?", default=None, help="Path to a result folder (positional)")
    parser.add_argument("--result", dest="result_flag", default=None, help="Path to a result folder (named)")
    parsed, _ = parser.parse_known_args()
    result = parsed.result_flag or parsed.result
    if result is None:
        parser.error("--result is required when running as a script")
    return result


def make_result_picker(initial_path: Path | str | None = None):
    """Build the (cli_result, result_picker, confirm_button) triple for a cell.

    Assign all three directly to notebook globals and display the last two
    (e.g. `mo.vstack([result_picker, confirm_button])`); pass them straight
    through to `resolve_result_path` in a later cell.
    """
    if not mo.running_in_notebook():
        return parse_script_result(), None, None

    cli_result = mo.cli_args().get("result")
    if cli_result:
        return cli_result, None, None

    result_picker = mo.ui.file_browser(
        initial_path=initial_path or Path.cwd(),
        selection_mode="file",
        filetypes=[".py"],
        filter=lambda p: p.name == MODEL_FILE_NAME,
        multiple=False,
        label=f"Navigate to a run folder and select its `{MODEL_FILE_NAME}`",
    )
    confirm_button = mo.ui.run_button(label="Use this folder")
    return None, result_picker, confirm_button


def resolve_result_path(cli_result, result_picker, confirm_button) -> str | None:
    """The chosen result folder as a string, or None outside a notebook run.

    Calls `mo.stop` (raising `MarimoStopError`) until a file is picked *and*
    confirmed, so nothing downstream of this cell computes on every click.
    """
    if cli_result:
        return cli_result
    if result_picker is None:
        return None

    mo.stop(
        not result_picker.value,
        mo.md(
            f"Navigate into a run folder and click its **{MODEL_FILE_NAME}** "
            "to select that run."
        ),
    )
    selected_dir = Path(result_picker.value[0].path).parent
    mo.stop(
        not confirm_button.value,
        mo.md(f"Selected **{selected_dir}**. Click **Use this folder** to load it."),
    )
    return str(selected_dir)


def build_args(result_path: str | None, attr_names) -> dict:
    """{'result': ..., **model_and_priors attrs}, all None if no folder yet."""
    args = {"result": result_path}
    if result_path is not None:
        args.update(load_model_attrs(result_path, attr_names))
    else:
        args.update({name: None for name in attr_names})
    return args
