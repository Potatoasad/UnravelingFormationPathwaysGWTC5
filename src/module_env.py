"""Pull Lmod modules (e.g. LaTeX) into a running notebook's environment.

marimo and Jupyter kernels don't inherit `module load`s from the shell that
would normally set up a script's environment, so the first cell of a notebook
calls

    load_modules("gcc", "julia", "latex")

It does nothing unless running in a marimo or Jupyter notebook *and* one of
`unless_found` is missing from PATH; list an executable there for each module
you rely on.
Call it before importing matplotlib: matplotlib caches its executable lookups,
so a missing `latex` stays missing once it has looked.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import warnings

_SPLIT = "__MODULE_ENV_SPLIT__"


def _parse_env(chunk: str) -> dict[str, str]:
    return dict(kv.split("=", 1) for kv in chunk.split("\0") if "=" in kv)


def _in_notebook() -> bool:
    if "marimo" in sys.modules and sys.modules["marimo"].running_in_notebook():
        return True
    # Jupyter/IPython kernels; get_ipython is only importable once IPython is loaded
    ipython = sys.modules.get("IPython")
    return ipython is not None and getattr(ipython.get_ipython(), "kernel", None) is not None


def load_modules(*modules: str, unless_found=("latex", "dvipng")) -> str | None:
    """`module load` `modules` into os.environ when in a notebook and needed.

    Returns a short status in a notebook (None outside one) and warns if the
    load fails, so a missing LaTeX doesn't go unnoticed.
    """
    if not _in_notebook():
        return None
    if all(shutil.which(exe) for exe in unless_found):
        return "skipped: already on PATH"

    # Dump the env before and after `module load` in the same shell and apply
    # only the diff. NUL-separated so multi-line values (BASH_FUNC_*) survive.
    names = " ".join(modules)
    command = (
        "source /etc/profile >/dev/null 2>&1; "
        "type module >/dev/null 2>&1 || exit 3; "
        f"env -0; printf '{_SPLIT}\\0'; "
        f"module load {names} >/dev/null 2>&1 || exit 4; env -0"
    )
    result = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
    if result.returncode == 3:
        return "skipped: Lmod `module` not available on this machine"
    if result.returncode != 0:
        warnings.warn(f"`module load {names}` failed (exit {result.returncode})", stacklevel=2)
        return "failed"

    before, after = (_parse_env(c) for c in result.stdout.split(f"{_SPLIT}\0", 1))
    for key, value in after.items():
        if before.get(key) != value:
            os.environ[key] = value
    for key in before.keys() - after.keys():
        os.environ.pop(key, None)

    if "matplotlib" in sys.modules:
        # imported too early: flush its cached executable lookups
        sys.modules["matplotlib"]._get_executable_info.cache_clear()
    return f"loaded: {names}"
