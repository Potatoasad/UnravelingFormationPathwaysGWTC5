#!/bin/bash -l
# Jupyter kernel launcher for this project's uv .venv, with the Lmod modules the
# notebook needs (juliacall/PythonCall.jl for the Bayes-factor macro, LaTeX for
# matplotlib text rendering, gcc for the runtime libs both link against).
#
# Modelled on ~/j_launch_asad, the wrapper already known to work with this
# VS Code / Jupyter setup. Two things matter:
#   * `#!/bin/bash -l` -- a login shell, so Lmod is initialised the normal way.
#   * every argument is passed straight through to python. The kernelspec
#     supplies `-Xfrozen_modules=off -m ipykernel_launcher -f {connection_file}`,
#     so this script must not add `-m ipykernel_launcher` itself.
#
# Why a wrapper rather than an "env" block in kernel.json: LD_LIBRARY_PATH is
# read by the dynamic linker when the process starts, so setting it from inside
# Python is already too late for the libraries juliacall dlopen()s. Loading the
# modules before exec'ing python is the only thing that reliably works, and it
# avoids hardcoding /mnt/sw store paths that change when modules are updated.

module -q purge
module -q add gcc julia latex

# cd/pwd are bash builtins; dirname is not, and PATH may be minimal here.
PROJECT_ROOT="$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd)"

# Record what this launch looked like. Overwritten each start, so it always
# describes the most recent attempt -- the first place to look when VS Code
# says it cannot connect to the kernel.
{
    echo "args    : $*"
    echo "python  : ${PROJECT_ROOT}/.venv/bin/python"
    echo "modules : ${LOADEDMODULES:-<none>}"
    echo "julia   : $(command -v julia || echo MISSING)"
    echo "latex   : $(command -v latex || echo MISSING)"
} > "${HOME}/.cache/gwtc5-kernel-launch.log" 2>&1

exec "${PROJECT_ROOT}/.venv/bin/python" "$@"
