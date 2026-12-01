#!/usr/bin/env bash
# SLURM batch script for run_pop_analysis.py in this repo.
#
# Usage:
#   sbatch submit_run.sh <path/to/model_file.py> [extra run_pop_analysis.py flags...]
#   bash   submit_run.sh <path/to/model_file.py> [...]     # same thing, run locally
#
# Any arguments after the model file are forwarded verbatim, e.g.:
#   sbatch submit_run.sh models/fiducial_model.py --seed 100 --run-suffix seed100
#
# Uses this repo's uv .venv (`uv sync --extra cuda12`), NOT the VENV_PATH /
# REPO_DIR constants in the model file, which point at the older
# o4b_multivariate... repo. MODULE_LOADS in the model file is still honoured.
# Override the repo or venv with the ANALYSIS_REPO / VENV_PATH env vars.
#
#SBATCH -p gpu
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --mem=80G
#SBATCH --time=0-10:00:00

set -euo pipefail

# SLURM runs a spool-dir copy of this script, so the repo can't be found from
# the script's own location; it is fixed here instead.
ANALYSIS_REPO="${ANALYSIS_REPO:-/mnt/home/ahussain/Explorations/UnravelingFormationPathwaysGWTC5}"
VENV_PATH="${VENV_PATH:-${ANALYSIS_REPO}/.venv}"
PYTHON="${VENV_PATH}/bin/python"

MODEL_FILE="${1:?Usage: sbatch submit_run.sh <path/to/model_file.py> [extra args...]}"
shift
MODEL_FILE="$(realpath "${MODEL_FILE}")"

echo "=== gravpop submit_run ==="
echo "MODEL_FILE : ${MODEL_FILE}"
echo "REPO       : ${ANALYSIS_REPO}"
echo "PYTHON     : ${PYTHON}"
echo "Running on : $(hostname)"
echo "SLURM JOB  : ${SLURM_JOB_ID:-local}"

[[ -f "${MODEL_FILE}" ]] || { echo "Model file not found: ${MODEL_FILE}"; exit 1; }
[[ -x "${PYTHON}" ]] || { echo "No venv python at ${PYTHON}; run 'uv sync --extra cuda12' in ${ANALYSIS_REPO}"; exit 1; }

# --- Load any MODULE_LOADS listed in the model file (read without executing it) ---
MODS="$("${PYTHON}" - "${MODEL_FILE}" <<'_EOF'
import ast, sys
tree = ast.parse(open(sys.argv[1]).read())
for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "MODULE_LOADS" for t in node.targets):
        try:
            print(" ".join(ast.literal_eval(node.value)))
        except (ValueError, TypeError):
            pass
        break
_EOF
)"
if [[ -n "${MODS}" ]]; then
    echo "Loading modules: ${MODS}"
    for mod in ${MODS}; do
        module load "${mod}" || echo "Warning: failed to load module ${mod}"
    done
fi

nvidia-smi || true

# sbatch exports the submitting shell's environment. Workstations set
# XDG_CACHE_HOME=/home/$USER/.cache (local NVMe), which doesn't exist on compute
# nodes; arviz and matplotlib then crash or warn trying to create it.
# The fallback is per job, not the shared ${HOME}/.cache: arviz's once-a-day
# warning stamp is written via a fixed-name temp file, so seeds starting
# together raced on it and one crashed with FileNotFoundError.
JOB_CACHE="${TMPDIR:-/tmp}/${USER}-cache-${SLURM_JOB_ID:-$$}"
for var in XDG_CACHE_HOME CCACHE_DIR; do
    dir="${!var:-}"
    if [[ -n "${dir}" ]] && ! mkdir -p "${dir}" 2>/dev/null; then
        echo "${var}=${dir} is not writable here; using ${JOB_CACHE}"
        mkdir -p "${JOB_CACHE}"
        export "${var}=${JOB_CACHE}"
    fi
done
export MPLCONFIGDIR="${MPLCONFIGDIR:-${XDG_CACHE_HOME:-${HOME}/.cache}/matplotlib}"

# Call the venv python directly; an inherited VIRTUAL_ENV would only confuse uv/tools.
unset VIRTUAL_ENV
export PYTHONUNBUFFERED=1
cd "${ANALYSIS_REPO}"

echo "==========================="

LAUNCH=()
[[ -n "${SLURM_JOB_ID:-}" ]] && LAUNCH=(srun)

"${LAUNCH[@]}" "${PYTHON}" "${ANALYSIS_REPO}/run_pop_analysis.py" \
    --model-file "${MODEL_FILE}" \
    "$@"
