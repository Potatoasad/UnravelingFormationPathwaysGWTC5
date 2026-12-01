#!/usr/bin/env bash
# Submit one submit_run.sh job per seed in an inclusive range.
#
# Usage:
#   bash submit_seeds.sh [--dry-run] <path/to/model_file.py> <seed_start> <seed_end> [extra run_pop_analysis.py flags...]
#
# Each job runs with `--seed N --subdir seedN`, so results land in
#   <results_base>/<run_name>/seedN
# e.g. results/final/raw/fiducial/seed10, .../seed11, ...  Extra flags are
# forwarded to every job. Do not pass --seed or --subdir yourself; they are
# set per job. Combine the seeds afterwards with combine_seeds.py.
#
# --dry-run prints the sbatch commands without submitting anything.

set -euo pipefail

ANALYSIS_REPO="${ANALYSIS_REPO:-/mnt/home/ahussain/Explorations/UnravelingFormationPathwaysGWTC5}"
SUBMIT_RUN="${ANALYSIS_REPO}/submit_run.sh"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

USAGE="Usage: bash submit_seeds.sh [--dry-run] <path/to/model_file.py> <seed_start> <seed_end> [extra args...]"
MODEL_FILE="${1:?${USAGE}}"
SEED_START="${2:?${USAGE}}"
SEED_END="${3:?${USAGE}}"
shift 3

[[ -f "${MODEL_FILE}" ]] || { echo "Model file not found: ${MODEL_FILE}"; exit 1; }
MODEL_FILE="$(realpath "${MODEL_FILE}")"

[[ "${SEED_START}" =~ ^[0-9]+$ && "${SEED_END}" =~ ^[0-9]+$ ]] \
    || { echo "Seeds must be non-negative integers"; exit 1; }
(( SEED_START <= SEED_END )) || { echo "seed_start must be <= seed_end"; exit 1; }

for arg in "$@"; do
    case "${arg}" in
        --seed|--seed=*|--subdir|--subdir=*)
            echo "Don't pass ${arg%%=*}; submit_seeds.sh sets it per seed"; exit 1 ;;
    esac
done

MODEL_NAME="$(basename "${MODEL_FILE}" .py)"

for (( seed = SEED_START; seed <= SEED_END; seed++ )); do
    cmd=(sbatch --job-name "${MODEL_NAME}-seed${seed}" "${SUBMIT_RUN}" "${MODEL_FILE}"
         --seed "${seed}" --subdir "seed${seed}" "$@")
    if (( DRY_RUN )); then
        printf '%q ' "${cmd[@]}"; echo
    else
        echo "seed ${seed}: $("${cmd[@]}")"
    fi
done
