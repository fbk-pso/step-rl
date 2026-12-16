#!/usr/bin/env bash
#SBATCH --job-name=aaai27-plan
#SBATCH --partition=identical-8
#SBATCH --array=0-3
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/plan-%A_%a.out
#SBATCH --error=slurm_logs/plan-%A_%a.err

set -euo pipefail

ARTIFACT_DIR="${AAAI27_ROOT:-${SLURM_SUBMIT_DIR:?}}"
SOURCE="${1:-augmented}"
RESULT_TAG="${2:-all-augmented-full}"
SCOPE_SELECTION="${3:-both}"
PROBLEM_ID="${4:-}"
METHOD="${AAAI27_METHOD:-}"
TASK_INDEX="${SLURM_ARRAY_TASK_ID:?}"

case "$SOURCE" in
    augmented)
        BENCHMARKS=(majsp kitting t_plant_watering matchcellar)
        ;;
    RL)
        BENCHMARKS=(majsp kitting matchcellar)
        ;;
    *)
        echo "Source must be augmented or RL, found: $SOURCE" >&2
        exit 2
        ;;
esac

if (( TASK_INDEX < 0 || TASK_INDEX >= ${#BENCHMARKS[@]} )); then
    echo "Invalid array index $TASK_INDEX for source $SOURCE" >&2
    exit 2
fi

case "$SCOPE_SELECTION" in
    both)
        SCOPES=(training testing)
        ;;
    training|testing)
        SCOPES=("$SCOPE_SELECTION")
        ;;
    *)
        echo "Scope must be training, testing, or both: $SCOPE_SELECTION" >&2
        exit 2
        ;;
esac

if [[ -n "$PROBLEM_ID" && ! "$PROBLEM_ID" =~ ^[0-9]+$ ]]; then
    echo "Problem ID must be a non-negative integer: $PROBLEM_ID" >&2
    exit 2
fi

cd "$ARTIFACT_DIR"
for SCOPE in "${SCOPES[@]}"; do
    COMMAND=(
        .venv/bin/python run_planning.py "${BENCHMARKS[$TASK_INDEX]}"
        --automata-source "$SOURCE"
        --scope "$SCOPE"
        --heuristic hadd
        --timeout 600
        --output-tag "$RESULT_TAG"
    )
    if [[ -n "$PROBLEM_ID" ]]; then
        COMMAND+=(--problem-id "$PROBLEM_ID")
    fi
    if [[ -n "$METHOD" ]]; then
        COMMAND+=(--method "$METHOD")
    fi
    "${COMMAND[@]}"
done
