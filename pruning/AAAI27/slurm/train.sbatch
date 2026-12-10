#!/usr/bin/env bash
#SBATCH --job-name=aaai27-train
#SBATCH --partition=identical-8
#SBATCH --array=0-3
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/train-%A_%a.out
#SBATCH --error=slurm_logs/train-%A_%a.err

set -euo pipefail

ARTIFACT_DIR="${AAAI27_ROOT:-${SLURM_SUBMIT_DIR:?}}"
SOURCE="${1:-augmented}"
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

cd "$ARTIFACT_DIR"
.venv/bin/python run_training.py "${BENCHMARKS[$TASK_INDEX]}" \
    --trace-source "$SOURCE"
