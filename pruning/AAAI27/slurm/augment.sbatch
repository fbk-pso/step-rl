#!/usr/bin/env bash
#SBATCH --job-name=aaai27-augment
#SBATCH --partition=identical-8
#SBATCH --array=0-3
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/augment-%A_%a.out
#SBATCH --error=slurm_logs/augment-%A_%a.err

set -euo pipefail

ARTIFACT_DIR="${AAAI27_ROOT:-${SLURM_SUBMIT_DIR:?}}"
BENCHMARKS=(majsp kitting t_plant_watering matchcellar)
TASK_INDEX="${SLURM_ARRAY_TASK_ID:?}"

if (( TASK_INDEX < 0 || TASK_INDEX >= ${#BENCHMARKS[@]} )); then
    echo "Invalid array index: $TASK_INDEX" >&2
    exit 2
fi

cd "$ARTIFACT_DIR"
.venv/bin/python run_refinement.py "${BENCHMARKS[$TASK_INDEX]}" --timeout 600
