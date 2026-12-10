#!/usr/bin/env bash
#SBATCH --job-name=aaai27-analysis
#SBATCH --partition=identical-8
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=slurm_logs/analysis-%j.out
#SBATCH --error=slurm_logs/analysis-%j.err

set -euo pipefail

ARTIFACT_DIR="${AAAI27_ROOT:-${SLURM_SUBMIT_DIR:?}}"
RL_RESULT_TAG="${1:-all-rl-full}"
AUGMENTED_RESULT_TAG="${2:-all-augmented-full}"
ANALYSIS_TAG="${3:-all-full}"

cd "$ARTIFACT_DIR"
.venv/bin/python run_analysis.py \
    --experiment-source both \
    --scope training --scope testing \
    --rl-result-tag "$RL_RESULT_TAG" \
    --augmented-result-tag "$AUGMENTED_RESULT_TAG" \
    --analysis-tag "$ANALYSIS_TAG"
