#!/usr/bin/env bash
# SLURM:  sbatch scripts/cluster/sweep.slurm        (from the repo root)
# Each array task takes every N-th job; when all finish, run
#   sbatch --dependency=afterok:<jobid> --wrap "bash scripts/cluster/aggregate.sh"
# or simply: bash scripts/cluster/aggregate.sh
# Adapt partition / gres / time to your cluster (ask: sinfo, or the cluster wiki).
#SBATCH --job-name=dvid-tau
#SBATCH --array=0-7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%A_%a.out
##SBATCH --partition=gpu
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/config.sh
source "$VENV/bin/activate"
ARGS=(--input "$DATA" --output "$OUT" --bands $BANDS --seeds $SEEDS --taus $TAUS --modes $MODES $EXTRA)
[[ -n "$BORDER" ]] && ARGS+=(--border "$BORDER")
python scripts/run_tau_sweep.py "${ARGS[@]}"   # shard from SLURM_ARRAY_TASK_ID/COUNT
