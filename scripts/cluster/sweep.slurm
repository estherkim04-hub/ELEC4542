#!/usr/bin/env bash
# HKU CS GPU Farm batch run. Submit from the gateway (gpu2gate1/2), repo root:
#   sbatch scripts/cluster/sweep.slurm
# 4 array tasks share the jobs; %2 = at most 2 at once (the farm's per-user GPU limit).
# Re-submitting skips finished runs. Check: squeue -u $USER ; cancel: scancel <jobid>
# When all tasks are done: bash scripts/cluster/aggregate.sh
#SBATCH -J dvid-tau
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --array=0-3%2
#SBATCH --mail-type=END,FAIL
#SBATCH --output=slurm-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/config.sh
activate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mapfile -t ARGS < <(sweep_args)
python scripts/run_tau_sweep.py "${ARGS[@]}"   # shard = SLURM_ARRAY_TASK_ID of SLURM_ARRAY_TASK_COUNT
