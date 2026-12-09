#!/usr/bin/env bash
# Plain CUDA machine (no SLURM):  bash scripts/cluster/run_sweep.sh
# Uses every GPU in CUDA_VISIBLE_DEVICES (default: all), one shard per GPU,
# then aggregates. Resumable: just run it again after an interruption.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/cluster/config.sh
source "$VENV/bin/activate"
mkdir -p "$OUT/logs"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
fi
IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
N=${#GPUS[@]}
ARGS=(--input "$DATA" --output "$OUT" --bands $BANDS --seeds $SEEDS --taus $TAUS --modes $MODES $EXTRA)
[[ -n "$BORDER" ]] && ARGS+=(--border "$BORDER")
python scripts/run_tau_sweep.py "${ARGS[@]}" --list | tail -1
for i in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup python scripts/run_tau_sweep.py "${ARGS[@]}" --shard "$i/$N" \
      > "$OUT/logs/shard$i.log" 2>&1 &
done
wait
python scripts/aggregate_sweep.py --output "$OUT"
