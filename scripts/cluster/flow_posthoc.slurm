#!/usr/bin/env bash
# RAFT flow-warping error + border/disocclusion temporal MAE on frames the sweep already saved (no inpainting re-run).
#   sbatch scripts/cluster/flow_posthoc.slurm        (from the repo root, on the gateway)
# Output: $OUT/posthoc_flow.csv and $OUT/posthoc_flow_summary.csv (included by aggregate.sh)
#   FLOW_GT=1 sbatch scripts/cluster/flow_posthoc.slurm
#     -> only the common-pixel version (RAFT flow + valid mask from the GT pair, same for
#        every condition): $OUT/posthoc_flowgt.csv
#SBATCH -J dvid-flow
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=slurm-flow-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/config.sh
activate
if [[ -n "${FLOW_GT:-}" ]]; then
    python scripts/posthoc_metrics.py --input "$DATA" --results "$OUT" --out "$OUT/posthoc_flowgt.csv" \
        --flow-gt --no-gt --device cuda ${FLOW_CONDITIONS:+--conditions $FLOW_CONDITIONS}
else
    python scripts/posthoc_metrics.py --input "$DATA" --results "$OUT" --out "$OUT/posthoc_flow.csv" \
        --flow --temporal-regions --no-gt --device cuda ${FLOW_CONDITIONS:+--conditions $FLOW_CONDITIONS}
fi
