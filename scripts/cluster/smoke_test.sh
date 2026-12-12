#!/usr/bin/env bash
# ~10 min check on an interactive GPU node: 1 sequence, seed 0, C / D / one E.
#   gpu-interactive        (then, on the GPU node, from the repo root)
#   bash scripts/cluster/smoke_test.sh
# Prints the measured seconds per inpainted frame; use it with --list --sec-per-frame.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/cluster/config.sh
activate
SMOKE=${OUT}_smoke
python scripts/run_tau_sweep.py --input "$DATA" --output "$SMOKE" --bands $BANDS --seeds 0 \
    --baselines C_selective D_reuse --taus 0.6 --taus-outside 1.0 --modes proposed outside --lpips --limit-sequences 1 --overwrite
python scripts/aggregate_sweep.py --output "$SMOKE"
python - "$SMOKE" <<'PY'
import json, sys, glob
rows = [r for f in glob.glob(sys.argv[1] + "/*/C_selective/seed0/frames.json") for r in json.load(open(f))]
t = [r["inpaint_seconds"] for r in rows if r["inpaint_seconds"] > 0]
print(f"measured: {sum(t)/len(t):.1f} s per inpainted frame ({len(t)} frames)" if t else "no inpainted frames")
PY
mapfile -t ARGS < <(sweep_args)
echo "full plan with this config:"; python scripts/run_tau_sweep.py "${ARGS[@]}" --list | tail -1
