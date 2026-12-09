#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/cluster/config.sh
source "$VENV/bin/activate"
python scripts/aggregate_sweep.py --output "$OUT"
