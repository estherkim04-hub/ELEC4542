#!/usr/bin/env bash
# Tables + figures for the paper (CPU only; fine on the gateway or a GPU node).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/cluster/config.sh
activate
python scripts/aggregate_sweep.py --output "$OUT"
python scripts/analyze_rq1.py --output "$OUT"
python scripts/analyze_rq3.py --output "$OUT"
python scripts/analyze_budget.py "$OUT/metrics.csv" --out "$OUT" || true
# small bundle to download (no frame PNGs)
tar czf "$OUT/../sweep_summary.tgz" -C "$OUT" $(cd "$OUT" && ls *.csv *.png *.pdf 2>/dev/null)
echo "download: $OUT/../sweep_summary.tgz"
