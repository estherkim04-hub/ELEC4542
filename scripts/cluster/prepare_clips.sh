#!/usr/bin/env bash
# New RealEstate10K clips -> runs/re10k_<id>_d<band>/ (Condition A + GT), ready for sweep.slurm.
# Run on a GPU node (gpu-interactive), from the repo root:
#   bash scripts/cluster/prepare_clips.sh <txt_dir> <clip_id> [<clip_id> ...]
# Steps: download + frame extraction (yt-dlp) -> source frame -> Depth Anything 3 -> export.
# A clip whose YouTube video is gone is skipped; pick the next candidate.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/cluster/config.sh
activate
TXT_DIR=$1; shift
ROOT=${ROOT:-$HOME/elec4542_data}
mkdir -p "$ROOT/re10k" "$ROOT/re10k_src" "$ROOT/re10k_depth" "$DATA"
ok=()
for id in "$@"; do
  if [[ ! -f "$ROOT/re10k/$id/cameras.npz" ]]; then
    python scripts/re10k_extract.py --txt "$TXT_DIR/$id.txt" --out "$ROOT/re10k" || { echo "skip $id (download failed)"; continue; }
  fi
  [[ -f "$ROOT/re10k/$id/cameras.npz" ]] && ok+=("$id")
done
[[ ${#ok[@]} -eq 0 ]] && { echo "no clip extracted"; exit 1; }
python scripts/collect_sources.py --re10k "$ROOT/re10k" --out "$ROOT/re10k_src"
imgs=(); for id in "${ok[@]}"; do [[ -f "$ROOT/re10k_depth/$id/depth.npy" ]] || imgs+=("$ROOT/re10k_src/$id.jpg"); done
[[ ${#imgs[@]} -gt 0 ]] && python scripts/run_da3.py --images "${imgs[@]}" --out "$ROOT/re10k_depth"
python scripts/export_re10k.py --re10k "$ROOT/re10k" --depth-dir "$ROOT/re10k_depth" --out "$DATA" --clips "${ok[@]}"
echo "ready: ${ok[*]}"
ls -d "$DATA"/re10k_*_d* | wc -l
