#!/usr/bin/env bash
# One-time setup on the cluster login node:  bash scripts/cluster/setup_env.sh
# Then pre-download the models (compute nodes often have no internet).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/cluster/config.sh
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
# Pick the wheel for the cluster's CUDA (check with nvidia-smi); cu121 shown here.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r scripts/cluster/requirements-gpu.txt
python - <<'PY'
from diffusers import StableDiffusionInpaintPipeline
StableDiffusionInpaintPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-inpainting")
import lpips; lpips.LPIPS(net="alex")
try:
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    raft_large(weights=Raft_Large_Weights.DEFAULT)
except Exception as e:
    print("RAFT weights not downloaded (drop --flow from EXTRA):", e)
print("models cached")
PY
python scripts/run_tau_sweep.py --input "$DATA" --output "$OUT" --bands $BANDS --seeds $SEEDS \
    --taus $TAUS --modes $MODES --list | tail -1
