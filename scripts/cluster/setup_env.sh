#!/usr/bin/env bash
# One-time setup. Run on a GPU node (after `gpu-interactive`), from the repo root:
#   bash scripts/cluster/setup_env.sh
# Installs Miniconda in $HOME if needed (no sudo), creates the conda env, installs
# packages and downloads the models into $HOME (shared with every node).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/cluster/config.sh
if [[ ! -x "$CONDA_ROOT/bin/conda" ]]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$CONDA_ROOT"
  rm /tmp/miniconda.sh
fi
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda env list | grep -q "^$CONDA_ENV " || conda create -y -n "$CONDA_ENV" python=3.11
conda activate "$CONDA_ENV"
# cu118 wheels run on older drivers too; check `nvidia-smi` (driver >= 520 needed).
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r scripts/cluster/requirements-gpu.txt
python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
from diffusers import StableDiffusionInpaintPipeline
StableDiffusionInpaintPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-inpainting")
import lpips; lpips.LPIPS(net="alex")
try:
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    raft_large(weights=Raft_Large_Weights.DEFAULT)
except Exception as e:
    print("RAFT weights not downloaded (set EXTRA=--lpips):", e)
print("models cached")
PY
conda clean -y --tarballs >/dev/null; pip cache purge >/dev/null || true
mapfile -t ARGS < <(sweep_args)
python scripts/run_tau_sweep.py "${ARGS[@]}" --list | tail -1
