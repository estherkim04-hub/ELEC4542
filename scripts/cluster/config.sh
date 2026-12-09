# Edit this file only. Sourced by run_sweep.sh and sweep.slurm.
DATA=${DATA:-$HOME/elec4542_data/runs}          # folder with re10k_<id>_d<band>/ (from export_re10k.py)
OUT=${OUT:-$HOME/elec4542_data/sweep_results}  # results (resumable; safe to re-run)
BORDER=${BORDER:-}                              # optional: folder with <seq>/border_XXXX.png
BANDS=${BANDS:-"0.05 0.1 0.2"}
SEEDS=${SEEDS:-"0 1 2"}
TAUS=${TAUS:-"0.2 0.4 0.6 0.8"}
MODES=${MODES:-"disc"}                          # add "reproj" for the reprojection ablation
EXTRA=${EXTRA:-"--lpips --flow"}                # drop --flow if torchvision RAFT weights can't download
VENV=${VENV:-$HOME/elec4542_venv}               # python venv (created by setup_env.sh)
export DVID_CPU_OFFLOAD=${DVID_CPU_OFFLOAD:-0}  # 0 = keep SD on GPU (needs ~6 GB); 1 for small GPUs
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
