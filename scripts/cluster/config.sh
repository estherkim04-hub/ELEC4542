# Settings for the HKU CS GPU Farm scripts. Edit here, or override per run:
#   MODES="proposed" BASELINES="C_selective D_reuse" sbatch scripts/cluster/sweep.slurm
DATA=${DATA:-$HOME/elec4542_data/runs}           # re10k_<id>_d<band>/ folders (A_warp/seed0 + gt/)
OUT=${OUT:-$HOME/elec4542_data/sweep_results}   # results; resumable, safe to re-submit
BORDER=${BORDER:-}                               # optional, if border_XXXX.png live elsewhere
BANDS=${BANDS:-"0.05 0.1 0.2"}
SEEDS=${SEEDS:-"0"}                              # stage 3: SEEDS="1 2"
BASELINES=${BASELINES:-"C_selective D_reuse"}   # add B_full / A_warp if the paper needs them
TAUS=${TAUS:-"0.2 0.4 0.6 0.8"}
TAUS_OUTSIDE=${TAUS_OUTSIDE:-"0.1 0.3 0.6 1.0"}  # for outside / random_outside (1.0 = disocclusions only)
TAUS_FRACTION=${TAUS_FRACTION:-"0.25 0.5 0.75"} # for fraction: share re-inpainted each frame (reuse-ratio sweep)
MODES=${MODES:-"proposed outside random_outside"}  # + "boundary random" for the proposed-score ablations
EXTRA=${EXTRA:-"--lpips --flow"}                 # drop --flow if RAFT weights can't be downloaded
CONDA_ENV=${CONDA_ENV:-dvid}
CONDA_ROOT=${CONDA_ROOT:-$HOME/miniconda3}
export DVID_CPU_OFFLOAD=${DVID_CPU_OFFLOAD:-0}   # SD1.5 fp16 fits on an 11 GB GPU without offload
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}

sweep_args() {
  local a=(--input "$DATA" --output "$OUT" --bands $BANDS --seeds $SEEDS --baselines $BASELINES
           --taus $TAUS --taus-outside $TAUS_OUTSIDE --taus-fraction $TAUS_FRACTION --modes $MODES $EXTRA)
  [[ -n "$BORDER" ]] && a+=(--border "$BORDER")
  printf '%s\n' "${a[@]}"
}

activate() {
  # shellcheck disable=SC1091
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
}
