# ELEC4542 source code
Repository: https://github.com/estherkim04-hub/ELEC4542
Use CONVENTIONS.md and scripts/cluster/config.sh for data paths.
- Prepare RealEstate10K input (dataset and checkpoints not bundled): scripts/cluster/prepare_clips.sh.
- Configure GPU environment: scripts/cluster/setup_env.sh and scripts/cluster/requirements-gpu.txt.
- Run evaluation: scripts/run_tau_sweep.py; aggregate: scripts/aggregate_sweep.py; analysis: scripts/analyze_budget.py, scripts/heldout_budget.py, scripts/posthoc_metrics.py and plotting scripts.
See script docstrings and --help for options. The final experiments require the original dataset, model weights, and generated frame outputs; those large files are not included. No new GPU experiment was run during packaging.
