# ELEC4542 source code
This bundle combines the saved final experiment scripts with the matching project source files retrieved from the GitHub branch `claude/project-thread-9557as`, including the data-preparation scripts, contracts, geometry, and requirements. The three offline analysis files are included from the local final-code backup.
Repository: https://github.com/estherkim04-hub/ELEC4542
Use CONVENTIONS.md and scripts/cluster/config.sh for data paths.
- Prepare RealEstate10K input (dataset and checkpoints not bundled): scripts/cluster/prepare_clips.sh.
- Configure GPU environment: scripts/cluster/setup_env.sh and scripts/cluster/requirements-gpu.txt.
- Run evaluation: scripts/run_tau_sweep.py; aggregate: scripts/aggregate_sweep.py; analysis: scripts/analyze_budget.py, scripts/heldout_budget.py, scripts/posthoc_metrics.py and plotting scripts.
See script docstrings and --help for options. The final experiments require the original dataset, model weights, and generated frame outputs; those large files are not included. No new GPU experiment was run during packaging.
