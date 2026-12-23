# Condition E: confidence-gated temporal reuse

Implementation: `dvid/reuse.py`. Runner: `scripts/run_tau_sweep.py`. Analysis: `aggregate_sweep.py`, `analyze_rq1.py`, `analyze_rq3.py`.
How to run on the HKU CS GPU Farm: `docs/HKU_GPU_FARM_GUIDE_KO.md`.

## Confidence
For every inpainted pixel p:

    c(p) = exp(−α·e_boundary(p) − β·e_reproj(p)),   Reuse(p) = 1[c(p) ≥ τ]      (α = 4, β = 1)

- `e_boundary = exp(−dist / 8 px)`, dist = distance to the nearest discontinuity of the **estimated** depth
  (|Δ log z| > 0.05). Image borders are not depth edges.
- `e_reproj`: lift p to 3D, project into the previous camera. Free-space violation (t−1 saw a farther surface
  there) → `(gap − tol)/tol`; same surface → `|ΔRGB| / 20`; occluded / out of view / t = 0 → 0.
  Stored with the point when it is inserted.
- **No ground truth is used for gating.** GT is only used to evaluate.

The gate acts on **new points** (after inpainting, only candidates with c ≥ τ are added) and on **stored points**
(an inpainted point that wins a pixel of the current view is re-scored with e_boundary in the current view and its
stored e_reproj; if it fails it is removed and the region is re-inpainted). `--no-gate-stored` ablates the latter.
Per-point insertion frame and display count are tracked for RQ1.

τ = 0 ≡ D and τ = ∞ ≡ C, bit-exact (tested), so the E curve runs between the two baselines.

## Hole-type score (E-Outside), added after the first sweep
The first sweep (1 clip, d0.05/0.1) showed that reuse error is concentrated **far from depth edges, in content
outside the source view** (≥64 px from an edge: C 16.8 vs D 57.1 hole MAE), and that c(p) correlated positively with
error (ρ = +0.13 in D). So a second score gates on where the content lies relative to the source view:

    c_out(p) = exp(−d_out(p) / 32 px)

d_out = px outside the source image after lifting p with its depth and projecting into the source camera
(0 = disocclusion). τ = 1 reuses disocclusions only and re-inpaints all border content every frame; smaller τ also
reuses border content up to 32·ln(1/τ) px outside. Modes: `outside` and its matched control `random_outside`
(random pixels, same count per frame). RQ1 bins error by d_out (`rq1_error_vs_outside`).

Scattered random pixels splat into far larger displayed coverage (2nd sweep: reuse 0.78 vs 0.36 for E-Outside τ=1),
so two further controls (run with `--taus-outside 1.0`):
- `random_region`: random hole regions (connected component × 32 px cell) with the same pixel count as E-Outside,
  which keeps the displayed reuse ratio comparable;
- `border_only`: the opposite rule, reusing border content and re-inpainting disocclusions.

## Ablations
`E_proposed`, `E_boundary` (β = 0) and `E_random`. With matched selection (default) the ablations add/remove
exactly as many pixels per frame as `E_proposed` at the same τ, choosing which ones by their own score.
Point counts are matched, but displayed coverage can still differ (scattered random points are spread by
splatting/crack filling), so compare variants on `reuse_vs_hole_PSNR.png` (x = measured reuse fraction) as well as
on the Pareto plot.

## Evaluation
- Every condition is scored on **Condition A's fixed hole mask** (`hole_*`), split into re-rendered (`hole_reused_*`)
  and freshly inpainted (`hole_fresh_*`) pixels; `reuse_fraction` = re-rendered share.
- Temporal MAE uses **one correspondence field for all conditions** (A's depth + background guess). Static reused
  content is favoured by this metric, so read it together with Hole PSNR / LPIPS. `--flow` adds a depth-free RAFT
  flow-warping error.

## Outputs
| file | content | RQ |
|---|---|---|
| `metrics.csv` | one row per frame × clip × seed × condition | all |
| `summary.csv` | mean ± std over clip×seed units, per band and pooled | all |
| `pareto_hole_PSNR`, `pareto_hole_LPIPS` | fidelity vs temporal MAE, C–E–D curves | RQ2 |
| `reuse_vs_hole_PSNR` | fidelity vs measured reuse fraction (ablation at matched ratio) | RQ2 |
| `rq1_hole_mae_by_frame`, `rq1_error_vs_{age,count,dist,conf}`, `rq1_spearman.csv` | error over time, by reuse age/count, by distance to estimated depth edge; ρ(c, error) | RQ1 |
| `rq3_sensitivity`, `rq3_nondominated.csv`, `rq3_weight_sweep.csv`, `rq3_loco.csv` | metrics vs τ per band; Pareto set; preferred τ vs fidelity weight; leave-one-clip-out selection | RQ3 |

τ is not tuned on the reported data: `rq3_loco.csv` picks τ on the other clips and scores the held-out clip.

Existing outputs (the 12/09 pilot) can be re-scored on the fixed mask without a GPU with `scripts/posthoc_metrics.py`.
