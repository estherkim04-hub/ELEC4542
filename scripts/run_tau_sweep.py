"""Confidence-guided reuse (Condition E): tau sweep between C and D.

Runs every prepared RealEstate10K sequence (re10k_<id>_d<band>/ from
export_re10k.py) x seed x condition, and scores every frame against the real
frame on Condition A's FIXED hole mask, so all conditions are scored on the
same pixels.

    python scripts/run_tau_sweep.py --input runs --output sweep_results \
        --bands 0.05 0.1 0.2 --seeds 0 1 2 --taus 0.2 0.4 0.6 0.8 --lpips --device cuda

Conditions (labels = output folder names):
    A_warp, B_full, C_selective, D_reuse     baselines
    E_proposed_tau<τ>     c = exp(-α e_boundary - β e_reproj) >= τ   (dvid/reuse.py)
    E_boundary_tau<τ>     ablation: boundary term only, same number of pixels per frame
    E_random_tau<τ>       ablation: random pixels, same number per frame
    E_outside_tau<τ>      hole-type gate: c = exp(-d_out/32px), d_out = px outside the
                          source view (τ=1: reuse disocclusions only, border always fresh)
    E_random_outside_tau<τ>  random pixels, same number per frame as E_outside
    E_random_region_tau<τ>   random hole REGIONS, same pixel count as E_outside (coverage-matched control)
    E_border_only_tau<τ>     opposite rule: reuse what E_outside would not (border), re-inpaint the rest
    E_fraction_tau<τ>        reuse-ratio sweep: keep a random (1-τ) share of candidates, in regions
    (suffix _nostored: gate only new points, not points already in the scene)
E with tau=0 is D and with tau=inf is C, so those two are not run again.
Each frame row also carries RQ1 statistics ("rq1": error binned by distance to
the estimated depth boundary, by age and display count of reused content, and
by confidence; Spearman rho of confidence vs error). See analyze_rq1.py.

All conditions, including C, are produced by dvid.pipeline.run_sequence from
the same source scene, so E's endpoints equal C and D exactly.

Resumable: a run whose frames.json exists is skipped. Split the work with
--shard i/n (or SLURM_ARRAY_TASK_ID / SLURM_ARRAY_TASK_COUNT). --list prints
the job list and a GPU-time estimate without running anything.
Afterwards: python scripts/aggregate_sweep.py --output sweep_results
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dvid.contracts import H, W  # noqa: E402
from dvid.evaluation import (flow_warping_error, frame_metrics,  # noqa: E402
                             temporal_reprojection_error)
from dvid.geometry import fill_background_depth, scene_from_rgbd  # noqa: E402
from dvid.pipeline import run_sequence  # noqa: E402
from dvid.reuse import ReusePolicy, boundary_distance, outside_distance  # noqa: E402

BASELINES = ("A_warp", "B_full", "C_selective", "D_reuse")
MODES = ("proposed", "boundary", "random", "outside", "random_outside", "random_region", "border_only",
         "fraction")
OUTSIDE_MODES = ("outside", "random_outside", "random_region", "border_only")
DIST_BINS = [0, 2, 4, 8, 16, 32, 64, np.inf]           # px to estimated depth edge
AGE_BINS = [0, 1, 2, 3, 4, 6, 9, 13, np.inf]          # 0 = inpainted this frame
CONF_BINS = list(np.linspace(0, 1, 11))
OUT_BINS = [0, 1e-3, 8, 16, 32, 64, 128, np.inf]      # px outside the source view (0 = inside)


def read_rgb(p):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    if a.shape != (H, W, 3):
        raise ValueError(f"{p}: unexpected shape {a.shape}")
    return a


def read_mask(p):
    a = np.asarray(Image.open(p).convert("L")) > 127
    if a.shape != (H, W):
        raise ValueError(f"{p}: unexpected shape {a.shape}")
    return a


def band_of(seq):
    return float(seq.name.rsplit("_d", 1)[-1])


def find_sequences(root, bands=None):
    seqs = sorted(p for p in Path(root).glob("re10k_*_d*")
                  if (p / "A_warp" / "seed0" / "poses.json").exists())
    if bands:
        seqs = [s for s in seqs if any(abs(band_of(s) - b) < 1e-9 for b in bands)]
    return seqs


def condition_specs(baselines, taus, modes, gate_stored=True, alpha=4.0, beta=1.0,
                    taus_outside=(0.1, 0.3, 0.6, 1.0), taus_fraction=(0.25, 0.5, 0.75)):
    specs = [dict(label=c, condition=c) for c in baselines]
    suffix = "" if gate_stored else "_nostored"
    for m in modes:
        for tau in (taus_outside if m in OUTSIDE_MODES else taus_fraction if m == "fraction" else taus):
            if tau <= 0 or np.isinf(tau):
                continue  # == D / == C
            specs.append(dict(label=f"E_{m}_tau{tau:.2f}{suffix}", condition="E_conf",
                              tau=float(tau), score=m, gate_stored=gate_stored,
                              alpha=alpha, beta=beta))
    return specs


def _binned(values, err, edges):
    """[[sum_err, n], ...] per bin of `values` (pixel-level, pooled later)."""
    b = np.digitize(values, edges[1:-1], right=False)
    sums = np.bincount(b, weights=err, minlength=len(edges) - 1)
    cnts = np.bincount(b, minlength=len(edges) - 1)
    return [[float(s), int(c)] for s, c in zip(sums, cnts)]


def _spearman(a, b, rng, max_n=50000):
    if len(a) < 10:
        return float("nan")
    if len(a) > max_n:
        i = rng.choice(len(a), max_n, replace=False)
        a, b = a[i], b[i]
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def rq1_stats(rgb, gt, fixed_hole, boundary_dist, diag, seed=0, out_dist=None):
    """RQ1: where and when is hole error large? GT is used here only to MEASURE."""
    rng = np.random.default_rng(seed)
    err = np.abs(rgb.astype(np.float32) - gt.astype(np.float32)).mean(axis=2)
    out = {"dist": _binned(boundary_dist[fixed_hole], err[fixed_hole], DIST_BINS)}
    if out_dist is not None:
        out["outside"] = _binned(out_dist[fixed_hole], err[fixed_hole], OUT_BINS)
    out_rows = {"spearman_dist_err": _spearman(boundary_dist[fixed_hole], err[fixed_hole], rng)}
    if diag is not None:
        shown = fixed_hole & (diag["age"] >= 0)          # reused (>=1) or fresh (0)
        out["age"] = _binned(diag["age"][shown], err[shown], AGE_BINS)
        out["count"] = _binned(diag["count"][shown], err[shown], AGE_BINS)
        reused = fixed_hole & (diag["age"] >= 1)
        if reused.any():
            c = diag["conf"][reused]
            out["conf"] = _binned(c, err[reused], CONF_BINS)
            out_rows["spearman_conf_err"] = _spearman(c, err[reused], rng)
            out_rows["reused_dist_mean"] = float(np.mean(np.minimum(boundary_dist[reused], 1e4)))
    return out, out_rows


def make_jobs(seqs, seeds, specs):
    jobs = []
    for seq in seqs:
        for seed in seeds:
            for spec in specs:
                if spec["condition"] == "A_warp" and seed != seeds[0]:
                    continue  # deterministic
                jobs.append((seq, seed, spec))
    return jobs


def load_sequence(seq):
    base = seq / "A_warp" / "seed0"
    cams = json.loads((base / "poses.json").read_text())
    K = np.asarray(cams["K"], np.float64)
    poses = [np.asarray(T, np.float64) for T in cams["poses"]]
    gt0 = seq / "gt" / "frame_0000.jpg"
    src = read_rgb(gt0) if gt0.exists() else read_rgb(base / "frame_0000.png")
    depth0 = np.load(base / "depth_0000.npy").astype(np.float32)
    return base, K, poses, src, depth0


def border_mask(seq, base, border_root, k, fixed_hole):
    for p in ([border_root / seq.name / f"border_{k:04d}.png"] if border_root else []) + \
             [base / f"border_{k:04d}.png"]:
        if p.exists():
            return read_mask(p) & fixed_hole
    return None


def run_job(seq, seed, spec, out_root, opts, flow_fn=None):
    outdir = out_root / seq.name / spec["label"] / f"seed{seed}"
    done = outdir / "frames.json"
    if done.exists() and not opts.overwrite:
        print(f"skip (done) {seq.name} {spec['label']} seed={seed}", flush=True)
        return json.loads(done.read_text())
    base, K, poses, src, depth0 = load_sequence(seq)
    scene = scene_from_rgbd(src, depth0, K)
    t0 = time.perf_counter()
    policy = None
    if spec["condition"] == "E_conf":
        score, ref = spec["score"], "proposed"
        if score in OUTSIDE_MODES:
            score, ref = {"outside": ("outside", "outside"), "random_outside": ("random", "outside"),
                          "random_region": ("random_region", "outside"),
                          "border_only": ("border_only", "outside")}.get(score, (score, ref))
        if spec["score"] == "fraction":
            score, ref = "random_region", "fraction"
        policy = ReusePolicy(tau=spec["tau"], score=score, ref=ref, gate_stored=spec["gate_stored"],
                             alpha=spec["alpha"], beta=spec["beta"], seed=seed)
    frames = run_sequence(scene, poses, spec["condition"], seed=seed, policy=policy)
    wall = time.perf_counter() - t0

    outdir.mkdir(parents=True, exist_ok=True)
    rows, prev = [], None
    for k, f in enumerate(frames):
        rgb, own_hole = f["rgb"], f["hole_mask"]
        fixed_hole = read_mask(base / f"hole_{k:04d}.png")
        a_depth_p = base / f"depth_{k:04d}.npy"
        a_depth = np.load(a_depth_p).astype(np.float32) if a_depth_p.exists() else f["depth"]
        # SAME correspondence field for every condition: A's depth with the
        # background guess in A's holes (not the condition's own depth).
        corr_depth = fill_background_depth(a_depth, fixed_hole)
        # Estimated depth boundaries of this view (same for every condition).
        bdist = boundary_distance(corr_depth)
        odist = outside_distance(corr_depth, fixed_hole, poses[k], K)
        reuse = f.get("reuse") or {}
        row = {"clip": seq.name, "band": band_of(seq), "frame": k, "seed": seed,
               "label": spec["label"], "condition": spec["condition"],
               "tau": spec.get("tau", float("nan")), "score": spec.get("score", ""),
               "gate_stored": spec.get("gate_stored", ""),
               "own_hole_fraction": float(own_hole.mean()),
               "inpainted": bool(own_hole.any() and spec["condition"] != "A_warp"),
               "inpaint_seconds": f["timing"].get("inpaint", 0.0),
               "render_seconds": f["timing"].get("render", 0.0),
               "scene_update_seconds": f["timing"].get("scene_update", 0.0),
               "points_added": reuse.get("added", 0), "points_gated": reuse.get("gated", 0),
               "stored_rejected_px": reuse.get("stored_rejected_px", 0)}
        gt_p = seq / "gt" / f"frame_{k:04d}.jpg"
        if k > 0 and gt_p.exists():  # frame 0 is the source photo itself
            gt = read_rgb(gt_p)
            row.update(frame_metrics(rgb, gt, fixed_hole, own_hole,
                                     border_mask(seq, base, opts.border, k, fixed_hole),
                                     use_lpips=opts.lpips, device=opts.device))
            if fixed_hole.any():
                row["rq1"], extra = rq1_stats(rgb, gt, fixed_hole, bdist, f.get("diag"), seed + k, odist)
                row["outside_fraction_of_hole"] = float((odist[fixed_hole] > 0).mean())
                row.update(extra)
        if prev is not None:
            for name, region in (("all", np.ones((H, W), bool)), ("hole", prev["fixed_hole"])):
                r = temporal_reprojection_error(prev["rgb"], rgb, prev["corr_depth"], corr_depth,
                                                K, poses[k - 1], poses[k], region)
                row[f"temporal_mae_{name}"] = r["temporal_mae"]
                row[f"temporal_match_fraction_{name}"] = r["match_fraction"]
            if flow_fn is not None:
                r = flow_warping_error(prev["rgb"], rgb, fixed_hole, flow_fn)
                row["flow_warp_mae_hole"] = r["flow_warp_mae"]
                row["flow_valid_fraction_hole"] = r["flow_valid_fraction"]
        if opts.save_frames:
            Image.fromarray(rgb).save(outdir / f"frame_{k:04d}.png")
            Image.fromarray(own_hole.astype(np.uint8) * 255).save(outdir / f"hole_{k:04d}.png")
        rows.append(row)
        prev = {"rgb": rgb, "fixed_hole": fixed_hole, "corr_depth": corr_depth}
    for r in rows:
        r["sequence_wall_seconds"] = wall
    tmp = outdir / "frames.json.tmp"
    tmp.write_text(json.dumps(rows, indent=1, allow_nan=True))
    tmp.replace(done)  # written last: its presence marks the run complete
    print(f"done {seq.name} {spec['label']} seed={seed} ({wall:.0f}s)", flush=True)
    return rows


def parse_shard(s):
    if s:
        i, n = s.split("/")
        return int(i), int(n)
    if "SLURM_ARRAY_TASK_ID" in os.environ:
        n = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1"))
        i = int(os.environ["SLURM_ARRAY_TASK_ID"]) - int(os.environ.get("SLURM_ARRAY_TASK_MIN", "0"))
        return i, n
    return 0, 1


def estimate(jobs, sec_per_frame):
    frames = 0
    for seq, _, spec in jobs:
        if spec["condition"] == "A_warp":
            continue
        n = len(json.loads((seq / "A_warp" / "seed0" / "poses.json").read_text())["poses"])
        frames += n - 1  # frame 0 normally has (almost) no holes
    return frames, frames * sec_per_frame / 3600


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="folder with re10k_<id>_d<band>/ sequences")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--border", type=Path, default=None, help="optional folder with <seq>/border_XXXX.png")
    p.add_argument("--bands", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--baselines", nargs="*", default=list(BASELINES), choices=BASELINES)
    p.add_argument("--taus", type=float, nargs="*", default=[0.2, 0.4, 0.6, 0.8])
    p.add_argument("--taus-fraction", type=float, nargs="*", default=[0.25, 0.5, 0.75],
                   help="τ for the fraction mode: share of candidates re-inpainted each frame")
    p.add_argument("--taus-outside", type=float, nargs="*", default=[0.1, 0.3, 0.6, 1.0],
                   help="τ for the outside / random_outside modes (1.0 = disocclusions only)")
    p.add_argument("--modes", nargs="*", default=["proposed", "boundary", "random"], choices=list(MODES),
                   help="E variants: proposed (+ matched ablations boundary / random) and "
                        "outside (+ matched random_outside)")
    p.add_argument("--no-gate-stored", action="store_true",
                   help="ablation: gate only new points (labels get _nostored)")
    p.add_argument("--alpha", type=float, default=4.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--flow", action="store_true", help="RAFT flow-warping error (torchvision)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit-sequences", type=int, default=None, help="first N sequences only (smoke test)")
    p.add_argument("--shard", default=None, help="i/n: run every n-th job starting at i")
    p.add_argument("--save-frames", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--list", action="store_true", help="print jobs + time estimate, run nothing")
    p.add_argument("--sec-per-frame", type=float, default=13.4,
                   help="inpainting seconds per frame for --list (pilot: 13.4 s, SD1.5 with CPU offload)")
    opts = p.parse_args(argv)

    seqs = find_sequences(opts.input, opts.bands)
    if not seqs:
        raise FileNotFoundError(f"no re10k_*_d* sequences for bands {opts.bands} under {opts.input}")
    if opts.limit_sequences:
        seqs = seqs[:opts.limit_sequences]
    jobs = make_jobs(seqs, opts.seeds, condition_specs(opts.baselines, opts.taus, opts.modes,
                                                       not opts.no_gate_stored, opts.alpha, opts.beta,
                                                       opts.taus_outside, opts.taus_fraction))
    i, n = parse_shard(opts.shard)
    mine = jobs[i::n]
    if opts.list:
        for seq, seed, spec in mine:
            print(f"{seq.name}\t{spec['label']}\tseed{seed}")
        frames, hours = estimate(mine, opts.sec_per_frame)
        print(f"# {len(seqs)} sequences, {len(jobs)} jobs total, {len(mine)} in shard {i}/{n}; "
              f"~{frames} inpainted frames ≈ {hours:.1f} GPU-hours at {opts.sec_per_frame} s/frame")
        return mine
    flow_fn = None
    if opts.flow:
        from dvid.evaluation import raft_flow
        flow_fn = raft_flow(opts.device)
    for seq, seed, spec in mine:
        run_job(seq, seed, spec, opts.output, opts, flow_fn)
    print(f"shard {i}/{n} finished: {len(mine)} jobs", flush=True)
    return mine


if __name__ == "__main__":
    main()
