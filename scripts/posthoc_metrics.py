"""Per-frame metrics for outputs that already exist (no inpainting is re-run).

Works on any <results>/<seq>/<condition>/seed<k>/frame_XXXX.png tree, e.g. the
12/09 pilot (run_final_experiments.py) or run_tau_sweep.py with --save-frames.

  --gt (default on)  Hole/visible PSNR, SSIM[, LPIPS] on Condition A's FIXED hole mask
  --flow             depth-free temporal consistency: RAFT flow-warping error between
                     consecutive output frames, on A's hole mask and on the whole frame.
                     Independent of the background-depth correspondence used by
                     temporal_mae_*, which can favour static reused content.
  --flow-gt          same flow-warping error, but with RAFT flow and the valid mask computed
                     once on the GT frame pair: every condition is scored on identical
                     correspondences and pixels (flow_gt_* columns). GT is used only here,
                     for evaluation.
  --temporal-regions temporal MAE (same correspondence field as the sweep) split into
                     border / disocclusion holes (needs border_XXXX.png from split_holes.py)

    python scripts/posthoc_metrics.py --input runs --results sweep_results \
        --out sweep_results/posthoc_flow.csv --flow --no-gt --device cuda

Writes the per-frame CSV and <out>_summary.csv (mean, std, n over clip x seed
units per condition x band, and band "all").
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import json

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dvid.contracts import H, W  # noqa: E402
from dvid.evaluation import flow_field, flow_warping_error, frame_metrics, temporal_reprojection_error  # noqa: E402
from dvid.geometry import fill_background_depth  # noqa: E402
from run_tau_sweep import read_mask, read_rgb  # noqa: E402


_GT_FIELDS = {}


def gt_field(seq, k, flow_fn):
    """GT flow k -> k-1 and valid mask, cached across conditions/seeds."""
    key = (str(seq), k)
    if key not in _GT_FIELDS:
        p0, p1 = seq / "gt" / f"frame_{k - 1:04d}.jpg", seq / "gt" / f"frame_{k:04d}.jpg"
        _GT_FIELDS[key] = flow_field(read_rgb(p0), read_rgb(p1), flow_fn) \
            if p0.exists() and p1.exists() else None
    return _GT_FIELDS[key]


def score_sequence(seed_dir, seq, opts, flow_fn):
    rows, prev = [], None
    a_dir = seq / "A_warp" / "seed0"
    cams = None
    if getattr(opts, "temporal_regions", False):
        c = json.loads((a_dir / "poses.json").read_text())
        cams = (np.asarray(c["K"], np.float64), [np.asarray(T, np.float64) for T in c["poses"]])
    for frame_p in sorted(seed_dir.glob("frame_*.png")):
        k = int(frame_p.stem.split("_")[1])
        fixed_p = seq / "A_warp" / "seed0" / f"hole_{k:04d}.png"
        if not fixed_p.exists():
            prev = None
            continue
        rgb, fixed = read_rgb(frame_p), read_mask(fixed_p)
        row = {"clip": seq.name, "band": float(seq.name.rsplit("_d", 1)[-1]),
               "condition": seed_dir.parent.name, "seed": int(seed_dir.name[4:]), "frame": k}
        gt_p = seq / "gt" / f"frame_{k:04d}.jpg"
        if opts.gt and k > 0 and gt_p.exists():
            own_p = seed_dir / f"hole_{k:04d}.png"
            border_p = seq / "A_warp" / "seed0" / f"border_{k:04d}.png"
            row.update(frame_metrics(rgb, read_rgb(gt_p), fixed,
                                     read_mask(own_p) if own_p.exists() else None,
                                     read_mask(border_p) & fixed if border_p.exists() else None,
                                     use_lpips=opts.lpips, device=opts.device))
        if flow_fn is not None and getattr(opts, "flow", True) and prev is not None and prev[0] == k - 1:
            for name, region in (("hole", fixed), ("all", np.ones((H, W), bool))):
                r = flow_warping_error(prev[1], rgb, region, flow_fn)
                row[f"flow_warp_mae_{name}"] = r["flow_warp_mae"]
                row[f"flow_valid_fraction_{name}"] = r["flow_valid_fraction"]
        if flow_fn is not None and getattr(opts, "flow_gt", False) and prev is not None \
                and prev[0] == k - 1 and k > 0:
            fld = gt_field(seq, k, flow_fn)
            if fld is not None:
                for name, region in (("hole", fixed), ("all", np.ones((H, W), bool))):
                    r = flow_warping_error(prev[1], rgb, region, field=fld)
                    row[f"flow_gt_warp_mae_{name}"] = r["flow_warp_mae"]
                    row[f"flow_gt_valid_fraction_{name}"] = r["flow_valid_fraction"]
        if cams is not None:
            dp, bp = a_dir / f"depth_{k:04d}.npy", a_dir / f"border_{k:04d}.png"
            corr = fill_background_depth(np.load(dp).astype(np.float32), fixed) if dp.exists() else None
            border = read_mask(bp) & fixed if bp.exists() else None
            if prev is not None and prev[0] == k - 1 and corr is not None and prev[2] is not None \
                    and prev[3] is not None:
                K, poses = cams
                pb, pf = prev[3], prev[4]
                for name, region in (("border", pb), ("disocclusion", pf & ~pb), ("hole", pf)):
                    r = temporal_reprojection_error(prev[1], rgb, prev[2], corr, K, poses[k - 1], poses[k], region)
                    row[f"temporal_mae_{name}"] = r["temporal_mae"]
                    row[f"temporal_match_fraction_{name}"] = r["match_fraction"]
            prev = (k, rgb, corr, border, fixed)
        else:
            prev = (k, rgb)
        if len(row) > 5:
            rows.append(row)
    return rows


def summarize(rows):
    def num(v):
        return isinstance(v, float) and np.isfinite(v)
    units = {}
    for r in rows:
        if r["frame"] > 0:
            units.setdefault((r["condition"], r["band"], r["clip"], r["seed"]), []).append(r)
    means = []
    for (cond, band, clip, seed), g in units.items():
        m = {"condition": cond, "band": band}
        for key in set().union(*(x.keys() for x in g)) - {"clip", "band", "condition", "seed", "frame"}:
            v = [x[key] for x in g if num(x.get(key))]
            if v:
                m[key] = float(np.mean(v))
        means.append(m)
    out = []
    for band in sorted({m["band"] for m in means}) + ["all"]:
        for cond in sorted({m["condition"] for m in means}):
            g = [m for m in means if m["condition"] == cond and (band == "all" or m["band"] == band)]
            if not g:
                continue
            rec = {"condition": cond, "band": band, "n_units": len(g)}
            for key in sorted(set().union(*(m.keys() for m in g)) - {"condition", "band"}):
                v = [m[key] for m in g if key in m]
                rec[key] = float(np.mean(v))
                rec[key + "_std"] = float(np.std(v))
            out.append(rec)
    return out


def write_csv(path, rows, first):
    cols = [c for c in first if any(c in r for r in rows)]
    cols += sorted(set().union(*(r.keys() for r in rows)) - set(cols))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="sequences with A_warp/seed0 and gt/")
    p.add_argument("--results", type=Path, required=True, help="<seq>/<condition>/seed<k>/frame_XXXX.png")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--flow", action="store_true")
    p.add_argument("--flow-gt", action="store_true",
                   help="also flow-warp with GT-pair flow/valid mask (implies RAFT)")
    p.add_argument("--temporal-regions", action="store_true")
    p.add_argument("--conditions", nargs="*", default=None, help="only these condition folders")
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    flow_fn = None
    if a.flow or a.flow_gt:
        from dvid.evaluation import raft_flow
        flow_fn = raft_flow(a.device)
    return run(a, flow_fn)


def run(a, flow_fn):
    rows = []
    for seed_dir in sorted(a.results.glob("*/*/seed*")):
        if not seed_dir.is_dir() or (a.conditions and seed_dir.parent.name not in a.conditions):
            continue
        seq = a.input / seed_dir.parent.parent.name
        if not (seq / "A_warp" / "seed0").exists():
            continue
        r = score_sequence(seed_dir, seq, a, flow_fn)
        rows.extend(r)
        print(f"{seq.name} {seed_dir.parent.name} {seed_dir.name}: {len(r)} frames", flush=True)
    if not rows:
        raise FileNotFoundError("no frames with matching A_warp hole masks found")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(a.out, rows, ["clip", "band", "condition", "seed", "frame"])
    summary = summarize(rows)
    write_csv(a.out.with_name(a.out.stem + "_summary.csv"), summary, ["condition", "band", "n_units"])
    print(f"{len(rows)} rows -> {a.out}")
    return rows, summary


if __name__ == "__main__":
    main()
