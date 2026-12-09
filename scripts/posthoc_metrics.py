"""Per-frame Hole PSNR / SSIM / LPIPS for outputs that already exist.

Re-scores frames saved by run_final_experiments.py (e.g. the 12/09 pilot on
Drive) on Condition A's FIXED hole mask, so C and D are compared on the same
pixels. No inpainting is run; LPIPS works on CPU (a few seconds per frame).

    python scripts/posthoc_metrics.py --input runs_share --results final_results \
        --out final_results/posthoc_metrics.csv --lpips
"""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dvid.evaluation import frame_metrics  # noqa: E402
from run_tau_sweep import read_mask, read_rgb  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True, help="sequences with A_warp/seed0 and gt/")
    p.add_argument("--results", type=Path, required=True, help="<seq>/<condition>/seed<k>/frame_XXXX.png")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    rows = []
    for frame_p in sorted(a.results.glob("*/*/seed*/frame_*.png")):
        seed_dir = frame_p.parent
        seq = a.input / seed_dir.parent.parent.name
        k = int(frame_p.stem.split("_")[1])
        gt_p = seq / "gt" / f"frame_{k:04d}.jpg"
        fixed_p = seq / "A_warp" / "seed0" / f"hole_{k:04d}.png"
        if k == 0 or not gt_p.exists() or not fixed_p.exists():
            continue
        own_p = seed_dir / f"hole_{k:04d}.png"
        fixed = read_mask(fixed_p)
        border_p = seq / "A_warp" / "seed0" / f"border_{k:04d}.png"
        row = {"clip": seq.name, "condition": seed_dir.parent.name,
               "seed": int(seed_dir.name[4:]), "frame": k}
        row.update(frame_metrics(read_rgb(frame_p), read_rgb(gt_p), fixed,
                                 read_mask(own_p) if own_p.exists() else None,
                                 read_mask(border_p) & fixed if border_p.exists() else None,
                                 use_lpips=a.lpips, device=a.device))
        rows.append(row)
        print(row["clip"], row["condition"], row["seed"], k, f"hole_PSNR={row['hole_PSNR']:.2f}", flush=True)
    if not rows:
        raise FileNotFoundError("no frames with matching ground truth and A hole masks found")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["clip", "condition", "seed", "frame"]
    cols += sorted(set().union(*(r.keys() for r in rows)) - set(cols))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
