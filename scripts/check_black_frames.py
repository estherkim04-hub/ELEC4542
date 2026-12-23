"""Find runs whose inpainting returned black fills (SD safety-checker false positives).

A frame is flagged when at least --min-share of its own hole pixels (hole_XXXX.png
saved next to frame_XXXX.png) are near-black (max channel <= --level). Under
reuse (D/E) the black content is stored in the scene and shows up in later
frames too, so a flagged frame invalidates the whole run.

    python scripts/check_black_frames.py --results sweep_results              # report
    python scripts/check_black_frames.py --results sweep_results --quarantine # + move bad runs aside

--quarantine moves each bad run to <results>/_quarantine_black/..., so the next
run_tau_sweep.py submission (resumable) regenerates exactly those runs.
Writes <results>/black_frames.csv.
"""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image



def black_share(frame_p, hole_p, level):
    hole = np.asarray(Image.open(hole_p).convert("L")) > 127
    if hole.sum() == 0:
        return 0.0, 0
    rgb = np.asarray(Image.open(frame_p).convert("RGB"))
    return float((rgb[hole].max(axis=1) <= level).mean()), int(hole.sum())


def scan(results, level=8, min_share=0.5, min_pixels=200):
    rows = []
    for seed_dir in sorted(Path(results).glob("*/*/seed*")):
        if not seed_dir.is_dir() or seed_dir.parts[-4:-3] == ("_quarantine_black",):
            continue
        for frame_p in sorted(seed_dir.glob("frame_*.png")):
            hole_p = seed_dir / frame_p.name.replace("frame_", "hole_")
            if not hole_p.exists():
                continue
            share, n = black_share(frame_p, hole_p, level)
            if n >= min_pixels and share >= min_share:
                rows.append({"sequence": seed_dir.parent.parent.name, "condition": seed_dir.parent.name,
                             "seed": seed_dir.name, "frame": int(frame_p.stem.split("_")[1]),
                             "hole_pixels": n, "black_share": round(share, 3), "run": str(seed_dir)})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--level", type=int, default=8)
    p.add_argument("--min-share", type=float, default=0.5)
    p.add_argument("--quarantine", action="store_true")
    a = p.parse_args(argv)
    rows = scan(a.results, a.level, a.min_share)
    runs = sorted({r["run"] for r in rows})
    out = a.results / "black_frames.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sequence", "condition", "seed", "frame", "hole_pixels", "black_share", "run"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} black frames in {len(runs)} runs -> {out}")
    for (seq, cond), n in sorted(Counter((r["sequence"], r["condition"]) for r in rows).items()):
        print(f"  {seq:34s} {cond:26s} {n} frames")
    if a.quarantine and runs:
        q = a.results / "_quarantine_black"
        for run in runs:
            src = Path(run)
            dst = q / src.relative_to(a.results)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.rmtree(dst)
            shutil.move(str(src), str(dst))
        print(f"moved {len(runs)} runs to {q}; re-submit the sweep to regenerate them")
    return rows, runs


if __name__ == "__main__":
    main()
