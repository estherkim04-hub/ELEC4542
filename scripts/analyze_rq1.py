"""RQ1 error analysis from run_tau_sweep.py outputs (hypothesis tests, not assumptions).

H1a  Hole error of reused content grows with time      -> error vs age / display count
H1b  Hole error concentrates near ESTIMATED depth edges -> error vs distance to edge
H1c  The gating score tracks real error                 -> Spearman rho(c(p), |error|)
     (expected negative if the score is useful; GT is used only to measure this)

    python scripts/analyze_rq1.py --output sweep_results [--labels C_selective D_reuse E_proposed_tau0.40]

Writes rq1_by_frame.csv, rq1_bins.csv, rq1_spearman.csv and rq1_*.png/pdf in --output.
Distances are to discontinuities of the ESTIMATED depth (A's render + background
guess), not image borders; border vs disocclusion holes are in metrics.csv.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from aggregate_sweep import GRID, INK, INK2, load_rows  # noqa: E402
from run_tau_sweep import AGE_BINS, CONF_BINS, DIST_BINS, OUT_BINS  # noqa: E402

BINS = {"dist": DIST_BINS, "age": AGE_BINS, "count": AGE_BINS, "conf": CONF_BINS, "outside": OUT_BINS}
XLABEL = {"dist": "distance to estimated depth edge (px)", "age": "age of reused content (frames; 0 = fresh)",
          "count": "times the content was displayed (0 = fresh)", "conf": "confidence c(p)",
          "outside": "px outside the source view (0 = disocclusion)"}
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def _bin_label(edges, i):
    lo, hi = edges[i], edges[i + 1]
    if np.isinf(hi):
        return f">={lo:g}"
    if lo == 0 and hi < 1:
        return "0"
    return f"{lo:g}" if hi - lo == 1 and float(lo).is_integer() else f"{lo:g}-{hi:g}"


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def by_frame(rows):
    acc = {}
    for r in rows:
        if r["frame"] > 0 and isinstance(r.get("hole_MAE"), float) and np.isfinite(r["hole_MAE"]):
            acc.setdefault((r["label"], r["band"], r["frame"]), []).append(r["hole_MAE"])
    return [{"label": l, "band": b, "frame": f, "hole_MAE": float(np.mean(v)),
             "hole_MAE_std": float(np.std(v)), "n": len(v)} for (l, b, f), v in sorted(acc.items())]


def pooled_bins(rows):
    acc = {}
    for r in rows:
        for kind, bins in (r.get("rq1") or {}).items():
            for band in (r["band"], "all"):
                a = acc.setdefault((r["label"], band, kind), np.zeros((len(bins), 2)))
                a += np.asarray(bins, float)
    out = []
    for (label, band, kind), a in sorted(acc.items(), key=lambda x: str(x[0])):
        for i, (s, n) in enumerate(a):
            out.append({"label": label, "band": band, "kind": kind, "bin": _bin_label(BINS[kind], i),
                        "bin_index": i, "mae": float(s / n) if n else float("nan"), "n_pixels": int(n)})
    return out


def spearman_table(rows):
    acc = {}
    for r in rows:
        for key in ("spearman_conf_err", "spearman_dist_err"):
            v = r.get(key)
            if isinstance(v, float) and np.isfinite(v):
                for band in (r["band"], "all"):
                    acc.setdefault((r["label"], band, key), []).append(v)
    return [{"label": l, "band": b, "stat": k, "mean_rho": float(np.mean(v)),
             "std_rho": float(np.std(v)), "n_frames": len(v)} for (l, b, k), v in sorted(acc.items(), key=str)]


def _style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7, colors=INK2)


def figures(out, frame_rows, bin_rows, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color = {l: PALETTE[i % len(PALETTE)] for i, l in enumerate(labels)}
    bands = sorted({r["band"] for r in frame_rows})
    if bands:
        fig, axes = plt.subplots(1, len(bands), figsize=(3.4 * len(bands), 2.9), squeeze=False)
        for ax, band in zip(axes[0], bands):
            for l in labels:
                pts = [(r["frame"], r["hole_MAE"]) for r in frame_rows if r["label"] == l and r["band"] == band]
                if pts:
                    ax.plot(*zip(*pts), color=color[l], lw=2, marker="o", ms=4, label=l)
            ax.set_title(f"d_norm = {band:g}", fontsize=9, color=INK)
            ax.set_xlabel("frame index", fontsize=8, color=INK2)
            _style(ax)
        axes[0][0].set_ylabel("hole MAE (lower = better)", fontsize=8, color=INK2)
        h, lab = axes[0][0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=7)
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        fig.savefig(out / "rq1_hole_mae_by_frame.png", dpi=200); fig.savefig(out / "rq1_hole_mae_by_frame.pdf")
        plt.close(fig)
    for kind in BINS:
        sel = [r for r in bin_rows if r["kind"] == kind and r["band"] == "all" and r["label"] in labels]
        if not sel:
            continue
        fig, ax = plt.subplots(figsize=(4.2, 2.9))
        for l in labels:
            pts = [(r["bin_index"], r["mae"]) for r in sel if r["label"] == l and r["n_pixels"] > 0]
            if pts:
                ax.plot(*zip(*pts), color=color[l], lw=2, marker="o", ms=5, label=l)
        ticks = range(len(BINS[kind]) - 1)
        ax.set_xticks(list(ticks))
        ax.set_xticklabels([_bin_label(BINS[kind], i) for i in ticks], fontsize=7, rotation=30)
        ax.set_xlabel(XLABEL[kind], fontsize=8, color=INK2)
        ax.set_ylabel("hole MAE (lower = better)", fontsize=8, color=INK2)
        _style(ax)
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"rq1_error_vs_{kind}.png", dpi=200); fig.savefig(out / f"rq1_error_vs_{kind}.pdf")
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--labels", nargs="*", default=None,
                   help="conditions to plot (default: C, D and every E_proposed)")
    a = p.parse_args(argv)
    rows = load_rows(a.output)
    labels = a.labels or sorted({r["label"] for r in rows
                                 if r["label"] in ("C_selective", "D_reuse") or r["label"].startswith("E_proposed")
                                 or r["label"].startswith("E_outside")})
    fr, br, sp = by_frame(rows), pooled_bins(rows), spearman_table(rows)
    write_csv(a.output / "rq1_by_frame.csv", fr)
    write_csv(a.output / "rq1_bins.csv", br)
    write_csv(a.output / "rq1_spearman.csv", sp)
    figures(a.output, fr, br, labels)
    for r in sp:
        if r["band"] == "all" and r["label"] in labels:
            print(f"{r['label']:28s} {r['stat']:18s} rho = {r['mean_rho']:+.3f} ± {r['std_rho']:.3f} (n={r['n_frames']})")
    return fr, br, sp


if __name__ == "__main__":
    main()
