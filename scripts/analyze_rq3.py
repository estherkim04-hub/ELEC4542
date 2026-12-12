"""RQ3: sensitivity of the fidelity-consistency trade-off to tau, per camera displacement.

No single "optimal" tau is claimed: which tau is preferable depends on how much
weight w one puts on fidelity (hole PSNR) versus consistency (temporal MAE).
This script reports, per displacement band:
  rq3_sensitivity.csv   metrics vs tau for every score (C = tau inf, D = tau 0)
  rq3_nondominated.csv  which settings are Pareto non-dominated
  rq3_weight_sweep.csv  the preferred tau as a function of w (descriptive)
  rq3_loco.csv          leave-one-clip-out: tau chosen on the other clips, scored on
                        the held-out clip, so the reported number is not a
                        post-hoc pick on the same data
  rq3_sensitivity.png/pdf

    python scripts/analyze_rq3.py --output sweep_results [--scores proposed outside]
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from aggregate_sweep import COLORS, GRID, INK, INK2, load_rows, summarize  # noqa: E402

Q, TM = "hole_PSNR", "temporal_mae_hole"


def _tau(s):
    if s["label"] == "C_selective":
        return np.inf
    if s["label"] == "D_reuse":
        return 0.0
    return float(s["tau"])


def curve(summary, band, score):
    pts = [s for s in summary if s["band"] == band and Q in s and TM in s and (
        s["label"] in ("C_selective", "D_reuse") or (s["condition"] == "E_conf" and s["score"] == score
                                                     and s["gate_stored"] is not False))]
    return sorted(pts, key=_tau)


def nondominated(pts):
    out = []
    for p in pts:
        dom = any(q[Q] >= p[Q] and q[TM] <= p[TM] and (q[Q] > p[Q] or q[TM] < p[TM]) for q in pts)
        out.append(not dom)
    return out


def preferred(pts, w):
    q = np.array([p[Q] for p in pts]); t = np.array([p[TM] for p in pts])
    zq = (q - q.min()) / (np.ptp(q) or 1); zt = (t - t.min()) / (np.ptp(t) or 1)
    return pts[int(np.argmax(w * zq - (1 - w) * zt))]


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scores", nargs="*", default=["proposed", "outside"])
    p.add_argument("--weights", type=float, nargs="*", default=[0.25, 0.5, 0.75])
    a = p.parse_args(argv)
    rows = load_rows(a.output)
    summary = summarize(rows)
    bands = sorted(b for b in {s["band"] for s in summary} if b != "all")
    sens, nd, sweep, loco = [], [], [], []
    for band in bands:
        for score in COLORS:
            for s in curve(summary, band, score):
                if score != "proposed" and s["condition"] != "E_conf":
                    continue
                sens.append({"band": band, "score": score if s["condition"] == "E_conf" else s["label"],
                             "tau": _tau(s), Q: s[Q], TM: s[TM], "hole_LPIPS": s.get("hole_LPIPS", float("nan")),
                             "reuse_fraction": s.get("reuse_fraction", float("nan")), "n_units": s["n_units"]})
        # non-dominated set over C, D and every E variant together
        allpts = [s for s in summary if s["band"] == band and Q in s and TM in s and (
            s["label"] in ("C_selective", "D_reuse") or (s["condition"] == "E_conf" and s["gate_stored"] is not False))]
        for s, ok in zip(allpts, nondominated(allpts)):
            nd.append({"band": band, "label": s["label"], "tau": _tau(s), Q: s[Q], TM: s[TM], "nondominated": ok})
        for score in a.scores:
            pts = curve(summary, band, score)
            if len(pts) <= 2:  # only C and D
                continue
            for w in np.round(np.linspace(0, 1, 11), 2):
                s = preferred(pts, w)
                sweep.append({"band": band, "score": score, "w_fidelity": w, "preferred": s["label"], "tau": _tau(s)})
            # leave-one-clip-out selection
            clips = sorted({r["clip"] for r in rows if r["band"] == band})
            labels = {s["label"] for s in pts}
            for held in clips if len(clips) > 1 else []:
                train = summarize([r for r in rows if r["band"] == band and r["clip"] != held and r["label"] in labels])
                test = {s["label"]: s for s in summarize([r for r in rows if r["clip"] == held and r["label"] in labels])
                        if s["band"] == band}
                tpts = [s for s in train if s["band"] == band and Q in s and TM in s]
                tpts = sorted(tpts, key=_tau)
                for w in a.weights:
                    if not tpts:
                        continue
                    chosen = preferred(tpts, w)["label"]
                    t = test.get(chosen)
                    if t is None or Q not in t or TM not in t:
                        continue
                    loco.append({"band": band, "score": score, "held_out_clip": held, "w_fidelity": w, "chosen": chosen,
                                 Q: t[Q], TM: t[TM],
                                 "C_" + Q: test.get("C_selective", {}).get(Q, float("nan")),
                                 "C_" + TM: test.get("C_selective", {}).get(TM, float("nan")),
                                 "D_" + Q: test.get("D_reuse", {}).get(Q, float("nan")),
                                 "D_" + TM: test.get("D_reuse", {}).get(TM, float("nan"))})
    write_csv(a.output / "rq3_sensitivity.csv", sens)
    write_csv(a.output / "rq3_nondominated.csv", nd)
    write_csv(a.output / "rq3_weight_sweep.csv", sweep)
    write_csv(a.output / "rq3_loco.csv", loco)
    figure(a.output, sens, bands)
    return sens, nd, sweep, loco


def figure(out, sens, bands):
    if not sens:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(bands), figsize=(3.2 * len(bands), 5.0), squeeze=False)
    for col, band in enumerate(bands):
        for row, (key, name) in enumerate(((Q, "hole PSNR (higher = better)"),
                                           (TM, "temporal MAE, hole (lower = steadier)"))):
            ax = axes[row][col]
            base = {r["score"]: r for r in sens if r["band"] == band and r["score"] in ("C_selective", "D_reuse")}
            for score, color in COLORS.items():
                pts = sorted((r["tau"], r[key]) for r in sens if r["band"] == band and r["score"] == score)
                if pts:
                    ax.plot(*zip(*pts), color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=f"E ({score})")
            for lab, ls in (("C_selective", "--"), ("D_reuse", ":")):
                if lab in base:
                    ax.axhline(base[lab][key], color=INK, ls=ls, lw=1.2, label=lab.split("_")[0])
            ax.set_xlabel("τ", fontsize=8, color=INK2)
            if col == 0:
                ax.set_ylabel(name, fontsize=8, color=INK2)
            if row == 0:
                ax.set_title(f"d_norm = {band:g}", fontsize=9, color=INK)
            ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=7, colors=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "rq3_sensitivity.png", dpi=200); fig.savefig(out / "rq3_sensitivity.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
