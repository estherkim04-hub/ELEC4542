"""Collect run_tau_sweep.py results into tables and the C-D Pareto figure.

    python scripts/aggregate_sweep.py --output sweep_results

Writes, in --output:
    metrics.csv   one row per frame (every clip, seed, condition)
    summary.csv   per condition x band (and band "all"): mean, std and n over
                  (clip, seed) units, where each unit is first averaged over its frames
    pareto_<metric>.png / .pdf   fidelity (y) vs temporal error (x), one panel per band
Only frames >= 1 are scored (frame 0 is the source photo).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ID_COLS = ("clip", "band", "frame", "seed", "label", "condition", "tau", "score", "gate_stored")
COLORS = {"proposed": "#257de0", "boundary": "#f47230", "random": "#00b894",
          "outside": "#6a4ce2", "random_outside": "#f2a600",
          "random_region": "#ee7fac", "border_only": "#008a17",
          "fraction": "#ec4647"}  # categorical slots 1, 2, 3, 7, 4, 5, 6, 8
BASE_MARK = {"C_selective": ("s", "C"), "D_reuse": ("D", "D")}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def load_rows(out):
    rows = []
    for f in sorted(Path(out).glob("*/*/seed*/frames.json")):
        rows.extend(json.loads(f.read_text()))
    return rows


def write_csv(path, rows, first=()):
    if not rows:
        return
    rows = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows]
    keys = set().union(*(r.keys() for r in rows))
    cols = [c for c in first if c in keys] + sorted(keys - set(first))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


def summarize(rows):
    rows = [r for r in rows if r["frame"] > 0]
    units = {}
    for r in rows:
        units.setdefault((r["label"], r["band"], r["clip"], r["seed"]), []).append(r)
    unit_means = []
    for (label, band, clip, seed), group in units.items():
        m = {"label": label, "band": band, "clip": clip, "seed": seed,
             "tau": group[0]["tau"], "score": group[0].get("score", ""),
             "gate_stored": group[0].get("gate_stored", ""), "condition": group[0]["condition"]}
        for key in set().union(*(g.keys() for g in group)) - set(ID_COLS):
            vals = [g[key] for g in group if _num(g.get(key))]
            if vals:
                m[key] = float(np.mean(vals))
        unit_means.append(m)
    out = []
    for band_key in sorted({u["band"] for u in unit_means}) + ["all"]:
        sel = [u for u in unit_means if band_key == "all" or u["band"] == band_key]
        for label in sorted({u["label"] for u in sel}):
            g = [u for u in sel if u["label"] == label]
            rec = {"label": label, "band": band_key, "condition": g[0]["condition"],
                   "tau": g[0]["tau"], "score": g[0]["score"], "gate_stored": g[0]["gate_stored"],
                   "n_units": len(g)}
            for key in sorted(set().union(*(u.keys() for u in g)) - set(ID_COLS)):
                vals = [u[key] for u in g if _num(u.get(key))]
                if vals:
                    rec[key] = float(np.mean(vals))
                    rec[key + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            out.append(rec)
    return out


def pareto_figure(summary, x_key, y_key, path, y_higher_better=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    real = sorted(b for b in {s["band"] for s in summary} if b != "all")
    bands = real + (["all"] if len(real) > 1 else [])
    fig, axes = plt.subplots(1, len(bands), figsize=(3.4 * len(bands), 3.0), squeeze=False)
    drawn = False
    label_mode = None  # tau labels on one curve only, to avoid collisions
    for ax, band in zip(axes[0], bands):
        rows = {s["label"]: s for s in summary if s["band"] == band and x_key in s and y_key in s}
        C, D = rows.get("C_selective"), rows.get("D_reuse")
        for mode, color in COLORS.items():
            pts = sorted((s["tau"], s[x_key], s[y_key]) for s in rows.values()
                         if s["condition"] == "E_conf" and s["score"] == mode
                         and s["gate_stored"] is not False)
            if not pts:
                continue
            # the curve runs from D (tau=0) through the E points to C (tau=inf)
            xs = ([D[x_key]] if D else []) + [p[1] for p in pts] + ([C[x_key]] if C else [])
            ys = ([D[y_key]] if D else []) + [p[2] for p in pts] + ([C[y_key]] if C else [])
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8, mec="white", mew=2,
                    label=f"E ({mode})", zorder=3)
            label_mode = label_mode or mode
            for tau, x, y in (pts if mode == label_mode else []):
                ax.annotate(f"τ={tau:g}", (x, y), textcoords="offset points", xytext=(6, -10),
                            fontsize=7, color=INK2)
            drawn = True
        for label, (marker, name) in BASE_MARK.items():
            s = rows.get(label)
            if s:
                ax.plot(s[x_key], s[y_key], marker=marker, ms=9, color=INK, mec="white", mew=2,
                        ls="none", zorder=4)
                ax.annotate(name, (s[x_key], s[y_key]), textcoords="offset points",
                            xytext=(7, 4), fontsize=9, color=INK, weight="bold")
                drawn = True
        ax.set_title("all bands" if band == "all" else f"d_norm = {band:g}", fontsize=9, color=INK)
        ax.set_xlabel(x_key.replace("_", " ") + ("  (lower = steadier)" if "temporal" in x_key
                                                  or "flow" in x_key else ""), fontsize=8, color=INK2)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, colors=INK2)
    axes[0][0].set_ylabel(y_key.replace("_", " ") + ("  (higher = better)" if y_higher_better
                                                      else "  (lower = better)"), fontsize=8, color=INK2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    if drawn:
        fig.savefig(path.with_suffix(".png"), dpi=200)
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return drawn


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True, help="run_tau_sweep.py --output folder")
    p.add_argument("--x", default="temporal_mae_hole")
    p.add_argument("--y", nargs="+", default=["hole_PSNR", "hole_LPIPS"])
    a = p.parse_args(argv)
    rows = load_rows(a.output)
    if not rows:
        raise FileNotFoundError(f"no */*/seed*/frames.json under {a.output}")
    write_csv(a.output / "metrics.csv", rows, ID_COLS)
    summary = summarize(rows)
    write_csv(a.output / "summary.csv", summary,
              ("label", "band", "condition", "tau", "score", "gate_stored", "n_units"))
    for y in a.y:
        if pareto_figure(summary, a.x, y, a.output / f"pareto_{y}", not y.endswith("LPIPS")):
            print("figure:", a.output / f"pareto_{y}.png")
        # matched-ratio view: at equal reuse fraction, which pixels to reuse matters
        if pareto_figure(summary, "reuse_fraction", y, a.output / f"reuse_vs_{y}", not y.endswith("LPIPS")):
            print("figure:", a.output / f"reuse_vs_{y}.png")
    print(f"{len(rows)} frame rows -> metrics.csv, {len(summary)} rows -> summary.csv")
    return summary


if __name__ == "__main__":
    main()
