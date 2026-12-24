"""Paper figures: reuse-ratio trade-off curves (dev/test) and hole fraction vs reuse effect.

  python scripts/paper_figures.py results/metrics.csv results/posthoc_flowgt.csv --out figs
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import heldout_budget as hb  # noqa: E402

FRAC = ["C_selective", "E_fraction_tau0.90", "E_fraction_tau0.75", "E_fraction_tau0.50", "D_reuse"]
GATES = {"E_border_only_tau1.00": "Border-only", "E_proposed_tau0.20": "Confidence",
         "E_outside_tau1.00": "Outside-view", "E_random_region_tau1.00": "Random-region"}
GREY, ACC, ACC2 = "#8a8a8a", "#1f5fbf", "#c2410c"


def load(metrics, flowgt):
    m = pd.read_csv(metrics)
    f = pd.read_csv(flowgt).rename(columns={"condition": "label"})
    m = m.merge(f[["clip", "label", "seed", "frame", "flow_gt_warp_mae_hole"]],
                on=["clip", "label", "seed", "frame"], how="left")
    m["base"] = m["clip"].map(hb.base)
    m["dev"] = m.base.isin(hb.DEV)
    return m


def means(x):
    cols = ["reuse_fraction", "hole_PSNR", "flow_gt_warp_mae_hole"]
    return x.groupby(["clip", "seed", "label"])[cols].mean().groupby("label").mean()


def fig_tradeoff(m, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, col, ylab in ((axes[0], "hole_PSNR", "Hole PSNR (dB) ↑"),
                          (axes[1], "flow_gt_warp_mae_hole", "Flow-GT error ↓")):
        for dev, color, name in ((True, ACC, "Dev (5 clips)"), (False, GREY, "Test (10 clips)")):
            u = means(m[m.dev == dev]).reindex(FRAC).dropna()
            ax.plot(u.reuse_fraction, u[col], "-o", color=color, ms=4, lw=1.5, label=f"Fraction τ, {name}")
        g = means(m[m.dev]).reindex(list(GATES)).dropna()
        ax.scatter(g.reuse_fraction, g[col], marker="x", color=ACC2, s=30, zorder=3, label="Where-gating (dev)")
        for k, r in g.iterrows():
            below = GATES[k] == "Confidence" and col == "hole_PSNR"  # would overlap Border-only
            ax.annotate(GATES[k], (r.reuse_fraction, r[col]), fontsize=6.5, xytext=(3, -9 if below else 3),
                        textcoords="offset points", color=ACC2)
        ax.set_xlabel("Reuse fraction of hole pixels")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig2_tradeoff.{ext}"), dpi=200)


def fig_hole(m, out, theta=0.073):
    t = m[~m.dev & m.label.isin(["C_selective", "E_fraction_tau0.90"])]
    s = t.groupby(["clip", "label"])[["hole_PSNR", "flow_gt_warp_mae_hole", "fixed_hole_fraction"]].mean().unstack()
    h = s["fixed_hole_fraction"]["C_selective"]
    gain = s["flow_gt_warp_mae_hole"]["C_selective"] - s["flow_gt_warp_mae_hole"]["E_fraction_tau0.90"]
    loss = s["hole_PSNR"]["C_selective"] - s["hole_PSNR"]["E_fraction_tau0.90"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, y, ylab in ((axes[0], gain, "Flow-GT gain of reuse ↑"), (axes[1], loss, "PSNR loss of reuse (dB) ↓")):
        on = h >= theta
        ax.scatter(h[~on], y[~on], color=GREY, s=16, label="Gate OFF (τ=0.9 effect, not selected)")
        ax.scatter(h[on], y[on], color=ACC, s=16, label="Gate ON (τ=0.9 selected)")
        ax.axvline(theta, color="#444", lw=0.8, ls="--")
        ax.axhline(0, color="#bbb", lw=0.6)
        ax.text(theta, ax.get_ylim()[1], f" θ={theta}", fontsize=7, va="top")
        ax.set_xlabel("Warp hole fraction h (GT-free)")
        ax.set_ylabel(ylab)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig3_hole_vs_effect.{ext}"), dpi=200)


def fig_temporal(m, out, seqs=(("re10k_6ed53f7a04720147_d0.1", "Kitchen (gate ON)"),
                               ("re10k_38a9a0f5e76103d2_d0.1", "Bedroom (gate OFF)"))):
    """Per-frame Flow-GT error of the two Fig. 4 sequences (seed 0), C against tau=0.9."""
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
    for ax, (clip, title) in zip(axes, seqs):
        for lab, color, ls, name in (("C_selective", GREY, "--", "C (fresh)"),
                                     ("E_fraction_tau0.90", ACC, "-", "Reuse (τ=0.9)")):
            s = m[(m["clip"] == clip) & (m.label == lab) & (m.seed == 0) & (m.frame > 0)].sort_values("frame")
            print(title, name, "mean Flow-GT %.2f" % s.flow_gt_warp_mae_hole.mean())
            ax.plot(s.frame, s.flow_gt_warp_mae_hole, ls, color=color, lw=1.3, label=name)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("Frame", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.3, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, None)  # shared; set after both panels are drawn
    axes[0].set_ylabel("Flow-GT error ↓", fontsize=7)
    axes[1].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig5_temporal.{ext}"), dpi=200)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metrics")
    p.add_argument("flowgt")
    p.add_argument("--out", default=".")
    p.add_argument("--theta", type=float, default=0.073)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = load(a.metrics, a.flowgt)
    fig_tradeoff(m, a.out)
    fig_hole(m, a.out, a.theta)
    fig_temporal(m, a.out)


if __name__ == "__main__":
    main()
