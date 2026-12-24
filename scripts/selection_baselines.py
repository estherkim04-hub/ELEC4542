"""Does the hole-fraction gate beat other ways of choosing which test sequences to reuse?

  python scripts/selection_baselines.py results/metrics.csv results/posthoc_flowgt.csv

Every policy uses tau=0.9 reuse on the selected test sequences and C elsewhere:
  gate          h >= theta (theta frozen on dev)
  fixed         all sequences
  random        same count as the gate, uniform (exact over all subsets)
  band-matched  same count as the gate within each displacement band (exact)
  motion-n      same count as the gate, largest displacement band first, ties random
  motion-rule   d >= threshold, fit on dev with the same PSNR budget as theta
Costs (PSNR, LPIPS) are lower-better, gains (TMAE, Flow-GT) higher-better, all against C.
CIs resample test clips; for random policies they compare against the expected value.
"""
import argparse
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
import heldout_budget as hb  # noqa: E402

COLS = ["PSNR", "LPIPS", "TMAE", "FlowGT"]
SIGN = {"PSNR": -1, "LPIPS": -1, "TMAE": 1, "FlowGT": 1}  # +1: larger is better
NOISY = ["re10k_524b3be636cfee4a", "re10k_5edce6199cff7605"]


def effects(metrics, flowgt):
    """Per-sequence effect of tau=0.9 against C (seeds averaged, frame 0 excluded)."""
    m = pd.read_csv(metrics)
    f = pd.read_csv(flowgt).rename(columns={"condition": "label"})
    m = m.merge(f[["clip", "label", "seed", "frame", "flow_gt_warp_mae_hole"]],
                on=["clip", "label", "seed", "frame"], how="left")
    m = m[(m.frame > 0) & m.label.isin(["C_selective", "E_fraction_tau0.90"])]
    src = ["fixed_hole_fraction", "hole_PSNR", "hole_LPIPS", "temporal_mae_hole",
           "flow_gt_warp_mae_hole", "reuse_fraction"]
    s = (m.groupby(["clip", "band", "label", "seed"])[src].mean()
         .groupby(["clip", "band", "label"]).mean().unstack("label"))
    c, q = (s.xs(k, axis=1, level="label") for k in ("C_selective", "E_fraction_tau0.90"))
    e = pd.DataFrame({"h": c.fixed_hole_fraction, "PSNR": c.hole_PSNR - q.hole_PSNR,
                      "LPIPS": q.hole_LPIPS - c.hole_LPIPS,
                      "TMAE": c.temporal_mae_hole - q.temporal_mae_hole,
                      "FlowGT": c.flow_gt_warp_mae_hole - q.flow_gt_warp_mae_hole,
                      "reuse_C": c.reuse_fraction, "reuse_F": q.reuse_fraction}).reset_index()
    e["scene"] = e["clip"].map(hb.base)
    return e


def subset_sums(x, k):
    """Sums of x over every k-subset, split in two halves to stay fast."""
    a, b = x[:len(x) // 2], x[len(x) // 2:]
    for i in range(max(0, k - len(b)), min(k, len(a)) + 1):
        sa = np.array([sum(c) for c in combinations(a, i)])
        sb = np.sort([sum(c) for c in combinations(b, k - i)])
        yield sa, sb


def random_beats_gate(x, k, gate_sum, sign):
    """Share of k-subsets at least as good as the gate, and the number of subsets."""
    hit = total = 0
    for sa, sb in subset_sums(sign * x, k):
        hit += (len(sb) - np.searchsorted(sb, sign * gate_sum - sa - 1e-9)).sum()
        total += len(sa) * len(sb)
    return hit / total, total


def band_matched_beats_gate(t, gate, col, sign):
    sums = np.zeros(1)
    for b in sorted(t.band.unique()):
        i = (t.band == b).to_numpy()
        x = sign * t[col].to_numpy()[i]
        s = np.array([sum(c) for c in combinations(x, int(gate[i].sum()))])
        sums = (sums[:, None] + s).ravel()
    return (sums >= sign * (gate * t[col]).sum() - 1e-9).mean()


def motion_threshold(dev, budget):
    ok = [d for d in sorted(dev.band.unique()) if (dev.PSNR * (dev.band >= d)).mean() <= budget]
    return min(ok) if ok else np.inf


def weights(t, gate, d_thr):
    """Selection probability of each sequence under every comparison policy."""
    k, left, motion = int(gate.sum()), int(gate.sum()), np.zeros(len(t))
    for b in sorted(t.band.unique(), reverse=True):
        i = (t.band == b).to_numpy()
        motion[i] = min(1, left / i.sum())
        left = max(0, left - i.sum())
    return {"fixed": np.ones(len(t)), "random": np.full(len(t), k / len(t)),
            "band-matched": pd.Series(gate).groupby(t.band.to_numpy()).transform("mean").to_numpy(),
            "motion-n": motion, f"motion-rule(d>={d_thr:g})": (t.band >= d_thr).to_numpy(float)}


def boot_ci(t, diff, n=10000, seed=0):
    g = pd.DataFrame(diff).groupby(t.scene.to_numpy())
    s, cnt = g.sum().to_numpy(), g.size().to_numpy()
    p = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    return np.percentile(s[p].sum(1) / cnt[p].sum(1)[:, None], [2.5, 97.5], axis=0)


def report(t, theta, d_thr):
    gate = (t.h >= theta).to_numpy(float)
    X = t[COLS].to_numpy()
    print(f"{len(t)} sequences, gate selects {int(gate.sum())}; mean effect against C")
    row = "{:22s}" + " {:>8.4f}" * 4 + "   reuse {:.4f}"
    reuse = lambda w: (t.reuse_C + w * (t.reuse_F - t.reuse_C)).mean()  # noqa: E731
    print(f"{'':22s}" + "".join(f" {c:>8s}" for c in COLS))
    print(row.format("gate", *(gate @ X / len(t)), reuse(gate)))
    W = weights(t, gate, d_thr)
    for name, w in W.items():
        print(row.format(name, *(w @ X / len(t)), reuse(w)))
    print("gate minus policy [95% clip bootstrap CI]")
    for name, w in W.items():
        diff = (gate - w)[:, None] * X
        lo, hi = boot_ci(t, diff)
        print(f"{name:22s}", "  ".join(f"{c} {v:+.3f} [{a:+.3f}, {b:+.3f}]"
                                       for c, v, a, b in zip(COLS, diff.mean(0), lo, hi)))
    print("share of selections at least as good as the gate")
    for c in COLS:
        p, n = random_beats_gate(t[c].to_numpy(), int(gate.sum()), (gate * t[c]).sum(), SIGN[c])
        print(f"  {c:7s} random {p:.5%} of {n}   band-matched {band_matched_beats_gate(t, gate, c, SIGN[c]):.4%}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metrics")
    p.add_argument("flowgt")
    p.add_argument("--budget", type=float, default=0.5)
    a = p.parse_args()
    e = effects(a.metrics, a.flowgt)
    dev, t = (e[e.scene.isin(hb.DEV) == k].reset_index(drop=True) for k in (True, False))
    o = dev.sort_values("h", ascending=False)
    theta = o.h[o.PSNR.cumsum() / len(o) <= a.budget].min()
    d_thr = motion_threshold(dev, a.budget)
    print(f"theta {theta:.4f}, motion threshold d >= {d_thr:g} (dev budget {a.budget} dB)\n")
    report(t, theta, d_thr)
    print("\n== without the two clips that keep high-error frames")
    report(t[~t.scene.isin(NOISY)].reset_index(drop=True), theta, d_thr)
    print("\n== Spearman on test: h, d, and h ranked within each displacement band")
    print(f"h vs d {spearmanr(t.h, t.band)[0]:.2f}")
    z = lambda x: x.groupby(t.band).rank() - x.groupby(t.band).rank().groupby(t.band).transform("mean")  # noqa: E731
    for c in COLS:
        print(f"  {c:7s} h {spearmanr(t.h, t[c])[0]:+.2f}  d {spearmanr(t.band, t[c])[0]:+.2f}"
              f"  h within band {np.corrcoef(z(t.h), z(t[c]))[0, 1]:+.2f}")
    print(t.groupby("band").h.agg(["min", "max", "size"]))


if __name__ == "__main__":
    main()
