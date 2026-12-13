"""Reuse *budgeting* analysis: does allocating reuse unevenly across sequences beat uniform reuse?

For every sequence (clip x band, seeds averaged) we take the available reuse levels
C (0), E_fraction_tau<t> (1-t) and D (1). Moving one sequence from one level to the next
costs dP hole-PSNR and gains dT temporal MAE. A policy spends a total consistency budget
(lambda * sum of D's gains) by buying these steps in some order:

  uniform  every sequence moves together along the C-D chord (linear model)
  uniform_measured  every sequence at the same measured E_fraction level (needs the fraction sweep)
  hole     sequences with larger Condition-A hole fraction first (GT-free, no parameters)
  hole_levelwise  first reuse step of every sequence (hole order), then the next step, ...
  band     larger camera displacement first (GT-free)
  oracle   cheapest dB-per-TMAE step first (uses GT; upper bound)

and we report mean PSNR lost at matched consistency gain. Use --exclude to drop clips
(e.g. black-frame contaminated ones) and --relative to measure TMAE gain as % of C's.

  python scripts/analyze_budget.py results/sweep/metrics.csv --out results/sweep/budget
"""
import argparse
import os
import re

import numpy as np
import pandas as pd


def sequence_table(m, relative=False, tcol="temporal_mae_hole"):
    lv = {"C_selective": 0.0, "D_reuse": 1.0}
    for lab in m.label.unique():
        g = re.fullmatch(r"E_fraction_tau([\d.]+)", lab)
        if g:
            lv[lab] = round(1 - float(g.group(1)), 4)
    m = m[m.label.isin(lv)]
    s = (m.groupby(["clip", "band", "label"])
          [["hole_PSNR", tcol, "fixed_hole_fraction", "outside_fraction_of_hole"]]
          .mean().reset_index().rename(columns={tcol: "temporal_mae_hole"}))
    s["level"] = s.label.map(lv)
    feats = (s[s.label == "C_selective"].set_index(["clip", "band"])
             [["fixed_hole_fraction", "outside_fraction_of_hole"]])
    steps = []
    for (clip, band), g in s.groupby(["clip", "band"]):
        g = g.sort_values("level")
        if g.level.iloc[0] != 0 or g.level.iloc[-1] != 1:
            continue  # need both C and D
        tc = g.temporal_mae_hole.iloc[0]
        for a, b in zip(g.itertuples(), list(g.itertuples())[1:]):
            dT = a.temporal_mae_hole - b.temporal_mae_hole
            steps.append(dict(clip=clip, band=band, lo=a.level, hi=b.level,
                              dP=a.hole_PSNR - b.hole_PSNR,
                              dT=dT / tc * 100 if relative else dT))
    st = pd.DataFrame(steps).join(feats, on=["clip", "band"])
    return st, st.groupby(["clip", "band"]).ngroups


def spend(st, order, lam, nseq):
    """Buy steps in `order` (each sequence's steps in level order) until lam of the total gain."""
    target, got, lost = lam * st.dT.sum(), 0.0, 0.0
    for _, r in st.loc[order].iterrows():
        if got >= target:
            break
        take = 1.0 if r.dT <= 0 else min(1.0, (target - got) / r.dT)
        got += take * r.dT
        lost += take * r.dP
    return lost / nseq


def uniform_measured(st, lam, nseq):
    """Every sequence at the same measured reuse level, interpolated between levels."""
    levels = sorted(set(st.lo) | set(st.hi))
    gain, loss = [0.0], [0.0]
    for l in levels[1:]:
        done = st[st.hi <= l]
        gain.append(done.dT.sum())
        loss.append(done.dP.sum())
    if set(st.groupby(["clip", "band"]).size()) != {len(levels) - 1}:
        return np.nan  # not every sequence has every level
    return float(np.interp(lam * st.dT.sum(), gain, loss)) / nseq


def curves(st, nseq, lams):
    orders = {
        "uniform": None,
        "hole": st.sort_values(["fixed_hole_fraction", "lo"], ascending=[False, True]).index,
        "hole_levelwise": st.sort_values(["lo", "fixed_hole_fraction"], ascending=[True, False]).index,
        "band": st.sort_values(["band", "lo"], ascending=[False, True]).index,
        "oracle": st.assign(r=st.dP / st.dT.where(st.dT > 0, np.nan)).sort_values("r").index,
    }
    rows = []
    for lam in lams:
        row = {"lambda": lam, "uniform": lam * st.dP.sum() / nseq}
        for k, o in orders.items():
            if o is not None:
                row[k] = spend(st, o, lam, nseq)
        row["uniform_measured"] = uniform_measured(st, lam, nseq)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metrics")
    p.add_argument("--out", default=None)
    p.add_argument("--exclude", nargs="*", default=[], help="clip id substrings to drop")
    p.add_argument("--relative", action="store_true", help="TMAE gain as %% of C's TMAE")
    p.add_argument("--consistency", default=None, metavar="CSV:COLUMN",
                   help="score consistency with another per-frame metric, e.g. "
                        "posthoc_flowgt.csv:flow_gt_warp_mae_hole (joined on clip/condition/seed/frame)")
    p.add_argument("--lambdas", type=float, nargs="*", default=[0.25, 0.5, 0.75])
    a = p.parse_args()
    m = pd.read_csv(a.metrics)
    for x in a.exclude:
        m = m[~m["clip"].astype(str).str.contains(x)]
    tcol = "temporal_mae_hole"
    if a.consistency:
        path, tcol = a.consistency.rsplit(":", 1)
        c = pd.read_csv(path).rename(columns={"condition": "label"})[["clip", "label", "seed", "frame", tcol]]
        m = m.merge(c, on=["clip", "label", "seed", "frame"], how="left")
    st, n = sequence_table(m, a.relative, tcol)
    res = curves(st, n, a.lambdas)
    print(f"{n} sequences, levels per sequence: {st.groupby(['clip','band']).size().max() + 1}")
    print("mean hole-PSNR lost (dB) at matched consistency gain:")
    print(res.round(3).to_string(index=False))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        st.to_csv(os.path.join(a.out, "budget_steps.csv"), index=False)
        res.to_csv(os.path.join(a.out, "budget_curves.csv"), index=False)


if __name__ == "__main__":
    main()
