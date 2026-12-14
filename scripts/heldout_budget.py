"""Dev -> held-out test of hole-ranked reuse budgeting.

Dev clips fix the rule; test clips only evaluate it. Policies use one common set of
reuse levels: C, E_fraction_tau{0.90,0.75,0.50}, D (override with --labels).

  python scripts/heldout_budget.py results/metrics.csv --flowgt results/posthoc_flowgt.csv \
      --dev re10k_7842e7dce39cae03 re10k_8a2f8d48f81d6f1b ...   (default: the 5 original clips)

Reports, on the TEST sequences, for consistency = TMAE and flow-gt:
  1. average-budget curves (uniform measured level vs hole-ranked vs oracle), parameter-free;
  2. a frozen rule: per-step hole-fraction thresholds fit on dev under an average PSNR
     budget B, applied unchanged to test, against each fixed level;
  3. Spearman of hole / outside fraction with each sequence's gain and loss (test).
Bootstrap CIs resample test clips.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
import analyze_budget as ab  # noqa: E402

DEV = ["re10k_7842e7dce39cae03", "re10k_8a2f8d48f81d6f1b", "re10k_bb6d106fb22b1f54",
       "re10k_db5305826fefcbc0", "re10k_f8df532511809597"]
LABELS = ["C_selective", "E_fraction_tau0.90", "E_fraction_tau0.75", "E_fraction_tau0.50", "D_reuse"]


def base(clip):
    return clip.rsplit("_d", 1)[0]


def fit_thresholds(st, B, feat="fixed_hole_fraction"):
    """Greedy level-wise purchase on dev; threshold = smallest feature value bought per step."""
    n = st.groupby(["clip", "band"]).ngroups
    spent, thr = 0.0, {}
    for _, r in st.sort_values(["lo", feat], ascending=[True, False]).iterrows():
        if spent + r.dP / n > B:
            break
        spent += r.dP / n
        thr[r.lo] = min(thr.get(r.lo, np.inf), r[feat])
    return thr


def apply_rule(st, thr, feat="fixed_hole_fraction"):
    out = []
    for (clip, band), g in st.groupby(["clip", "band"]):
        P = T = 0.0
        lvl = 0.0
        for _, r in g.sort_values("lo").iterrows():
            if r.lo in thr and r[feat] >= thr[r.lo]:
                P += r.dP; T += r.dT; lvl = r.hi
            else:
                break
        out.append(dict(clip=clip, band=band, loss=P, gain=T, level=lvl))
    return pd.DataFrame(out)


def fixed_level(st, level):
    g = st[st.hi <= level + 1e-9].groupby(["clip", "band"]).agg(loss=("dP", "sum"), gain=("dT", "sum"))
    return g.reindex(st.groupby(["clip", "band"]).size().index).fillna(0).reset_index()


def boot(df_a, df_b, col, n=2000, seed=0):
    """CI of mean(a[col]) - mean(b[col]) resampling clips (paired by sequence)."""
    a = df_a.set_index(["clip", "band"])[col]; b = df_b.set_index(["clip", "band"])[col]
    d = (a - b).rename("d").reset_index(); d["base"] = d["clip"].map(base)
    clips = d.base.unique(); rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        pick = rng.choice(clips, len(clips))
        out.append(pd.concat([d[d.base == c] for c in pick])["d"].mean())
    return np.percentile(out, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metrics")
    p.add_argument("--flowgt", default=None)
    p.add_argument("--dev", nargs="*", default=DEV)
    p.add_argument("--labels", nargs="*", default=LABELS)
    p.add_argument("--seed0", action="store_true", help="use seed 0 only (dev has 3 seeds)")
    p.add_argument("--budgets", type=float, nargs="*", default=[0.5, 1.0])
    a = p.parse_args()
    m = pd.read_csv(a.metrics)
    m = m[m.label.isin(a.labels)]
    if a.seed0:
        m = m[m.seed == 0]
    metrics = {"TMAE": "temporal_mae_hole"}
    if a.flowgt:
        f = pd.read_csv(a.flowgt).rename(columns={"condition": "label"})
        m = m.merge(f[["clip", "label", "seed", "frame", "flow_gt_warp_mae_hole"]],
                    on=["clip", "label", "seed", "frame"], how="left")
        metrics["flow-gt"] = "flow_gt_warp_mae_hole"
    m["base"] = m["clip"].map(base)
    dev, test = m[m.base.isin(a.dev)], m[~m.base.isin(a.dev)]
    print(f"dev clips {dev.base.nunique()} ({dev["clip"].nunique()} seqs), "
          f"test clips {test.base.nunique()} ({test["clip"].nunique()} seqs)")
    for name, col in metrics.items():
        sd, nd = ab.sequence_table(dev, tcol=col)
        stt, nt = ab.sequence_table(test, tcol=col)
        print(f"\n=== consistency = {name}  (test: D gain {stt.dT.sum() / nt:.2f}, "
              f"D loss {stt.dP.sum() / nt:.2f} dB)")
        seq = stt.groupby(["clip", "band"]).agg(gain=("dT", "sum"), loss=("dP", "sum"),
                                                h=("fixed_hole_fraction", "first"),
                                                o=("outside_fraction_of_hole", "first"))
        first = stt[stt.lo == 0].set_index(["clip", "band"])
        print("test Spearman: rho(hole, D gain) %.2f  rho(hole, D loss) %.2f  rho(outside, D loss) %.2f"
              "  rho(outside, first-step loss) %.2f" % (
                  spearmanr(seq.h, seq.gain)[0], spearmanr(seq.h, seq.loss)[0],
                  spearmanr(seq.o, seq.loss)[0], spearmanr(first.outside_fraction_of_hole, first.dP)[0]))
        # 1. parameter-free average-budget curves on test
        rows = []
        o_h = stt.sort_values(["lo", "fixed_hole_fraction"], ascending=[True, False]).index
        o_or = stt.assign(r=stt.dP / stt.dT.where(stt.dT > 0, np.nan)).sort_values("r").index
        for lam in (0.25, 0.5, 0.75):
            rows.append(dict(lam=lam, uniform_measured=ab.uniform_measured(stt, lam, nt),
                             hole_levelwise=ab.spend(stt, o_h, lam, nt), oracle=ab.spend(stt, o_or, lam, nt)))
        print("1) test, PSNR lost at matched consistency (fraction lam of D's gain):")
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        # 2. frozen dev rule vs fixed levels
        print("2) rule frozen on dev, applied to test  (mean loss dB / mean gain / share of seqs > budget):")
        for lvl in sorted(set(stt.hi)):
            fx = fixed_level(stt, lvl)
            print(f"   fixed level {lvl:.2f}: {fx.loss.mean():.2f} / {fx.gain.mean():.2f}")
        for B in a.budgets:
            thr = fit_thresholds(sd, B)
            r = apply_rule(stt, thr)
            line = (f"   hole rule B={B:.1f}: {r.loss.mean():.2f} / {r.gain.mean():.2f} / "
                    f"{(r.loss > B).mean():.0%}  thresholds={ {k: round(v, 3) for k, v in thr.items()} }")
            # best fixed level on dev that meets B on average
            ok = [l for l in sorted(set(sd.hi)) if fixed_level(sd, l).loss.mean() <= B]
            if ok:
                fx = fixed_level(stt, max(ok))
                lo, hi = boot(r, fx, "gain")
                lo2, hi2 = boot(r, fx, "loss")
                line += (f"\n      vs dev-best fixed level {max(ok):.2f}: {fx.loss.mean():.2f} / "
                         f"{fx.gain.mean():.2f};  gain diff CI [{lo:.2f}, {hi:.2f}], loss diff CI [{lo2:.2f}, {hi2:.2f}]")
            print(line)


if __name__ == "__main__":
    main()
