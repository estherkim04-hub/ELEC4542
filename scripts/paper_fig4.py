"""Qualitative figure (Fig. 4): GT | C | tau=0.9 for a gate-ON and a gate-OFF sequence.

Usage: python scripts/paper_fig4.py <frame_dir> <out_prefix> [on_label] [off_label]
<frame_dir> holds ON_GT.jpg, ON_C.png, ON_Fraction.png, OFF_GT.jpg, OFF_C.png, OFF_Fraction.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

src, out = Path(sys.argv[1]), sys.argv[2]
NAMES = [("GT.jpg", "Ground truth"), ("C.png", "C (fresh inpaint)"), ("Fraction.png", r"Reuse ($\tau=0.9$)")]


def load(key, name):
    return np.asarray(Image.open(src / f"{key}_{name}").convert("RGB"))


on = [load("ON", n) for n, _ in NAMES]
off = [load("OFF", n) for n, _ in NAMES]
h_full = on[0].shape[0] / on[0].shape[1]
fig, axes = plt.subplots(2, 3, figsize=(7.0, 7.0 / 3 * 2 * h_full + 0.3),
                         gridspec_kw=dict(hspace=0.03, wspace=0.02))
rows = [(on, "Gate ON\n" + (sys.argv[3] if len(sys.argv) > 3 else "")),
        (off, "Gate OFF\n" + (sys.argv[4] if len(sys.argv) > 4 else ""))]
# column of the proposed rule's actual output in each row: ON -> reuse (tau=0.9), OFF -> C
PROPOSED = {0: 2, 1: 1}
GREEN = "#1a9850"
for r, (ims, lab) in enumerate(rows):
    for c, im in enumerate(ims):
        ax = axes[r, c]
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        chosen = PROPOSED[r] == c
        for sp in ax.spines.values():
            sp.set_linewidth(2.2 if chosen else 0.4)
            sp.set_edgecolor(GREEN if chosen else "black")
        if chosen:
            ax.text(0.015, 0.97, "Proposed output", transform=ax.transAxes, fontsize=6.5, va="top", ha="left",
                    color="white", bbox=dict(boxstyle="square,pad=0.25", fc=GREEN, ec="none"))
        elif c > 0:
            ax.text(0.015, 0.97, "Not selected", transform=ax.transAxes, fontsize=6.5, va="top", ha="left",
                    color="white", bbox=dict(boxstyle="square,pad=0.25", fc="#555555", ec="none"))
        if r == 0:
            ax.set_title(NAMES[c][1], fontsize=8, pad=3)
        if c == 0:
            ax.set_ylabel(lab, fontsize=8)
fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
fig.savefig(out + ".png", bbox_inches="tight", pad_inches=0.01, dpi=200)
