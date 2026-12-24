"""Qualitative figure (Fig. 4): one full frame plus the same crop in consecutive frames.

  python scripts/paper_fig4.py <root> <out_prefix> [--compact]
<root> holds runs/<seq>/gt/frame_XXXX.jpg and sweep_results/<seq>/<label>/seed0/frame_XXXX.png.
Rows are GT, C and tau=0.9 for a gate-ON and a gate-OFF test sequence;
--compact drops the gate-OFF ground truth (short paper version).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

root, out, COMPACT = Path(sys.argv[1]), sys.argv[2], "--compact" in sys.argv
FRAMES, FULL = (10, 11, 12, 13), 12
GREEN, RED = "#1a9850", "#d7301f"
ROWS = [("Ground truth", "runs/{s}/gt/frame_{f:04d}.jpg"),
        ("C (fresh)", "sweep_results/{s}/C_selective/seed0/frame_{f:04d}.png"),
        ("Reuse (τ=0.9)", "sweep_results/{s}/E_fraction_tau0.90/seed0/frame_{f:04d}.png")]
# sequence, block title, row holding the rule's actual output, crop (x, y, w, h)
SCENES = [("re10k_6ed53f7a04720147_d0.1", "Kitchen, gate ON ($h=0.174$)", 2, (600, 360, 384, 216)),
          ("re10k_38a9a0f5e76103d2_d0.1", "Bedroom, gate OFF ($h=0.036$)", 1, (640, 300, 384, 216))]

fig = plt.figure(figsize=(7.0, 3.75 if COMPACT else 4.95))
outer = fig.add_gridspec(2, 1, hspace=0.15 if COMPACT else 0.13, height_ratios=(3, 2 if COMPACT else 3), left=0.05, right=0.998, top=0.95, bottom=0.004)
for b, (seq, title, chosen, (x, y, w, h)) in enumerate(SCENES):
    rows = ROWS[1:] if COMPACT and b == 1 else ROWS
    chosen -= len(ROWS) - len(rows)
    grid = outer[b].subgridspec(len(rows), 5, hspace=0.05, wspace=0.03)
    for r, (name, path) in enumerate(rows):
        for c, f in enumerate((FULL,) + FRAMES):
            im = np.asarray(Image.open(root / path.format(s=seq, f=f)).convert("RGB"))
            ax = fig.add_subplot(grid[r, c])
            ax.imshow(im if c == 0 else im[y:y + h, x:x + w], aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(1.8 if r == chosen else 0.4)
                sp.set_edgecolor(GREEN if r == chosen else "black")
            if c == 0:
                ax.add_patch(Rectangle((x, y), w - 4, h - 4, fill=False, ec=RED, lw=1.0))
                ax.set_ylabel(name, fontsize=6.5, labelpad=2)
                if r == chosen:
                    ax.text(0.02, 0.96, "Proposed output", transform=ax.transAxes, fontsize=5.5, va="top",
                            color="white", bbox=dict(boxstyle="square,pad=0.2", fc=GREEN, ec="none"))
            if r == 0:
                ax.set_title(title if c == 0 else f"Frame {f}", fontsize=6.5, pad=2.5)
fig.savefig(out + ".pdf", dpi=300)
fig.savefig(out + ".png", dpi=250)
