"""Figure 1: pipeline diagram (matplotlib, no data).  python scripts/paper_fig1.py --out figs"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

GREY, ACC, INK, LIGHT = "#6b6b6b", "#1f5fbf", "#222222", "#eef3fb"


def box(ax, x, y, w, h, text, accent=False, fs=7):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=LIGHT if accent else "white", ec=ACC if accent else GREY,
                                lw=1.3 if accent else 0.9))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.3)


def arrow(ax, p, q, color=GREY, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=1.0,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def path(ax, pts, color=GREY, ls="-"):
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=color, lw=1.0, ls=ls, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color, ls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 2.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 5.4); ax.axis("off")
    y, H = 3.5, 1.0
    tops = [(1.05, 1.9, "Source image\n+ DA3 depth", False),
            (3.65, 1.9, "3D point cloud\n(scene)", False),
            (6.45, 2.3, "Render on RE10K\ncamera path (A)", False),
            (9.35, 2.1, "Hole mask $M_t$,\nhole ratio $h$", False),
            (12.45, 2.3, "Gate (GT-free)\n$h \\geq \\theta$ ?", True)]
    for x, w, t, acc in tops:
        box(ax, x, y, w, H, t, acc)
    for (x0, w0, *_), (x1, w1, *_) in zip(tops, tops[1:]):
        arrow(ax, (x0 + w0 / 2, y), (x1 - w1 / 2, y))
    yb = 1.55
    box(ax, 1.05, yb, 1.9, 0.8, "Output video")
    box(ax, 7.0, yb, 3.0, 0.95, "No: selective inpainting (C)\nre-inpaint $M_t$ every frame")
    box(ax, 11.6, yb, 3.3, 0.95, "Yes: fraction reuse ($\\tau$=0.9)\nre-inpaint 90%, keep the rest", True)
    # gate -> branches
    arrow(ax, (11.6, y - H / 2), (7.6, yb + 0.48))
    ax.text(9.25, 2.6, "no", fontsize=6.5, color=GREY, ha="center")
    arrow(ax, (12.45, y - H / 2), (12.0, yb + 0.48), ACC)
    ax.text(12.45, 2.6, "yes", fontsize=6.5, color=ACC, ha="left")
    # branches -> output
    arrow(ax, (5.5, yb), (2.0, yb))
    path(ax, [(11.6, yb - 0.48), (11.6, 0.45), (1.05, 0.45), (1.05, yb - 0.4)])
    # reuse loop over the top row
    path(ax, [(13.25, yb), (14.05, yb), (14.05, 4.85), (3.65, 4.85), (3.65, y + H / 2)], ACC, "--")
    ax.text(8.85, 4.93, "inpainted pixels back-projected into the scene and reused in later frames",
            fontsize=6.5, color=ACC, ha="center", va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"fig1_pipeline.{ext}"), dpi=220, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    main()
