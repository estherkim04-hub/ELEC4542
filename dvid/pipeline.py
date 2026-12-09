"""Runs one camera trajectory under one experimental condition (A-E).

This is the only place where the conditions differ, so the controlled
comparison is visible in ~25 lines.

E_conf (confidence-guided reuse) is D with a confidence gate on which
inpainted pixels are added to the scene: tau=0 -> D, tau=inf -> C.
"""
import time

import numpy as np

from .geometry import add_to_scene, fill_background_depth, render
from .inpainting import inpaint, selective_composite

CONDITIONS = ("A_warp", "B_full", "C_selective", "D_reuse", "E_conf")


def run_sequence(scene, poses, condition, seed=0, tau=None, conf_mode="disc",
                 conf_params=None):
    """Generate one frame per pose.

    Returns a list of dicts: rgb, hole_mask, depth, timing (seconds per stage),
    and for D/E the add_to_scene stats ("reuse").
    """
    assert condition in CONDITIONS, f"unknown condition {condition!r}"
    if condition == "E_conf" and tau is None:
        raise ValueError("E_conf needs tau (0 = D, inf = C)")
    frames = []
    prev = None
    for T in poses:
        t = {}
        t0 = time.perf_counter()
        warped, holes, depth = render(scene, T)
        t["render"] = time.perf_counter() - t0

        if condition == "A_warp" or not holes.any():
            out = warped
        else:
            t0 = time.perf_counter()
            raw = inpaint(warped, holes, seed=seed)
            t["inpaint"] = time.perf_counter() - t0
            out = raw if condition == "B_full" else selective_composite(warped, raw, holes)

        stats = None
        if condition in ("D_reuse", "E_conf") and holes.any():
            t0 = time.perf_counter()
            kw = {} if condition == "D_reuse" else dict(
                tau=tau, conf_mode=conf_mode, prev=prev, conf_params=conf_params)
            scene, stats = add_to_scene(scene, out, holes, T, rendered_depth=depth,
                                        return_stats=True, **kw)
            t["scene_update"] = time.perf_counter() - t0

        frames.append({"rgb": out, "hole_mask": holes, "depth": depth,
                       "hole_fraction": float(holes.mean()), "timing": t,
                       "reuse": stats})
        # What the next frame's reprojection check compares against: this
        # output, with the background-depth guess inside its holes.
        prev = (out, fill_background_depth(depth, holes) if holes.any() else depth,
                np.asarray(T, np.float64))
    return frames
