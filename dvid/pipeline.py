"""Runs one camera trajectory under one experimental condition (A-E).

A-C differ only in what happens after rendering; D and E additionally update
the scene (dvid/reuse.py). E is D with a confidence gate: tau=0 -> D, tau=inf -> C.
"""
import time

from .geometry import render
from .inpainting import inpaint, selective_composite
from .reuse import ReusePolicy, run_reuse

CONDITIONS = ("A_warp", "B_full", "C_selective", "D_reuse", "E_conf")


def run_sequence(scene, poses, condition, seed=0, tau=None, policy=None):
    """Generate one frame per pose.

    Returns a list of dicts: rgb, hole_mask, depth, timing (seconds per stage);
    D/E also "reuse" (scene-update stats) and "diag" (per-pixel age / reuse
    count / confidence of displayed inpainted content, for RQ1).
    E_conf takes `policy` (dvid.reuse.ReusePolicy) or just `tau` (proposed score).
    """
    assert condition in CONDITIONS, f"unknown condition {condition!r}"
    if condition == "D_reuse":
        return run_reuse(scene, poses, seed=seed, policy=ReusePolicy(tau=0.0))
    if condition == "E_conf":
        if policy is None:
            if tau is None:
                raise ValueError("E_conf needs tau or policy (tau=0 -> D, inf -> C)")
            policy = ReusePolicy(tau=float(tau))
        return run_reuse(scene, poses, seed=seed, policy=policy)
    frames = []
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

        frames.append({"rgb": out, "hole_mask": holes, "depth": depth,
                       "hole_fraction": float(holes.mean()), "timing": t})
    return frames
