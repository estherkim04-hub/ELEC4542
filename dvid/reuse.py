"""Condition E: confidence-gated temporal reuse.

Every inpainted pixel p gets a reuse confidence

    c(p) = exp(-alpha * e_boundary(p) - beta * e_reproj(p))      in (0, 1]

and is reused only if c(p) >= tau. Both error terms use ONLY what the method
itself observes (rendered/estimated depth, the previous OUTPUT frame and its
camera); ground truth is never used for gating, only for evaluation.

e_boundary(p) = exp(-dist(p) / scale_px), dist = distance in pixels to the nearest
    discontinuity of the ESTIMATED depth map (|d log z| > edge_thresh between
    neighbours). Image borders are not depth discontinuities. 1 on an edge, -> 0
    far away. Hypothesis (RQ1): single-image 3D points near depth edges are wrong
    most often (flying pixels, wrong foreground/background assignment).
e_reproj(p) = disagreement with frame t-1 after lifting p to 3D and projecting it
    into the previous camera:
      (gap - tol) / tol      if t-1 saw a FARTHER surface there (free-space
                             violation: p would have hidden it, so p's depth is wrong)
      |dRGB| / color_scale   if t-1 saw the same surface (|gap| <= tol)
      0                      out of view, occluded at t-1, unknown depth, or t = 0
    Stored with each point at insertion.

The gate acts twice per frame:
  1. stored points: an inpainted point that wins a pixel of the current view is
     re-scored (e_boundary in the CURRENT view, its stored e_reproj) and, if it
     fails, removed from the scene, so the region is re-inpainted;
  2. new points: after inpainting, only candidates that pass are added.
tau = 0 never gates (== Condition D); tau = inf adds nothing (== Condition C).

Ablations (score): "proposed" (above), "boundary" (beta = 0) and "random".
With matched=True (default) the ablations remove/add exactly as many pixels
per frame as the reference score `ref` would at the same tau, choosing WHICH by
their own score, so any difference at a given tau is due to the choice of
pixels, not the reuse ratio.

Hole-type score "outside" (added after the first sweep showed that reuse error
concentrates in regions OUTSIDE the source view, far from depth edges):

    c_out(p) = exp(-d_out(p) / out_scale_px)

d_out = how far (px) p lands outside the source image when lifted with its depth
and projected into the source camera (0 inside, i.e. a disocclusion; large or
behind the camera = border content the source never saw). tau = 1 reuses only
disocclusions and re-inpaints all border content every frame; smaller tau
also reuses border content up to out_scale * ln(1/tau) px outside. The source
camera never moves, so c_out is fixed per point and the stored-point gate has
nothing to re-decide. Use score="random", ref="outside" for its matched control.

Controls for the outside score (ref="outside"):
  random_region  random candidate REGIONS (connected hole components cut into
                 tile x tile px cells) until the same number of pixels as the
                 reference is kept. Unlike scattered random pixels, which splat
                 into much larger displayed coverage, this keeps the displayed
                 reuse ratio comparable.
  border_only    the opposite rule: reuse exactly the candidates the reference
                 would NOT reuse (border content), re-inpaint disocclusions.

Reuse-ratio sweep (ref="fraction", score="random_region"): every frame keeps a
random (1 - tau) share of the candidate pixels, in whole regions; tau=0 == D.
Traces the C-D trade-off as a function of HOW MUCH is reused, independent of
which pixels.
"""
from dataclasses import dataclass

import numpy as np

from .contracts import H, W
from .geometry import (NEAR, append_points, depth_edges, fill_background_depth, render,
                       reuse_candidates, unproject)
from .inpainting import inpaint, selective_composite
from .types import Scene

SCORES = ("proposed", "boundary", "random", "outside", "random_region", "border_only")
REFS = ("proposed", "outside", "fraction")


@dataclass
class ReusePolicy:
    tau: float = 0.0
    score: str = "proposed"
    matched: bool = True
    gate_stored: bool = True
    alpha: float = 4.0
    beta: float = 1.0
    edge_thresh: float = 0.05
    scale_px: float = 8.0
    depth_tol: float = 0.05
    color_scale: float = 20.0
    seed: int = 0
    ref: str = "proposed"
    out_scale_px: float = 32.0
    tile_px: int = 32

    def __post_init__(self):
        if self.score not in SCORES:
            raise ValueError(f"unknown score {self.score!r}")
        if self.ref not in REFS:
            raise ValueError(f"unknown ref {self.ref!r}")
        if self.score == "outside":
            self.ref = "outside"
        if self.tau < 0:
            raise ValueError("tau must be >= 0")

    @property
    def active(self):
        return self.tau > 0


# --------------------------------------------------------------------------- #
# Error terms and confidence
# --------------------------------------------------------------------------- #
def boundary_distance(depth, edge_thresh=0.05):
    """Distance (px) to the nearest discontinuity of `depth` (0 = invalid is ignored)."""
    import cv2
    edges = depth_edges(depth.astype(np.float32), edge_thresh)
    if not edges.any():
        return np.full(depth.shape, np.inf, np.float32)
    return cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 5)


def boundary_error(depth, edge_thresh=0.05, scale_px=8.0):
    return np.exp(-boundary_distance(depth, edge_thresh) / scale_px).astype(np.float32)


def reprojection_error(new_depth, mask, rgb, T, K, prev, depth_tol=0.05, color_scale=20.0):
    """e_reproj for the pixels in `mask` (0 elsewhere). prev = (rgb, depth, T) of
    the previous output frame, or None."""
    err = np.zeros((H, W), np.float32)
    if prev is None or not mask.any():
        return err
    prev_rgb, prev_depth, prev_T = prev
    sel = mask & (new_depth > NEAR) & np.isfinite(new_depth)
    if not sel.any():
        return err
    P_cam, v, u = unproject(np.where(sel, new_depth, 0).astype(np.float32), K)
    P_world = (P_cam - T[:3, 3]) @ T[:3, :3]
    Q = P_world @ prev_T[:3, :3].T + prev_T[:3, 3]
    z = Q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        pu = np.rint(K[0, 0] * Q[:, 0] / z + K[0, 2])
        pv = np.rint(K[1, 1] * Q[:, 1] / z + K[1, 2])
    inb = (z > NEAR) & np.isfinite(pu) & np.isfinite(pv) & (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
    i = np.nonzero(inb)[0]
    pu, pv = pu[i].astype(np.int64), pv[i].astype(np.int64)
    dp = prev_depth[pv, pu].astype(np.float64)
    gap = (dp - z[i]) / np.maximum(z[i], 1e-6)
    known = dp > 0
    violate = known & (gap > depth_tol)
    same = known & (np.abs(gap) <= depth_tol)
    e = np.zeros(len(i), np.float32)
    e[violate] = (gap[violate] - depth_tol) / depth_tol
    diff = np.abs(rgb[v[i], u[i]].astype(np.float32) - prev_rgb[pv, pu].astype(np.float32)).mean(axis=1)
    e[same] = diff[same] / color_scale
    err[v[i], u[i]] = e
    return err


def confidence(e_boundary, e_reproj, alpha=4.0, beta=1.0):
    return np.exp(-alpha * e_boundary - beta * e_reproj).astype(np.float32)


def outside_distance(depth, mask, T, K, behind=1e4):
    """Pixels (H,W) of `mask` lifted with `depth` from pose T and projected into
    the SOURCE camera (world frame, identity pose, same K): distance in px to the
    source image rectangle (0 inside; `behind` if behind the source camera or no
    depth). Elsewhere 0."""
    out = np.zeros((H, W), np.float32)
    sel = mask & (depth > 0) & np.isfinite(depth)
    out[mask & ~sel] = behind
    if not sel.any():
        return out
    P_cam, v, u = unproject(np.where(sel, depth, 0).astype(np.float32), K)
    P = (P_cam - T[:3, 3]) @ T[:3, :3]          # world = source camera frame
    z = P[:, 2]
    d = np.full(len(z), behind, np.float32)
    ok = z > NEAR
    pu = K[0, 0] * P[ok, 0] / z[ok] + K[0, 2]
    pv = K[1, 1] * P[ok, 1] / z[ok] + K[1, 2]
    dx = np.maximum(np.maximum(-pu, pu - (W - 1)), 0)
    dy = np.maximum(np.maximum(-pv, pv - (H - 1)), 0)
    d[ok] = np.minimum(np.hypot(dx, dy), behind)
    out[v, u] = d
    return out


# --------------------------------------------------------------------------- #
# Selection (proposed threshold, or matched-count ablations)
# --------------------------------------------------------------------------- #
def _select(cands, c_prop, e_b, policy, rng):
    """Boolean mask (subset of `cands`) of pixels that pass the gate. `c_prop`
    is the reference score's confidence (policy.ref). With matched=True the
    ablations keep the same number as the reference would."""
    passed = cands & (c_prop >= policy.tau)
    if policy.score == policy.ref:
        return passed
    if policy.score == "boundary" and not policy.matched:
        return cands & (confidence(e_b, 0.0, policy.alpha, 0.0) >= policy.tau)
    if policy.score == "border_only":
        return cands & ~passed
    n = int(passed.sum())
    if policy.ref == "fraction":
        n = int(round((1.0 - min(policy.tau, 1.0)) * cands.sum()))
    if policy.score == "random_region":
        return _random_regions(cands, n, policy.tile_px, rng)
    ys, xs = np.nonzero(cands)
    if policy.score == "boundary":
        key = e_b[ys, xs] + 1e-6 * rng.random(len(ys))  # lower e_b = more trusted
    else:
        key = rng.random(len(ys))
    order = np.argsort(key, kind="stable")[:n]
    out = np.zeros_like(cands)
    out[ys[order], xs[order]] = True
    return out


def _random_regions(cands, n, tile, rng):
    """Keep random regions (component x tile cells) of `cands` until >= n pixels;
    the last region is trimmed so exactly n pixels are kept."""
    import cv2
    out = np.zeros_like(cands)
    if n <= 0:
        return out
    _, comp = cv2.connectedComponents(cands.astype(np.uint8), connectivity=8)
    yy, xx = np.mgrid[0:H, 0:W]
    cell = (yy // tile) * ((W + tile - 1) // tile) + (xx // tile)
    key = comp.astype(np.int64) * (cell.max() + 1) + cell
    ys, xs = np.nonzero(cands)
    regions, inv = np.unique(key[ys, xs], return_inverse=True)
    order = rng.permutation(len(regions))
    rank = np.empty(len(regions), np.int64)
    rank[order] = np.arange(len(regions))
    px_order = np.argsort(rank[inv], kind="stable")[:n]   # whole regions first, in random order
    out[ys[px_order], xs[px_order]] = True
    return out


# --------------------------------------------------------------------------- #
# Stateful run (D and E)
# --------------------------------------------------------------------------- #
def run_reuse(scene, poses, seed=0, policy=None, timer=None):
    """Condition D (policy None or tau=0) and E. Returns pipeline-style frame dicts
    with extra per-pixel diagnostics for RQ1 ("diag")."""
    import time
    policy = policy or ReusePolicy(tau=0.0)
    rng = np.random.default_rng(policy.seed + 7919 * seed)
    n_src = len(scene)
    born = np.full(0, -1, np.int32)          # metadata for inpainted points only
    e_rep = np.zeros(0, np.float32)
    shown = np.zeros(0, np.int32)            # frames in which the point was displayed
    frames, prev = [], None
    for t_idx, T in enumerate(poses):
        tm = {}
        t0 = time.perf_counter()
        warped, holes, depth, index = render(scene, T, return_index=True)
        tm["render"] = time.perf_counter() - t0
        stats = {"stored_rejected_px": 0, "stored_removed_pts": 0}

        # (1) gate stored inpainted points in the current view
        reused_px = (index >= n_src)
        if policy.active and policy.gate_stored and policy.ref == "proposed" and reused_px.any():
            e_b = boundary_error(depth, policy.edge_thresh, policy.scale_px)
            er = np.zeros((H, W), np.float32)
            er[reused_px] = e_rep[index[reused_px] - n_src]
            c_prop = confidence(e_b, er, policy.alpha, policy.beta)
            keep_px = _select(reused_px, c_prop, e_b, policy, rng)
            reject_px = reused_px & ~keep_px
            if reject_px.any():
                drop = np.unique(index[reject_px]) - n_src
                alive = np.ones(len(born), bool)
                alive[drop] = False
                scene = Scene(points=np.concatenate([scene.points[:n_src], scene.points[n_src:][alive]]),
                              colors=np.concatenate([scene.colors[:n_src], scene.colors[n_src:][alive]]),
                              K=scene.K)
                born, e_rep, shown = born[alive], e_rep[alive], shown[alive]
                stats["stored_rejected_px"] = int(reject_px.sum())
                stats["stored_removed_pts"] = int(len(drop))
                t0 = time.perf_counter()
                warped, holes, depth, index = render(scene, T, return_index=True)
                tm["render"] += time.perf_counter() - t0

        # diagnostics of what is shown from inpainted points this frame
        reused_px = (index >= n_src)
        j = index[reused_px] - n_src
        np.add.at(shown, np.unique(j), 1)
        age = np.full((H, W), -1, np.int16)
        count = np.full((H, W), -1, np.int16)
        conf_map = np.full((H, W), np.nan, np.float32)
        if reused_px.any():
            age[reused_px] = (t_idx - born[j]).astype(np.int16)
            count[reused_px] = shown[j].astype(np.int16)
            e_b_now = boundary_error(depth, policy.edge_thresh, policy.scale_px)
            conf_map[reused_px] = confidence(e_b_now[reused_px], e_rep[j], policy.alpha, policy.beta)

        # inpaint what is still missing
        if holes.any():
            t0 = time.perf_counter()
            raw = inpaint(warped, holes, seed=seed)
            tm["inpaint"] = time.perf_counter() - t0
            out = selective_composite(warped, raw, holes)
        else:
            out = warped
        age[holes] = 0
        count[holes] = 0

        # (2) gate new points
        if holes.any():
            t0 = time.perf_counter()
            new_depth, cands, cstats = reuse_candidates(scene, out, holes, T, rendered_depth=depth)
            stats.update(cstats)
            er_new = reprojection_error(new_depth, cands, out, T, scene.K, prev,
                                        policy.depth_tol, policy.color_scale)
            if policy.active:
                if np.isinf(policy.tau):
                    keep = np.zeros_like(cands)
                else:
                    comb = np.where(holes, new_depth, depth).astype(np.float32)
                    e_b = boundary_error(comb, policy.edge_thresh, policy.scale_px)
                    if policy.ref == "fraction":
                        c_ref = np.zeros((H, W), np.float32)   # unused: count set by tau
                    elif policy.ref == "outside":
                        d_out = outside_distance(new_depth, cands, T, scene.K)
                        c_ref = np.exp(-d_out / policy.out_scale_px).astype(np.float32)
                        stats["outside_candidates"] = int((cands & (d_out > 0)).sum())
                    else:
                        c_ref = confidence(e_b, er_new, policy.alpha, policy.beta)
                    keep = _select(cands, c_ref, e_b, policy, rng)
            else:
                keep = cands
            stats["candidates"] = int(cands.sum())
            stats["gated"] = int((cands & ~keep).sum())
            stats["added"] = int(keep.sum())
            if keep.any():
                scene, v, u = append_points(scene, new_depth, keep, out, T)
                born = np.concatenate([born, np.full(len(v), t_idx, np.int32)])
                e_rep = np.concatenate([e_rep, er_new[v, u]])
                shown = np.concatenate([shown, np.zeros(len(v), np.int32)])
            tm["scene_update"] = time.perf_counter() - t0

        frames.append({"rgb": out, "hole_mask": holes, "depth": depth,
                       "hole_fraction": float(holes.mean()), "timing": tm, "reuse": stats,
                       "diag": {"age": age, "count": count, "conf": conf_map}})
        prev = (out, fill_background_depth(depth, holes) if holes.any() else depth,
                np.asarray(T, np.float64))
    return frames
