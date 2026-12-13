"""Condition E: confidence-gated reuse. tau=0 must equal D, tau=inf must equal C,
the gate must be monotone in tau, and the sweep runner + aggregator must run
end to end on a synthetic sequence (fake inpainting backend, CPU only)."""
import json
import os
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

from dvid import geometry, inpainting
from dvid.contracts import H, W
from dvid.evaluation import flow_warping_error, frame_metrics
from dvid.geometry import add_to_scene, pose_from_center, render, scene_from_rgbd
from dvid.inpainting import selective_composite
from dvid.pipeline import run_sequence
from dvid.reuse import ReusePolicy, boundary_error, confidence, outside_distance, reprojection_error
from dvid.types import Scene

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import aggregate_sweep  # noqa: E402
import analyze_rq1  # noqa: E402
import analyze_rq3  # noqa: E402
import posthoc_metrics  # noqa: E402
import check_black_frames  # noqa: E402
import run_tau_sweep  # noqa: E402

F = 0.8 * W
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], dtype=np.float64)
BOX = (150, 420, 300, 700)


def texture(seed):
    rng = np.random.default_rng(seed)
    c = cv2.resize(rng.integers(0, 256, (36, 64, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(c.astype(int) + rng.integers(-30, 30, (H, W, 3)), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def world():
    wall_tex, box_tex = texture(1), texture(2)
    y0, y1, x0, x1 = BOX
    src_rgb = wall_tex.copy()
    src_rgb[y0:y1, x0:x1] = box_tex[y0:y1, x0:x1]
    src_depth = np.full((H, W), 4.0, np.float32)
    src_depth[y0:y1, x0:x1] = 2.5
    src = scene_from_rgbd(src_rgb, src_depth, K)
    Kw = K.copy(); Kw[0, 0] /= 3; Kw[1, 1] /= 3
    wall = scene_from_rgbd(wall_tex, np.full((H, W), 4.0, np.float32), Kw, drop_depth_edges=False)
    box_d = np.zeros((H, W), np.float32); box_d[y0:y1, x0:x1] = 2.5
    box = scene_from_rgbd(src_rgb, box_d, K, drop_depth_edges=False)
    gt = Scene(points=np.concatenate([wall.points, box.points]),
               colors=np.concatenate([wall.colors, box.colors]), K=K)
    return src_rgb, src_depth, src, gt


@pytest.fixture(autouse=True)
def fake_backend():
    def fake(rgb, hole, seed):  # deterministic "inpainting": seeded noise
        out = rgb.copy()
        out[hole] = np.random.default_rng(seed).integers(0, 256, (int(hole.sum()), 3), dtype=np.uint8)
        return out
    geometry.set_depth_estimator(None)
    inpainting.set_inpainting_backend(fake)
    yield
    inpainting.set_inpainting_backend(None)


POSES = [pose_from_center([x, 0, 0]) for x in (0.0, 0.1, 0.2, 0.3)]


def _old_D(scene, poses, seed):
    """Condition D exactly as before reuse.py (render, inpaint, add_to_scene)."""
    frames = []
    for T in poses:
        warped, holes, depth = render(scene, T)
        out = warped if not holes.any() else selective_composite(warped, inpainting.inpaint(warped, holes, seed), holes)
        if holes.any():
            scene = add_to_scene(scene, out, holes, T, rendered_depth=depth)
        frames.append(out)
    return frames


def test_endpoints_equal_C_and_D(world):
    _, _, src, _ = world
    C = run_sequence(src, POSES, "C_selective", seed=1)
    D = run_sequence(src, POSES, "D_reuse", seed=1)
    old = _old_D(src, POSES, 1)
    E0 = run_sequence(src, POSES, "E_conf", seed=1, tau=0.0)
    Einf = run_sequence(src, POSES, "E_conf", seed=1, tau=float("inf"))
    for a, b, c in zip(E0, D, old):
        assert np.array_equal(a["rgb"], b["rgb"]) and np.array_equal(b["rgb"], c)
    for a, b in zip(Einf, C):
        assert np.array_equal(a["rgb"], b["rgb"])
    assert D[-1]["hole_fraction"] < C[-1]["hole_fraction"]  # reuse really happened


def _total(frames, key):
    return sum(f["reuse"].get(key, 0) for f in frames)


def test_gate_is_monotone_in_tau(world):
    _, _, src, _ = world
    added = [_total(run_sequence(src, POSES, "E_conf", seed=0, tau=t), "added")
             for t in (0.0, 0.3, 0.6, 0.9, np.inf)]
    assert all(a >= b for a, b in zip(added, added[1:])), added
    assert added[0] > added[2] > 0


@pytest.mark.parametrize("score", ["boundary", "random"])
def test_ablations_match_proposed_count(world, score):
    _, _, src, _ = world
    prop = run_sequence(src, POSES, "E_conf", seed=0, policy=ReusePolicy(tau=0.6))
    abl = run_sequence(src, POSES, "E_conf", seed=0, policy=ReusePolicy(tau=0.6, score=score))
    # first update happens on identical inputs, so counts must match exactly there
    first = next(i for i, f in enumerate(prop) if f["reuse"].get("candidates", 0))
    assert abl[first]["reuse"]["added"] == prop[first]["reuse"]["added"]
    assert abl[first]["reuse"]["candidates"] == prop[first]["reuse"]["candidates"]


def test_stored_points_are_gated_and_tracked(world, monkeypatch):
    _, _, src, _ = world
    from dvid import reuse
    # Points look perfect when inserted, then sit on an edge in every later view:
    # the stored-point gate must remove them (and only when enabled).
    state = {"stage": None}
    real = reuse.boundary_error
    def fake_boundary(depth, *a, **k):
        return np.ones_like(real(depth, *a, **k)) if state["stage"] == "stored" else np.zeros((H, W), np.float32)
    monkeypatch.setattr(reuse, "boundary_error", lambda d, *a, **k: fake_boundary(d, *a, **k))
    real_render = reuse.render
    def render_tag(*a, **k):
        state["stage"] = "stored"  # boundary_error right after a render scores stored points
        return real_render(*a, **k)
    real_cands = reuse.reuse_candidates
    def cands_tag(*a, **k):
        state["stage"] = "new"
        return real_cands(*a, **k)
    monkeypatch.setattr(reuse, "render", render_tag)
    monkeypatch.setattr(reuse, "reuse_candidates", cands_tag)
    frames = run_sequence(src, POSES, "E_conf", seed=0, policy=ReusePolicy(tau=0.5))
    nost = run_sequence(src, POSES, "E_conf", seed=0, policy=ReusePolicy(tau=0.5, gate_stored=False))
    assert _total(frames, "added") > 0
    assert _total(frames, "stored_rejected_px") > 0
    assert _total(nost, "stored_rejected_px") == 0
    assert frames[-1]["hole_fraction"] > nost[-1]["hole_fraction"]   # rejected -> re-inpainted
    monkeypatch.undo()
    D = run_sequence(src, POSES, "D_reuse", seed=0)
    last = D[-1]["diag"]
    reused = last["age"] >= 1
    assert reused.any()
    assert last["count"][reused].min() >= 1 and last["age"][reused].max() <= len(POSES) - 1
    assert np.isfinite(last["conf"][reused]).all()
    assert (last["age"][D[-1]["hole_mask"]] == 0).all()


def test_outside_distance():
    T = pose_from_center([0.5, 0, 0])            # camera moved right by 0.5 m
    depth = np.full((H, W), 4.0, np.float32)
    mask = np.ones((H, W), bool)
    d = outside_distance(depth, mask, T, K)
    # a wall at 4 m shifts by f*0.5/4 = 102 px: the right ~102 columns were never seen
    shift = K[0, 0] * 0.5 / 4.0
    assert d[:, : W - int(shift) - 2].max() == 0
    assert d[H // 2, W - 1] == pytest.approx(shift, abs=1.5)
    assert outside_distance(np.zeros((H, W), np.float32), mask, T, K)[0, 0] == 1e4  # no depth


def test_outside_gate_tau1_reuses_only_disocclusions(world):
    _, _, src, _ = world
    frames = run_sequence(src, POSES[:2], "E_conf", seed=0, policy=ReusePolicy(tau=1.0, score="outside"))
    r = frames[1]["reuse"]
    assert r["outside_candidates"] > 0               # border content existed ...
    assert 0 < r["added"] <= r["candidates"] - r["outside_candidates"]   # ... and none of it was added
    D = run_sequence(src, POSES[:2], "D_reuse", seed=0)
    assert D[1]["reuse"]["added"] > r["added"]
    added = [_total(run_sequence(src, POSES, "E_conf", seed=0, policy=ReusePolicy(tau=t, score="outside")), "added")
             for t in (0.0, 0.1, 0.6, 1.0, np.inf)]
    assert all(x >= y for x, y in zip(added, added[1:])), added
    assert added[-1] == 0 and added[-2] > 0


def test_random_outside_matches_outside_count(world):
    _, _, src, _ = world
    out = run_sequence(src, POSES, "E_conf", seed=0, policy=ReusePolicy(tau=1.0, score="outside"))
    rnd = run_sequence(src, POSES, "E_conf", seed=0, policy=ReusePolicy(tau=1.0, score="random", ref="outside"))
    first = next(i for i, f in enumerate(out) if f["reuse"].get("candidates", 0))
    assert rnd[first]["reuse"]["added"] == out[first]["reuse"]["added"]


def test_random_regions_keep_exact_count_in_whole_cells():
    from dvid.reuse import _random_regions
    cands = np.zeros((H, W), bool); cands[100:300, 100:500] = True; cands[400:420, 600:700] = True
    out = _random_regions(cands, 20000, 32, np.random.default_rng(0))
    assert out.sum() == 20000 and not (out & ~cands).any()
    # contiguous: far fewer boundary pixels than scattered random pixels of the same count
    edge = lambda m: int((m ^ np.roll(m, 1, axis=1)).sum())
    ys, xs = np.nonzero(cands)
    idx = np.random.default_rng(0).choice(len(ys), 20000, replace=False)
    scattered = np.zeros_like(cands); scattered[ys[idx], xs[idx]] = True
    assert edge(out) < 0.1 * edge(scattered)


def test_border_only_is_the_complement_of_outside(world):
    _, _, src, _ = world
    poses = [POSES[0], POSES[2]]   # frame 0 has no border content; frame 1 does
    out = run_sequence(src, poses, "E_conf", seed=0, policy=ReusePolicy(tau=1.0, score="outside"))
    bo = run_sequence(src, poses, "E_conf", seed=0, policy=ReusePolicy(tau=1.0, score="border_only", ref="outside"))
    rr = run_sequence(src, poses, "E_conf", seed=0, policy=ReusePolicy(tau=1.0, score="random_region", ref="outside"))
    o, b, r = out[1]["reuse"], bo[1]["reuse"], rr[1]["reuse"]
    assert o["outside_candidates"] > 0
    assert b["added"] == o["candidates"] - o["added"] and b["added"] > 0
    assert r["added"] == o["added"]


def test_fraction_mode_keeps_share_of_candidates(world):
    _, _, src, _ = world
    poses = [POSES[0], POSES[2]]
    D = run_sequence(src, poses, "E_conf", seed=0, policy=ReusePolicy(tau=0.0, score="random_region", ref="fraction"))
    half = run_sequence(src, poses, "E_conf", seed=0, policy=ReusePolicy(tau=0.5, score="random_region", ref="fraction"))
    none = run_sequence(src, poses, "E_conf", seed=0, policy=ReusePolicy(tau=1.0, score="random_region", ref="fraction"))
    c = half[0]["reuse"]["candidates"]
    assert half[0]["reuse"]["added"] == round(0.5 * c)
    assert none[1]["reuse"]["added"] == 0 and D[1]["reuse"]["gated"] == 0


def test_posthoc_flow_on_saved_frames(world, tmp_path):
    import argparse
    _write_sequence(tmp_path / "runs", world, "re10k_a_d0.1")
    out = tmp_path / "out"
    run_tau_sweep.main(["--input", str(tmp_path / "runs"), "--output", str(out), "--bands", "0.1",
                        "--seeds", "0", "--baselines", "C_selective", "D_reuse", "--modes", "fraction",
                        "--taus-fraction", "0.5", "--device", "cpu"])
    a_dir = tmp_path / "runs" / "re10k_a_d0.1" / "A_warp" / "seed0"
    for k in range(len(POSES)):   # border = right half of each hole (stand-in for split_holes.py)
        hole = np.asarray(Image.open(a_dir / f"hole_{k:04d}.png")) > 127
        b = hole.copy(); b[:, : W // 2] = False
        Image.fromarray(b.astype(np.uint8) * 255).save(a_dir / f"border_{k:04d}.png")
    a = argparse.Namespace(input=tmp_path / "runs", results=out, out=out / "posthoc.csv", gt=False,
                           lpips=False, conditions=None, device="cpu", temporal_regions=True)
    rows, summary = posthoc_metrics.run(a, lambda x, y: np.zeros((H, W, 2), np.float32))
    conds = {r["condition"] for r in rows}
    assert conds == {"C_selective", "D_reuse", "E_fraction_tau0.50"}
    assert all("flow_warp_mae_hole" in r for r in rows)
    assert any(np.isfinite(r.get("temporal_mae_border", np.nan)) for r in rows)
    assert all("temporal_mae_disocclusion" in r for r in rows)
    # black-frame scan: no black fills, then plant one and quarantine its run
    _, runs = check_black_frames.main(["--results", str(out)])
    assert runs == []
    d = out / "re10k_a_d0.1" / "D_reuse" / "seed0"
    k = next(i for i in range(1, len(POSES)) if (np.asarray(Image.open(d / f"hole_{i:04d}.png")) > 127).sum() > 200)
    f = np.asarray(Image.open(d / f"frame_{k:04d}.png")).copy()
    f[np.asarray(Image.open(d / f"hole_{k:04d}.png")) > 127] = 0
    Image.fromarray(f).save(d / f"frame_{k:04d}.png")
    rows_b, runs = check_black_frames.main(["--results", str(out), "--quarantine"])
    assert runs == [str(d)] and not d.exists()
    assert (out / "_quarantine_black" / "re10k_a_d0.1" / "D_reuse" / "seed0" / "frames.json").exists()
    assert (out / "posthoc_summary.csv").exists()
    assert any(s["band"] == "all" and s["condition"] == "D_reuse" for s in summary)


def test_boundary_error_uses_depth_edges_not_image_border():
    depth = np.full((H, W), 4.0, np.float32)
    depth[:, :300] = 2.0
    e = boundary_error(depth, scale_px=8)
    assert e[:, 300].min() > 0.9 and e[:, 340].max() < 0.01
    assert e[0, 800] < 0.01 and e[H // 2, W - 1] < 0.01   # image border is not an edge
    flat = boundary_error(np.full((H, W), 3.0, np.float32))
    assert (flat == 0).all()


def test_reprojection_error_free_space_and_colour():
    T = np.eye(4)
    m = np.zeros((H, W), bool); m[200:260, 400:460] = True
    new = np.full((H, W), 3.0, np.float32)
    rgb = np.full((H, W, 3), 100, np.uint8)
    far = np.full((H, W), 5.0, np.float32)
    assert reprojection_error(new, m, rgb, T, K, (rgb, far, T))[m].min() > 5     # violation
    same = np.full((H, W), 3.0, np.float32)
    assert reprojection_error(new, m, rgb, T, K, (rgb, same, T))[m].max() == 0
    other = np.full((H, W, 3), 140, np.uint8)
    assert reprojection_error(new, m, rgb, T, K, (other, same, T))[m] == pytest.approx(2.0)
    near = np.full((H, W), 1.0, np.float32)                                      # occluded at t-1
    assert reprojection_error(new, m, rgb, T, K, (other, near, T))[m].max() == 0
    assert reprojection_error(new, m, rgb, T, K, None).max() == 0
    c = confidence(np.zeros((H, W)), reprojection_error(new, m, rgb, T, K, (other, same, T)), beta=1.0)
    assert c[m] == pytest.approx(np.exp(-2.0)) and (c[~m] == 1).all()


def test_frame_metrics_use_fixed_mask_and_split_reuse():
    gt = np.full((H, W, 3), 50, np.uint8)
    rgb = gt.copy()
    fixed = np.zeros((H, W), bool); fixed[:, :100] = True
    own = np.zeros((H, W), bool); own[:, :40] = True
    rgb[:, :40] = 60
    m = frame_metrics(rgb, gt, fixed, own)
    assert m["reuse_fraction"] == pytest.approx(0.6)
    assert m["hole_reused_MAE"] == 0 and m["hole_fresh_MAE"] == pytest.approx(10)
    assert m["hole_MAE"] == pytest.approx(4)


def test_rq1_stats_bins():
    gt = np.zeros((H, W, 3), np.uint8)
    rgb = gt.copy(); rgb[:, :10] = 30
    fixed = np.zeros((H, W), bool); fixed[:, :20] = True
    dist = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    age = np.full((H, W), -1, np.int16); age[:, :20] = 2; age[:, :5] = 0
    diag = {"age": age, "count": age.copy(), "conf": np.where(age >= 1, 0.5, np.nan).astype(np.float32)}
    stats, extra = run_tau_sweep.rq1_stats(rgb, gt, fixed, dist, diag)
    d = stats["dist"]
    assert sum(n for _, n in d) == fixed.sum()
    assert d[0][0] / d[0][1] == pytest.approx(30)            # px 0-1: all wrong
    assert stats["age"][0][1] == 5 * H                       # fresh
    assert extra["spearman_dist_err"] < -0.5


def test_flow_warping_error_zero_for_static_frames():
    rgb = texture(3)
    r = flow_warping_error(rgb, rgb, np.ones((H, W), bool), lambda a, b: np.zeros((H, W, 2), np.float32))
    assert r["flow_warp_mae"] == 0 and r["flow_valid_fraction"] > 0.99


def _write_sequence(root, world, name="re10k_test_d0.1"):
    src_rgb, src_depth, src, gt = world
    seq = root / name
    a = seq / "A_warp" / "seed0"
    a.mkdir(parents=True)
    (seq / "gt").mkdir()
    for k, T in enumerate(POSES):
        rgb, holes, depth = render(src, T)
        Image.fromarray(rgb).save(a / f"frame_{k:04d}.png")
        Image.fromarray(holes.astype(np.uint8) * 255).save(a / f"hole_{k:04d}.png")
        np.save(a / f"depth_{k:04d}.npy", depth if k else src_depth)
        truth, _, _ = render(gt, T, hole_dilate=0)
        Image.fromarray(src_rgb if k == 0 else truth).save(seq / "gt" / f"frame_{k:04d}.jpg", quality=100)
    (a / "poses.json").write_text(json.dumps({"K": K.tolist(), "poses": [T.tolist() for T in POSES]}))
    return seq


def test_sweep_runner_analysis_end_to_end(world, tmp_path):
    _write_sequence(tmp_path / "runs", world, "re10k_a_d0.1")
    _write_sequence(tmp_path / "runs", world, "re10k_b_d0.1")
    out = tmp_path / "out"
    args = ["--input", str(tmp_path / "runs"), "--output", str(out), "--bands", "0.1",
            "--seeds", "0", "--taus", "0.6", "--device", "cpu", "--no-save-frames"]
    outside_jobs = run_tau_sweep.main(args + ["--modes", "outside", "random_outside", "--taus-outside", "1.0", "--list"])
    assert {j[2]["label"] for j in outside_jobs} >= {"E_outside_tau1.00", "E_random_outside_tau1.00"}
    args += ["--modes", "proposed", "boundary", "random", "outside", "--taus-outside", "1.0"]
    jobs = run_tau_sweep.main(args + ["--list"])
    labels = sorted({j[2]["label"] for j in jobs})
    assert labels == sorted(["A_warp", "B_full", "C_selective", "D_reuse", "E_proposed_tau0.60",
                             "E_boundary_tau0.60", "E_random_tau0.60", "E_outside_tau1.00"])
    run_tau_sweep.main(args + ["--shard", "0/2"])
    run_tau_sweep.main(args + ["--shard", "1/2"])
    assert len(list(out.glob("*/*/seed0/frames.json"))) == 16
    summary = aggregate_sweep.main(["--output", str(out), "--y", "hole_PSNR"])
    by = {(s["label"], s["band"]): s for s in summary}
    C, D, E = by[("C_selective", 0.1)], by[("D_reuse", 0.1)], by[("E_proposed_tau0.60", 0.1)]
    assert D["reuse_fraction"] > E["reuse_fraction"] >= C["reuse_fraction"] == 0
    assert "temporal_mae_hole" in D and "hole_PSNR" in E
    assert (out / "pareto_hole_PSNR.png").exists() and (out / "reuse_vs_hole_PSNR.png").exists()
    fr, br, sp = analyze_rq1.main(["--output", str(out)])
    assert any(r["kind"] == "age" and r["label"] == "D_reuse" and r["n_pixels"] for r in br)
    assert any(r["kind"] == "outside" and r["bin"] == "0" and r["n_pixels"] for r in br)
    assert any(r["stat"] == "spearman_conf_err" and r["label"] == "D_reuse" for r in sp)
    assert (out / "rq1_error_vs_dist.png").exists()
    sens, nd, sweep, loco = analyze_rq3.main(["--output", str(out)])
    assert {r["score"] for r in sens} >= {"proposed", "boundary", "random", "C_selective", "D_reuse"}
    assert any(r["nondominated"] for r in nd) and len(sweep) == 22 and loco
    assert any(r["label"] == "E_outside_tau1.00" for r in nd)
    assert (out / "rq3_sensitivity.png").exists()
    # resumable: a second run skips finished jobs
    f = out / "re10k_a_d0.1" / "D_reuse" / "seed0" / "frames.json"
    mtime = f.stat().st_mtime
    run_tau_sweep.main(args)
    assert f.stat().st_mtime == mtime


def test_posthoc_flow_gt_uses_same_pixels_for_every_condition(world, tmp_path):
    import argparse
    _write_sequence(tmp_path / "runs", world, "re10k_a_d0.1")
    out = tmp_path / "out"
    run_tau_sweep.main(["--input", str(tmp_path / "runs"), "--output", str(out), "--bands", "0.1",
                        "--seeds", "0", "--baselines", "C_selective", "D_reuse", "--device", "cpu",
                        "--modes", "fraction", "--taus-fraction", "0.5"])
    posthoc_metrics._GT_FIELDS.clear()
    a = argparse.Namespace(input=tmp_path / "runs", results=out, out=out / "posthoc.csv", gt=False,
                           lpips=False, conditions=None, device="cpu", flow=False, flow_gt=True)
    rows, _ = posthoc_metrics.run(a, lambda x, y: np.zeros((H, W, 2), np.float32))
    scored = [r for r in rows if "flow_gt_warp_mae_hole" in r]
    assert scored and not any("flow_warp_mae_hole" in r for r in rows)
    by_frame = {}
    for r in scored:
        by_frame.setdefault(r["frame"], set()).add(round(r["flow_gt_valid_fraction_hole"], 9))
    assert all(len(v) == 1 for v in by_frame.values())   # identical valid pixels across conditions
