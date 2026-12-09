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
from dvid.geometry import (add_to_scene, discontinuity_confidence, pose_from_center,
                           render, reprojection_confidence, scene_from_rgbd)
from dvid.pipeline import run_sequence
from dvid.types import Scene

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import aggregate_sweep  # noqa: E402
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


POSES = [pose_from_center([x, 0, 0]) for x in (0.0, 0.15, 0.3)]


def _update(src, tau, **kw):
    T = POSES[2]
    warped, holes, depth = render(src, T)
    out = warped.copy(); out[holes] = 128
    return add_to_scene(src, out, holes, T, rendered_depth=depth, return_stats=True, tau=tau, **kw)


def test_tau_zero_is_D_and_inf_adds_nothing(world):
    _, _, src, _ = world
    d_scene, d_stats = _update(src, None)
    e0, _ = _update(src, 0.0)
    einf, inf_stats = _update(src, float("inf"))
    assert d_stats["added"] > 0
    assert np.array_equal(e0.points, d_scene.points)
    assert len(einf) == len(src) and inf_stats["added"] == 0


@pytest.mark.parametrize("mode", ["disc", "disc+reproj"])
def test_gate_is_monotone_in_tau(world, mode):
    _, _, src, _ = world
    prev = None
    if mode == "disc+reproj":
        rgb, holes, depth = render(src, POSES[1])
        prev = (rgb, geometry.fill_background_depth(depth, holes), POSES[1])
    added = [_update(src, tau, conf_mode=mode, prev=prev)[1]["added"] for tau in (0.0, 0.3, 0.6, 0.9, np.inf)]
    assert all(a >= b for a, b in zip(added, added[1:])), added
    assert added[0] > added[3]


def test_pipeline_endpoints_equal_C_and_D(world):
    _, _, src, _ = world
    C = run_sequence(src, POSES, "C_selective", seed=1)
    D = run_sequence(src, POSES, "D_reuse", seed=1)
    E0 = run_sequence(src, POSES, "E_conf", seed=1, tau=0.0)
    Einf = run_sequence(src, POSES, "E_conf", seed=1, tau=float("inf"))
    for a, b in zip(E0, D):
        assert np.array_equal(a["rgb"], b["rgb"])
    for a, b in zip(Einf, C):
        assert np.array_equal(a["rgb"], b["rgb"])
    assert D[2]["hole_fraction"] < C[2]["hole_fraction"]  # reuse really happened


def test_discontinuity_confidence_is_low_at_occlusion_edges():
    rendered = np.full((H, W), 4.0, np.float32)
    rendered[:, :300] = 2.0          # foreground on the left
    holes = np.zeros((H, W), bool)
    holes[:, 300:400] = True
    rendered[holes] = 0
    new = np.where(holes, 4.0, rendered).astype(np.float32)
    new[:, 300:302] = 2.0            # flying pixels stuck to the foreground edge
    conf = discontinuity_confidence(new, rendered, holes, scale_px=16)
    assert conf[:, 302].max() < 0.1            # next to the jump
    assert conf[:, 330].mean() > conf[:, 310].mean()   # graded with distance
    assert conf[:, 399].min() > 0.99           # ~100 px away
    assert (conf[~holes] == 1).all()


def test_reprojection_confidence_flags_free_space_and_colour():
    T = np.eye(4)
    holes = np.zeros((H, W), bool); holes[200:260, 400:460] = True
    new = np.full((H, W), 3.0, np.float32)
    rgb = np.full((H, W, 3), 100, np.uint8)
    # previous view (same pose) saw a surface FARTHER away -> violation
    c = reprojection_confidence(new, holes, rgb, T, K, (rgb, np.full((H, W), 5.0, np.float32), T))
    assert c[holes].max() < 0.01
    # same surface, same colour -> fully confident; different colour -> low
    same = np.full((H, W), 3.0, np.float32)
    assert reprojection_confidence(new, holes, rgb, T, K, (rgb, same, T))[holes].min() == pytest.approx(1)
    other = np.full((H, W, 3), 200, np.uint8)
    assert reprojection_confidence(new, holes, rgb, T, K, (other, same, T))[holes].max() < 0.01
    # previous view saw something NEARER (point was occluded) -> no evidence
    near = np.full((H, W), 1.0, np.float32)
    assert reprojection_confidence(new, holes, rgb, T, K, (other, near, T))[holes].min() == 1


def test_frame_metrics_use_fixed_mask_and_split_reuse():
    gt = np.full((H, W, 3), 50, np.uint8)
    rgb = gt.copy()
    fixed = np.zeros((H, W), bool); fixed[:, :100] = True
    own = np.zeros((H, W), bool); own[:, :40] = True      # 40 of 100 columns re-inpainted
    rgb[:, :40] = 60                                       # fresh pixels wrong by 10
    m = frame_metrics(rgb, gt, fixed, own)
    assert m["reuse_fraction"] == pytest.approx(0.6)
    assert m["hole_reused_MAE"] == 0 and m["hole_fresh_MAE"] == pytest.approx(10)
    assert m["hole_MAE"] == pytest.approx(4)
    assert m["visible_PSNR"] == float("inf")


def test_flow_warping_error_zero_for_static_frames():
    rgb = texture(3)
    region = np.ones((H, W), bool)
    r = flow_warping_error(rgb, rgb, region, lambda a, b: np.zeros((H, W, 2), np.float32))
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


def test_sweep_runner_and_aggregator_end_to_end(world, tmp_path):
    _write_sequence(tmp_path / "runs", world)
    out = tmp_path / "out"
    args = ["--input", str(tmp_path / "runs"), "--output", str(out), "--bands", "0.1",
            "--seeds", "0", "--taus", "0.5", "--modes", "disc", "reproj", "--device", "cpu"]
    jobs = run_tau_sweep.main(args + ["--list"])
    labels = sorted(j[2]["label"] for j in jobs)
    assert labels == sorted(["A_warp", "B_full", "C_selective", "D_reuse",
                             "E_disc_tau0.50", "E_reproj_tau0.50"])
    run_tau_sweep.main(args + ["--shard", "0/2"])
    run_tau_sweep.main(args + ["--shard", "1/2"])
    assert len(list(out.glob("*/*/seed0/frames.json"))) == 6
    summary = aggregate_sweep.main(["--output", str(out), "--y", "hole_PSNR"])
    by = {(s["label"], s["band"]): s for s in summary}
    C, D = by[("C_selective", 0.1)], by[("D_reuse", 0.1)]
    E = by[("E_disc_tau0.50", 0.1)]
    assert D["reuse_fraction"] > E["reuse_fraction"] >= C["reuse_fraction"] == 0
    assert "temporal_mae_hole" in D and "hole_PSNR" in E
    assert (out / "pareto_hole_PSNR.png").exists() and (out / "metrics.csv").exists()
    # resumable: a second run skips finished jobs
    mtime = (out / "re10k_test_d0.1" / "D_reuse" / "seed0" / "frames.json").stat().st_mtime
    run_tau_sweep.main(args)
    assert (out / "re10k_test_d0.1" / "D_reuse" / "seed0" / "frames.json").stat().st_mtime == mtime
