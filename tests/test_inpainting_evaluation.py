"""CPU-only tests for production contracts, masked metrics and temporal geometry."""
import numpy as np
import pytest
from dvid.contracts import H, W
from dvid import inpainting
from dvid.evaluation import mae, psnr, hole_regions, temporal_reprojection_error


def test_selective_preserves_warped_pixels():
    warp = np.full((H, W, 3), 90, np.uint8)
    raw = np.full((H, W, 3), 140, np.uint8)
    hole = np.zeros((H, W), bool)
    hole[20:30, 40:50] = True
    out = inpainting.selective_composite(warp, raw, hole)
    assert (out[~hole] == 90).all()
    assert (out[hole] == 140).all()


def test_injected_backend_is_deterministic():
    image = np.zeros((H, W, 3), np.uint8)
    mask = np.ones((H, W), bool)
    try:
        inpainting.set_inpainting_backend(lambda rgb, hole, seed: np.full_like(rgb, seed))
        assert (inpainting.inpaint(image, mask, 7) == 7).all()
    finally:
        inpainting.set_inpainting_backend(None)


def test_region_metrics_and_holes():
    original = np.zeros((H, W, 3), np.uint8)
    edited = original.copy()
    edited[5, 5] = 100
    r = np.zeros((H, W), bool); r[5, 5] = True
    assert mae(edited, original, ~r) == 0
    assert psnr(edited, original, ~r) == float("inf")
    assert mae(edited, original, r) == pytest.approx(100)
    border = np.zeros_like(r); border[5, 5] = True
    masks = hole_regions(r, border)
    assert masks["border"].sum() == 1
    assert masks["disocclusion"].sum() == 0


def test_identity_temporal_correspondence():
    img = np.full((H, W, 3), 77, np.uint8)
    depth = np.ones((H, W), np.float32) * 3
    K = np.array([[800, 0, W / 2], [0, 800, H / 2], [0, 0, 1]], np.float64)
    T = np.eye(4, dtype=np.float64)
    r = np.zeros((H, W), bool); r[100:110, 100:110] = True
    result = temporal_reprojection_error(img, img, depth, depth, K, T, T, region=r)
    assert result["temporal_mae"] == pytest.approx(0)
    assert result["matches"] == 100


def test_invalid_depth_skips_all():
    img = np.zeros((H, W, 3), np.uint8)
    depth = np.zeros((H, W), np.float32)
    K = np.array([[800, 0, W / 2], [0, 800, H / 2], [0, 0, 1]], np.float64)
    T = np.eye(4, dtype=np.float64)
    result = temporal_reprojection_error(img, img, depth, depth, K, T, T)
    assert np.isnan(result["temporal_mae"])
