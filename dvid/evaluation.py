"""Region-aware image metrics and pose-guided temporal reprojection.

All masks use True to SELECT the evaluation region, unlike hole semantics
(which merely happen to select missing pixels). World-to-camera poses, z-depth,
OpenCV coordinates follow CONVENTIONS.md.
"""
import numpy as np
from .contracts import H, W, check_K, check_mask, check_pose, check_rgb


def mae(pred, target, region):
    check_rgb(pred); check_rgb(target); check_mask(region)
    if not np.any(region):
        return float("nan")
    return float(np.abs(pred.astype(np.float32) - target.astype(np.float32))[region].mean())


def psnr(pred, target, region):
    """PSNR computed only over selected RGB samples (255 range)."""
    check_rgb(pred); check_rgb(target); check_mask(region)
    if not np.any(region):
        return float("nan")
    mse = np.square(pred.astype(np.float64) - target.astype(np.float64))[region].mean()
    return float("inf") if mse == 0 else float(10 * np.log10((255.0 ** 2) / mse))


def ssim(pred, target, region):
    """Mean local SSIM map over selected pixels; local window can cross mask edge."""
    from skimage.metrics import structural_similarity
    check_rgb(pred); check_rgb(target); check_mask(region)
    if not np.any(region):
        return float("nan")
    _, scoremap = structural_similarity(pred, target, channel_axis=2,
                                        data_range=255, full=True)
    return float(scoremap[region].mean())


_LPIPS = None

def lpips_region(pred, target, region, net="alex", device="cpu"):
    """Spatial LPIPS average over masked pixels, with full-image context."""
    global _LPIPS
    check_rgb(pred); check_rgb(target); check_mask(region)
    if not region.any():
        return float("nan")
    import torch
    import lpips
    key = (net, device)
    if _LPIPS is None or _LPIPS[0] != key:
        _LPIPS = (key, lpips.LPIPS(net=net, spatial=True).eval().to(device))
    def tensor(x):
        return torch.from_numpy(x.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 127.5 - 1.0
    with torch.inference_mode():
        lossmap = _LPIPS[1](tensor(pred), tensor(target))
    a = lossmap[0, 0].detach().cpu().numpy()
    if a.shape != region.shape:
        import cv2
        a = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    return float(a[region].mean())


def hole_regions(hole, border=None):
    """Return disjoint masks; if border unavailable, region metrics are NaN."""
    check_mask(hole)
    visible = ~hole
    if border is None:
        return {"visible": visible, "hole": hole}
    check_mask(border, "border")
    if np.any(border & ~hole):
        raise ValueError("border mask must be a subset of holes")
    return {"visible": visible, "hole": hole,
            "border": border, "disocclusion": hole & ~border}


def temporal_reprojection_error(rgb0, rgb1, depth0, depth1, K, T0, T1,
                                region=None, tolerance=0.05):
    """Forward-project view 0 into view 1; compare colors at valid matches.

    Checks agreement of projected z with depth1 (relative tolerance), rejecting
    occlusion, out-of-frame and invalid-depth correspondences. Returns MAE
    averaged over RGB channels and a valid-correspondence fraction.
    """
    check_rgb(rgb0); check_rgb(rgb1); check_K(K); check_pose(T0); check_pose(T1)
    if depth0.shape != (H, W) or depth1.shape != (H, W):
        raise ValueError("depth map shape does not match image size")
    if region is None:
        region = np.ones((H, W), dtype=bool)
    check_mask(region)
    valid = region & (depth0 > 0) & np.isfinite(depth0)
    n = int(valid.sum())
    if not n:
        return {"temporal_mae": float("nan"), "matches": 0, "candidate_pixels": 0,
                "match_fraction": float("nan")}
    yy, xx = np.nonzero(valid)
    z = depth0[yy, xx].astype(np.float64)
    xyz = np.stack([(xx - K[0, 2]) * z / K[0, 0],
                    (yy - K[1, 2]) * z / K[1, 1], z], axis=1)
    rel = T1 @ np.linalg.inv(T0)
    target = xyz @ rel[:3, :3].T + rel[:3, 3]
    zz = target[:, 2]
    forward = zz > 0.05
    with np.errstate(divide="ignore", invalid="ignore"):
        uu = K[0, 0] * target[:, 0] / zz + K[0, 2]
        vv = K[1, 1] * target[:, 1] / zz + K[1, 2]
    good = forward & np.isfinite(uu) & np.isfinite(vv)
    good &= (uu >= 0) & (uu < W - 1) & (vv >= 0) & (vv < H - 1)
    if not good.any():
        return {"temporal_mae": float("nan"), "matches": 0,
                "candidate_pixels": n, "match_fraction": 0.0}
    # cv2.remap samples at fractional target coordinates for color and depth.
    import cv2
    xq, yq, zq = uu[good].astype(np.float32), vv[good].astype(np.float32), zz[good]
    # cv2.remap requires each output dimension to be below SHRT_MAX (32767).
    # Flattening a full HD image into one row would violate that limit.
    def _sample_chunks(source, interpolation, chunk_size=16384):
        chunks = []
        for start in range(0, len(xq), chunk_size):
            stop = min(start + chunk_size, len(xq))
            xmap = xq[start:stop].reshape(1, -1)
            ymap = yq[start:stop].reshape(1, -1)
            sampled = cv2.remap(source, xmap, ymap,
                                interpolation=interpolation,
                                borderMode=cv2.BORDER_CONSTANT)
            chunks.append(sampled.reshape(-1, *source.shape[2:]))
        return np.concatenate(chunks, axis=0)

    sampled_depth = _sample_chunks(depth1.astype(np.float32), cv2.INTER_NEAREST)
    consistent = (sampled_depth > 0) & (np.abs(sampled_depth - zq) <= tolerance * np.maximum(zq, 1e-4))
    matched = int(consistent.sum())
    if not matched:
        return {"temporal_mae": float("nan"), "matches": 0,
                "candidate_pixels": n, "match_fraction": 0.0}
    sampled_rgb = _sample_chunks(rgb1, cv2.INTER_LINEAR)
    ref_rgb = rgb0[yy[good], xx[good]]
    error = np.abs(ref_rgb[consistent].astype(np.float32) - sampled_rgb[consistent].astype(np.float32)).mean()
    return {"temporal_mae": float(error), "matches": matched,
            "candidate_pixels": n, "match_fraction": float(matched / n)}
