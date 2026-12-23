"""Run A/B/C/D on pre-exported RealEstate10K sequences, evaluate and save.

Example (Google Colab, GPU required for B/C/D):
 python scripts/run_final_experiments.py --input /content/drive/MyDrive/ELEC4542/runs_share \
   --border /content/drive/MyDrive/ELEC4542/runs_border \
   --output /content/drive/MyDrive/ELEC4542/final_results --seeds 0 1 2

Runs ONLY on actual sequences found on disk; never invents missing datasets
or metrics. Outputs are not committed to GitHub.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image

from dvid.contracts import H, W
from dvid.evaluation import (hole_regions, mae, psnr, ssim, lpips_region,
                             temporal_reprojection_error)
from dvid.geometry import scene_from_rgbd, fill_background_depth
from dvid.inpainting import inpaint, selective_composite
from dvid.pipeline import run_sequence


def read_rgb(p):
    a = np.asarray(Image.open(p).convert('RGB'), dtype=np.uint8)
    if a.shape != (H, W, 3):
        raise ValueError(f'{p}: unexpected shape {a.shape}')
    return a


def read_mask(p):
    a = np.asarray(Image.open(p).convert('L')) > 127
    if a.shape != (H, W):
        raise ValueError(f'{p}: unexpected shape {a.shape}')
    return a


def save_png(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a.astype(np.uint8)).save(path)


def camera_info(seq):
    a = json.loads((seq / 'A_warp' / 'seed0' / 'poses.json').read_text())
    return np.asarray(a['K'], np.float64), [np.asarray(T, np.float64) for T in a['poses']]


def evaluate_frame(seq, k, rgb, hole, border, metrics, lpips_enabled, device):
    gt_path = seq / 'gt' / f'frame_{k:04d}.jpg'
    if not gt_path.exists():
        return
    gt = read_rgb(gt_path)
    for region_name, region in hole_regions(hole, border).items():
        metrics[f'{region_name}_MAE'] = mae(rgb, gt, region)
        metrics[f'{region_name}_PSNR'] = psnr(rgb, gt, region)
        metrics[f'{region_name}_SSIM'] = ssim(rgb, gt, region)
        if lpips_enabled:
            metrics[f'{region_name}_LPIPS'] = lpips_region(rgb, gt, region, device=device)


def run_one(seq, border_root, output_root, condition, seed, opts):
    meta_path = seq / 'meta.json'
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    K, poses = camera_info(seq)
    n = int(meta.get('n_frames', len(poses)))
    if n != len(poses):
        raise ValueError(f'{seq.name}: n_frames ({n}) != pose count ({len(poses)})')
    outdir = output_root / seq.name / condition / f'seed{seed}'
    outdir.mkdir(parents=True, exist_ok=True)
    d_norms = meta.get('d_norm')
    if not isinstance(d_norms, list) or len(d_norms) != n:
        d_norms = [float(seq.name.rsplit('_d', 1)[-1])] * n
    base = seq / 'A_warp' / 'seed0'
    drender = None
    if condition == 'D_reuse':
        src = read_rgb(seq / 'gt' / 'frame_0000.jpg') if (seq / 'gt' / 'frame_0000.jpg').exists() else read_rgb(base / 'frame_0000.png')
        source_depth = np.load(base / 'depth_0000.npy')
        if source_depth.shape != (H, W):
            raise ValueError('source depth shape mismatch')
        scene = scene_from_rgbd(src, source_depth.astype(np.float32), K)
        # Existing pipeline updates the Scene after inpainting each frame.
        drender = run_sequence(scene, poses, 'D_reuse', seed=seed)
    previous = None
    rows = []
    videos = []
    for k in range(n):
        start = time.perf_counter()
        warp = read_rgb(base / f'frame_{k:04d}.png')
        base_hole = read_mask(base / f'hole_{k:04d}.png')
        dp = base / f'depth_{k:04d}.npy'
        base_depth = np.load(dp).astype(np.float32) if dp.exists() else None
        if condition == 'D_reuse':
            frame = drender[k]
            rgb = frame['rgb']; hole = frame['hole_mask']
            depth = frame['depth']; timing = frame['timing']
        elif condition == 'A_warp' or k == 0:
            rgb, hole, depth, timing = warp, base_hole, base_depth, {'inpaint': 0.0}
        else:
            t = time.perf_counter()
            raw = inpaint(warp, base_hole, seed=seed)
            timing = {'inpaint': time.perf_counter() - t}
            rgb = raw if condition == 'B_full' else selective_composite(warp, raw, base_hole)
            hole, depth = base_hole, base_depth
        # Rendered depth is zero inside holes. Fill only for estimating motion
        # correspondence: this is an ASSUMED background-depth proxy, not ground truth.
        proxy_depth = None
        if depth is not None:
            proxy_depth = fill_background_depth(depth, hole)
        border_file = border_root / seq.name / f'border_{k:04d}.png' if border_root else None
        border = read_mask(border_file) & hole if border_file is not None and border_file.exists() else None
        row = {'clip': seq.name, 'frame': k, 'seed': seed,
               'condition': condition, 'd_norm': float(d_norms[k]),
               'hole_fraction': float(hole.mean()),
               'fresh_inpainting_fraction': float(hole.mean()) if condition in ('B_full','C_selective','D_reuse') and k > 0 else 0.0,
               'inpaint_seconds': timing.get('inpaint', 0.0),
               'render_seconds': timing.get('render', float('nan'))}
        if k > 0:  # zero-error source frame must NOT be included in averages
            evaluate_frame(seq, k, rgb, hole, border, row, opts.lpips, opts.device)
            if previous and proxy_depth is not None and previous['depth'] is not None:
                for label, region in (('all', np.ones((H,W), bool)), ('reconstructed', previous['hole'])):
                    result = temporal_reprojection_error(previous['rgb'], rgb,
                             previous['depth'], proxy_depth, K, poses[k-1], poses[k], region)
                    for key, val in result.items():
                        row[f'{label}_temporal_{key}'] = val
        save_png(outdir / f'frame_{k:04d}.png', rgb)
        save_png(outdir / f'hole_{k:04d}.png', hole.astype(np.uint8) * 255)
        videos.append(rgb)
        previous = {'rgb': rgb, 'hole': hole, 'depth': proxy_depth}
        row['total_seconds'] = time.perf_counter() - start
        rows.append(row)
        print(f'{seq.name} {condition} seed={seed} {k+1}/{n}', flush=True)
    (outdir / 'timing_and_metrics.json').write_text(json.dumps(rows, indent=2, allow_nan=True))
    if opts.video:
        import cv2
        writer = cv2.VideoWriter(str(outdir / 'video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), opts.fps, (W,H))
        if not writer.isOpened():
            raise RuntimeError('Could not open MP4 video writer')
        for im in videos:
            writer.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        writer.release()
    return rows


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = sorted(set().union(*(r.keys() for r in rows)))
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader(); writer.writerows(rows)


def aggregate(rows):
    groups = {}
    for r in rows:
        if r['frame'] == 0:
            continue
        # One row per condition / displacement band; retain clip-level data in metrics.csv.
        band = r['clip'].rsplit('_d', 1)[-1]
        groups.setdefault((r['condition'],band), []).append(r)
    summary = []
    for (condition,band), group in sorted(groups.items()):
        fields = sorted(set().union(*(g.keys() for g in group)))
        record = {'condition': condition, 'displacement_band': band,
                  'n_frames': len(group), 'n_clips': len(set(g['clip'] for g in group))}
        for key in fields:
            if key in ('frame', 'seed', 'd_norm', 'clip', 'condition'):
                continue
            vals = [float(g[key]) for g in group if key in g and isinstance(g[key], (float,int,np.floating))]
            vals = [v for v in vals if np.isfinite(v)]
            if vals:
                record[key] = float(np.mean(vals))
        summary.append(record)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True, help='runs_share directory')
    p.add_argument('--border', type=Path, default=None, help='runs_border directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[0,1,2])
    p.add_argument('--conditions', nargs='+', choices=['A_warp','B_full','C_selective','D_reuse'],
                   default=['A_warp','B_full','C_selective','D_reuse'])
    p.add_argument('--lpips', action='store_true', help='requires lpips + torch')
    p.add_argument('--device', default='cpu', help='LPIPS device (cpu or cuda)')
    p.add_argument('--video', action='store_true')
    p.add_argument('--fps', type=int, default=8)
    p.add_argument('--limit-sequences', type=int, default=None)
    args = p.parse_args()
    sequences = sorted(p for p in args.input.glob('re10k_*_d*') if (p/'A_warp'/'seed0'/'poses.json').exists())
    if args.limit_sequences:
        sequences = sequences[:args.limit_sequences]
    if not sequences:
        raise FileNotFoundError(f'No RealEstate10K sequence data found under {args.input}')
    results = []
    for seq in sequences:
        for seed in args.seeds:
            for condition in args.conditions:
                try:
                    results.extend(run_one(seq,args.border,args.output,condition,seed,args))
                    write_table(args.output/'metrics.csv',results)
                    write_table(args.output/'summary.csv',aggregate(results))
                except Exception as ex:
                    print(f'FAILED {seq.name} {condition} seed={seed}: {ex}', flush=True)
                    raise  # no false claims of complete evaluation
    print('Saved:', args.output/'metrics.csv',args.output/'summary.csv')

if __name__ == '__main__':
    main()
