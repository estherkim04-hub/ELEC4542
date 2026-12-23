"""CPU-only final evaluation of completed ELEC4542 RealEstate10K sequences.

Never runs diffusion; never overwrites original experiment CSVs or frames.
Uses original A masks for all four conditions, original A camera geometry for
all temporal comparisons, and skips incomplete sequences.
"""
import argparse
import json
import math
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from skimage.metrics import structural_similarity

CONDITIONS = ("A_warp", "B_full", "C_selective", "D_reuse")


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def mask(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) > 127


def metrics(x, y, m, do_ssim=True):
    if not np.any(m):
        return dict(mae=float('nan'), psnr=float('nan'), ssim=float('nan'))
    diff = x.astype(np.float32) - y.astype(np.float32)
    mae = float(np.abs(diff[m]).mean())
    mse = float((diff[m] ** 2).mean())
    psnr = float('inf') if mse == 0 else float(10*np.log10((255**2)/mse))
    if do_ssim:
        _, smap = structural_similarity(x, y, data_range=255, channel_axis=2, full=True)
        ssim = float(smap[m].mean())
    else:
        ssim = float('nan')
    return dict(mae=mae, psnr=psnr, ssim=ssim)


def sample(source, xs, ys, kind):
    """Sample matched points without exceeding OpenCV's 32767 px remap limit."""
    result = []
    for start in range(0, len(xs), 16384):
        end = min(start + 16384, len(xs))
        out = cv2.remap(source, xs[start:end][None, :], ys[start:end][None, :],
                        interpolation=kind, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0)
        result.append(out.reshape((-1,) + source.shape[2:]))
    return np.concatenate(result, axis=0)


def temporal(a, b, d0, d1, K, T0, T1, region, tolerance=.05):
    good0 = region & np.isfinite(d0) & (d0 > 0)
    n = int(good0.sum())
    if n == 0:
        return float('nan'), 0, 0
    yy, xx = np.nonzero(good0)
    z = d0[yy, xx].astype(np.float64)
    P0 = np.column_stack(((xx-K[0, 2])*z/K[0, 0],
                          (yy-K[1, 2])*z/K[1, 1], z))
    rel = T1 @ np.linalg.inv(T0)
    P1 = P0 @ rel[:3, :3].T + rel[:3, 3]
    zz = P1[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = K[0, 0]*P1[:, 0]/zz + K[0, 2]
        v = K[1, 1]*P1[:, 1]/zz + K[1, 2]
    h, w = d0.shape
    ok = (zz > .05) & np.isfinite(u) & np.isfinite(v) & (u>=0) & (u<w-1) & (v>=0) & (v<h-1)
    if not ok.any():
        return float('nan'), 0, n
    xs, ys = u[ok].astype(np.float32), v[ok].astype(np.float32)
    dep = sample(d1.astype(np.float32), xs, ys, cv2.INTER_NEAREST)
    match = (dep > 0) & (np.abs(dep-zz[ok]) <= tolerance*np.maximum(zz[ok], 1e-4))
    if not match.any():
        return float('nan'), 0, n
    col = sample(b, xs, ys, cv2.INTER_LINEAR)
    ref = a[yy[ok], xx[ok]]
    return float(np.abs(ref[match].astype(np.float32)-col[match].astype(np.float32)).mean()), int(match.sum()), n


def fallback_depth(depth, hole):
    """Same nearest-background depth proxy as the geometry module."""
    valid = (depth > 0) & (~hole)
    def propagate(axis, reverse):
        d, v = (depth.T, valid.T) if axis == 0 else (depth, valid)
        if reverse:
            d, v = d[:, ::-1], v[:, ::-1]
        idx = np.maximum.accumulate(np.where(v, np.arange(d.shape[1])[None, :], -1), axis=1)
        out = np.where(idx >= 0, np.take_along_axis(d, np.maximum(idx, 0), axis=1), 0.)
        if reverse:
            out = out[:, ::-1]
        return out.T if axis == 0 else out
    fill = np.maximum(propagate(1, False), propagate(1, True))
    fill = np.where(fill > 0, fill, np.maximum(propagate(0, False), propagate(0, True)))
    return np.where(hole, fill, depth).astype(np.float32)


def write_csv(path, rows):
    if not rows:
        return
    import pandas as pd
    pd.DataFrame(rows).to_csv(path, index=False)


def save_contact(seq, results, output, band, indexes):
    try:
        from PIL import ImageFont
        images = []
        for k in indexes:
            for cond in (*CONDITIONS, 'Ground truth'):
                p = (seq/'gt'/f'frame_{k:04d}.jpg') if cond == 'Ground truth' else results/seq.name/cond/'seed0'/f'frame_{k:04d}.png'
                im = Image.open(p).convert('RGB')
                im.thumbnail((384,216))
                canvas = Image.new('RGB', (384, 248), 'white')
                canvas.paste(im, (0,32))
                ImageDraw.Draw(canvas).text((8, 9), f'{cond} · frame {k:04d}', fill='black')
                images.append(canvas)
        cols = 5
        sheet = Image.new('RGB', (cols*384, len(indexes)*248), 'white')
        for i,im in enumerate(images):
            sheet.paste(im, ((i%cols)*384, (i//cols)*248))
        sheet.save(output/f'contact_sheet_d{band}.jpg', quality=88)
    except Exception as e:
        print('Contact sheet skipped:',e)


def plot_summary(summary, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.DataFrame(summary)
    for col, ylabel, name in [
        ('reconstructed_temporal_mae', 'Region temporal MAE (lower is better)', 'reconstructed_temporal_mae'),
        ('hole_psnr', 'Hole PSNR, dB (higher is better)', 'hole_psnr'),
        ('visible_psnr', 'Visible PSNR, dB (higher is better)', 'visible_psnr'),
        ('fresh_inpainting_fraction', 'Fresh inpainting pixel fraction', 'fresh_inpainting_fraction'),
    ]:
        fig, ax = plt.subplots(figsize=(7.0,4.3))
        if col not in df.columns:
            plt.close(fig)
            continue
        for cond in CONDITIONS:
            z=df[df.condition==cond].sort_values('band')
            if len(z): ax.plot([float(k) for k in z.band], z[col], marker='o', label=cond)
        ax.set_xlabel('Normalized displacement band')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out/f'{name}.png', dpi=160)
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--drive-root', type=Path, default=Path('/content/drive/MyDrive/ELEC4542'))
    ap.add_argument('--experiment', default='displacement_experiments')
    ap.add_argument('--bands', nargs='+', default=['0.05','0.1'])
    ap.add_argument('--no-ssim', action='store_true')
    ap.add_argument('--skip-temporal', action='store_true')
    args=ap.parse_args()
    srcroot=args.drive_root/'runs_share'
    outputroot=args.drive_root/args.experiment
    analysis=outputroot/'cpu_final_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    source_sequences=sorted(p for p in srcroot.glob('re10k_*_d*') if p.name.rsplit('_d',1)[-1] in args.bands)
    if not source_sequences:
        raise FileNotFoundError(f'No matching RealEstate10K sequences in {srcroot}')
    allrows=[]
    status=[]
    for seq in source_sequences:
        cfg=seq/'A_warp'/'seed0'/'poses.json'
        if not cfg.exists(): continue
        cams=json.loads(cfg.read_text())
        poses=[np.asarray(x, dtype=np.float64) for x in cams['poses']]
        K=np.asarray(cams['K'], dtype=np.float64)
        n=len(poses)
        present={cond:sum((outputroot/seq.name/cond/'seed0'/f'frame_{k:04d}.png').is_file() for k in range(n)) for cond in CONDITIONS}
        complete=all(count==n for count in present.values()) and all((seq/'gt'/f'frame_{k:04d}.jpg').is_file() for k in range(1,n))
        status.append({'sequence':seq.name,'expected':n,**present,'complete':complete})
        print(f'{seq.name}: {present} -> {"READY" if complete else "INCOMPLETE/SKIP"}', flush=True)
        if not complete: continue
        base=seq/'A_warp'/'seed0'
        imgs={c:[] for c in CONDITIONS}
        holes=[]; depth=[]; gt=[]; borders=[]
        for k in range(n):
            hole=mask(base/f'hole_{k:04d}.png')
            holes.append(hole)
            d=np.load(base/f'depth_{k:04d}.npy').astype(np.float32)
            depth.append(fallback_depth(d,hole))
            for c in CONDITIONS:
                imgs[c].append(rgb(outputroot/seq.name/c/'seed0'/f'frame_{k:04d}.png'))
            gt.append(rgb(seq/'gt'/f'frame_{k:04d}.jpg') if (seq/'gt'/f'frame_{k:04d}.jpg').exists() else None)
            bp=args.drive_root/'runs_border'/seq.name/f'border_{k:04d}.png'
            borders.append(mask(bp) & hole if bp.exists() else None)
        for k in range(1,n):
            regions={'visible':~holes[k], 'hole':holes[k]}
            if borders[k] is not None:
                regions['border']=borders[k]
                regions['disocclusion']=holes[k] & ~borders[k]
            for cond in CONDITIONS:
                rec={'clip':seq.name, 'band':seq.name.rsplit('_d',1)[-1],
                     'condition':cond, 'seed':0, 'frame':k,
                     'hole_fraction':float(holes[k].mean()),
                     'region_definition':'fixed_original_A_masks',
                     'temporal_geometry':'fixed_A_depth_proxy'}
                for name,region in regions.items():
                    for key,val in metrics(imgs[cond][k],gt[k],region, not args.no_ssim).items():
                        rec[f'{name}_{key}']=val
                if not args.skip_temporal:
                    for name,region in (('all',np.ones_like(holes[k-1],bool)),('reconstructed',holes[k-1])):
                        err,matches,candidates=temporal(imgs[cond][k-1],imgs[cond][k],depth[k-1],depth[k],K,poses[k-1],poses[k],region)
                        rec[name+'_temporal_mae']=err
                        rec[name+'_temporal_matches']=matches
                        rec[name+'_temporal_candidates']=candidates
                        rec[name+'_temporal_match_fraction']=matches/candidates if candidates else float('nan')
                allrows.append(rec)
            if k%5==0 or k==n-1: print(f'  evaluated {k}/{n-1}', flush=True)
        save_contact(seq,outputroot,analysis,seq.name.rsplit('_d',1)[-1],[1,n//2,n-1])
        write_csv(analysis/'metrics_fixed_regions.csv',allrows)
    write_csv(analysis/'completeness.csv',status)
    if not allrows:
        print('No complete 4-condition sequences found. See completeness.csv')
        return
    import pandas as pd
    df=pd.DataFrame(allrows)
    summaries=df.groupby(['clip','band','condition'],as_index=False).mean(numeric_only=True)
    # Restore only trustworthy resource statistics from the completed source runs.
    # The original total_seconds for Condition D excludes generation: NEVER use it.
    rawcsv=outputroot/'metrics.csv'
    if rawcsv.exists():
        raw=pd.read_csv(rawcsv)
        raw=raw[(raw['frame']>0)&(raw['seed']==0)]
        raw=raw.groupby(['clip','condition'],as_index=False).agg(
            fresh_inpainting_fraction=('fresh_inpainting_fraction','mean'),
            recorded_inpaint_seconds=('inpaint_seconds','mean'))
        summaries=summaries.merge(raw,on=['clip','condition'],how='left')
    # Aggregate one sequence per record, not across duplicated frames / seeds.
    write_csv(analysis/'summary_by_sequence.csv',summaries.to_dict('records'))
    wanted=['clip','band','condition','visible_psnr','visible_ssim','hole_psnr','hole_ssim',
            'reconstructed_temporal_mae','reconstructed_temporal_matches','all_temporal_mae',
            'border_psnr','disocclusion_psnr','fresh_inpainting_fraction','recorded_inpaint_seconds']
    print('\nFIXED-REGION COMPARISON:')
    print(summaries[[x for x in wanted if x in summaries]].round(4).to_string(index=False))
    plot_summary(summaries.to_dict('records'),analysis)
    comparisons=[]
    for (clip,band),group in summaries.groupby(['clip','band']):
        c=group[group.condition=='C_selective']
        d=group[group.condition=='D_reuse']
        if c.empty or d.empty:continue
        c=c.iloc[0];d=d.iloc[0]
        temp_change=100*(c['reconstructed_temporal_mae']-d['reconstructed_temporal_mae'])/c['reconstructed_temporal_mae'] if 'reconstructed_temporal_mae' in c.index and c['reconstructed_temporal_mae']>0 else float('nan')
        comparisons.append({'clip':clip,'band':band,'temporal_error_reduction_pct':temp_change,
                            'hole_psnr_change_db':d.hole_psnr-c.hole_psnr,
                            'visible_psnr_change_db':d.visible_psnr-c.visible_psnr,
                            'same_temporal_matches': bool(c.reconstructed_temporal_matches==d.reconstructed_temporal_matches) if 'reconstructed_temporal_matches' in c.index else None,
                            'fresh_pixel_reduction_pct': 100*(1-d.fresh_inpainting_fraction/c.fresh_inpainting_fraction) if ('fresh_inpainting_fraction' in c.index and c.fresh_inpainting_fraction>0) else float('nan')})
    write_csv(analysis/'C_vs_D_comparison.csv',comparisons)
    with open(analysis/'RESULTS_SUMMARY.md','w') as f:
        f.write('# CPU re-evaluation of completed ELEC4542 experiments\n\n')
        f.write('Only completed A/B/C/D RealEstate10K sequences are included. Frames 1..n-1 are evaluated against corresponding GT. Fixed Condition-A masks and depth-derived pose reprojection are reused across all conditions. Temporal depth in holes is a **background-depth estimate**, not measured ground truth.\n\n')
        f.write('## Fixed-region metrics\n\n'+summaries[[x for x in wanted if x in summaries]].round(4).to_markdown(index=False)+'\n\n')
        f.write('## C vs D\n\n'+pd.DataFrame(comparisons).round(4).to_markdown(index=False)+'\n\n')
        f.write('## Caveats\n\n- No LPIPS unless separately run with a model.\n- The current D inference still runs diffusion on each frame. Fresh area fraction is not inference speed-up.\n- Existing D total_seconds omitted its generation stage; do not report it.\n- Temporal MAE evaluates correspondence colour consistency, not realism.\n- These are exploratory results from available completed sequences and seed 0; avoid statistical generalization.\n')
    print('\nAll outputs:',analysis)

if __name__=='__main__':main()
