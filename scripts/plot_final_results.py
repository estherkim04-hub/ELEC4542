"""Plot validated, measured summary.csv results; no fabricated values."""
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--summary',required=True,type=Path)
p.add_argument('--output',required=True,type=Path)
a=p.parse_args()
rows=list(csv.DictReader(a.summary.open()))
a.output.mkdir(parents=True,exist_ok=True)
for metric in ('visible_PSNR','hole_LPIPS','reconstructed_temporal_temporal_mae',
               'inpaint_seconds','fresh_inpainting_fraction'):
    fig, ax=plt.subplots(figsize=(6,4))
    plotted=False
    for condition in ('A_warp','B_full','C_selective','D_reuse'):
        samples=[]
        for row in rows:
            if row['condition']!=condition or not row.get(metric): continue
            x=float(row['displacement_band']); y=float(row[metric])
            if np.isfinite(x) and np.isfinite(y): samples.append((x,y))
        if samples:
            samples.sort()
            ax.plot(*zip(*samples),marker='o',label=condition)
            plotted=True
    ax.set_xlabel('Normalized camera displacement (band)')
    ax.set_ylabel(metric.replace('_',' '))
    ax.set_title(metric.replace('_',' '))
    if plotted: ax.legend()
    fig.tight_layout();fig.savefig(a.output/f'{metric}.png',dpi=180);plt.close(fig)
