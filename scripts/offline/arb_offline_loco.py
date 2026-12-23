#!/usr/bin/env python3
"""Leakage-safe sequence-level adaptive reuse policy selection.

Only uses stored, pre-generated videos. Does NOT generate new images or use GT
at inference. Training labels require GT/flow error, inference uses geometry
features from Condition A/C and known camera displacement band.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ARMS=['C_selective','E_fraction_tau0.75','E_fraction_tau0.50','E_fraction_tau0.25','D_reuse']
FEATS={'fixed':[], 'hole':['hole'], 'motion':['motion'],
       'hole_outside':['hole','outside'], 'joint':['hole','outside','motion']}

def build(metrics, flow):
    m=pd.read_csv(metrics)
    m=m[(m['label'].isin(ARMS)) & (m['frame']>0)].copy()
    m['baseclip']=m['clip'].str.replace(r'_d0\.[0-9]+$','',regex=True)
    keys=['clip','baseclip','band','seed','label']
    values=['hole_PSNR','hole_LPIPS','temporal_mae_hole','reuse_fraction','fixed_hole_fraction','outside_fraction_of_hole']
    per=m.groupby(keys,as_index=False)[values].mean()
    f=pd.read_csv(flow)
    f=f[(f['condition'].isin(ARMS)) & (f['frame']>0)].copy()
    f=f.groupby(['clip','band','seed','condition'],as_index=False)['flow_gt_warp_mae_hole'].mean()
    f=f.rename(columns={'condition':'label','flow_gt_warp_mae_hole':'flow_gt'})
    per=per.merge(f,on=['clip','band','seed','label'],how='left',validate='one_to_one')
    # Match clip, band, seed before averaging over seeds; don't treat seed as independent sample.
    present=per.groupby(['clip','band','seed'])['label'].nunique()
    complete=present[present==len(ARMS)].index
    per=per.set_index(['clip','band','seed']).loc[complete].reset_index()
    units=per.groupby(['clip','baseclip','band','label'],as_index=False)[values+['flow_gt']].mean()
    # C-only geometry features computed on input warp, not on synthesized outputs.
    cf=units[units.label=='C_selective'][['clip','fixed_hole_fraction','outside_fraction_of_hole']]
    cf=cf.rename(columns={'fixed_hole_fraction':'hole','outside_fraction_of_hole':'outside'})
    units=units.drop(columns=['fixed_hole_fraction','outside_fraction_of_hole']).merge(cf,on='clip',validate='many_to_one')
    units['motion']=units['band'].astype(float)  # proxy: displacement band, NOT actual per-frame pose translation
    c=units[units.label=='C_selective'][['clip','hole_PSNR','temporal_mae_hole','flow_gt']].rename(
        columns={'hole_PSNR':'c_psnr','temporal_mae_hole':'c_tmae','flow_gt':'c_flow'})
    units=units.merge(c,on='clip',validate='many_to_one')
    units['loss']=units.c_psnr-units.hole_PSNR
    units['gain']=units.c_tmae-units.temporal_mae_hole
    units['flow_gain']=units.c_flow-units.flow_gt
    assert units.groupby('clip').label.nunique().eq(len(ARMS)).all()
    return units.sort_values(['baseclip','band','label']).reset_index(drop=True)

def predict(train,test,cols,alpha):
    outcomes=['loss','gain']
    if not cols:
        return {out:np.full(len(test),train[out].mean()) for out in outcomes}
    x=train[cols].to_numpy(float);xt=test[cols].to_numpy(float)
    mu=x.mean(axis=0); sd=x.std(axis=0); sd=np.where(sd<1e-9,1,sd)
    x=(x-mu)/sd;xt=(xt-mu)/sd
    X=np.column_stack((np.ones(len(x)),x));TX=np.column_stack((np.ones(len(xt)),xt))
    reg=np.diag([0.]+[alpha]*len(cols))
    return {o:TX @ np.linalg.solve(X.T@X+reg,X.T@train[o].to_numpy(float)) for o in outcomes}

def choose(df, psnr_budget):
    # Predicted gain maximization, subject to predicted PSNR loss <= B.
    ok=df[df.pred_loss<=psnr_budget+1e-9]
    if ok.empty:
        return df.sort_values(['pred_loss','label']).iloc[0]
    return ok.sort_values(['pred_gain','pred_loss','label'],ascending=[False,True,True]).iloc[0]

def run(units,B,alpha):
    rows=[]
    clips=units.baseclip.unique()
    for held in clips:
        train=units[units.baseclip!=held].copy()
        test=units[units.baseclip==held].copy()
        for model,features in FEATS.items():
            if model=='fixed':
                s=train.groupby('label')[['loss','gain']].mean().reset_index()
                s=s.rename(columns={'loss':'pred_loss','gain':'pred_gain'})
                fixed_label=str(choose(s,B).label)
            for clip,g in test.groupby('clip'):
                if model=='fixed':
                    chosen=g[g.label==fixed_label].iloc[0]
                else:
                    candidates=[]
                    for label in ARMS:
                        sub=train[train.label==label]
                        testrow=g[g.label==label]
                        preds=predict(sub,testrow,features,alpha)
                        rr=testrow.iloc[0].copy()
                        rr['pred_loss']=preds['loss'][0];rr['pred_gain']=preds['gain'][0]
                        candidates.append(rr)
                    chosen=choose(pd.DataFrame(candidates),B)
                rows.append({'held_clip':held,'clip':clip,'band':float(chosen.band),
                             'model':model,'B':B,'selected':chosen.label,
                             'hole':float(chosen.hole),'outside':float(chosen.outside),
                             'motion_proxy':float(chosen.motion),
                             'loss':float(chosen.loss),'gain':float(chosen.gain),
                             'flow_gain':float(chosen.flow_gain),
                             'psnr':float(chosen.hole_PSNR),'lpips':float(chosen.hole_LPIPS),
                             'tmae':float(chosen.temporal_mae_hole),'flow_gt':float(chosen.flow_gt),
                             'reuse':float(chosen.reuse_fraction),
                             'budget_violated':bool(chosen.loss>B+1e-9)})
    return pd.DataFrame(rows)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--metrics',required=True)
    a.add_argument('--flowgt',required=True)
    a.add_argument('--out',default='arb_offline_results')
    a.add_argument('--budgets',type=float,nargs='+',default=[0.5,1.0,1.5,2.0])
    a.add_argument('--ridge-alpha',type=float,default=8.0)
    args=a.parse_args()
    dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
    units=build(args.metrics,args.flowgt)
    units.to_csv(dest/'policy_units.csv',index=False)
    selected=pd.concat([run(units,B,args.ridge_alpha) for B in args.budgets],ignore_index=True)
    selected.to_csv(dest/'loco_predictions.csv',index=False)
    report=selected.groupby(['B','model'],as_index=False).agg(n_units=('clip','size'),
        n_clips=('held_clip','nunique'),mean_psnr_loss=('loss','mean'),
        mean_tmae_gain=('gain','mean'),mean_flowgt_gain=('flow_gain','mean'),
        mean_lpips=('lpips','mean'),mean_reuse=('reuse','mean'),
        budget_violation_rate=('budget_violated','mean'))
    report.to_csv(dest/'loco_comparison.csv',index=False)
    counts=selected.groupby(['B','model','selected']).size().rename('count').reset_index()
    counts.to_csv(dest/'policy_counts.csv',index=False)
    lines=['# ARB v1: offline policy-selection LOCO analysis','',
        'This evaluates selecting among **already-generated sequence-wide fixed policies**, NOT a new frame-level run. ',
        'For each held-out clip, all of its displacement bands and seeds are excluded from training. ',
        'GT PSNR and temporal error are used as training targets and evaluation only, never as inference features. ',
        'The `motion` feature is the experiment displacement **band** (0.05,0.1,0.2), not measured camera speed.',
        'Training and feature selection still originate from just five distinct clips; treat comparisons as exploratory.',
        'Predicted PSNR budgets are **not guaranteed** to hold; measured violations are reported.','',
        '## LOCO summary','',report.round(4).to_markdown(index=False),'',
        '## Interpretation','',
        'Compare adaptive variants against **fixed** at the same B. If an adaptive method does not consistently improve ',
        'held-out temporal gains with similar PSNR losses and violation rates, do not claim a benefit.',
        'A budget selected from a stored policy has the same pixels as its previously generated video; rerunning is not required ',
        'to evaluate a **sequence-level policy selector**. A frame-adaptive controller WOULD require new generation.',
        'The in-sample cross-sequence `analyze_budget.py` result (e.g. 0.96 → 0.53 dB) evaluates a different pooled-budget ',
        'allocation objective and must NOT be presented as this LOCO per-sequence controller gain.','']
    (dest/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Clips',units.baseclip.nunique(),'clip-band units',units['clip'].nunique(),'candidate policies',len(ARMS))
    print(report.round(4).to_string(index=False));print('Saved to',dest)
if __name__=='__main__':main()
