"""Matched-count temporal rejection replay on the preserved out-of-fold scores.

This is a software/prediction replay, not a new camera acquisition or model fit.
Monte Carlo intervals describe mask randomness, not population uncertainty.
"""
from pathlib import Path
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'outputs/webcam-research/results/expanded'
OUT=ROOT/'outputs/webcam-research/results/event_rejection'
FRACTIONS=[0.,.2,.4,.6,.8]
POLICIES=['independent','contiguous','quality_rank','confidence_rank']

def measures(y,p,t,record_ids,fall,onset,accepted):
    flags=(p>=.5)&accepted
    tp=np.sum(flags&(y==1));fp=np.sum(flags&(y==0));fn=np.sum(~flags&(y==1))
    hits=0;opportunities=0;prompts=0
    for rec in np.unique(record_ids):
        ix=np.flatnonzero(record_ids==rec)
        if fall[ix[0]]:
            eligible=ix[(t[ix]>=onset[ix[0]])&(t[ix]<=onset[ix[0]]+10)]
            opportunities+=int(np.any(p[eligible]>=.5))
            hits+=int(np.any(flags[eligible]))
        negative=ix[(y[ix]==0)&flags[ix]]
        last=-np.inf
        for j in negative:
            if t[j]-last>=5:prompts+=1;last=t[j]
    return {'event_hits':hits,'baseline_detectable_events':opportunities,'lost_detectable_events':opportunities-hits,
            'window_f1':float(2*tp/max(2*tp+fp+fn,1)),'accepted_error':float(np.mean((p[accepted]>=.5)!=y[accepted])) if accepted.any() else None,
            'coverage':float(accepted.mean()),'false_prompts':prompts}

def main():
    with (SOURCE/'ur_predictions.csv').open() as handle:raw=list(csv.DictReader(handle))
    rows=[]
    for model in ['logistic','random_forest','mlp']:
        for condition in ['clean','dim','occluded','outage']:
            part=sorted([r for r in raw if r['model']==model and r['condition']==condition],key=lambda r:(r['record'],float(r['time_s'])))
            y=np.array([int(r['label']) for r in part]);p=np.array([float(r['prediction']) for r in part]);q=np.array([float(r['quality']) for r in part])
            t=np.array([float(r['time_s']) for r in part]);rec=np.array([r['record'] for r in part]);fall=np.array([r['is_fall_record']=='True' for r in part])
            onset=np.array([float(r['onset_s']) if r['onset_s'] not in ['', 'None'] else np.nan for r in part])
            groups=[np.flatnonzero(rec==name) for name in np.unique(rec)]
            for fraction in FRACTIONS:
                for seed in range(200):
                    masks={name:np.ones(len(part),dtype=bool) for name in POLICIES}
                    rng=np.random.default_rng(41000+seed)
                    for ix in groups:
                        removed=int(np.floor(len(ix)*fraction))
                        if not removed:continue
                        # All controls remove precisely the same count in each recording.
                        masks['independent'][rng.choice(ix,removed,replace=False)]=False
                        start=int(rng.integers(0,len(ix)-removed+1));masks['contiguous'][ix[start:start+removed]]=False
                        tie=rng.random(len(ix))
                        masks['quality_rank'][ix[np.lexsort((tie,q[ix]))[:removed]]]=False
                        masks['confidence_rank'][ix[np.lexsort((tie,np.abs(p[ix]-.5)))[:removed]]]=False
                    assert len({int(v.sum()) for v in masks.values()})==1
                    for policy,mask in masks.items():
                        rows.append(dict(model=model,condition=condition,rejection_target=fraction,seed=seed,policy=policy,
                                         **measures(y,p,t,rec,fall,onset,mask)))
            print('Replayed',model,condition,flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'replicates.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=[]
    for model in ['logistic','random_forest','mlp']:
        for c in ['clean','dim','occluded','outage']:
            for f in FRACTIONS:
                for policy in POLICIES:
                    part=[r for r in rows if r['model']==model and r['condition']==c and r['rejection_target']==f and r['policy']==policy]
                    result=dict(model=model,condition=c,rejection_target=f,policy=policy,replicates=len(part))
                    for name in ['event_hits','lost_detectable_events','window_f1','accepted_error','coverage','false_prompts']:
                        values=np.array([r[name] for r in part if r[name] is not None])
                        result[name+'_mean']=float(np.mean(values));result[name+'_2.5pct']=float(np.percentile(values,2.5));result[name+'_97.5pct']=float(np.percentile(values,97.5))
                    summary.append(result)
    (OUT/'summary.json').write_text(json.dumps({'protocol':'UPGRADE_PROTOCOL.md; all controls matched rejection count per recording',
             'interpretation':'Monte Carlo mask variation only, not confidence intervals over subjects','summary':summary},indent=2))
    print('Completed',len(rows),'matched-rejection replay rows',flush=True)

if __name__=='__main__':main()
