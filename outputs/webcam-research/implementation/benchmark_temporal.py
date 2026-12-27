"""Fixed 2x2 temporal CNN ablation using the preserved recording folds.

Availability indicators and dropout augmentation are independently varied.
No test-set tuning, early stopping or subject-independent claim.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
os.environ['MPLCONFIGDIR']=str(ROOT/'work/mplconfig')
import csv
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from benchmark_ur import aggregate,summarize,CACHE,CONDITIONS

OUT=ROOT/'outputs/webcam-research/results/temporal'
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

class TemporalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1=nn.Conv1d(12,16,3);self.c2=nn.Conv1d(16,32,3)
        self.drop=nn.Dropout(.1);self.head=nn.Linear(32,1)
    def forward(self,x):
        x=self.drop(F.relu(self.c1(F.pad(x,(2,0)))))
        x=self.drop(F.relu(self.c2(F.pad(x,(2,0)))))
        return self.head(x.mean(-1)).squeeze(-1)

def sequence_rows(record,condition):
    cache=np.load(CACHE/f'{record}-{condition}.npz')
    t=cache['time'];geometry=cache['features'];rows=aggregate(record,condition)
    for row in rows:
        grid=row['time_s']-np.arange(14,-1,-1)*.1
        ix=np.searchsorted(t,grid+1e-8,side='right')-1
        good=(ix>=0)&((grid-t[np.maximum(ix,0)])<=.15)
        values=np.full((15,10),np.nan)
        values[good]=geometry[ix[good]]
        row['sequence']=values
    return rows

def channels(values,available,explicit):
    # Geometry is standardized using clean training-fold observations only.
    x=values.clone();x[~available.unsqueeze(-1).expand_as(x)]=0
    extras=torch.zeros((len(x),15,2),dtype=x.dtype)
    if explicit:
        extras[:,:,0]=available.float()
        age=torch.ones(len(x),dtype=x.dtype)*1.5
        for i in range(15):
            age=torch.where(available[:,i],torch.zeros_like(age),torch.clamp(age+.1,max=1.5))
            extras[:,i,1]=age/1.5
    return torch.cat([x,extras],dim=-1).transpose(1,2)

def main():
    base=json.loads((ROOT/'outputs/webcam-research/results/expanded/ur_results.json').read_text())
    folds=base['folds'];records=sorted(set(folds[0]['train']+folds[0]['test']))
    by_condition={c:sum([sequence_rows(r,c) for r in records],[]) for c in CONDITIONS}
    predictions=[];losses=[];timings=[]
    for fold in folds:
        train=[r for r in by_condition['clean'] if r['record'] in fold['train']]
        raw=np.array([r['sequence'] for r in train]);valid=np.isfinite(raw).all(-1)
        pooled=raw[valid]
        median=np.median(pooled,axis=0);scale=np.std(pooled,axis=0);scale=np.maximum(scale,.01)
        standardized=np.nan_to_num((raw-median)/scale,nan=0,posinf=0,neginf=0)
        values=torch.tensor(standardized,dtype=torch.float32);masks=torch.tensor(valid)
        y=torch.tensor([r['label'] for r in train],dtype=torch.float32)
        pos_weight=(len(y)-float(y.sum()))/max(float(y.sum()),1)
        for explicit in [False,True]:
            for augment in [False,True]:
                name=f'tcn_mask{int(explicit)}_augment{int(augment)}'
                torch.manual_seed(8400+fold['fold']);rng=np.random.default_rng(9500+fold['fold']);aug_rng=np.random.default_rng(10500+fold['fold'])
                model=TemporalCNN();optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
                criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight));tic=time.perf_counter()
                for epoch in range(60):
                    model.train();total=0.
                    order=rng.permutation(len(train))
                    for start in range(0,len(order),32):
                        ix=torch.tensor(order[start:start+32]);batch=values[ix];available=masks[ix].clone()
                        if augment:
                            random_keep=torch.tensor(aug_rng.random(available.shape)>=.1)
                            available&=random_keep
                            for k in range(len(ix)):
                                if aug_rng.random()<.5:
                                    length=int(aug_rng.integers(0,7));begin=int(aug_rng.integers(0,16-length))
                                    available[k,begin:begin+length]=False
                        optim.zero_grad();logits=model(channels(batch,available,explicit))
                        loss=criterion(logits,y[ix]);loss.backward();optim.step();total+=float(loss.detach())*len(ix)
                    losses.append({'fold':fold['fold'],'model':name,'epoch':epoch+1,'training_loss':total/len(train)})
                timings.append({'fold':fold['fold'],'model':name,'training_seconds':time.perf_counter()-tic})
                model.eval()
                with torch.inference_mode():
                    for condition in CONDITIONS:
                        test=[r for r in by_condition[condition] if r['record'] in fold['test']]
                        seq=np.array([r['sequence'] for r in test]);ok=np.isfinite(seq).all(-1)
                        normal=np.nan_to_num((seq-median)/scale,nan=0,posinf=0,neginf=0)
                        probs=torch.sigmoid(model(channels(torch.tensor(normal,dtype=torch.float32),torch.tensor(ok),explicit))).numpy()
                        assert np.isfinite(probs).all()
                        for row,prob in zip(test,probs):
                            item={k:v for k,v in row.items() if k not in ['x','sequence']}
                            item.update(fold=fold['fold'],model=name,prediction=float(prob));predictions.append(item)
                print(json.dumps({'finished_fold':fold['fold'],'model':name,'seconds':timings[-1]['training_seconds']}),flush=True)
    summary=[]
    for model_name in sorted({r['model'] for r in predictions}):
        for condition in CONDITIONS:
            selected=[r for r in predictions if r['model']==model_name and r['condition']==condition]
            for policy in ['unconditional','pose_quality_0.5']:
                rows=[dict(r,accepted=policy=='unconditional' or r['quality']>=.5) for r in selected]
                summary.append(dict(model=model_name,condition=condition,policy=policy,**summarize(rows)))
    OUT.mkdir(parents=True,exist_ok=True)
    for filename,rows in [('predictions.csv',predictions),('training_losses.csv',losses),('training_times.csv',timings),('summary.csv',summary)]:
        with (OUT/filename).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report={'protocol':'UPGRADE_PROTOCOL.md','seed':8400,'epochs':60,'torch_version':torch.__version__,
            'folds':folds,'recordings':len(records),'subject_independent':False,
            'architecture':'Causal Conv1d(12,16,3), Conv1d(16,32,3), ReLU/dropout .1, temporal mean, linear logit',
            'ablation':'Explicit binary availability + time-since-valid channels versus zero channels; augmentation varied independently',
            'summary':summary,'limitations':['Repeated identities may occur across folds','Small staged dataset','No test-based checkpoint selection','No novel neural architecture claim']}
    (OUT/'results.json').write_text(json.dumps(report,indent=2));print('Temporal ablation complete',flush=True)

if __name__=='__main__':main()
