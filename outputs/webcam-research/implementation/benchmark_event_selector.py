"""Nested recording-fold acceptance learning with an event-opportunity penalty.

Incremental research prototype; not a SelectiveNet reproduction or clinical policy.
All threshold fitting is inside each outer training fold. Retrospective ranked
coverage outputs are explicitly separate from calibrated-threshold predictions.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
os.environ['MPLCONFIGDIR']=str(ROOT/'work/mplconfig')
import csv
import json
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from benchmark_ur import aggregate,summarize,CONDITIONS

OUT=ROOT/'outputs/webcam-research/results/event_selector'
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)

def base_model():
    return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(32,16),alpha=.1,max_iter=800,random_state=42))

def fit_base(rows):
    model=base_model();model.fit(np.array([r['x'] for r in rows]),np.array([r['label'] for r in rows]));return model

def score_rows(model,rows):
    probabilities=model.predict_proba(np.array([r['x'] for r in rows]))[:,1]
    return [dict(r,prediction=float(p),has_geometry=bool(np.isfinite(r['x'][:10]).any())) for r,p in zip(rows,probabilities)]

def gate_features(rows):
    features=[];previous={}
    for r in rows:
        key=(r['record'],r['condition']);p=r['prediction'];q=r['quality']
        prev=previous.get(key)
        oldp,oldq=(prev['prediction'],prev['quality']) if prev is not None and r['time_s']-prev['time_s']<=1 else (.5,0.)
        features.append([p,2*abs(p-.5),q,oldp,oldq,p-oldp,q-oldq])
        previous[key]=r
    return np.array(features,dtype=np.float32)

def opportunity_groups(rows):
    groups={}
    for i,r in enumerate(rows):
        if r['is_fall_record'] and r['onset_s'] is not None and 0<=r['time_s']-r['onset_s']<=10 and r['prediction']>=.5 and r['label']==1 and r['has_geometry']:
            groups.setdefault((r['record'],r['condition']),[]).append(i)
    return [torch.tensor(ix,dtype=torch.long) for ix in groups.values()]

def fit_gate(rows,regularizer,seed):
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(7,8),nn.ReLU(),nn.Linear(8,1))
    x=torch.tensor(gate_features(rows));valid=torch.tensor([r['has_geometry'] for r in rows],dtype=torch.float32)
    errors=torch.tensor([int((r['prediction']>=.5)!=r['label']) for r in rows],dtype=torch.float32)
    groups=opportunity_groups(rows)
    positive_ix=torch.cat(groups) if groups else torch.tensor([],dtype=torch.long)
    optimizer=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=.001)
    history=[]
    for epoch in range(300):
        model.train();g=torch.sigmoid(model(x).squeeze(-1))*valid
        risk=(g*errors).sum()/g.sum().clamp_min(1.)
        budget=20*(g.mean()-.6)**2
        opportunity=torch.stack([torch.prod(1-g[ix]) for ix in groups]).mean() if groups else torch.tensor(0.)
        positive_penalty=(1-g[positive_ix]).mean() if len(positive_ix) else torch.tensor(0.)
        penalty=opportunity if regularizer=='event' else positive_penalty if regularizer=='positive' else 0
        loss=risk+budget+penalty
        optimizer.zero_grad();loss.backward();optimizer.step()
        history.append({'epoch':epoch+1,'loss':float(loss.detach()),'risk':float(risk.detach()),'soft_coverage':float(g.mean().detach()),'event_penalty':float(opportunity.detach())})
    model.eval()
    with torch.inference_mode():scores=torch.sigmoid(model(x).squeeze(-1)).numpy()*valid.numpy()
    threshold=float(np.quantile(scores,.4))
    return model,threshold,history

def main():
    source=json.loads((ROOT/'outputs/webcam-research/results/expanded/ur_results.json').read_text())
    folds=source['folds'];records=sorted(set(folds[0]['train']+folds[0]['test']))
    by_condition={c:sum([aggregate(r,c) for r in records],[]) for c in CONDITIONS}
    predictions=[];logs=[];provenance=[]
    for fold in folds:
        outer_train=fold['train'];outer_test=set(fold['test'])
        inner_scores=[];inner_manifest=[]
        splits=StratifiedKFold(n_splits=3,shuffle=True,random_state=3200+fold['fold']).split(outer_train,[r.startswith('fall') for r in outer_train])
        for inner,(it,iv) in enumerate(splits):
            train_ids={outer_train[i] for i in it};validation_ids={outer_train[i] for i in iv}
            assert train_ids.isdisjoint(validation_ids) and (train_ids|validation_ids).isdisjoint(outer_test)
            model=fit_base([r for r in by_condition['clean'] if r['record'] in train_ids])
            for c in CONDITIONS:inner_scores+=score_rows(model,[r for r in by_condition[c] if r['record'] in validation_ids])
            inner_manifest.append({'inner_fold':inner,'base_train':sorted(train_ids),'score_records':sorted(validation_ids)})
        inner_scores.sort(key=lambda r:(r['record'],r['condition'],r['time_s']))
        fitted={};thresholds={}
        for name,regularizer in [('risk_only','none'),('event_aware','event'),('positive_window','positive')]:
            model,threshold,history=fit_gate(inner_scores,regularizer,11200+fold['fold'])
            fitted[name]=model;thresholds[name]=threshold
            logs.extend(dict(fold=fold['fold'],selector=name,**r) for r in history)
        thresholds['quality']=float(np.quantile([r['quality'] if r['has_geometry'] else 0 for r in inner_scores],.4))
        thresholds['margin']=float(np.quantile([2*abs(r['prediction']-.5) if r['has_geometry'] else 0 for r in inner_scores],.4))
        thresholds['positive_override']=float(np.quantile([(2*abs(r['prediction']-.5)+int(r['prediction']>=.5)) if r['has_geometry'] else 0 for r in inner_scores],.4))
        base=fit_base([r for r in by_condition['clean'] if r['record'] in outer_train])
        for c in CONDITIONS:
            testing=score_rows(base,[r for r in by_condition[c] if r['record'] in outer_test])
            testing.sort(key=lambda r:(r['record'],r['time_s']))
            features=torch.tensor(gate_features(testing));valid=np.array([r['has_geometry'] for r in testing],dtype=bool)
            scores={'quality':np.array([r['quality'] for r in testing])*valid,
                    'margin':np.array([2*abs(r['prediction']-.5) for r in testing])*valid,
                    'positive_override':np.array([2*abs(r['prediction']-.5)+int(r['prediction']>=.5) for r in testing])*valid}
            with torch.inference_mode():
                for name,model in fitted.items():scores[name]=torch.sigmoid(model(features).squeeze(-1)).numpy()*valid
            for name,values in scores.items():
                for row,value,eligible in zip(testing,values,valid):
                    item={k:v for k,v in row.items() if k!='x'}
                    item.update(fold=fold['fold'],selector=name,acceptance_score=float(value),calibrated_threshold=thresholds[name],
                                accepted=bool(eligible and value>=thresholds[name]))
                    predictions.append(item)
        provenance.append({'outer_fold':fold['fold'],'outer_train':outer_train,'outer_test':fold['test'],'inner_folds':inner_manifest,'thresholds':thresholds})
        print('Completed nested selector fold',fold['fold'],flush=True)
    metrics=[]
    for c in CONDITIONS:
        for name in ['risk_only','event_aware','positive_window','quality','margin','positive_override']:
            rows=[r for r in predictions if r['condition']==c and r['selector']==name]
            metrics.append(dict(condition=c,selector=name,operating_point='training_calibrated',**summarize(rows)))
            # This exact-count curve uses no test labels, but it is retrospective
            # and cannot be treated as an online calibrated threshold.
            for coverage in [.4,.6,.8]:
                scores=np.array([r['acceptance_score'] if r['has_geometry'] else -np.inf for r in rows])
                order=np.lexsort((np.arange(len(rows)), -scores));keep=min(int(round(len(rows)*coverage)),sum(r['has_geometry'] for r in rows))
                accepted=set(order[:keep].tolist())
                selected=[dict(r,accepted=i in accepted) for i,r in enumerate(rows)]
                metrics.append(dict(condition=c,selector=name,operating_point=f'retrospective_rank_{coverage:.1f}',**summarize(selected)))
    OUT.mkdir(parents=True,exist_ok=True)
    for filename,rows in [('predictions.csv',predictions),('training_losses.csv',logs),('metrics.csv',metrics)]:
        with (OUT/filename).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report={'protocol':'UPGRADE_PROTOCOL.md event-aware acceptance addition','records':len(records),'outer_folds':provenance,
            'objective':'accepted 0/1 error + 20*(soft_coverage-.6)^2 + lambda*mean_event product_opportunity(1-g)',
            'lambda_ablation':[0,1],'additional_controls':['pointwise-positive penalty','positive-override margin score'],'gate_epochs':300,'no_test_threshold_tuning':True,'subject_independent':False,
            'limitations':['Retrospective public-benchmark development','Same people may occur across folds','Fixed corruption families used in selector training',
                           'No probability calibration or clinical coverage guarantee','Soft-OR/selective-learning principles are established prior art'],
            'metrics':metrics}
    (OUT/'results.json').write_text(json.dumps(report,indent=2));print('Event selector experiment complete',flush=True)

if __name__=='__main__':main()
