"""Audit and summarize the separately preserved expanded RGB fall experiment."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
os.environ['MPLCONFIGDIR']=str(ROOT/'work/mplconfig')
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

OUT=ROOT/'outputs/webcam-research'
DEST=OUT/'results/expanded'

def main():
    report=json.loads((DEST/'ur_results.json').read_text())
    n=report['recording_count'];conditions=report['test_conditions']
    with (DEST/'ur_predictions.csv').open() as f:raw=list(csv.DictReader(f))
    for split in report['folds']:assert set(split['train']).isdisjoint(split['test'])
    record_folds={}
    for row in raw:record_folds.setdefault(row['record'],set()).add(int(row['fold']))
    assert len(record_folds)==n and all(len(v)==1 for v in record_folds.values())
    def metric(model,c,gate=False):
        return next(r for r in report['metrics'] if r['model']==model and r['condition']==c and r['policy']==('pose_quality_0.5' if gate else 'unconditional'))
    events=metric('mlp','clean')['fall_events']
    rows=['# Expanded public RGB fall experiment','',f'Completed run: {n} recordings, {events} fall events; five-fold recording-grouped out-of-fold predictions. This is not subject-independent. All complete downloaded RGB/timestamp pairs available at run start were used. The initial 20-recording pilot is retained separately. Selection was by file availability, not model score.','',
          '| Model / condition | F1 no gate / gate | Gated coverage | Events detected no gate / gate | False prompts no gate / gate |',
          '| --- | ---: | ---: | ---: | ---: |']
    for model in ['logistic','random_forest','mlp']:
        for c in conditions:
            a,b=metric(model,c),metric(model,c,True)
            rows.append(f"| {model} / {c} | {a['window_f1']:.3f} / {b['window_f1']:.3f} | {b['coverage']:.1%} | {a['events_detected_within_10s']}/{events} / {b['events_detected_within_10s']}/{events} | {a['false_prompts']} / {b['false_prompts']} |")
    rng=np.random.default_rng(734);intervals=[]
    for c in conditions:
        part=[r for r in raw if r['model']=='mlp' and r['condition']==c]
        names=sorted({r['record'] for r in part});groups={name:[r for r in part if r['record']==name] for name in names}
        scores=[]
        for _ in range(1000):
            sample=sum([groups[name] for name in rng.choice(names,len(names),replace=True)],[])
            y=np.array([int(r['label']) for r in sample]);p=np.array([float(r['prediction'])>=.5 for r in sample])
            eligible=np.array([float(r['quality'])>=.5 for r in sample])
            scores.append((f1_score(y,p,zero_division=0),f1_score(y,p&eligible,zero_division=0)))
        scores=np.asarray(scores);delta=scores[:,1]-scores[:,0]
        intervals.append({'condition':c,'resamples':1000,'unit':'recording, not subject','paired_gate_minus_ungated_f1_2.5pct':float(np.percentile(delta,2.5)),
                          'paired_gate_minus_ungated_f1_97.5pct':float(np.percentile(delta,97.5)),
                          'unconditional_f1_2.5pct':float(np.percentile(scores[:,0],2.5)),
                          'unconditional_f1_97.5pct':float(np.percentile(scores[:,0],97.5))})
    (DEST/'paired_recording_bootstrap.json').write_text(json.dumps(intervals,indent=2))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(4.2,5.2));x=np.arange(len(conditions));width=.35
    for i,gate in enumerate([False,True]):
        selected=[metric('mlp',c,gate) for c in conditions]
        label='Always classify' if not gate else 'Pose-quality gate'
        axes[0].bar(x+(i-.5)*width,[r['window_f1'] for r in selected],width,label=label)
        axes[1].bar(x+(i-.5)*width,[r['coverage'] for r in selected],width,label=label)
    for ax in axes:ax.set_xticks(x,conditions);ax.set_ylim(0,1.05);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Window F1');axes[1].set_ylabel('Output coverage');axes[0].legend(fontsize=8)
    fig.suptitle(f'MLP: {n} UR recordings\nRecording-grouped evaluation',fontsize=11)
    fig.tight_layout();fig.savefig(DEST/'fall_quality_tradeoff.png',dpi=200);plt.close(fig)
    exposure=metric('mlp','clean')['nonfall_window_hours']*3600
    rows+=['',f"Evaluated nonfall-window exposure: {exposure:.1f} seconds. Per-hour false-prompt rates are unstable extrapolations from short selected clips, not home-deployment rates. Missing or rejected positive windows are counted as negatives for the reported overall F1, hence reduce recall; this is not F1 conditioned on acceptance. The positive class includes falling and subsequent lying states inside fall recordings. Events are matched from first labelled positive sample to 10 seconds after onset, with one hit per fall recording. False flags on negative windows are merged with a five-second refractory interval.",'',
           'Bootstrap intervals use paired recording resampling and are descriptive. They do not account for repeated people across recordings or model-refitting uncertainty. Do not infer clinical significance or participant-level generalization. No hyperparameters were changed after examining expanded outcomes.','',
           '![Expanded fall results](results/expanded/fall_quality_tradeoff.png)','',
           'The expanded acquisition attempted all 70 camera-0 RGB archives; 13 downloads timed out. The acquisition manifest records actual outcomes. Some downloaded recordings were not complete at the start of intermediate runs; only the final run count above is a result. No human pulse validation or joint fall/pulse evaluation is included here.']
    (OUT/'EXPANDED_RESULTS.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    checks={'recordings':n,'each_record_one_test_fold':True,'train_test_record_overlap':False,'subject_independence_verified':False,
            'all_predictions_finite':all(np.isfinite(float(r['prediction'])) for r in raw)}
    assert checks['all_predictions_finite']
    (DEST/'experiment_checks.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2),flush=True)

if __name__=='__main__':main()
