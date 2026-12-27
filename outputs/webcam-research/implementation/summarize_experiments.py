"""Generate figures and a descriptive report from saved pilot predictions."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
config=ROOT/'work/mplconfig';config.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(config)
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

OUT=ROOT/'outputs/webcam-research'
RESULTS=OUT/'results'


def main():
    ur=json.loads((RESULTS/'ur_results.json').read_text())
    pulse=json.loads((RESULTS/'scamps_results.json').read_text())
    with (RESULTS/'ur_predictions.csv').open() as f:raw=list(csv.DictReader(f))
    # Audit that every record is predicted in precisely one held-out fold.
    record_folds={}
    for row in raw:record_folds.setdefault(row['record'],set()).add(int(row['fold']))
    assert len(record_folds)==20 and all(len(v)==1 for v in record_folds.values())
    for split in ur['folds']:
        assert set(split['train']).isdisjoint(split['test'])
    # Descriptive recording-cluster bootstrap; not subject-level inference.
    intervals=[];rng=np.random.default_rng(734)
    for condition in ur['test_conditions']:
        part=[r for r in raw if r['model']=='mlp' and r['condition']==condition]
        names=sorted({r['record'] for r in part})
        groups={n:[r for r in part if r['record']==n] for n in names}
        for policy in ['unconditional','pose_quality_0.5']:
            scores=[]
            for _ in range(1000):
                sample=sum([groups[n] for n in rng.choice(names,len(names),replace=True)],[])
                y=[int(r['label']) for r in sample]
                p=[float(r['prediction'])>=.5 and (policy=='unconditional' or float(r['quality'])>=.5) for r in sample]
                scores.append(f1_score(y,p,zero_division=0))
            intervals.append({'model':'mlp','condition':condition,'policy':policy,
                              'f1_recording_bootstrap_2.5pct':float(np.percentile(scores,2.5)),
                              'f1_recording_bootstrap_97.5pct':float(np.percentile(scores,97.5))})
    (RESULTS/'ur_recording_bootstrap.json').write_text(json.dumps(intervals,indent=2))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    conditions=ur['test_conditions'];x=np.arange(len(conditions));width=.34
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for i,policy in enumerate(['unconditional','pose_quality_0.5']):
        selected=[next(r for r in ur['metrics'] if r['model']=='mlp' and r['condition']==c and r['policy']==policy) for c in conditions]
        label='Always classify' if i==0 else 'Pose-quality gate'
        axes[0].bar(x+(i-.5)*width,[r['window_f1'] for r in selected],width,label=label)
        axes[1].bar(x+(i-.5)*width,[r['coverage'] for r in selected],width,label=label)
    for a in axes:a.set_xticks(x,conditions);a.set_ylim(0,1.08);a.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Window F1');axes[1].set_ylabel('Output coverage')
    axes[0].legend(fontsize=8);fig.suptitle('UR pilot: 20 recordings, recording-grouped OOF (not subject-independent)')
    fig.tight_layout();fig.savefig(RESULTS/'fall_quality_tradeoff.png',dpi=180);plt.close(fig)
    with (RESULTS/'scamps_predictions.csv').open() as f:
        points=[r for r in csv.DictReader(f) if r['condition']=='clean' and r['method']=='POS' and r['policy']=='unconditional']
    target=np.array([float(r['reference_bpm']) for r in points]);estimate=np.array([float(r['predicted_bpm']) for r in points])
    fig,ax=plt.subplots(figsize=(5,4));ax.plot([60,145],[60,145],ls='--',color='gray',label='Identity')
    ax.scatter(target,estimate,color='#176281',s=50);ax.set(xlabel='Reference-waveform-derived rate (bpm)',ylabel='Estimated rate (bpm)',
                  title='SCAMPS: four synthetic cases only')
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(RESULTS/'synthetic_pulse_agreement.png',dpi=180);plt.close(fig)
    rows=['# Measured pilot results','',
          'These are preliminary results, not clinical validation or a completed journal experiment. The fall benchmark uses 20 selected recordings with 5-fold recording-grouped evaluation; subject identities were not established. Pulse evaluation uses four publicly released SYNTHETIC SCAMPS cases, not human recordings.','',
          '## RGB fall benchmark','',
          '| Model / condition | F1 without gate | F1 with gate | Gated coverage | Detected events without / with gate |',
          '| --- | ---: | ---: | ---: | ---: |']
    for name in ['logistic','random_forest','mlp']:
        for condition in conditions:
            a=next(r for r in ur['metrics'] if r['model']==name and r['condition']==condition and r['policy']=='unconditional')
            b=next(r for r in ur['metrics'] if r['model']==name and r['condition']==condition and r['policy']=='pose_quality_0.5')
            rows.append(f"| {name} / {condition} | {a['window_f1']:.3f} | {b['window_f1']:.3f} | {b['coverage']:.1%} | {a['events_detected_within_10s']}/10 / {b['events_detected_within_10s']}/10 |")
    rows+=['','The gate helped under occlusion but reduced recall during outages. This is a mixed result, not evidence of universal improvement. Only 10 fall events and about one minute of evaluated nonfall-window time contribute to this pilot. Per-hour false-prompt rates in ur_summary.csv are unstable extrapolations; use counts and denominators rather than deployment claims. Bootstrap intervals are descriptive recording-level intervals and do not establish subject-level generalization.','',
           '![Fall trade-off](results/fall_quality_tradeoff.png)','','## Synthetic pulse benchmark','',
           '| Method / condition | Accepted cases | MAE on accepted cases (bpm) |', '| --- | ---: | ---: |']
    for r in pulse['summary']:
        mae=f"{r['mae_bpm']:.2f}" if r['mae_bpm'] is not None else 'Not defined: no accepted cases'
        rows.append(f"| {r['method']} / {r['condition']} / {r['policy']} | {r['accepted']}/{r['cases']} | {mae} |")
    rows+=['','Both baseline methods selected the same discrete spectral bin on the four clean cases. Their equal average error is not evidence of equivalence. Additive trace-noise and outage tests are artificial software perturbations; the noisy cases were all rejected by the fixed quality threshold, so accepted-case MAE is undefined, not zero.','',
           '![Synthetic agreement](results/synthetic_pulse_agreement.png)','','## Public-data access outcomes','',
           '- UR: 20 RGB recordings plus labels acquired from the official academic-use host, with checksums. Approximately 1.40 GB including the pose model and label files.',
           '- UBFC: authors public Drive share could be listed, but requested videos/reference files returned quota-limit errors. Authors alternate OneDrive returned HTTP 403. No download restrictions were bypassed.',
           '- PURE, iBVP, MMPD, and COHFACE: official pages indicate institutional request, licence approval, or restricted access. No requests were sent on the user\'s behalf.',
           '- SCAMPS: first four .mat cases in the official example archive, selected before viewing predictions. Original images are not included in deliverables.',
           '', '## Reproducibility', '',
           'Scripts: implementation/benchmark_ur.py, benchmark_scamps.py, summarize_experiments.py. Splits, per-window predictions, per-case estimates, and summaries are in results/. Original videos/models remain in work/public-data and are excluded from the downloadable package. Environment versions are recorded in results/environment_freeze.txt.','',
           'No claim is made for joint pulse-assisted fall detection, a trained pulse DL model, live clinical use, seated-slump detection, or a new state-of-the-art algorithm.']
    (OUT/'RESULTS.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    checks={'recordings':len(record_folds),'each_record_one_test_fold':True,'train_test_record_overlap':False,
            'fall_conditions':len(conditions),'pulse_cases':len(points),'pulse_synthetic_only':True,
            'subject_independence_verified':False}
    (RESULTS/'experiment_checks.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__':main()
