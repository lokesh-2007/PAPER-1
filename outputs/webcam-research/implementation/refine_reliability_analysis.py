"""Exact finite-record rejection controls and paired pulse selection analysis.

Circular block rejection matches each window's marginal removal probability to
uniform scattered rejection. It is a dependence control, not a physical outage.
Uncertainty summaries are descriptive for this fixed, identity-unverified cohort.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
os.environ['MPLCONFIGDIR']=str(ROOT/'work/mplconfig')
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=ROOT/'outputs/webcam-research/results/refinement'
FRACTIONS=[0.,.2,.4,.6,.8]
DEADLINES=[1.,2.,5.,10.]

def exact_hit_probability(n,k,opportunities,control):
    positions=np.asarray(opportunities,dtype=int)
    if n<=0 or not 0<=k<=n:raise ValueError('Invalid recording or rejection count')
    if len(positions)==0:return 0.
    if k==0:return 1.
    if k==n:return 0.
    if control=='scattered':
        m=len(positions)
        return 1.-(math.comb(n-m,k-m)/math.comb(n,k) if k>=m else 0.)
    starts=range(n) if control=='circular_block' else range(n-k+1)
    hits=[]
    for start in starts:
        removed={(start+j)%n for j in range(k)}
        hits.append(any(int(i) not in removed for i in positions))
    return float(np.mean(hits))

def read_rows(path):
    with path.open() as handle:return list(csv.DictReader(handle))

def rejection_analysis():
    raw=read_rows(ROOT/'outputs/webcam-research/results/expanded/ur_predictions.csv')
    record_results=[];summaries=[]
    for model in ['logistic','random_forest','mlp']:
        for condition in ['clean','dim','occluded','outage']:
            part=[r for r in raw if r['model']==model and r['condition']==condition]
            groups={name:sorted([r for r in part if r['record']==name],key=lambda r:float(r['time_s'])) for name in sorted({r['record'] for r in part})}
            for fraction in FRACTIONS:
                retained=sum(len(rows)-math.floor(len(rows)*fraction) for rows in groups.values())
                coverage=retained/sum(map(len,groups.values()))
                expected_errors={name:0. for name in ['scattered','linear_block','circular_block']}
                for rows in groups.values():
                    size=len(rows);removed=math.floor(size*fraction)
                    errors=np.array([int((float(r['prediction'])>=.5)!=int(r['label'])) for r in rows])
                    for control in ['scattered','circular_block']:
                        expected_errors[control]+=float(errors.sum())*(size-removed)/size
                    starts=range(size-removed+1)
                    for i,error in enumerate(errors):
                        accepted_probability=sum(not(start<=i<start+removed) for start in starts)/(size-removed+1)
                        expected_errors['linear_block']+=int(error)*accepted_probability
                for deadline in DEADLINES:
                    controls={name:[] for name in ['scattered','linear_block','circular_block']};baseline=0
                    for name,rows in groups.items():
                        if not name.startswith('fall'):continue
                        n=len(rows);k=math.floor(n*fraction);onset=float(rows[0]['onset_s'])
                        opportunities=[i for i,r in enumerate(rows) if float(r['prediction'])>=.5 and 0<=float(r['time_s'])-onset<=deadline]
                        baseline+=int(bool(opportunities))
                        for control in controls:
                            hit=exact_hit_probability(n,k,opportunities,control);controls[control].append(hit)
                            record_results.append({'model':model,'condition':condition,'rejection_target':fraction,'deadline_s':deadline,'record':name,
                                 'assessed_windows':n,'removed_windows':k,'positive_opportunities':len(opportunities),
                                 'control':control,'exact_hit_probability':hit})
                    for control,hits in controls.items():
                        summaries.append({'model':model,'condition':condition,'rejection_target':fraction,'deadline_s':deadline,'control':control,
                            'actual_coverage':coverage,'fall_records':len(hits),'base_detectable_events':baseline,'expected_hits':float(sum(hits)),
                            'expected_accepted_error':expected_errors[control]/retained if retained else None,
                            'expected_opportunity_loss':float(baseline-sum(hits)),
                            'equal_window_rejection_marginals':control in ['scattered','circular_block']})
    with (OUT/'exact_event_probabilities.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(record_results[0]));writer.writeheader();writer.writerows(record_results)
    report={'interpretation':'Exact expectation over masks conditional on fixed predictions, not population estimates or confidence bounds',
            'controls':{'scattered':'Uniform subset of exactly K rejected windows out of N',
                        'linear_block':'Uniform start among N-K+1 non-wrapping positions; marginal rejection depends on position',
                        'circular_block':'Uniform start among N circular positions; every window has rejection probability K/N'},
            'deadlines_s':DEADLINES,'summary':summaries}
    (OUT/'exact_rejection_results.json').write_text(json.dumps(report,indent=2))
    return summaries

def paired_pulse_analysis():
    raw=read_rows(ROOT/'outputs/webcam-research/results/aiva/record_estimates.csv')
    signatures={}
    for record in {r['record'] for r in raw}:
        path=ROOT/'work/public-data/aiva'/f'{record}-session.json'
        info=json.loads(path.read_text()).get('participant',{})
        signatures[record]=(info.get('birthDate',record),info.get('gender','unknown'))
    comparisons=[];agreement=[];rng=np.random.default_rng(95013)
    for method in ['GREEN','POS','CHROM']:
        base={r['record']:r for r in raw if r['method']==method and r['policy']=='unconditional'}
        base_errors={name:float(r['absolute_error_bpm']) for name,r in base.items() if r['absolute_error_bpm']}
        signed=np.array([float(r['estimated_record_median_bpm'])-float(r['reference_record_median_bpm']) for r in base.values() if r['estimated_record_median_bpm']])
        bias=float(signed.mean());sd=float(signed.std(ddof=1))
        agreement.append({'method':method,'records':len(signed),'signed_bias_bpm':bias,'sd_of_signed_differences_bpm':sd,
             'descriptive_lower_agreement_bpm':bias-1.96*sd,'descriptive_upper_agreement_bpm':bias+1.96*sd,
             'median_absolute_error_bpm':float(np.median(np.abs(signed))),
             'records_within_5_bpm':int(np.sum(np.abs(signed)<=5)),'records_within_10_bpm':int(np.sum(np.abs(signed)<=10)),
             'maximum_absolute_error_bpm':float(np.abs(signed).max()),'limitation':'Recording-summary differences; not instantaneous or clinical agreement limits'})
        for policy in ['spectral_0.35','spatial_consensus_8bpm']:
            gated={r['record']:r for r in raw if r['method']==method and r['policy']==policy}
            names=sorted(name for name in base_errors if gated[name]['absolute_error_bpm'])
            excluded=[name for name in base_errors if name not in names]
            original=np.array([base_errors[name] for name in names]);filtered=np.array([float(gated[name]['absolute_error_bpm']) for name in names]);delta=filtered-original
            keys=sorted({signatures[name] for name in names});clusters=[[i for i,name in enumerate(names) if signatures[name]==key] for key in keys]
            differences=[]
            for _ in range(2000):
                ix=sum([clusters[i] for i in rng.integers(0,len(clusters),len(clusters))],[])
                differences.append(float(delta[ix].mean()))
            comparisons.append({'method':method,'policy':policy,'all_base_records':len(base_errors),'paired_retained_records':len(names),'excluded_records':len(excluded),
               'base_mae_all_records':float(np.mean(list(base_errors.values()))),'base_mae_paired_records':float(original.mean()),'gated_mae_paired_records':float(filtered.mean()),
               'base_mae_excluded_records':float(np.mean([base_errors[name] for name in excluded])) if excluded else None,
               'paired_delta_gated_minus_base_bpm':float(delta.mean()),'proxy_cluster_delta_2.5pct':float(np.percentile(differences,2.5)),
               'proxy_cluster_delta_97.5pct':float(np.percentile(differences,97.5)),
               'proxy_signature_groups':len(keys),'resamples':2000,
               'limitation':'Paired recording medians can cover different time intervals; absolute clocks unverified. Proxy signatures are not verified participant IDs.'})
    report={'comparisons':comparisons,'record_summary_agreement':agreement}
    (OUT/'paired_pulse_results.json').write_text(json.dumps(report,indent=2))
    return report,raw

def make_figures(summaries,pulse,raw):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(4.2,4.5))
    for control,label in [('scattered','Scattered: exact'),('circular_block','Circular block: exact'),('linear_block','Linear block: exact')]:
        selected=sorted([r for r in summaries if r['model']=='mlp' and r['condition']=='clean' and r['control']==control and r['deadline_s']==10],key=lambda r:r['actual_coverage'])
        axes[0].plot([r['actual_coverage'] for r in selected],[r['expected_hits'] for r in selected],marker='o',ms=3,label=label)
    axes[0].set(xlabel='Retained window fraction',ylabel='Expected event hits / 30',ylim=(0,31));axes[0].legend(fontsize=7)
    for control,label in [('scattered','Scattered'),('circular_block','Circular block')]:
        selected=sorted([r for r in summaries if r['model']=='mlp' and r['condition']=='clean' and r['control']==control and r['rejection_target']==.6],key=lambda r:r['deadline_s'])
        axes[1].plot([r['deadline_s'] for r in selected],[r['expected_hits'] for r in selected],marker='o',label=label)
    axes[1].set(xlabel='Maximum onset-to-detection delay (s)',ylabel='Expected event hits / 30',xticks=DEADLINES,ylim=(0,31));axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('Fixed MLP scores: exact mask expectations\nCircular control matches removal marginals',fontsize=10)
    fig.tight_layout();fig.savefig(OUT/'exact_temporal_controls.png',dpi=220);plt.close(fig)
    selected=[r for r in raw if r['method']=='POS' and r['policy']=='unconditional' and r['estimated_record_median_bpm']]
    reference=np.array([float(r['reference_record_median_bpm']) for r in selected]);prediction=np.array([float(r['estimated_record_median_bpm']) for r in selected])
    item=next(r for r in pulse['record_summary_agreement'] if r['method']=='POS')
    fig,ax=plt.subplots(figsize=(4.2,3.5));ax.scatter((reference+prediction)/2,prediction-reference,s=25,alpha=.8)
    ax.axhline(item['signed_bias_bpm'],color='#14637c',label='Mean difference')
    ax.axhline(item['descriptive_lower_agreement_bpm'],color='gray',ls='--',label='Mean +/- 1.96 SD')
    ax.axhline(item['descriptive_upper_agreement_bpm'],color='gray',ls='--')
    ax.set(xlabel='Mean of recording-summary rates (bpm)',ylabel='Estimate minus device summary (bpm)',title='POS-inspired: 33 AIVA session summaries')
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(OUT/'record_summary_differences.png',dpi=220);plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summaries=rejection_analysis();pulse,raw=paired_pulse_analysis();make_figures(summaries,pulse,raw)
    focus=[r for r in summaries if r['model']=='mlp' and r['condition']=='clean' and r['rejection_target']==.6 and r['deadline_s']==10]
    print(json.dumps({'exact_clean_mlp_focus':focus,'pos_paired_comparisons':[r for r in pulse['comparisons'] if r['method']=='POS'],
                      'pos_record_summary_agreement':next(r for r in pulse['record_summary_agreement'] if r['method']=='POS')},indent=2),flush=True)

if __name__=='__main__':main()
