"""Retrospective event-endpoint/onset sensitivity on preserved predictions.

Perturbs the reference onset only. Does not correct labels or establish alignment.
"""
import argparse,csv,json,math
from pathlib import Path
def probability(n,k,positions,control):
    if not positions or k==n:return 0.
    if k==0:return 1.
    if control=='scattered':
        m=len(positions)
        return 1-(math.comb(n-m,k-m)/math.comb(n,k) if k>=m else 0.)
    return sum(any((p-start)%n>=k for p in positions) for start in range(n))/n
def run(out):
    with (out/'results/expanded/ur_predictions.csv').open(newline='') as f:raw=list(csv.DictReader(f))
    original=json.loads((out/'results/refinement/exact_rejection_results.json').read_text())['summary']
    index={(r['model'],r['condition'],r['deadline_s'],r['control']):r for r in original if r['rejection_target']==.6}
    grid=[];verified=0
    for model in ['logistic','random_forest','mlp']:
        for condition in ['clean','dim','occluded','outage']:
            rows=[r for r in raw if r['model']==model and r['condition']==condition]
            records=sorted({r['record'] for r in rows});seqs={k:sorted([r for r in rows if r['record']==k],key=lambda r:float(r['time_s'])) for k in records}
            coverage=sum(len(s)-math.floor(.6*len(s)) for s in seqs.values())/sum(map(len,seqs.values()))
            falls={k:v for k,v in seqs.items() if k.startswith('fall')};assert len(falls)==30
            for strict in [False,True]:
                for shift in [-1.,-.5,0.,.5,1.]:
                    for deadline in [1.,2.,5.,10.]:
                        hits={'scattered':0.,'circular_block':0.};baseline=0
                        for s in falls.values():
                            n=len(s);k=math.floor(.6*n);onset=float(s[0]['onset_s'])+shift
                            positions=[i for i,r in enumerate(s) if float(r['prediction'])>=.5 and 0<=float(r['time_s'])-onset<=deadline and (not strict or int(r['label'])==1)]
                            baseline+=bool(positions)
                            for control in hits:hits[control]+=probability(n,k,positions,control)
                        if not strict and shift==0:
                            for control,v in hits.items():
                                old=index[model,condition,deadline,control]
                                assert math.isclose(v,old['expected_hits'],abs_tol=1e-10)
                                assert baseline==old['base_detectable_events']
                                assert math.isclose(coverage,old['actual_coverage'],abs_tol=1e-12)
                                verified+=1
                        grid.append({'model':model,'condition':condition,'endpoint':'positive_output_and_positive_posture_label' if strict else 'positive_output','onset_shift_s':shift,'deadline_s':deadline,'nominal_rejection':.6,'actual_coverage':coverage,'fall_records':30,'baseline_detectable_events':int(baseline),'scattered_expected_hits':hits['scattered'],'circular_expected_hits':hits['circular_block'],'difference_scattered_minus_circular':hits['scattered']-hits['circular_block']})
    focus=[r for r in grid if r['model']=='mlp' and r['condition']=='clean' and r['deadline_s']==10]
    summary={'comparisons':len(grid),'positive_differences':sum(r['difference_scattered_minus_circular']>1e-12 for r in grid),'zero_differences':sum(abs(r['difference_scattered_minus_circular'])<=1e-12 for r in grid),'negative_differences':sum(r['difference_scattered_minus_circular']< -1e-12 for r in grid),'original_control_cells_reproduced':verified,'clean_mlp_10s_gap_min':min(r['difference_scattered_minus_circular'] for r in focus),'clean_mlp_10s_gap_max':max(r['difference_scattered_minus_circular'] for r in focus),'clean_mlp_10s_baseline_min':min(r['baseline_detectable_events'] for r in focus),'clean_mlp_10s_baseline_max':max(r['baseline_detectable_events'] for r in focus)}
    report={'status':'Post-hoc finite-record sensitivity, not preregistered confirmation or alignment validation','settings':{'onset_shifts_s':[-1.,-.5,0.,.5,1.],'deadlines_s':[1.,2.,5.,10.],'nominal_rejection':.6,'endpoints':['Positive classifier output','Positive classifier output with current positive posture label']},'limitations':['Predictions and window labels remain fixed; reference onset alone is perturbed','Positive posture includes falling and lying, not a transition-only clinical endpoint','The 480 settings reuse recordings and are not independent replications or significance tests','Does not establish true RGB/depth alignment or verified participant separation'],'summary':summary,'clean_mlp_all_deadlines':[r for r in grid if r['model']=='mlp' and r['condition']=='clean']}
    dest=out/'results/reviewer';dest.mkdir(exist_ok=True)
    (dest/'event_endpoint_sensitivity.json').write_text(json.dumps(report,indent=2),newline='\n')
    with (dest/'event_endpoint_sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(grid[0]),lineterminator='\n');w.writeheader();w.writerows(grid)
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results-root',type=Path,default=Path(__file__).resolve().parents[1]);run(p.parse_args().results_root)
