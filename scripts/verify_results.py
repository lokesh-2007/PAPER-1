"""Independently verify packaged results with only the Python standard library."""
import csv,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'outputs/webcam-research/results'
def read(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def close(a,b):
    if not math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10):raise ValueError(f'Numerical mismatch: {a} vs {b}')
def require(value,message):
    if not value:raise ValueError(message)
def main():
    j=json.loads((DATA/'expanded/ur_results.json').read_text());rows=read(DATA/'expanded/ur_predictions.csv')
    assignments={}
    for f in j['folds']:
        require(set(f['train']).isdisjoint(f['test']),'Fall train/test overlap')
        for r in f['test']:
            require(r not in assignments,'Repeated test assignment');assignments[r]=f['fold']
    require(len(assignments)==57,'Published cohort changed')
    for r in rows:
        require(assignments[r['record']]==int(r['fold']),'Prediction fold mismatch')
        require(math.isfinite(float(r['prediction'])),'Nonfinite prediction')
    for m in j['metrics']:
        part=[r for r in rows if r['model']==m['model'] and r['condition']==m['condition']]
        pairs=[(int(r['label']),float(r['prediction'])>=.5 and (m['policy']=='unconditional' or float(r['quality'])>=.5)) for r in part]
        tp=sum(y==1 and p for y,p in pairs);fp=sum(y==0 and p for y,p in pairs);fn=sum(y==1 and not p for y,p in pairs)
        close(2*tp/max(2*tp+fp+fn,1),m['window_f1'])
    selector=json.loads((DATA/'event_selector/results.json').read_text())
    for f in selector['outer_folds']:
        outer=set(f['outer_test']);require(outer.isdisjoint(f['outer_train']),'Outer selector leakage')
        for inner in f['inner_folds']:
            require(set(inner['base_train']).isdisjoint(inner['score_records']),'Inner selector leakage')
            require(outer.isdisjoint(inner['base_train']+inner['score_records']),'Selector test contamination')
    pulse=json.loads((DATA/'aiva/results.json').read_text());p=read(DATA/'aiva/record_estimates.csv')
    require(pulse['attempted_complete_videos']==33,'Human cohort changed')
    for s in pulse['summary']:
        selected=[r for r in p if r['method']==s['method'] and r['policy']==s['policy']]
        errors=[]
        for r in selected:
            if r['absolute_error_bpm']:
                e=float(r['estimated_record_median_bpm'])-float(r['reference_record_median_bpm']);close(abs(e),float(r['absolute_error_bpm']));errors.append(e)
        require(len(errors)==s['accepted_records'],'Pulse acceptance mismatch')
        close(sum(abs(e) for e in errors)/len(errors),s['mae_bpm']);close(math.sqrt(sum(e*e for e in errors)/len(errors)),s['rmse_bpm'])
        close(sum(int(r['accepted_windows']) for r in selected)/sum(int(r['windows']) for r in selected),s['window_coverage'])
    exact=json.loads((DATA/'refinement/exact_rejection_results.json').read_text())['summary'];index={(r['model'],r['condition'],r['rejection_target'],r['deadline_s'],r['control']):r for r in exact}
    for r in exact:
        if r['control']=='scattered':
            c=index[r['model'],r['condition'],r['rejection_target'],r['deadline_s'],'circular_block']
            close(r['actual_coverage'],c['actual_coverage']);close(r['expected_accepted_error'],c['expected_accepted_error'])
    review=json.loads((DATA/'reviewer/reviewer_checks.json').read_text())
    for r in review['pulse_error_decomposition']:close(r['apparent_full_to_filtered_change_bpm'],r['within_retained_change_bpm']+r['baseline_case_selection_contribution_bpm'])
    endpoint_file=DATA/'reviewer/event_endpoint_sensitivity.json'
    if endpoint_file.exists():
        endpoint=json.loads(endpoint_file.read_text());grid=read(DATA/'reviewer/event_endpoint_sensitivity.csv')
        require(len(grid)==480,'Endpoint grid incomplete')
        seen=set();reproduced=0;gaps=[]
        for r in grid:
            key=(r['model'],r['condition'],r['endpoint'],float(r['onset_shift_s']),float(r['deadline_s']))
            require(key not in seen,'Duplicate endpoint setting');seen.add(key)
            gap=float(r['scattered_expected_hits'])-float(r['circular_expected_hits'])
            close(gap,float(r['difference_scattered_minus_circular']));gaps.append(gap)
            require(0<=float(r['scattered_expected_hits'])<=int(r['baseline_detectable_events'])<=30,'Invalid event count')
            require(0<=float(r['circular_expected_hits'])<=int(r['baseline_detectable_events']),'Invalid circular count')
            if r['endpoint']=='positive_output' and float(r['onset_shift_s'])==0:
                for control,field in [('scattered','scattered_expected_hits'),('circular_block','circular_expected_hits')]:
                    old=index[r['model'],r['condition'],.6,float(r['deadline_s']),control]
                    close(float(r[field]),old['expected_hits']);close(float(r['actual_coverage']),old['actual_coverage']);reproduced+=1
        s=endpoint['summary'];require(reproduced==96==s['original_control_cells_reproduced'],'Original endpoint controls not reproduced')
        require(s['positive_differences']==sum(g>1e-12 for g in gaps),'Positive setting count mismatch')
        require(s['negative_differences']==sum(g< -1e-12 for g in gaps),'Negative setting count mismatch')
        require(s['zero_differences']==sum(abs(g)<=1e-12 for g in gaps),'Tied setting count mismatch')
    manifest=ROOT/'ARTIFACT_MANIFEST.json'
    if manifest.exists():
        for name,digest in json.loads(manifest.read_text()).items():
            p=(ROOT/name).resolve();require(p.is_relative_to(ROOT.resolve()),'Manifest path escape')
            require(hashlib.sha256(p.read_bytes()).hexdigest()==digest,'File changed: '+name)
    print(json.dumps({'verified':True,'fall_recordings':len(assignments),'fall_prediction_rows':len(rows),'human_pulse_sessions':33,'exact_summary_rows':len(exact),'subject_independence_verified':False},indent=2))
if __name__=='__main__':main()
