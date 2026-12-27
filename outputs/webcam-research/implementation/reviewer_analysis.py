"""Additional descriptive checks requested during manuscript review.

No model refitting or test-threshold selection. These are retrospective analyses.
"""
from pathlib import Path
import csv,json,math
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/webcam-research'
def main():
    rows=json.loads((OUT/'results/refinement/exact_rejection_results.json').read_text())['summary']
    index={(r['model'],r['condition'],r['rejection_target'],r['deadline_s'],r['control']):r for r in rows}
    contrasts=[]
    for r in rows:
        if r['control']!='scattered' or r['rejection_target']==0:continue
        c=index[r['model'],r['condition'],r['rejection_target'],r['deadline_s'],'circular_block']
        assert math.isclose(r['actual_coverage'],c['actual_coverage'],abs_tol=1e-12)
        assert math.isclose(r['expected_accepted_error'],c['expected_accepted_error'],abs_tol=1e-12)
        contrasts.append({k:r[k] for k in ['model','condition','rejection_target','deadline_s']}|{'scattered_expected_hits':r['expected_hits'],'circular_expected_hits':c['expected_hits'],'difference_scattered_minus_circular':r['expected_hits']-c['expected_hits']})
    paired=json.loads((OUT/'results/refinement/paired_pulse_results.json').read_text())['comparisons']
    decomposition=[]
    for r in paired:
        within=r['gated_mae_paired_records']-r['base_mae_paired_records'];selection=r['base_mae_paired_records']-r['base_mae_all_records'];total=r['gated_mae_paired_records']-r['base_mae_all_records']
        assert math.isclose(total,within+selection,abs_tol=1e-12)
        decomposition.append({'method':r['method'],'policy':r['policy'],'retained_records':r['paired_retained_records'],'apparent_full_to_filtered_change_bpm':total,'within_retained_change_bpm':within,'baseline_case_selection_contribution_bpm':selection,'interpretation':'Algebraic descriptive decomposition; time support differs; spatial policy also changes aggregation; not causal'})
    summary={'comparisons':len(contrasts),'positive':sum(r['difference_scattered_minus_circular']>1e-9 for r in contrasts),'negative':sum(r['difference_scattered_minus_circular']< -1e-9 for r in contrasts),'equal':sum(abs(r['difference_scattered_minus_circular'])<=1e-9 for r in contrasts),'interpretation':'Correlated fixed-cohort settings, not independent replications or significance tests'}
    focus=[r['difference_scattered_minus_circular'] for r in contrasts if r['rejection_target']==.6 and r['deadline_s']==10]
    summary['illustrative_12_setting_min_gap']=min(focus);summary['illustrative_12_setting_max_gap']=max(focus)
    dest=OUT/'results/reviewer';dest.mkdir(exist_ok=True)
    (dest/'reviewer_checks.json').write_text(json.dumps({'rejection_consistency':summary,'pulse_error_decomposition':decomposition},indent=2))
    for name,data in [('rejection_contrasts.csv',contrasts),('pulse_decomposition.csv',decomposition)]:
        with (dest/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print(json.dumps(summary))
if __name__=='__main__':main()
