"""Explicit project tasks; no network or camera access on import."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
IMPL=ROOT/'outputs/webcam-research/implementation'
TASKS={
 'test':['-m','unittest','discover','-s',str(IMPL),'-p','test_*.py','-v'],
 'verify-results':[str(ROOT/'scripts/verify_results.py')],
 'release-check':[str(ROOT/'scripts/check_release.py')],
 'reviewer-analysis':[str(IMPL/'reviewer_analysis.py')],
 'fall-benchmark':[str(IMPL/'benchmark_ur.py'),'--published-cohort'],
 'temporal-benchmark':[str(IMPL/'benchmark_temporal.py')],
 'selector-benchmark':[str(IMPL/'benchmark_event_selector.py')],
 'pulse-benchmark':[str(IMPL/'benchmark_aiva.py')],
 'lgi-benchmark':[str(IMPL/'benchmark_lgi_example.py')],
 'rejection-replay':[str(IMPL/'benchmark_event_rejection.py')],
 'refine-analysis':[str(IMPL/'refine_reliability_analysis.py')],
 'live-pulse':[str(IMPL/'webcam_pulse.py')],
}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('task',choices=TASKS);a=p.parse_args()
    subprocess.run([sys.executable,'-B',*TASKS[a.task]],cwd=ROOT,check=True)
if __name__=='__main__':main()
