"""Local CPU component timings, not live-system latency certification.

Uses cached public-data traces. Opens no webcam and preserves scientific outputs.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
from pathlib import Path
import contextlib,csv,hashlib,io,json,platform,time,warnings,pickle
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn import __version__ as sklearn_version
from benchmark_ur import aggregate
import benchmark_aiva as aiva
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/webcam-research'
def timing(fn,repeats=60):
    for _ in range(5):fn()
    values=[]
    for _ in range(repeats):
        start=time.perf_counter_ns();fn();values.append((time.perf_counter_ns()-start)/1e6)
    return {'calls':repeats,'median_ms':float(np.median(values)),'p95_ms':float(np.quantile(values,.95))}
def run():
    dest=OUT/'results/efficiency';dest.mkdir(exist_ok=True)
    fold=json.loads((OUT/'results/expanded/ur_results.json').read_text())['folds'][0]
    train=sum([aggregate(r,'clean') for r in fold['train']],[]);test=sum([aggregate(r,'clean') for r in fold['test']],[])
    X=np.array([r['x'] for r in train]);y=np.array([r['label'] for r in train]);z=np.array([test[0]['x']])
    models={
      'logistic':make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=42)),
      'random_forest':make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RandomForestClassifier(n_estimators=200,max_depth=6,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=2)),
      'mlp':make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),alpha=.1,max_iter=800,random_state=42))}
    heads=[]
    for name,model in models.items():
        start=time.perf_counter()
        with warnings.catch_warnings():warnings.simplefilter('ignore');model.fit(X,y)
        row={'model':name,'training_windows':len(train),'timed_batch_size':1,'representative_input':'First held-out feature vector in saved fold 0; includes imputation/scaling if applicable','fit_once_seconds':time.perf_counter()-start,**timing(lambda:model.predict_proba(z)),'serialized_pipeline_bytes':len(pickle.dumps(model,protocol=5))}
        if name=='mlp':row['learned_parameters']=sum(v.size for v in model[-1].coefs_+model[-1].intercepts_)
        heads.append(row)
    path=sorted((ROOT/'work/aiva-traces').glob('*.npz'))[0]
    with np.load(path) as c:t=c['time'];rgb=c['rgb']
    mask=(t>=0)&(t<20);t=t[mask];rgb=rgb[mask];pulse=[]
    for method in ['GREEN','POS','CHROM']:
        old=timing(lambda:[aiva.pulse_components(t,rgb,1,method) for _ in range(3)],12)
        new=timing(lambda:aiva.pulse_components(t,rgb,1,method),12)
        pulse.append({'method':method,'input_trace_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'comparison':'Three regional estimates and pooled estimate for a 20-second window; reused across 3 reporting policies','legacy_recompute':old,'reused_components':new,'median_speed_ratio':old['median_ms']/new['median_ms'],'core_calls_before':12,'core_calls_after':4})
    original_out=aiva.OUT;aiva.OUT=ROOT/'work/efficiency-replay-check';calls=0;original_estimate=aiva.estimate_pulse
    def counted(*args,**kwargs):
        nonlocal calls
        calls+=1;return original_estimate(*args,**kwargs)
    aiva.estimate_pulse=counted;start=time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):aiva.evaluate(sorted(aiva.DATA.glob('*-rgb.mp4')))
    replay_seconds=time.perf_counter()-start;aiva.estimate_pulse=original_estimate;compared={}
    for name in ['window_estimates.csv','record_estimates.csv']:
        expected=(original_out/name).read_bytes();actual=(aiva.OUT/name).read_bytes()
        # Git enforces LF while csv.writer may emit CRLF. Preserve exact content
        # comparison without treating checkout line endings as changed estimates.
        canonical_equal=actual.replace(b'\r\n',b'\n')==expected.replace(b'\r\n',b'\n')
        assert canonical_equal,name
        with (aiva.OUT/name).open(newline='') as f:count=sum(1 for _ in csv.DictReader(f))
        compared[name]={'rows':count,'byte_identical':actual==expected,'canonical_csv_bytes_identical':canonical_equal,'sha256':hashlib.sha256(actual).hexdigest()}
    assert calls==147*3*4,calls
    aiva.OUT=original_out
    report={'scope':'Local CPU component timings and cached offline replay; not end-to-end live monitoring, power, RAM, worst-case deadlines or clinical cost-effectiveness.','environment':{'platform':platform.platform(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),'python':platform.python_version(),'numpy':np.__version__,'native_thread_limit':2,'native_libraries':threadpool_info()},'fall_heads':heads,'pulse_policy_reuse':pulse,'complete_cached_replay':{'seconds':replay_seconds,'core_calls_after':calls,'core_calls_before':calls*3,'call_reduction_fraction':2/3,'outputs':compared},'limits':['Fall-head timings exclude pose detection and feature construction','Pulse timings exclude video decoding and face landmarks','Pulse requires at least 15 seconds valid trace within a 20-second analysis window; processing time is not acquisition delay','Quality rejection occurs after extraction and does not imply extraction compute savings','Joint body/face execution, memory, energy, thermal behavior and sustained real-time operation were not benchmarked','Single machine and session; timing does not establish general superiority']}
    report['environment']['scikit_learn']=sklearn_version
    for lib in report['environment']['native_libraries']:
        lib['library_file']=Path(lib.pop('filepath')).name
    (dest/'component_benchmarks.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
