"""Synthetic-only pulse pilot on the official first-four-case SCAMPS example.

NO HUMAN PHYSIOLOGICAL ACCURACY OR CLINICAL VALIDATION CLAIM IS SUPPORTED.
Uses provided face crops and a fixed rectangle, not ground-truth skin masks.
"""
from pathlib import Path
import csv
import json
import sys
import h5py
import numpy as np
from scipy.signal import find_peaks
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import estimate_pulse

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'work/public-data/scamps'
OUT=ROOT/'outputs/webcam-research/results'
FS=30.0


def reference_rate(signal):
    signal=np.asarray(signal,float).ravel()
    # Independent reference beat timing. All choices fixed before inspecting predictions.
    normalized=(signal-np.mean(signal))/max(np.std(signal),1e-9)
    peaks,_=find_peaks(normalized,distance=int(FS*.3),prominence=.4)
    if len(peaks)<4:raise ValueError('Insufficient reference waveform peaks')
    return 60.0/np.median(np.diff(peaks)/FS),len(peaks)


def main():
    manifest=json.loads((DATA/'subset_manifest.json').read_text())
    rows=[]
    for item in manifest['files']:
        with h5py.File(DATA/item['file'],'r') as f:
            ds=f['Xsub']
            assert ds.shape[0]==3 and ds.shape[1:3]==(240,240)
            n=ds.shape[-1]
            rgb=np.asarray(ds[:,60:180,35:175,:],float).mean(axis=(1,2)).T
            # Convert all channels together; never change relative colour gains.
            if rgb.max()<=1.01:rgb*=255
            reference=np.asarray(f['d_ppg']).ravel()[:n]
        t=np.arange(n)/FS
        target,peak_count=reference_rate(reference)
        for condition in ['clean','colour_noise','outage']:
            x=rgb.copy(); times=t.copy()
            if condition=='colour_noise':
                rng=np.random.default_rng(2026)
                x+=rng.normal(0,2,size=x.shape)
            elif condition=='outage':
                keep=~((times>=7)&(times<9));times=times[keep];x=x[keep]
            for method in ['GREEN','POS']:
                for policy,threshold in [('unconditional',0.0),('spectral_quality_0.35',.35)]:
                    result=estimate_pulse(times,x,method=method,concentration_threshold=threshold)
                    rows.append({'case':item['file'],'synthetic':True,'condition':condition,
                                 'method':method,'policy':policy,'reference_bpm':float(target),
                                 'reference_peaks':int(peak_count),'predicted_bpm':result.bpm,
                                 'absolute_error_bpm':abs(result.bpm-target) if result.bpm is not None else None,
                                 'status':result.status,'reason':result.reason,
                                 'spectral_concentration':result.spectral_concentration})
    summary=[]
    for method in ['GREEN','POS']:
        for condition in ['clean','colour_noise','outage']:
            for policy in ['unconditional','spectral_quality_0.35']:
                part=[r for r in rows if r['method']==method and r['condition']==condition and r['policy']==policy]
                errors=[r['absolute_error_bpm'] for r in part if r['absolute_error_bpm'] is not None]
                summary.append({'method':method,'condition':condition,'policy':policy,'cases':len(part),
                                'accepted':len(errors),'coverage':len(errors)/len(part),
                                'mae_bpm':float(np.mean(errors)) if errors else None,
                                'rmse_bpm':float(np.sqrt(np.mean(np.square(errors)))) if errors else None})
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'scamps_predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report={'synthetic_only':True,'case_count':len(manifest['files']),'sample_rate':FS,
            'selection':manifest['selection'],'reference':'Median beat interval from provided d_ppg; not reference sensor data',
            'face_region':'Fixed rectangle within provided Xsub face crop; no oracle skin segmentation',
            'thresholds':'Fixed before outcomes; no model trained, no test-set tuning',
            'limitations':['Four synthetic identities/cases only','No human pulse validation',
                          'Reference-derived rate rather than clinical device rate',
                          'Cannot assess deployed full-room camera face tracking',
                          'Noise condition is artificial additive RGB-trace noise, not a new human recording'],
            'summary':summary}
    (OUT/'scamps_results.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
