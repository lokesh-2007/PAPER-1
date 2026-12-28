"""Real-human public-video pulse benchmark, recording-level device-BPM reference.

No reference-dependent ROI selection or temporal-offset optimization. Absolute
clock synchronization is unverified, so do not claim instantaneous agreement.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
os.environ['MPLCONFIGDIR']=str(ROOT/'work/mplconfig')
import argparse
import csv
import hashlib
import json
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from core import estimate_pulse

DATA=ROOT/'work/public-data/aiva'
CACHE=ROOT/'work/aiva-traces'
OUT=ROOT/'outputs/webcam-research/results/aiva'
REGIONS=[(.25,.10,.75,.28),(.12,.48,.38,.68),(.62,.48,.88,.68)]

def extract(path):
    CACHE.mkdir(parents=True,exist_ok=True)
    dest=CACHE/(path.stem+'.npz')
    if dest.exists():return dest
    cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS)
    options=vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(ROOT/'work/public-data/models/face_landmarker.task')),
          running_mode=vision.RunningMode.VIDEO,num_faces=1,min_face_detection_confidence=.5,min_face_presence_confidence=.5,min_tracking_confidence=.5)
    times=[];colours=[];centres=[];areas=[];tic=time.perf_counter();frame=0
    with vision.FaceLandmarker.create_from_options(options) as detector:
        while True:
            ok,image=cap.read()
            if not ok:break
            stamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if stamp<0 or (times and stamp<=times[-1]):raise ValueError('Non-increasing video presentation timestamp')
            height,width=image.shape[:2]
            small=cv2.resize(image,(int(round(width*min(1,640/height))),min(height,640)))
            rgb=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
            face=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),int(round(stamp*1000)))
            means=np.full((3,3),np.nan);centre=np.full(2,np.nan);area=0.
            if face.face_landmarks:
                points=np.array([[p.x,p.y] for p in face.face_landmarks[0]])
                lo=points.min(0);hi=points.max(0);span=hi-lo
                if (span>.02).all() and (lo>=0).all() and (hi<=1).all():
                    centre=(hi+lo)/2;area=float(np.prod(span))
                    sh,sw=rgb.shape[:2]
                    for r,(x0,y0,x1,y1) in enumerate(REGIONS):
                        a=lo+span*np.array([x0,y0]);b=lo+span*np.array([x1,y1])
                        crop=rgb[int(a[1]*sh):int(b[1]*sh),int(a[0]*sw):int(b[0]*sw)]
                        if crop.shape[0]>=3 and crop.shape[1]>=3:means[r]=crop.mean(axis=(0,1))
            times.append(stamp);colours.append(means);centres.append(centre);areas.append(area);frame+=1
    cap.release()
    if frame<20:raise ValueError('Too few decoded frames')
    np.savez_compressed(dest,time=np.asarray(times),rgb=np.asarray(colours),centre=np.asarray(centres),face_area=areas,
                        nominal_fps=fps,extraction_seconds=time.perf_counter()-tic)
    print(json.dumps({'extracted':path.name,'frames':frame,'duration_s':times[-1],'nominal_fps':fps,
                      'face_fraction':float(np.isfinite(np.asarray(colours)[:,0,0]).mean())}),flush=True)
    return dest

def reference(path):
    records=json.loads(path.read_text())
    values=[float(r['value']) for r in records if r.get('type')=='bpm' and float(r['value'])>0]
    if len(values)<4:raise ValueError('Insufficient device BPM readings')
    return float(np.median(values)),len(values),float(np.ptp(values))

def pulse_components(t,rgb,windows,method):
    """Compute policy-independent signals once; reuse without changing estimates."""
    computed=[]
    for w in range(windows):
        mask=(t>=w*20)&(t<(w+1)*20);results=[]
        for roi in range(3):
            good=mask&np.isfinite(rgb[:,roi]).all(1)
            results.append(estimate_pulse(t[good],rgb[good,roi],method=method,concentration_threshold=0,
                                          min_sampling_hz=7.5,max_gap_seconds=.5))
        good=mask&np.isfinite(rgb).all(axis=(1,2))
        pooled=estimate_pulse(t[good],rgb[good].mean(axis=1),method=method,concentration_threshold=0,
                              min_sampling_hz=7.5,max_gap_seconds=.5)
        computed.append((results,pooled))
    return computed

def evaluate(paths):
    window_rows=[];record_rows=[];exclusions=[]
    for path in paths:
        name=path.name;record=name.split('-')[0]
        refs=DATA/(name.replace('-rgb.mp4','-hr.json'))
        if not refs.exists():exclusions.append({'record':record,'reason':'reference_not_downloaded'});continue
        target,count,spread=reference(refs)
        with np.load(extract(path)) as cached:
            t=cached['time'];rgb=cached['rgb'];fps=float(cached['nominal_fps'])
        windows=int(np.floor((t[-1]+np.median(np.diff(t)))/20))
        for method in ['GREEN','POS','CHROM']:
            computed=pulse_components(t,rgb,windows,method)
            for policy in ['unconditional','spectral_0.35','spatial_consensus_8bpm']:
                estimates=[];accepted=0
                for w in range(windows):
                    # Eligibility changes do not require re-extracting the signal.
                    results,pooled=computed[w]
                    value=pooled.bpm;reason=pooled.reason
                    if policy=='spectral_0.35' and pooled.spectral_concentration<.35:value=None;reason='weak_spectral_concentration'
                    if policy=='spatial_consensus_8bpm':
                        usable=[r.bpm for r in results if r.bpm is not None and r.spectral_concentration>=.35]
                        if len(usable)>=2 and np.ptp(usable)<=8:value=float(np.median(usable));reason='spatial_agreement'
                        else:value=None;reason='insufficient_spatial_agreement'
                    if value is not None:estimates.append(value);accepted+=1
                    window_rows.append({'record':record,'window':w,'method':method,'policy':policy,'start_s':w*20,'end_s':(w+1)*20,
                                        'bpm':value,'reason':reason,'spectral_concentration':pooled.spectral_concentration,
                                        'region_estimates':json.dumps([r.bpm for r in results]),'record_reference_median_bpm':target})
                prediction=float(np.median(estimates)) if estimates else None
                record_rows.append({'record':record,'method':method,'policy':policy,'nominal_fps':fps,'duration_s':float(t[-1]),
                                    'windows':windows,'accepted_windows':accepted,'window_coverage':accepted/windows if windows else 0,
                                    'estimated_record_median_bpm':prediction,'reference_record_median_bpm':target,'reference_readings':count,
                                    'reference_range_bpm':spread,'absolute_error_bpm':abs(prediction-target) if prediction is not None else None})
    OUT.mkdir(parents=True,exist_ok=True)
    for filename,rows in [('window_estimates.csv',window_rows),('record_estimates.csv',record_rows)]:
        if rows:
            with (OUT/filename).open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summaries=[]
    for method in ['GREEN','POS','CHROM']:
        for policy in ['unconditional','spectral_0.35','spatial_consensus_8bpm']:
            subset=[r for r in record_rows if r['method']==method and r['policy']==policy]
            used=[r for r in subset if r['absolute_error_bpm'] is not None]
            err=np.array([r['estimated_record_median_bpm']-r['reference_record_median_bpm'] for r in used])
            summaries.append({'method':method,'policy':policy,'records':len(subset),'accepted_records':len(used),
                              'window_coverage':sum(r['accepted_windows'] for r in subset)/max(sum(r['windows'] for r in subset),1),
                              'mae_bpm':float(np.abs(err).mean()) if len(err) else None,'rmse_bpm':float(np.sqrt(np.mean(err**2))) if len(err) else None,
                              'bias_bpm':float(err.mean()) if len(err) else None})
    rates=[r['nominal_fps'] for r in record_rows]
    report={'dataset':'AIVA official RGB human recordings','source_doi':'10.5281/zenodo.14764535','attempted_complete_videos':len(paths),
            'observed_nominal_fps_range':[min(rates),max(rates)] if rates else None,
            'endpoint':'Recording-level median estimate versus median device BPM; absolute RGB/reference synchronization unverified',
            'training':'No pulse model fitted; fixed signal-processing baselines and pretrained face extraction',
            'limitations':['Small public convenience sample','Repeated people may appear across sessions','No beat-level waveform reference',
                           'Absolute video/reference offset unverified; not instantaneous accuracy','Low nominal video sampling; observed rate for each video is reported in record_estimates.csv',
                           'Fixed spectral/spatial thresholds are engineering settings, not clinical calibration'],
            'summary':summaries,'exclusions':exclusions}
    (OUT/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--extract-only',action='store_true');args=p.parse_args()
    paths=sorted(DATA.glob('*-rgb.mp4'))
    if not paths:raise ValueError('No complete RGB files')
    if args.extract_only:
        for path in paths:extract(path)
    else:evaluate(paths)

if __name__=='__main__':main()
