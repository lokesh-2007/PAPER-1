"""One public human example with supplied matching face/PPG samples at 25 Hz."""
from pathlib import Path
import csv
import hashlib
import json
import h5py
import numpy as np
from scipy.signal import detrend
from core import estimate_pulse

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'work/public-data/lgi-example/example_data.mat'
OUT=ROOT/'outputs/webcam-research/results/lgi_example'
REGIONS=[(.25,.10,.75,.28),(.12,.48,.38,.68),(.62,.48,.88,.68)]

def reference_rate(segment,fs):
    signal=detrend(segment)*np.hanning(len(segment))
    nfft=2**int(np.ceil(np.log2(16*len(segment))))
    power=np.abs(np.fft.rfft(signal,n=nfft))**2
    freq=np.fft.rfftfreq(nfft,1/fs);band=(freq>=.7)&(freq<=3)
    selected=np.flatnonzero(band)[np.argmax(power[band])]
    return float(freq[selected]*60)

def main():
    traces=[]
    with h5py.File(DATA) as f:
        fs=float(f['fs'][0,0]);ppg=np.asarray(f['ppg']).ravel();refs=f['rgb'][:,0]
        assert len(refs)==len(ppg) and fs==25
        for ref in refs:
            image=np.asarray(f[ref]).transpose(2,1,0)
            h,w=image.shape[:2]
            traces.append([image[int(y0*h):int(y1*h),int(x0*w):int(x1*w)].mean(axis=(0,1)) for x0,y0,x1,y1 in REGIONS])
    rgb=np.asarray(traces);t=np.arange(len(rgb))/fs;rows=[]
    for window in range(int(len(t)//(20*fs))):
        mask=(t>=window*20)&(t<(window+1)*20)
        target=reference_rate(ppg[mask],fs)
        for method in ['GREEN','POS','CHROM']:
            pooled=estimate_pulse(t[mask],rgb[mask].mean(axis=1),method=method,concentration_threshold=0)
            regional=[estimate_pulse(t[mask],rgb[mask,r],method=method,concentration_threshold=0) for r in range(3)]
            for policy in ['unconditional','spectral_0.35','spatial_consensus_8bpm']:
                value=pooled.bpm
                if policy=='spectral_0.35' and pooled.spectral_concentration<.35:value=None
                if policy=='spatial_consensus_8bpm':
                    available=[r.bpm for r in regional if r.bpm is not None and r.spectral_concentration>=.35]
                    value=float(np.median(available)) if len(available)>=2 and np.ptp(available)<=8 else None
                rows.append({'window':window,'method':method,'policy':policy,'estimated_bpm':value,'reference_waveform_bpm':target,
                             'absolute_error_bpm':abs(value-target) if value is not None else None,
                             'pooled_spectral_concentration':pooled.spectral_concentration})
    summary=[]
    for method in ['GREEN','POS','CHROM']:
        for policy in ['unconditional','spectral_0.35','spatial_consensus_8bpm']:
            selected=[r for r in rows if r['method']==method and r['policy']==policy];used=[r for r in selected if r['absolute_error_bpm'] is not None]
            errors=np.array([r['estimated_bpm']-r['reference_waveform_bpm'] for r in used])
            summary.append({'method':method,'policy':policy,'windows':len(selected),'accepted_windows':len(used),
                            'mae_bpm':float(np.abs(errors).mean()) if len(errors) else None,'rmse_bpm':float(np.sqrt(np.mean(errors**2))) if len(errors) else None})
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'window_estimates.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    digest=hashlib.sha256(DATA.read_bytes()).hexdigest()
    report={'source':'https://github.com/partofthestars/PPGI-Toolbox','example_url':'https://www.dropbox.com/s/vv6ethy5az16wt4/example_data.mat?dl=1',
            'source_sha256':digest,'human_recordings':1,'frames_and_ppg_samples':len(t),'supplied_fs_hz':fs,
            'reference':'Dominant band frequency of corresponding finger-PPG segment, supplied same-index sample alignment',
            'limitations':['Single public example; no population validation','No independent verification of original clock synchronization',
                           'Provided face crops, not full raw-video face-detection validation','Rate derived spectrally; no beat-level accuracy claim'],
            'summary':summary}
    (OUT/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
