"""Download official UR resources enumerated in supplied provenance manifests.

Academic noncommercial use only. No source videos are redistributed here.
Run from the documented workspace layout. Never disables TLS verification.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[3]
PROV=ROOT/'outputs/webcam-research/results/provenance'
DATA=ROOT/'work/public-data'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--expanded',action='store_true')
    args=p.parse_args()
    manifest=json.loads((PROV/('ur_expansion_acquisition.json' if args.expanded else 'ur_pilot_acquisition.json')).read_text())
    files=list(manifest['files'])
    if args.expanded:
        # Pilot manifest also provides labels and the official pose checkpoint.
        files+=json.loads((PROV/'ur_pilot_acquisition.json').read_text())['files']
        files+=json.loads((PROV/'ur_timestamp_acquisition.json').read_text())['files']
    seen=set()
    for item in files:
        url=item['url']
        if url in seen:continue
        seen.add(url)
        if not url.startswith(('https://fenix.ur.edu.pl/~mkepski/ds/data/','https://storage.googleapis.com/mediapipe-models/')):
            raise ValueError('Unexpected data host')
        dest=DATA/('models' if url.endswith('.task') else 'ur')/url.rsplit('/',1)[1]
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            partial=dest.with_suffix(dest.suffix+'.part')
            with urllib.request.urlopen(url,timeout=60) as response,partial.open('wb') as handle:
                while block:=response.read(1024**2):handle.write(block)
            partial.replace(dest)
        observed=hashlib.sha256(dest.read_bytes()).hexdigest()
        if observed!=item['sha256']:raise ValueError('Checksum mismatch: '+dest.name)
        print('Verified '+dest.name,flush=True)
    print('Expanded per-record timing CSVs are separately enumerated in ur_timestamp_acquisition.json.',flush=True)

if __name__=='__main__':main()
