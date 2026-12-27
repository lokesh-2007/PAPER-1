"""Opt-in supporting downloads with expected checksums; no camera access."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RESOURCES={
 'face-model':('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task','work/public-data/models/face_landmarker.task','64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff',3758596),
 'lgi-example':('https://www.dropbox.com/s/vv6ethy5az16wt4/example_data.mat?dl=1','work/public-data/lgi-example/example_data.mat','73d7d7db5e1cd1e98879d1dd52f4e36223880b5399b43c9ca4303cefc3c9a0fe',188408298),
}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('resource',choices=RESOURCES);a=p.parse_args()
    url,name,expected,size=RESOURCES[a.resource];dest=ROOT/name;dest.parent.mkdir(parents=True,exist_ok=True)
    candidate=dest
    if not dest.exists():
        candidate=dest.with_suffix(dest.suffix+'.part')
        with urllib.request.urlopen(url,timeout=90) as response,candidate.open('wb') as f:
            total=0
            while block:=response.read(1024**2):
                total+=len(block)
                if total>size:raise ValueError('Unexpected download size')
                f.write(block)
    with candidate.open('rb') as f:observed=hashlib.file_digest(f,'sha256').hexdigest()
    if candidate.stat().st_size!=size or observed!=expected:raise ValueError('Source differs from the recorded resource; investigate before use')
    if candidate!=dest:candidate.replace(dest)
    print(json.dumps({'verified':True,'resource':a.resource,'bytes':size,'sha256':observed}))
if __name__=='__main__':main()
