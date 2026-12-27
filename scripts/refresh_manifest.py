"""Explicitly record checksums for a reviewed release, never on benchmark startup."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
IGNORED={'.git','work','.venv','venv','__pycache__','.pytest_cache'}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write',action='store_true');a=p.parse_args()
    hashes={}
    for f in sorted(ROOT.rglob('*')):
        relative=f.relative_to(ROOT)
        if not f.is_file() or any(x in IGNORED for x in relative.parts) or f.name=='ARTIFACT_MANIFEST.json':continue
        hashes[relative.as_posix()]=hashlib.sha256(f.read_bytes()).hexdigest()
    if a.write:(ROOT/'ARTIFACT_MANIFEST.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'files':len(hashes),'manifest_written':a.write}))
if __name__=='__main__':main()
