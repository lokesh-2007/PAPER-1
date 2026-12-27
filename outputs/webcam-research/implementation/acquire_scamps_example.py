"""Acquire exactly the first four synthetic cases from the official example.

This is the streaming acquisition procedure used for this study, adapted to the
deliverable folder layout. No human-video validation follows from these data.
"""
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parents[3]
DEST=ROOT/'work/public-data/scamps'
URL='https://facesyntheticspubwedata.z6.web.core.windows.net/neurips-2022/scamps_videos_example.tar.gz'

def main():
    DEST.mkdir(parents=True,exist_ok=True);records=[]
    with urllib.request.urlopen(URL,timeout=90) as response,tarfile.open(fileobj=response,mode='r|gz') as archive:
        for item in archive:
            if not item.isfile() or not item.name.endswith('.mat'):continue
            if item.size>200*1024**2:raise ValueError('Unexpected member size')
            # Use basename only: never extract arbitrary archive paths.
            dest=DEST/Path(item.name).name
            source=archive.extractfile(item)
            if source is None:raise ValueError('Missing archive member')
            total=0
            with dest.with_suffix('.mat.part').open('wb') as handle:
                while block:=source.read(4*1024**2):handle.write(block);total+=len(block)
            if total!=item.size:raise ValueError('Truncated archive member')
            dest.with_suffix('.mat.part').replace(dest)
            with dest.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
            records.append({'file':dest.name,'archive_member':item.name,'bytes':total,'sha256':digest})
            print('Acquired synthetic '+dest.name,flush=True)
            if len(records)==4:break
    if len(records)!=4:raise ValueError('Incomplete example subset')
    (DEST/'subset_manifest.json').write_text(json.dumps({'url':URL,'synthetic':True,'selection':'First four .mat entries in official example tar archive, selected before outcomes','files':records},indent=2))

if __name__=='__main__':main()
