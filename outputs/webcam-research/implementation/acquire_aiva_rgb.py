"""Reproduce acquisition of all 33 official AIVA RGB/HR/session members.

Academic noncommercial use only: archive README is stricter than Zenodo metadata.
Standard HTTP ranges select public ZIP members; no access control is bypassed.
Raw images and birth-date metadata must not be added to the paper/results ZIP.
"""
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import struct
import urllib.request
import zipfile
import zlib

ROOT=Path(__file__).resolve().parents[3]
DEST=ROOT/'work/public-data/aiva'
URL='https://zenodo.org/api/records/14764535/files/aiva-dataset.zip/content'

class RemoteArchive(io.RawIOBase):
    def __init__(self,size):self.size=size;self.pos=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        return self.pos
    def read(self,n=-1):
        n=min(n if n>=0 else self.size-self.pos,self.size-self.pos)
        if n<=0:return b''
        request=urllib.request.Request(URL,headers={'Range':f'bytes={self.pos}-{self.pos+n-1}'})
        with urllib.request.urlopen(request,timeout=90) as response:
            if response.status!=206:raise ValueError('Server did not honour HTTP range')
            data=response.read(n)
        self.pos+=len(data);return data

def acquire(item):
    dest=DEST/Path(item['name']).name
    if not dest.exists():
        start=item['offset'];stop=start+30+len(item['name'].encode())+65535+item['compressed']
        request=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{stop}'})
        with urllib.request.urlopen(request,timeout=90) as response:
            if response.status!=206:raise ValueError('HTTP range not honoured')
            header=struct.unpack('<4s5H3I2H',response.read(30))
            if header[0]!=b'PK\x03\x04' or header[3] not in [0,8]:raise ValueError('Unsupported ZIP header')
            response.read(header[9]+header[10]);remaining=item['compressed'];crc=0;total=0
            inflater=zlib.decompressobj(-15) if header[3]==8 else None
            partial=dest.with_suffix(dest.suffix+'.part')
            with partial.open('wb') as handle:
                while remaining:
                    block=response.read(min(2*1024**2,remaining))
                    if not block:raise ValueError('Truncated ZIP member')
                    remaining-=len(block);data=inflater.decompress(block) if inflater else block
                    handle.write(data);total+=len(data);crc=zlib.crc32(data,crc)
                if inflater:
                    data=inflater.flush();handle.write(data);total+=len(data);crc=zlib.crc32(data,crc)
            if total!=item['bytes'] or crc&0xffffffff!=item['crc32']:raise ValueError('Member size/CRC mismatch')
            partial.replace(dest)
    if dest.stat().st_size!=item['bytes']:raise ValueError('Existing member size mismatch')
    with dest.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
    print('Verified size/download: '+dest.name,flush=True)
    return dict(item,file=dest.name,sha256=digest)

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen('https://zenodo.org/api/records/14764535',timeout=40) as response:metadata=json.load(response)
    size=next(i['size'] for i in metadata['files'] if i['key']=='aiva-dataset.zip')
    with zipfile.ZipFile(RemoteArchive(size)) as archive:
        items=[{'name':i.filename,'bytes':i.file_size,'compressed':i.compress_size,'offset':i.header_offset,'crc32':i.CRC} for i in archive.infolist()
               if not i.filename.startswith('__MACOSX/') and i.filename.endswith(('-rgb.mp4','-hr.json','-session.json'))]
    files=[];errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(acquire,item):item['name'] for item in items}
        for future in concurrent.futures.as_completed(jobs):
            try:files.append(future.result())
            except Exception as exc:errors.append({'name':jobs[future],'error':str(exc)})
    (DEST/'acquisition_manifest.json').write_text(json.dumps({'source':URL,'record_doi':'10.5281/zenodo.14764535','licence_note':'Noncommercial academic use; see conflicting record/README terms','files':files,'errors':errors},indent=2))
    print(json.dumps({'files':len(files),'errors':len(errors)}))

if __name__=='__main__':main()
