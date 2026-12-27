"""Catch accidental raw-data, credential and local-path additions before release."""
import ast,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
IGNORE={'.git','work','.venv','venv','__pycache__','.pytest_cache'}
def main():
    failures=[];count=0
    for p in ROOT.rglob('*'):
        if not p.is_file() or any(part in IGNORE for part in p.relative_to(ROOT).parts):continue
        count+=1
        if p.suffix.lower() in {'.mp4','.avi','.mat','.npz','.task','.pem','.key'} or p.name.endswith(('-session.json','-hr.json')):failures.append(str(p.relative_to(ROOT))+': excluded data/key asset')
        if p.suffix.lower() in {'.py','.md','.json','.txt','.yml','.yaml'}:
            text=p.read_text(encoding='utf-8')
            if p.suffix=='.py':ast.parse(text,filename=str(p))
            for pattern in [r'ghp_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{30,}',r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',r'AKIA[0-9A-Z]{16}']:
                if re.search(pattern,text):failures.append(str(p.relative_to(ROOT))+': possible credential')
            if re.search(r'C:[\\/]+Users[\\/]+lokes',text,re.I):failures.append(str(p.relative_to(ROOT))+': local absolute user path')
    if failures:raise SystemExit('\n'.join(failures))
    print(json.dumps({'release_check_passed':True,'files_checked':count}))
if __name__=='__main__':main()
