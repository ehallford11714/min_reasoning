"""Fetch immutable public checkpoints to local disk. Verify bytes against saved model config."""
import argparse,hashlib,json,subprocess,os
from pathlib import Path
SNAPSHOTS={
    "pilot":"a39f36b100fe8a5377810d56c3f4789b9c53ac42",
    "gpt":"607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "instruct":"b5f4b394abe60fe0e4d666139e57bfce520302a9",
    "base":"93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "coder":"ea3f2471cf1b1f0db85067f1ef93848e38e88c25"}
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(root,name,verify):
    meta=json.loads((Path('results')/name/'config.json').read_text())
    rev=SNAPSHOTS[name]; repo=meta['model']
    target=root/repo.split('/')[-1];target.mkdir(exist_ok=True,parents=True)
    for file,checksum in meta['files'].items():
        path=target/file
        if not path.exists() and not verify:
            tmp=path.with_suffix(path.suffix+'.part')
            subprocess.run(['curl','-fL','--retry','3','-o',str(tmp),
                            f'https://huggingface.co/{repo}/resolve/{rev}/{file}'],check=True)
            if digest(tmp)!=checksum: raise ValueError(f'Unexpected file {tmp}')
            os.replace(tmp,path)
        if digest(path)!=checksum: raise ValueError(f'Unexpected file {path}')
        print('PASS',name,file)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--weights',type=Path,default=Path('weights'))
    a.add_argument('--verify-only',action='store_true')
    a.add_argument('models',nargs='*')
    args=a.parse_args()
    for name in (args.models or SNAPSHOTS): fetch(args.weights,name,args.verify_only)
