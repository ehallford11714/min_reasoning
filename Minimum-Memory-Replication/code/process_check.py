"""Independent restart check: encoding worker exits before the reading worker starts."""
import sys, os, csv, tempfile, subprocess, json, argparse, random
from pathlib import Path
ARMS=[('native',0),('shade',16),('pca',16),('quant',4),('quant',8),('recon',4)]
def tag(k,d): return k+(str(d) if d else '')
def worker(mode,root,tmp):
    from run import Frozen,MODELS,data,restart,clock,total
    import torch
    torch.set_num_threads(3)
    m=Frozen(root/'gpt2')
    if mode=='encode':
        m.fit()
        ps,_,_=data(1,'alias')
        idx=list(range(16)); random.Random(23991).shuffle(idx)
        (tmp/'evaluation_order.json').write_text(json.dumps(idx))
        ps=[ps[i] for i in idx]
        with torch.no_grad():
            x=m.pre(ps)
            for name,r in ARMS:
                atoms=m.atoms(name,r)
                payload=m.encode(name,r,x,ps,atoms)
                torch.save(dict(payload=payload,atoms=atoms),tmp/(tag(name,r)+'.pt'))
        return
    # No data() call, calibration, prefix model execution, or order file in this branch.
    with torch.no_grad():
        for name,r in ARMS:
            f=tmp/(tag(name,r)+'.pt')
            packet=torch.load(f,weights_only=True,map_location='cpu')
            assert set(packet)=={'payload','atoms'}
            ret={}
            for style in ['plain','comment']:
                pred,_,_=restart(m,name,r,packet['payload'],packet['atoms'],32,m.suffix('WXYZ',style))
                ret[style]=pred.tolist()
            (tmp/(tag(name,r)+'.json')).write_text(json.dumps(ret))
            del packet,ret,pred

def main(root):
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        for mode in ('encode','read'):
            subprocess.run([sys.executable,__file__,'--weights',str(root),'--stage',mode,'--tmp',folder],check=True)
        order=json.loads((tmp/'evaluation_order.json').read_text())
        with open('results/gpt/predictions.csv') as f:
            p={(tag(o['method'],int(o['rate'])),o['style'],int(o['row']),int(o['question'])):float(o['p'])
               for o in csv.DictReader(f) if o['layout']=='1' and o['family']=='alias'}
        records=[]
        for name,r in ARMS:
            k=tag(name,r); out=json.loads((tmp/(k+'.json')).read_text())
            pairs=[(s,p[k,style,original,q]) for style in out for i,original in enumerate(order)
                   for q,s in enumerate(out[style][i])]
            records.append(dict(codec=k,n=len(pairs),max_abs=max(abs(a-b) for a,b in pairs),
                                decision_flips=sum((a>.5)!=(b>.5) for a,b in pairs)))
        print(records)
        Path('results/process-check.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=Path('weights'))
    p.add_argument('--stage',choices=['encode','read'])
    p.add_argument('--tmp',type=Path)
    a=p.parse_args()
    if a.stage:worker(a.stage,a.weights,a.tmp)
    else:main(a.weights)
