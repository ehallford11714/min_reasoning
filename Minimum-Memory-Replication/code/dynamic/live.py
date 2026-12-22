"""Exploratory replication of the causal policy and 6-bit paired suffix effects.
Outputs are scored only after inference. From the root run
python code/dynamic/live.py --weights weights distil neo smol qbase
"""
import json,sys,csv,argparse
from pathlib import Path
from tree import ROOT,MODELS,GRID
import torch as t
import numpy as np
import pandas as pd
from experiment import Net,encode,restore,observe,hop,controls,setup,size
from analyze import train

def abc(k,mode):
    # Only calibration is used when independently fitting the policy.
    with (ROOT/k/'branches.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['layout']=='0' and r['mode']==mode]
    p={};f={}
    for r in rows:
        path=r['path'];i=int(r['row'])
        p.setdefault(path,[None]*16)[i]=[float(r[c]) for c in ('main','other') if r[c]]
        f.setdefault(path[:-1],[None]*16)[i]=float(r['feature'])
    return train({h:np.array(g)for h,g in p.items()},{h:np.array(g)for h,g in f.items()})[0]

@t.no_grad()
def single(m,mode,policy):
    # No siblings and no native/reference queries. Use exactly one path per row.
    # Batch order and size held fixed to avoid a simultaneous kernel change.
    ls=[0,1,2,3];names,initial=controls(ls);addr=initial
    x=setup(m,ls);hist=['']*64; log=[]
    for j in range(5):
        for i,v in enumerate(observe(x)):
            ctrl=policy[hist[i]];hist[i]+=ctrl['actions'][int(v>ctrl['cut'])]
        packets=[encode(x[:,:,i:i+1],int(h[-1]))for i,h in enumerate(hist)]
        del x
        x=t.cat([restore(z,int(h[-1])) for z,h in zip(packets,hist)],2)
        counts=[size(z) for z in packets]
        del packets
        p,x,nxt=hop(m,x,mode,names,initial,addr,j)
        for i in range(16,64):
            log.append(dict(mode=mode,layout=i//16,row=i%16,step=j,path=hist[i],address=addr[i],
                      main=p[i][0],other=p[i][1]if len(p[i])>1 else '',bytes=counts[i]))
        addr=nxt
    assert all(s in GRID for s in hist)
    return log

@t.no_grad()
def hybrids(m,mode):
    # Exactly i lossy writes followed by the model's native policy. Tree prefix
    # sharing is for measurement only. The suffix uses its own greedy actions.
    ls=[0,1,2,3];names,initial=controls(ls);out=[]
    def walk(x,a,h):
        j=len(h)
        for b in ([32] if 'F' in h else [32,6]):
            s=h+('F' if b==32 else '6')
            r=restore(encode(x,b),b)
            ps,y,addr=hop(m,r,mode,names,initial,a,j)
            if j<4:walk(y,addr,s)
            else:
                for i in range(16,64):
                    for u,v in enumerate(ps[i]):
                        out.append(dict(mode=mode,layout=i//16,row=i%16,slot=u,
                            writes=s.count('6'),path=s,terminal=v,addr=a[i]))
    walk(setup(m,ls),initial,'')
    return out
def main(k,opt):
    cfg=json.loads((ROOT/k/'config.json').read_text())
    t.set_num_threads(cfg['threads'])
    m=Net(Path(opt.weights)/MODELS[k].split('/')[-1])
    live=[];hy=[]
    for mode in ['chain','walk']:
        live+=single(m,mode,abc(k,mode))
        print('Live',k,mode,flush=True)
        hy+=hybrids(m,mode)
        print('Hybrids',k,mode,flush=True)
    pd.DataFrame(live).to_csv(ROOT/k/'live.csv',index=False)
    pd.DataFrame(hy).to_csv(ROOT/k/'hybrids.csv',index=False)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--weights',default='weights');a.add_argument('keys',nargs='+')
    opt=a.parse_args()
    for k in opt.keys:main(k,opt)
