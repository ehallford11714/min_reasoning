"""Exploratory paid-revelation analysis, with no additional network calls.

Address j arrives as two bits, most significant first. Each observed bit has
a fixed price. A compulsory deletion must be made by the second observation.
Measurements are frozen. Equality in the timing comparison means stop.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import load_model
from design import MODELS,TASKS,ROOT,WEIGHTS,route,changes
FEE=.005
TOL=1e-12
# The four rows mark the branches where a second observation is purchased.
SUBSETS=np.asarray([[0,0],[0,1],[1,0],[1,1]])
def tied(v):
    mask=v-v.min(-1,keepdims=True)<=TOL
    return mask/mask.sum(-1,keepdims=True)
def plan(x,z,h):
    # x: predicted action-by-address costs. z: actual costs.
    # Root, child and leaf conditional probabilities.
    w=WEIGHTS
    mass=w.reshape(4,2,2).sum(-1)
    child=w.reshape(4,2,2)/mass[...,None]
    def grouped(d):
        p=np.einsum('iaj,hj->iha',d,w)
        q=np.einsum('ialj,hlj->ihla',d.reshape(64,4,2,2),child)
        r=d.transpose(0,2,1).reshape(64,2,2,4)
        return p,q,r
    p,q,r=grouped(x)
    A,B,C=grouped(z)
    M=p.min(-1);c=q.min(-1);l=r.min(-1)
    leaf=np.einsum('ilj,hlj->ihl',l,child)
    gain=M-(c*mass).sum(-1)
    diff=c-leaf
    assert gain.min()>-TOL and diff.min()>-TOL
    G=gain[:,:,None]+np.einsum('ihl,hl,sl->ihs',diff,mass,SUBSETS)
    steps=1+np.einsum('hl,sl->hs',mass,SUBSETS)
    ceiling=(G/steps).max(-1)
    more=diff>h+TOL
    advantage=gain+(mass*np.maximum(diff-h,0)).sum(-1)-h
    first=advantage>TOL
    assert np.max(abs((G-steps*h).max(-1)-advantage))<TOL
    assert np.all(ceiling[first]>h) and np.all(ceiling[~first]<=h+2*TOL)
    terminal=np.einsum('ilj,hlj->ihl',(tied(r)*C).sum(-1),child)
    half=(tied(q)*B).sum(-1)
    immediate=(tied(p)*A).sum(-1)
    service=np.where(first,(np.where(more,terminal,half)*mass).sum(-1),immediate)
    paid=first*(1+(mass*more).sum(-1))
    return dict(gain=np.maximum(0,gain),ceiling=np.maximum(0,ceiling),wait=first,
                paid=paid,loss=service,bill=service+h*paid,immediate=immediate,
                exante=M-np.maximum(advantage,0))
def run(key,base):
    x,f,_=load_model(base/key,key)
    u=x.p.to_numpy().reshape(64,5,4)
    rows=[]
    for task in TASKS:
        y=changes(f[task].to_numpy().reshape(64,5,4))
        proxy=changes(route(u) if task=='walk' else u)
        oracle=plan(y,y,FEE)
        act=plan(proxy,y,FEE)
        assert np.max(abs(oracle['bill']-oracle['exante']))<3*TOL
        assert np.min(act['bill']-oracle['bill'])>-3*TOL
        assert np.max(oracle['bill']-oracle['immediate'])<3*TOL
        for i,h in np.ndindex((64,4)):
            rows.append(dict(model=key,task=task,i=i,priority=h,fee=FEE,
                gain=oracle['gain'][i,h],ceiling=oracle['ceiling'][i,h],predict_ceiling=act['ceiling'][i,h],
                should_wait=int(oracle['wait'][i,h]),did_wait=int(act['wait'][i,h]),
                predicted_immediate=act['immediate'][i,h],oracle_immediate=oracle['immediate'][i,h],
                steps=act['paid'][i,h],actual=act['bill'][i,h],oracle=oracle['bill'][i,h],
                regret=act['bill'][i,h]-oracle['bill'][i,h]))
    return rows
def test():
    # A balanced XOR-like distinction within each half, no one-step benefit
    # under equal posterior weights inside each branch (priority weighted here).
    x=np.tile(np.array([[0.,1,0,1],[1.,0,1,0],[1.,1,1,1],[1.,1,1,1]])[None],(64,1,1))
    out=plan(x,x,.05)
    assert abs(out['gain']).max()<TOL and abs(out['ceiling']-.10).max()<TOL
    assert out['wait'].all() and not plan(x,x,.1)['wait'].any()
    assert abs(out['bill']-.1).max()<TOL
    print('PASS two-bit example and tie behavior')
if __name__=='__main__':
    test()
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('--root',type=Path,default=ROOT)
    base=arg.parse_args().root
    raw=pd.DataFrame([r for k in MODELS for r in run(k,base)])
    raw.to_csv(base/'waiting.csv',index=False)
    agg=raw.groupby(['model','task'],sort=False).agg({c:('sum' if c in ['should_wait','did_wait'] else 'mean')
                                               for c in raw.columns[4:]})
    agg.to_csv(base/'waiting-summary.csv')
    print(agg.round(5).to_string())
