"""Post hoc validation of the two-transition signed decomposition and margin certificate."""
import numpy as np
import pandas as pd
from design import ROOT,MODELS,weight,route,changes,WEIGHTS
from analyze import load_model,tied,select
from pathlib import Path
import argparse

def ask(p,address):return np.take_along_axis(p,address,axis=-1)
def advance(j,p):return (j*2+(p>.5))%4
def audit(k,root):
    x,z,forecast=load_model(root/k,k)
    p=x.p.to_numpy().reshape(64,5,4)
    def cube(name):return z[name].to_numpy().reshape(64,5,4)
    j0=np.broadcast_to(np.arange(4),p.shape)
    a1,a2=cube('j1'),cube('j2')
    s1=advance(j0,p)
    s2=advance(s1,ask(p,s1))
    h=ask(p,s2)
    assert (route(p)==h).all()
    e=cube('walk')-ask(p,a2)
    r=ask(p,a2)-h
    assert np.max(abs(e+r-(cube('walk')-h)))<1e-13
    m0=np.abs(cube('delay')-p)<np.abs(p-.5)
    m1=np.abs(cube('second')-ask(p,a1))<np.abs(ask(p,a1)-.5)
    safe=m0&m1
    assert ((~safe)|((s1==a1)&(s2==a2))).all()
    diff=(a2!=s2)
    assert (abs(r)<=diff).all()
    wrong0=(p>.5)!=(cube('delay')>.5)
    wrong1=(ask(p,a1)>.5)!=(cube('second')>.5)
    assert ((~diff)|wrong0|wrong1).all()
    for score,t in [(p,cube('delay')),(ask(p,a1),cube('second'))]:
        assert np.isfinite(score).all() and np.isfinite(t).all()
    effect_e=weight(changes(e));effect_r=weight(changes(r))
    actual=weight(changes(cube('walk')));predicted=weight(changes(h))
    dev=abs(predicted-actual)
    limit=effect_e+effect_r
    assert np.max(dev-limit)<1e-12
    w=tied(predicted);best=tied(actual)
    assert np.max(select(w,actual)-select(best,actual)-select(w+best,limit))<2.e-12
    out=[]
    for i,pr,a in np.ndindex((64,4,4)):
        out.append(dict(model=k,i=i,priority=pr,a=a,actual=actual[i,pr,a],predicted=predicted[i,pr,a],
                      estimate_error=dev[i,pr,a],readout_term=effect_e[i,pr,a],routing_term=effect_r[i,pr,a]))
    m=[]
    for label,s in [('intact',slice(None,1)),('deleted',slice(1,None))]:
        m.append(dict(model=k,status=label,cases=diff[:,s].size,first_miss=wrong0[:,s].sum(),
            wrong_final_address=diff[:,s].sum(),both_margins_safe=safe[:,s].sum(),
            readout_abs=abs(e[:,s]).mean(),routing_abs=abs(r[:,s]).mean(),
            forecast_abs=abs(cube('walk')[:,s]-h[:,s]).mean()))
    return out,m
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT);root=parser.parse_args().root
    z=[audit(k,root) for k in MODELS]
    for i,f in enumerate(['route-bounds','route-summary']):
        out=pd.DataFrame([row for a in z for row in a[i]])
        out.to_csv(root/(f+'.csv'),index=False)
        if i==1:print(out.to_string(index=False))
        else:print(out.groupby('model')[['estimate_error','readout_term','routing_term']].mean().to_string())
