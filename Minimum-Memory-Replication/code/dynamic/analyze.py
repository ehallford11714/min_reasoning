"""Calibrate on layout zero, then evaluate held-out trajectories.

Run from the root with python code/dynamic/analyze.py. All probabilities refer to the
two-token forced choice. Use raw CSV with round-trip parsing for threshold decisions.
"""
import json
import numpy as np
import pandas as pd
from tree import ROOT, MODELS, GRID, PATHS, children

def group_data(frame,mode):
    cols=['main','other'] if mode=='chain' else ['main']
    p={};feature={};mem={};addr={}
    for path,dd in frame[frame['mode']==mode].groupby('path'):
        d=dd.sort_values(['layout','row'])
        assert (d.layout*16+d.row).tolist()==list(range(64))
        assert (d.step==len(path)-1).all()
        p[path]=d[cols].to_numpy()
        mem[path]=int(d.bytes.iloc[0]);assert d.bytes.nunique()==1
        addr[path]=d.address.to_numpy()
        f=d.feature.to_numpy()
        assert np.array_equal(feature.setdefault(path[:-1],f),f)
    assert set(p)=={s[:i] for s in PATHS for i in range(1,6)}
    return p,mem,addr,feature

def train(p,f):
    # Inputs to this function are sliced to ABCD before calibration.
    assert all(x.shape[0]==16 for x in [*p.values(),*f.values()])
    loss={h:abs(v-p['F'*len(h)]).mean(1) for h,v in p.items()}
    policy={}
    def fit(h):
        if len(h)==5:return np.zeros(16)
        opts={d:loss[h+d]+fit(h+d) for d in children(h,GRID)}
        cut=float(np.median(f[h]))
        hi=f[h]>cut
        actions=[]
        for sel in (~hi,hi):
            if not sel.any():sel=np.ones(16,dtype=bool)
            actions.append(min(opts,key=lambda a:(opts[a][sel].mean(),a)))
        policy[h]={'cut':cut,'actions':actions}
        return np.where(hi,opts[actions[1]],opts[actions[0]])
    fit('')
    best=min(GRID,key=lambda s:(sum(loss[s[:i]] for i in range(1,6)).mean(),s))
    return policy,best

def rollout(policy,f,i):
    h=''
    while len(h)<5:
        node=policy[h]
        h+=node['actions'][int(f[h][i]>node['cut'])]
    assert h in GRID
    return h

def gold(mode,l,r):
    bits=[int(i) for i in format(r,'04b')]
    if mode=='chain':return np.array([[bits[l],bits[(l+2)%4]]]*5)
    y=[];a=l
    for j in range(5):
        y.append([bits[a]])
        a=(2*a+bits[a])%4
    return np.array(y)

def evaluate(key,mode,data,policies,rows,steps):
    p,mem,addr,f=group_data(data,mode)
    policy,best=train({h:v[:16]for h,v in p.items()},{h:v[:16] for h,v in f.items()})
    policies[key][mode]=policy
    def retrieve(i,s):
        return np.stack([p[s[:j]][i] for j in range(1,6)])
    for i in range(16,64):
        l,r=divmod(i,16); y=gold(mode,l,r); ref=retrieve(i,'FFFFF')
        choice=rollout(policy,f,i)
        oracle=min(GRID,key=lambda s:(np.abs(retrieve(i,s)-ref).mean(),s))
        for arm,s in [(s,s) for s in PATHS]+[('adaptive',choice),('calbest',best),('oracle',oracle)]:
            v=retrieve(i,s); yhat=v>.5; match=yhat==(ref>.5); correct=yhat==y
            err=np.abs(v-ref)
            b=[mem[s[:j]] for j in range(1,6)]
            if s in GRID:assert sum(b)==sum(mem['6'*j]for j in range(1,6))
            changed=(~match).any(1)
            first=int(changed.argmax()) if changed.any() else 5
            base=dict(model=key,mode=mode,layout=l,row=r,arm=arm,path=s)
            rows.append(dict(**base,mae=err.mean(),agree=match.mean(),correct=correct.mean(),
                exact=int(match.all()),solved=int(correct.all()),first=first,peak=max(b),
                total=sum(b),final=err[-1].mean(),largest=err.max(),
                fixes=int((correct & ((ref>.5)!=y)).sum()),breaks=int(((~correct)&((ref>.5)==y)).sum())))
            for j in range(5):
                same=addr[s[:j+1]][i]==addr['F'*(j+1)][i]
                steps.append(dict(**base,step=j,precision=s[j],mae=err[j].mean(),
                    agree=match[j].mean(),correct=correct[j].mean(),same_address=int(same),
                    same_history=int(first>=j),peakbytes=b[j],first_change=int(first==j),
                    margin=float(abs(ref[j]-.5).min())))
def main():
    rows=[];steps=[];policies={}
    for k in list(MODELS)[1:]:
        assert (ROOT/k/'complete').exists(),k
        df=pd.read_csv(ROOT/k/'branches.csv',dtype={'path':str},float_precision='round_trip')
        assert len(df)==6272
        policies[k]={}
        for mode in ['chain','walk']:evaluate(k,mode,df,policies,rows,steps)
    (ROOT/'policies.json').write_text(json.dumps(policies,indent=2,sort_keys=True)+'\n')
    a=pd.DataFrame(rows); b=pd.DataFrame(steps)
    a.to_csv(ROOT/'paths.csv',index=False); b.to_csv(ROOT/'steps.csv',index=False)
    for path,keys in [('bymodel',['model','mode','arm']),('bymode',['mode','arm']),('pooled',['arm']),
                      ('bylayout',['model','mode','layout','arm'])]:
        d=a.groupby(keys).agg(n=('mae','size'),mae=('mae','mean'),agree=('agree','mean'),
            correct=('correct','mean'),exact=('exact','sum'),solved=('solved','sum'),
            peak=('peak','max'),total=('total','mean'),final=('final','mean'),largest=('largest','max'),
            fixes=('fixes','sum'),breaks=('breaks','sum'))
        d.to_csv(ROOT/(path+'.csv'))
    b.groupby(['mode','arm','step'])[['mae','agree','correct','same_address','same_history','first_change']].mean().to_csv(ROOT/'curves.csv')
    a.groupby(['model','mode','arm','path']).size().rename('n').to_csv(ROOT/'choices.csv')
    print('PASS',len(a),'path records and',len(b),'step records')
if __name__=='__main__':main()
